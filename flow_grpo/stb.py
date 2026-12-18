"""STB (Smooth Then Balance) multi-objective optimizer for DiffusionNFT.

``STB`` is the optimizer behind the ``stb`` training mode. On every refresh step it

  1. (smooth) optionally keeps a bias-corrected EMA of each globally averaged
     objective gradient (``gradient_momentum``, mu in the paper);
  2. (balance) normalizes the smoothed gradients, solves the preference-anchored
     min-norm problem min_w 0.5 ||G (w + lambda p)||^2 over the simplex
     (``_anchored_min_norm_simplex``), mixes the solution with the anchor p, and restores the
     natural gradient scale (``rescale``);
  3. smooths the resulting coefficients with an EMA (``ema_decay``, zeta) and
     caches them for the following ``refresh_interval - 1`` amortized
     one-backward updates.
"""

import torch
import torch.distributed as dist


def _anchored_min_norm_simplex(gram, anchor, lamda, max_iter=250, tol=1e-7):
    """Solve min_w .5 (w + lambda*p)^T G (w + lambda*p), w in simplex."""
    k = gram.shape[0]
    weight = torch.full((k,), 1.0 / k, device=gram.device, dtype=gram.dtype)
    anchor = anchor.to(device=gram.device, dtype=gram.dtype)
    for _ in range(max_iter):
        shifted = weight + float(lamda) * anchor
        grad = gram @ shifted
        vertex = torch.argmin(grad)
        direction = -weight
        direction[vertex] += 1.0
        denom = direction @ gram @ direction
        if denom <= 0:
            break
        gamma = torch.clamp(-(direction @ gram @ shifted) / denom, 0.0, 1.0)
        new_weight = weight + gamma * direction
        if torch.max(torch.abs(new_weight - weight)) < tol:
            weight = new_weight
            break
        weight = new_weight
    return weight / weight.sum().clamp_min(1e-12)


class STB:
    """Globally synchronized Smooth-Then-Balance optimizer with amortized one-backward updates."""

    state_filename = "stb_state.pt"

    def __init__(
        self,
        reward_names,
        params,
        device,
        lamda=0.3,
        anchor_weights=None,
        normalize=True,
        rescale=True,
        floor=1e-6,
        refresh_interval=10,
        ema_decay=0.7,
        gradient_momentum=0.0,
        gradient_diagnostics=False,
    ):
        self.reward_names = list(reward_names)
        self.params = list(params)
        self.device = device
        self.lamda = float(lamda)
        if self.lamda < 0:
            raise ValueError("anchor lambda must be non-negative")
        if anchor_weights is None:
            anchor = torch.ones(len(self.reward_names), device=device)
        else:
            anchor = torch.as_tensor(anchor_weights, device=device, dtype=torch.float32)
        if anchor.numel() != len(self.reward_names) or not torch.isfinite(anchor).all() or (anchor < 0).any():
            raise ValueError("anchor weights must be finite, non-negative, and match reward count")
        if anchor.sum() <= 0:
            raise ValueError("anchor weights must have positive sum")
        self.anchor = anchor / anchor.sum()
        self.normalize = bool(normalize)
        self.rescale = bool(rescale)
        self.floor = float(floor)
        self.refresh_interval = int(refresh_interval)
        self.ema_decay = float(ema_decay)
        self.gradient_momentum = float(gradient_momentum)
        if not 0.0 <= self.gradient_momentum < 1.0:
            raise ValueError("gradient momentum must be in [0, 1)")
        self.gradient_diagnostics = bool(gradient_diagnostics)
        self.alpha_bar = self.anchor.clone()
        self.reward_buf = [
            [torch.zeros_like(param, dtype=torch.float32) for param in self.params]
            for _ in self.reward_names
        ]
        self.kl_buf = [torch.zeros_like(param, dtype=torch.float32) for param in self.params]
        self.fused_buf = [torch.zeros_like(param, dtype=torch.float32) for param in self.params]
        self.reward_count = torch.zeros(len(self.reward_names), device=device)
        self.kl_count = torch.zeros((), device=device)
        self.fused_count = torch.zeros((), device=device)
        self.momentum_step = 0
        self.momentum_buf = (
            [
                torch.zeros(
                    sum(param.numel() for param in self.params),
                    device=device,
                    dtype=torch.float32,
                )
                for _ in self.reward_names
            ]
            if self.gradient_momentum > 0
            else []
        )
        # Per-objective EMA ages used for bias correction. momentum_step is the
        # total refresh count.
        self.momentum_ages = [0] * len(self.momentum_buf)
        self.previous_raw_buf = (
            [
                torch.zeros(
                    sum(param.numel() for param in self.params),
                    device=device,
                    dtype=torch.float32,
                )
                for _ in self.reward_names
            ]
            if self.gradient_diagnostics
            else []
        )
        self.has_previous_raw = False
        self.previous_raw_gram = None
        self.previous_momentum_gram = None

    def reset(self):
        for group in self.reward_buf:
            for tensor in group:
                tensor.zero_()
        for tensor in self.kl_buf:
            tensor.zero_()
        for tensor in self.fused_buf:
            tensor.zero_()
        self.reward_count.zero_()
        self.kl_count.zero_()
        self.fused_count.zero_()

    def is_refresh(self, global_step):
        return int(global_step) % self.refresh_interval == 0

    def cached_alpha(self):
        return self.alpha_bar.detach()

    def state_dict(self):
        return {
            "alpha_bar": self.alpha_bar.detach().cpu().clone(),
            "anchor": self.anchor.detach().cpu().clone(),
            "lamda": self.lamda,
            "gradient_momentum": self.gradient_momentum,
            "momentum_step": self.momentum_step,
            "momentum_ages": list(self.momentum_ages),
            "momentum_buf": [tensor.detach().cpu().clone() for tensor in self.momentum_buf],
            "has_previous_raw": self.has_previous_raw,
            "previous_raw_buf": [tensor.detach().cpu().clone() for tensor in self.previous_raw_buf],
            "previous_raw_gram": (
                None if self.previous_raw_gram is None else self.previous_raw_gram.detach().cpu().clone()
            ),
            "previous_momentum_gram": (
                None
                if self.previous_momentum_gram is None
                else self.previous_momentum_gram.detach().cpu().clone()
            ),
        }

    def load_state_dict(self, state):
        alpha = state.get("alpha_bar")
        if alpha is not None and alpha.numel() == self.alpha_bar.numel():
            self.alpha_bar.copy_(alpha.to(self.device, dtype=self.alpha_bar.dtype))
            self.alpha_bar.div_(self.alpha_bar.sum().clamp_min(1e-12))
        saved_momentum = state.get("momentum_buf", [])
        if len(saved_momentum) == len(self.momentum_buf):
            for target, source in zip(self.momentum_buf, saved_momentum):
                if target.shape == source.shape:
                    target.copy_(source.to(self.device, dtype=target.dtype))
            self.momentum_step = int(state.get("momentum_step", 0))
            ages = state.get(
                "momentum_ages", [self.momentum_step] * len(self.momentum_buf)
            )
            if len(ages) != len(self.momentum_buf) or any(
                not isinstance(age, int) or age < 0 for age in ages
            ):
                raise ValueError("invalid per-objective momentum ages in checkpoint")
            self.momentum_ages = list(ages)
        saved_previous = state.get("previous_raw_buf", [])
        if len(saved_previous) == len(self.previous_raw_buf):
            for target, source in zip(self.previous_raw_buf, saved_previous):
                if target.shape == source.shape:
                    target.copy_(source.to(self.device, dtype=target.dtype))
            self.has_previous_raw = bool(state.get("has_previous_raw", False))
        for attribute in ("previous_raw_gram", "previous_momentum_gram"):
            saved_gram = state.get(attribute)
            if saved_gram is not None and self.gradient_diagnostics:
                setattr(self, attribute, saved_gram.to(self.device, dtype=torch.float32))

    def _capture(self, target):
        for buffer, param in zip(target, self.params):
            if param.grad is not None:
                buffer.add_(param.grad.detach().float())
                param.grad = None

    def capture_reward(self, index, sample_count=1.0):
        self._capture(self.reward_buf[index])
        self.reward_count[index] += float(sample_count)

    def capture_kl(self):
        self._capture(self.kl_buf)
        self.kl_count += 1.0

    def capture_fused(self):
        self._capture(self.fused_buf)
        self.fused_count += 1.0

    @staticmethod
    def _all_reduce_mean(flat, count):
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
        return flat / count.clamp_min(1.0)

    def _solve_refresh_direction(self, gradients, norms, active):
        """Solve the anchored min-norm problem without mutating the coefficient EMA."""
        basis = [
            gradients[index] / norms[index] if self.normalize else gradients[index]
            for index in active
        ]
        gram = torch.stack(
            [torch.stack([torch.dot(left, right) for right in basis]) for left in basis]
        )
        anchor = self.anchor[active]
        anchor = anchor / anchor.sum().clamp_min(1e-12)
        raw_weight = (
            torch.ones(1, device=self.device)
            if len(active) == 1
            else _anchored_min_norm_simplex(gram, anchor, self.lamda)
        )
        effective = (raw_weight + self.lamda * anchor) / (1.0 + self.lamda)
        effective = effective / effective.sum().clamp_min(1e-12)
        scale = norms[active].mean() if self.rescale else norms.new_ones(())
        direction = torch.zeros_like(gradients[active[0]])
        for coeff, vector in zip(effective, basis):
            direction.add_(coeff * scale * vector)
        return basis, anchor, raw_weight, effective, scale, direction

    @torch.no_grad()
    def solve_write(self, kl_weight):
        gradients = []
        counts = self.reward_count.clone()
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        for index, group in enumerate(self.reward_buf):
            flat = torch.cat([tensor.reshape(-1) for tensor in group])
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            gradients.append(flat / counts[index].clamp_min(1.0))

        raw_gradients = gradients
        raw_norms = torch.stack([gradient.norm() for gradient in raw_gradients])

        # Optional temporal EMA of each objective gradient. Bias correction
        # preserves the initial gradient scale. This is deliberately separate
        # from AdamW momentum: it stabilizes the Gram matrix and
        # conflict direction across refresh windows.
        momentum_temporal_cosines = None
        if self.gradient_momentum > 0:
            self.momentum_step += 1
            smoothed = []
            momentum_temporal_cosines = []
            for index, (buffer, gradient) in enumerate(
                zip(self.momentum_buf, gradients)
            ):
                age = self.momentum_ages[index]
                if age > 0:
                    previous_smoothed = (
                        buffer / (1.0 - self.gradient_momentum**age)
                    ).clone()
                self.momentum_ages[index] = age + 1
                correction = 1.0 - self.gradient_momentum ** (age + 1)
                buffer.mul_(self.gradient_momentum).add_(
                    gradient, alpha=1.0 - self.gradient_momentum
                )
                current_smoothed = buffer / correction
                smoothed.append(current_smoothed)
                if age > 0:
                    momentum_temporal_cosines.append(
                        float(
                            self._cosine(
                                current_smoothed,
                                previous_smoothed,
                                current_smoothed.norm(),
                                previous_smoothed.norm(),
                            )
                        )
                    )
                else:
                    momentum_temporal_cosines.append(0.0)
            gradients = smoothed

        solver_gradients = gradients
        solver_norms = torch.stack([gradient.norm() for gradient in solver_gradients])

        norms = solver_norms
        max_norm = norms.max()
        active = [
            index
            for index, gradient in enumerate(gradients)
            if counts[index] > 0
            and torch.isfinite(gradient).all()
            and norms[index] > 0
            and norms[index] >= self.floor * max_norm
        ]
        info = {
            "mtl_num_active": float(len(active)),
            "mtl_anchor_lambda": self.lamda,
            "mtl_anchor_fraction": self.lamda / (1.0 + self.lamda),
            "mtl_gradient_momentum": self.gradient_momentum,
            "mtl_momentum_step": float(self.momentum_step),
            **{
                f"mtl_gnorm_{name}": float(norms[index])
                for index, name in enumerate(self.reward_names)
            },
        }
        if self.gradient_diagnostics:
            self._add_gradient_diagnostics(
                info,
                raw_gradients,
                raw_norms,
                solver_gradients,
                solver_norms,
                momentum_temporal_cosines,
            )
        if not active:
            return False, info

        basis, active_anchor, raw_weight, effective, scale, direction = (
            self._solve_refresh_direction(gradients, norms, active)
        )

        # Commit the selected coefficients exactly once (coefficient EMA).
        full_alpha = torch.zeros_like(self.alpha_bar)
        full_alpha[active] = effective
        previous_alpha_bar = self.alpha_bar.clone()
        self.alpha_bar.mul_(self.ema_decay).add_(
            full_alpha, alpha=1.0 - self.ema_decay
        )
        self.alpha_bar.div_(self.alpha_bar.sum().clamp_min(1e-12))
        alpha_delta = self.alpha_bar - previous_alpha_bar
        info["mtl_alpha_l1_change"] = float(alpha_delta.abs().sum())
        info["mtl_alpha_l2_change"] = float(alpha_delta.norm())
        info["mtl_alpha_entropy"] = float(
            -(self.alpha_bar * self.alpha_bar.clamp_min(1e-12).log()).sum()
        )

        for local_index, (coeff, index, vector) in enumerate(zip(effective, active, basis)):
            name = self.reward_names[index]
            info[f"mtl_alpha_raw_{name}"] = float(raw_weight[local_index])
            info[f"mtl_alpha_effective_{name}"] = float(coeff)
            info[f"mtl_alpha_{name}"] = float(coeff)
            info[f"mtl_anchor_weight_{name}"] = float(active_anchor[local_index])
        for name in self.reward_names:
            info.setdefault(f"mtl_alpha_raw_{name}", 0.0)
            info.setdefault(f"mtl_alpha_effective_{name}", 0.0)
            info.setdefault(f"mtl_alpha_{name}", 0.0)
            info.setdefault(f"mtl_anchor_weight_{name}", 0.0)

        direction_norm = direction.norm()
        cosines = []
        for index in active:
            cosine = torch.dot(direction, gradients[index]) / (direction_norm * norms[index]).clamp_min(1e-12)
            cosines.append(float(cosine))
            info[f"mtl_cos_{self.reward_names[index]}"] = float(cosine)
        info["mtl_cos_min"] = min(cosines)
        info["mtl_cos_mean"] = sum(cosines) / len(cosines)
        info["mtl_grad_norm"] = float(direction_norm)
        component_norm_sum = torch.zeros((), device=self.device)
        raw_update_cosines = []
        for local_index, (coeff, index, vector) in enumerate(zip(effective, active, basis)):
            component_norm_sum.add_(coeff * (scale * vector).norm())
            raw_cosine = self._cosine(
                direction,
                raw_gradients[index],
                direction_norm,
                raw_norms[index],
            )
            raw_update_cosines.append(float(raw_cosine))
            info[f"mtl_update_raw_cos_{self.reward_names[index]}"] = float(raw_cosine)
        info["mtl_update_raw_cos_min"] = min(raw_update_cosines)
        info["mtl_update_raw_cos_mean"] = sum(raw_update_cosines) / len(raw_update_cosines)
        info["mtl_cancellation_ratio"] = float(
            direction_norm / component_norm_sum.clamp_min(1e-12)
        )
        info["mtl_alpha_refreshed"] = 1.0
        for index, name in enumerate(self.reward_names):
            info[f"mtl_alpha_ema_{name}"] = float(self.alpha_bar[index])

        if kl_weight > 0 and self.kl_count > 0:
            kl_flat = torch.cat([tensor.reshape(-1) for tensor in self.kl_buf])
            kl_count = self.kl_count.clone()
            kl_flat = self._all_reduce_mean(kl_flat, kl_count)
            direction.add_(float(kl_weight) * kl_flat)

        offset = 0
        for param in self.params:
            size = param.numel()
            param.grad = direction[offset : offset + size].view_as(param).to(param.dtype)
            offset += size
        return True, info

    @staticmethod
    def _cosine(left, right, left_norm, right_norm):
        return torch.dot(left, right) / (left_norm * right_norm).clamp_min(1e-12)

    @torch.no_grad()
    def _add_gradient_diagnostics(
        self,
        info,
        raw_gradients,
        raw_norms,
        momentum_gradients,
        momentum_norms,
        momentum_temporal_cosines,
    ):
        """Log raw versus temporally smoothed objective-gradient geometry."""
        raw_unit = [
            gradient / norm.clamp_min(1e-12)
            for gradient, norm in zip(raw_gradients, raw_norms)
        ]
        momentum_unit = [
            gradient / norm.clamp_min(1e-12)
            for gradient, norm in zip(momentum_gradients, momentum_norms)
        ]
        raw_gram = torch.stack(
            [torch.stack([torch.dot(left, right) for right in raw_unit]) for left in raw_unit]
        )
        momentum_gram = torch.stack(
            [
                torch.stack([torch.dot(left, right) for right in momentum_unit])
                for left in momentum_unit
            ]
        )
        info["mtl_raw_scale_ratio"] = float(
            raw_norms.max() / raw_norms.min().clamp_min(1e-12)
        )
        info["mtl_momentum_scale_ratio"] = float(
            momentum_norms.max() / momentum_norms.min().clamp_min(1e-12)
        )

        for index, name in enumerate(self.reward_names):
            info[f"mtl_raw_gnorm_{name}"] = float(raw_norms[index])
            info[f"mtl_momentum_gnorm_{name}"] = float(momentum_norms[index])
            relative_delta = (momentum_gradients[index] - raw_gradients[index]).norm()
            info[f"mtl_momentum_relative_delta_{name}"] = float(
                relative_delta / raw_norms[index].clamp_min(1e-12)
            )
            if self.has_previous_raw:
                previous_norm = self.previous_raw_buf[index].norm()
                info[f"mtl_raw_temporal_cos_{name}"] = float(
                    self._cosine(
                        raw_gradients[index],
                        self.previous_raw_buf[index],
                        raw_norms[index],
                        previous_norm,
                    )
                )
                if momentum_temporal_cosines is None:
                    info[f"mtl_momentum_temporal_cos_{name}"] = info[
                        f"mtl_raw_temporal_cos_{name}"
                    ]
                else:
                    info[f"mtl_momentum_temporal_cos_{name}"] = momentum_temporal_cosines[index]

        raw_pairwise = []
        momentum_pairwise = []
        for left_index, left_name in enumerate(self.reward_names):
            for right_index in range(left_index + 1, len(self.reward_names)):
                right_name = self.reward_names[right_index]
                raw_pairwise.append(raw_gram[left_index, right_index])
                momentum_pairwise.append(momentum_gram[left_index, right_index])
                info[f"mtl_raw_cos_{left_name}__{right_name}"] = float(
                    raw_gram[left_index, right_index]
                )
                info[f"mtl_momentum_cos_{left_name}__{right_name}"] = float(
                    momentum_gram[left_index, right_index]
                )
        if raw_pairwise:
            raw_pairwise = torch.stack(raw_pairwise)
            momentum_pairwise = torch.stack(momentum_pairwise)
            info["mtl_raw_conflict_pair_fraction"] = float((raw_pairwise < 0).float().mean())
            info["mtl_raw_strong_conflict_pair_fraction"] = float(
                (raw_pairwise < -0.2).float().mean()
            )
            info["mtl_raw_conflict_severity"] = float((-raw_pairwise).clamp_min(0).mean())
            info["mtl_momentum_conflict_pair_fraction"] = float(
                (momentum_pairwise < 0).float().mean()
            )
            info["mtl_momentum_strong_conflict_pair_fraction"] = float(
                (momentum_pairwise < -0.2).float().mean()
            )
            info["mtl_momentum_conflict_severity"] = float(
                (-momentum_pairwise).clamp_min(0).mean()
            )

        if self.previous_raw_gram is not None:
            info["mtl_raw_gram_relative_drift"] = float(
                (raw_gram - self.previous_raw_gram).norm()
                / self.previous_raw_gram.norm().clamp_min(1e-12)
            )
        if self.previous_momentum_gram is not None:
            info["mtl_momentum_gram_relative_drift"] = float(
                (momentum_gram - self.previous_momentum_gram).norm()
                / self.previous_momentum_gram.norm().clamp_min(1e-12)
            )

        for target, source in zip(self.previous_raw_buf, raw_gradients):
            target.copy_(source)
        self.has_previous_raw = True
        self.previous_raw_gram = raw_gram.clone()
        self.previous_momentum_gram = momentum_gram.clone()

    @torch.no_grad()
    def reduce_fused_write(self):
        """Write the cached one-backward direction, which already includes KL."""
        fused = torch.cat([tensor.reshape(-1) for tensor in self.fused_buf])
        fused_count = self.fused_count.clone()
        fused = self._all_reduce_mean(fused, fused_count)
        info = {
            "mtl_alpha_refreshed": 0.0,
            "mtl_grad_norm": float(fused.norm()),
            "mtl_anchor_lambda": self.lamda,
            "mtl_anchor_fraction": self.lamda / (1.0 + self.lamda),
            "mtl_gradient_momentum": self.gradient_momentum,
            "mtl_momentum_step": float(self.momentum_step),
            **{
                f"mtl_alpha_ema_{name}": float(self.alpha_bar[index])
                for index, name in enumerate(self.reward_names)
            },
        }
        if not torch.isfinite(fused).all() or fused_count <= 0:
            return False, info
        offset = 0
        for param in self.params:
            size = param.numel()
            param.grad = fused[offset : offset + size].view_as(param).to(param.dtype)
            offset += size
        return True, info


__all__ = ["STB"]
