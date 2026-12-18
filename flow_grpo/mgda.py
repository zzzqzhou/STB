"""Globally synchronized MGDA baseline for DiffusionNFT."""

import torch
import torch.distributed as dist


def _min_norm_simplex(gram, max_iter=250, tol=1e-7):
    """Frank-Wolfe solve of min_a a^T G a subject to a>=0 and sum(a)=1."""
    k = gram.shape[0]
    alpha = torch.full((k,), 1.0 / k, device=gram.device, dtype=gram.dtype)
    for _ in range(max_iter):
        grad = gram @ alpha
        vertex = torch.argmin(grad)
        direction = -alpha
        direction[vertex] += 1.0
        denom = direction @ gram @ direction
        if denom <= 0:
            break
        gamma = torch.clamp(-(direction @ gram @ alpha) / denom, 0.0, 1.0)
        new_alpha = alpha + gamma * direction
        if torch.max(torch.abs(new_alpha - alpha)) < tol:
            alpha = new_alpha
            break
        alpha = new_alpha
    return alpha / alpha.sum().clamp_min(1e-12)


class MGDA:
    """Min-norm MGDA refresh plus amortized cached-alpha optimizer windows."""

    def __init__(
        self, reward_names, params, device, normalize=True, rescale=True, floor=1e-6,
        refresh_interval=10, ema_decay=0.7,
        gradient_diagnostics=False,
    ):
        self.reward_names = list(reward_names)
        self.params = list(params)
        self.device = device
        self.normalize = bool(normalize)
        self.rescale = bool(rescale)
        self.floor = float(floor)
        self.refresh_interval = int(refresh_interval)
        self.ema_decay = float(ema_decay)
        self.gradient_diagnostics = bool(gradient_diagnostics)
        self.alpha_bar = torch.full(
            (len(self.reward_names),), 1.0 / len(self.reward_names), device=device
        )
        self.reward_buf = [
            [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
            for _ in self.reward_names
        ]
        self.kl_buf = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
        self.fused_buf = [torch.zeros_like(p, dtype=torch.float32) for p in self.params]
        self.reward_count = torch.zeros(len(self.reward_names), device=device)
        self.kl_count = torch.zeros((), device=device)
        self.fused_count = torch.zeros((), device=device)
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
            "has_previous_raw": self.has_previous_raw,
            "previous_raw_buf": [tensor.detach().cpu().clone() for tensor in self.previous_raw_buf],
            "previous_raw_gram": (
                None if self.previous_raw_gram is None else self.previous_raw_gram.detach().cpu().clone()
            ),
        }

    def load_state_dict(self, state):
        alpha = state.get("alpha_bar")
        if alpha is not None and alpha.numel() == self.alpha_bar.numel():
            self.alpha_bar.copy_(alpha.to(self.device, dtype=self.alpha_bar.dtype))
            self.alpha_bar.div_(self.alpha_bar.sum().clamp_min(1e-12))
        saved_previous = state.get("previous_raw_buf", [])
        if len(saved_previous) == len(self.previous_raw_buf):
            for target, source in zip(self.previous_raw_buf, saved_previous):
                if target.shape == source.shape:
                    target.copy_(source.to(self.device, dtype=target.dtype))
            self.has_previous_raw = bool(state.get("has_previous_raw", False))
        saved_gram = state.get("previous_raw_gram")
        if saved_gram is not None and self.gradient_diagnostics:
            self.previous_raw_gram = saved_gram.to(self.device, dtype=torch.float32)

    def _capture(self, target):
        for buf, param in zip(target, self.params):
            if param.grad is not None:
                buf.add_(param.grad.detach().float())
                param.grad = None

    def capture_reward(self, index, sample_count=1.0):
        """Accumulate a reward-gradient sum and its normalization count.

        Unmasked training passes one mean gradient per microstep and therefore uses
        the default count of one. Masked training passes a sum over the locally
        valid samples and supplies their count, so the distributed reduction
        produces an exact global valid-sample mean even when ranks see different
        numbers of specialist prompts.
        """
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

    @torch.no_grad()
    def solve_write(self, kl_weight):
        gradients = []
        counts = self.reward_count.clone()
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        for index, group in enumerate(self.reward_buf):
            flat = torch.cat([tensor.reshape(-1) for tensor in group])
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            gradients.append(flat / counts[index].clamp_min(1.0))

        norms = torch.stack([gradient.norm() for gradient in gradients])
        max_norm = norms.max()
        active = [
            i for i, gradient in enumerate(gradients)
            if counts[i] > 0 and torch.isfinite(gradient).all() and norms[i] > 0
            and norms[i] >= self.floor * max_norm
        ]
        info = {
            "mtl_num_active": float(len(active)),
            **{f"mtl_gnorm_{name}": float(norms[i]) for i, name in enumerate(self.reward_names)},
        }
        if self.gradient_diagnostics:
            self._add_gradient_diagnostics(info, gradients, norms)
        if not active:
            return False, info

        basis = [gradients[i] / norms[i] if self.normalize else gradients[i] for i in active]
        gram = torch.stack([torch.stack([torch.dot(x, y) for y in basis]) for x in basis])
        alpha = torch.ones(1, device=self.device) if len(active) == 1 else _min_norm_simplex(gram)
        # Coefficient EMA: smooth the harmonization coefficients for the N-1 amortized updates.
        full_alpha = torch.zeros_like(self.alpha_bar)
        full_alpha[active] = alpha
        previous_alpha_bar = self.alpha_bar.clone()
        self.alpha_bar.mul_(self.ema_decay).add_(full_alpha, alpha=1.0 - self.ema_decay)
        self.alpha_bar.div_(self.alpha_bar.sum().clamp_min(1e-12))
        alpha_delta = self.alpha_bar - previous_alpha_bar
        info["mtl_alpha_l1_change"] = float(alpha_delta.abs().sum())
        info["mtl_alpha_l2_change"] = float(alpha_delta.norm())
        info["mtl_alpha_entropy"] = float(
            -(self.alpha_bar * self.alpha_bar.clamp_min(1e-12).log()).sum()
        )
        scale = norms[active].mean() if self.rescale else torch.ones((), device=self.device)
        direction = torch.zeros_like(gradients[active[0]])
        for coeff, index, vector in zip(alpha, active, basis):
            direction.add_(coeff * scale * vector)
            info[f"mtl_alpha_{self.reward_names[index]}"] = float(coeff)
        for name in self.reward_names:
            info.setdefault(f"mtl_alpha_{name}", 0.0)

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
        for coeff, index, vector in zip(alpha, active, basis):
            component_norm_sum.add_(coeff * (scale * vector).norm())
            raw_cosine = self._cosine(
                direction, gradients[index], direction_norm, norms[index]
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
    def _add_gradient_diagnostics(self, info, gradients, norms):
        """Log raw objective-gradient conflict and temporal stability."""
        unit = [
            gradient / norm.clamp_min(1e-12)
            for gradient, norm in zip(gradients, norms)
        ]
        gram = torch.stack(
            [torch.stack([torch.dot(left, right) for right in unit]) for left in unit]
        )
        info["mtl_raw_scale_ratio"] = float(
            norms.max() / norms.min().clamp_min(1e-12)
        )
        for index, name in enumerate(self.reward_names):
            info[f"mtl_raw_gnorm_{name}"] = float(norms[index])
            if self.has_previous_raw:
                previous_norm = self.previous_raw_buf[index].norm()
                info[f"mtl_raw_temporal_cos_{name}"] = float(
                    self._cosine(
                        gradients[index],
                        self.previous_raw_buf[index],
                        norms[index],
                        previous_norm,
                    )
                )
        pairwise = []
        for left_index, left_name in enumerate(self.reward_names):
            for right_index in range(left_index + 1, len(self.reward_names)):
                right_name = self.reward_names[right_index]
                pairwise.append(gram[left_index, right_index])
                info[f"mtl_raw_cos_{left_name}__{right_name}"] = float(
                    gram[left_index, right_index]
                )
        if pairwise:
            pairwise = torch.stack(pairwise)
            info["mtl_raw_conflict_pair_fraction"] = float((pairwise < 0).float().mean())
            info["mtl_raw_strong_conflict_pair_fraction"] = float(
                (pairwise < -0.2).float().mean()
            )
            info["mtl_raw_conflict_severity"] = float(
                (-pairwise).clamp_min(0).mean()
            )
        if self.previous_raw_gram is not None:
            info["mtl_raw_gram_relative_drift"] = float(
                (gram - self.previous_raw_gram).norm()
                / self.previous_raw_gram.norm().clamp_min(1e-12)
            )
        for target, source in zip(self.previous_raw_buf, gradients):
            target.copy_(source)
        self.has_previous_raw = True
        self.previous_raw_gram = gram.clone()

    @torch.no_grad()
    def reduce_fused_write(self):
        """Write the one-backward cached MGDA direction, including its KL term."""
        fused = torch.cat([tensor.reshape(-1) for tensor in self.fused_buf])
        fused_count = self.fused_count.clone()
        fused = self._all_reduce_mean(fused, fused_count)
        info = {
            "mtl_alpha_refreshed": 0.0,
            "mtl_grad_norm": float(fused.norm()),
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


__all__ = ["MGDA"]
