# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections import defaultdict
import os
import datetime
from concurrent import futures
import time
import json
from absl import flags
import logging
from diffusers import StableDiffusion3Pipeline
import numpy as np
import flow_grpo.rewards
from flow_grpo.stat_tracking import PerPromptStatTracker
from flow_grpo.diffusers_patch.pipeline_with_logprob import pipeline_with_logprob
from flow_grpo.diffusers_patch.train_dreambooth_lora_sd3 import encode_prompt
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import wandb
from functools import partial
import tqdm
import tempfile
from PIL import Image
from peft import LoraConfig, get_peft_model, PeftModel
import random
from torch.utils.data import Dataset, DataLoader, Sampler
from flow_grpo.ema import EMAModuleWrapper
from flow_grpo.training_controls import apply_configured_learning_rate
from ml_collections import config_flags
from torch.cuda.amp import GradScaler, autocast as torch_autocast

tqdm = partial(tqdm.tqdm, dynamic_ncols=True)


FLAGS = flags.FLAGS
config_flags.DEFINE_config_file("config", "config/base.py", "Training configuration.")

logger = logging.getLogger(__name__)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")


def setup_distributed(rank, lock_rank, world_size):
    os.environ["MASTER_ADDR"] = os.getenv("MASTER_ADDR", "localhost")
    os.environ["MASTER_PORT"] = os.getenv("MASTER_PORT", "12355")
    # NCCL's default 10-minute collective timeout can be too short for multi-node runs when a
    # single rank is briefly slowed down (e.g. by reward computation). Raise it via the
    # NCCL_COLL_TIMEOUT_MIN environment variable (default 60 minutes).
    coll_timeout_min = int(os.getenv("NCCL_COLL_TIMEOUT_MIN", "60"))
    dist.init_process_group(
        "nccl",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(minutes=coll_timeout_min),
    )
    torch.cuda.set_device(lock_rank)


def cleanup_distributed():
    dist.destroy_process_group()


def is_main_process(rank):
    return rank == 0


def set_seed(seed: int, rank: int = 0):
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    torch.cuda.manual_seed_all(seed + rank)


class MixedPromptDataset(Dataset):
    """Pick-a-Pic/GenEval/OCR prompts with per-example reward applicability."""

    def __init__(
        self,
        datasets,
        reward_names,
        split="train",
        max_prompts_per_source=None,
        subset_seed=0,
    ):
        self.reward_names = tuple(reward_names)
        self.records = []
        self.source_indices = {source: [] for source in ("pickscore", "geneval", "ocr")}
        for source in self.source_indices:
            root = datasets[source]
            if source == "geneval":
                path = os.path.join(root, f"{split}_metadata.jsonl")
                with open(path, "r", encoding="utf-8") as handle:
                    entries = [json.loads(line) for line in handle]
                source_records = [(entry["prompt"], entry) for entry in entries]
            else:
                path = os.path.join(root, f"{split}.txt")
                with open(path, "r", encoding="utf-8") as handle:
                    source_records = [(line.strip(), {}) for line in handle if line.strip()]

            if max_prompts_per_source is not None:
                sample_count = min(int(max_prompts_per_source), len(source_records))
                generator = torch.Generator()
                source_offset = list(self.source_indices).index(source)
                generator.manual_seed(int(subset_seed) + source_offset)
                selected = torch.randperm(len(source_records), generator=generator)[
                    :sample_count
                ].tolist()
                source_records = [source_records[index] for index in selected]

            for prompt, metadata in source_records:
                index = len(self.records)
                self.source_indices[source].append(index)
                self.records.append(
                    {
                        "prompt": prompt,
                        "metadata": metadata,
                        "source": source,
                        "reward_mask": [
                            (
                                source == reward_name
                                if reward_name in {"geneval", "ocr"}
                                else True
                            )
                            for reward_name in self.reward_names
                        ],
                    }
                )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.records[index]

    @staticmethod
    def collate_fn(examples):
        prompts = [example["prompt"] for example in examples]
        metadatas = [example["metadata"] for example in examples]
        reward_masks = torch.as_tensor(
            [example["reward_mask"] for example in examples], dtype=torch.bool
        )
        return prompts, metadatas, reward_masks


class BalancedMixedKRepeatSampler(Sampler):
    """Balance source ratios within a global batch or across consecutive batches."""

    sources = ("pickscore", "geneval", "ocr")

    def __init__(self, dataset, batch_size, k, num_replicas, rank, ratios=(1, 1, 1), seed=0):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.k = int(k)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.ratios = tuple(int(value) for value in ratios)
        self.seed = int(seed)
        self.epoch = 0

        if len(self.ratios) != len(self.sources) or any(value <= 0 for value in self.ratios):
            raise ValueError("mixed-data ratios must contain three positive integers")
        global_samples = self.num_replicas * self.batch_size
        if global_samples % self.k:
            raise ValueError("global sampling batch must contain complete prompt-repeat groups")
        self.global_groups = global_samples // self.k
        ratio_sum = sum(self.ratios)
        if self.global_groups % ratio_sum:
            # A 4-GPU run has one K-repeat prompt group per global batch. Rotate
            # sources between batches so a complete ratio window stays balanced.
            if self.global_groups != 1:
                raise ValueError(
                    f"{self.global_groups} global prompt groups cannot be split with ratios {self.ratios}"
                )
            self.cross_batch_schedule = [
                source
                for source, count in zip(self.sources, self.ratios)
                for _ in range(count)
            ]
            for source in self.cross_batch_schedule:
                if not self.dataset.source_indices[source]:
                    raise ValueError(f"dataset {source!r} contains no prompts")
            self.groups_per_source = None
            self.samples_per_source_per_rank = None
            return
        self.cross_batch_schedule = None
        multiplier = self.global_groups // ratio_sum
        self.groups_per_source = [multiplier * value for value in self.ratios]
        self.samples_per_source_per_rank = []
        for source, needed in zip(self.sources, self.groups_per_source):
            if len(self.dataset.source_indices[source]) < needed:
                raise ValueError(f"dataset {source!r} has fewer than {needed} prompts")
            global_source_samples = needed * self.k
            if global_source_samples % self.num_replicas:
                raise ValueError(
                    f"{global_source_samples} samples from {source!r} cannot be split "
                    f"equally across {self.num_replicas} ranks; adjust batch size, "
                    "repeat count, or mix ratios"
                )
            self.samples_per_source_per_rank.append(global_source_samples // self.num_replicas)
        if sum(self.samples_per_source_per_rank) != self.batch_size:
            raise ValueError("per-source rank shards do not sum to the local sampling batch size")

    def __iter__(self):
        while True:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            if self.cross_batch_schedule is not None:
                source = self.cross_batch_schedule[self.epoch % len(self.cross_batch_schedule)]
                candidates = self.dataset.source_indices[source]
                offset = torch.randint(len(candidates), (1,), generator=generator).item()
                global_indices = [candidates[offset]] * self.k
                shuffle = torch.randperm(len(global_indices), generator=generator).tolist()
                global_indices = [global_indices[index] for index in shuffle]
                start = self.rank * self.batch_size
                yield global_indices[start : start + self.batch_size]
                continue
            local_indices = []
            for source, group_count, per_rank_count in zip(
                self.sources, self.groups_per_source, self.samples_per_source_per_rank
            ):
                candidates = self.dataset.source_indices[source]
                order = torch.randperm(len(candidates), generator=generator)[:group_count].tolist()
                source_indices = []
                for offset in order:
                    source_indices.extend([candidates[offset]] * self.k)
                source_shuffle = torch.randperm(len(source_indices), generator=generator).tolist()
                source_indices = [source_indices[index] for index in source_shuffle]
                start = self.rank * per_rank_count
                local_indices.extend(source_indices[start : start + per_rank_count])

            # Preserve exact per-source counts while avoiding a source-ordered
            # local batch on every rank.
            local_shuffle = torch.randperm(len(local_indices), generator=generator).tolist()
            yield [local_indices[index] for index in local_shuffle]

    def set_epoch(self, epoch):
        self.epoch = int(epoch)


def gather_tensor_to_all(tensor, world_size):
    gathered_tensors = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered_tensors, tensor)
    return torch.cat(gathered_tensors, dim=0).cpu()


def compute_text_embeddings(prompt, text_encoders, tokenizers, max_sequence_length, device):
    with torch.no_grad():
        prompt_embeds, pooled_prompt_embeds = encode_prompt(text_encoders, tokenizers, prompt, max_sequence_length)
        prompt_embeds = prompt_embeds.to(device)
        pooled_prompt_embeds = pooled_prompt_embeds.to(device)
    return prompt_embeds, pooled_prompt_embeds


def return_decay(step, decay_type):
    """Schedule for the EMA coefficient eta used to update the sampling policy."""
    if decay_type == 0:
        flat = 0
        uprate = 0.0
        uphold = 0.0
    elif decay_type == 1:
        flat = 0
        uprate = 0.001
        uphold = 0.5
    elif decay_type == 2:
        flat = 75
        uprate = 0.0075
        uphold = 0.999
    else:
        assert False

    if step < flat:
        return 0.0
    else:
        decay = (step - flat) * uprate
        return min(max(0.0, decay), uphold)


def eval_fn(
    pipeline,
    test_dataloader,
    text_encoders,
    tokenizers,
    config,
    device,
    rank,
    world_size,
    global_step,
    reward_fn,
    executor,
    mixed_precision_dtype,
    ema,
    transformer_trainable_parameters,
):
    if config.train.ema and ema is not None:
        ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)

    pipeline.transformer.eval()

    neg_prompt_embed, neg_pooled_prompt_embed = compute_text_embeddings(
        [""], text_encoders, tokenizers, max_sequence_length=128, device=device
    )

    sample_neg_prompt_embeds = neg_prompt_embed.repeat(config.sample.test_batch_size, 1, 1)
    sample_neg_pooled_prompt_embeds = neg_pooled_prompt_embed.repeat(config.sample.test_batch_size, 1)

    all_rewards = defaultdict(list)

    test_sampler = (
        DistributedSampler(test_dataloader.dataset, num_replicas=world_size, rank=rank, shuffle=False)
        if world_size > 1
        else None
    )
    eval_loader = DataLoader(
        test_dataloader.dataset,
        batch_size=config.sample.test_batch_size,  # This is per-GPU batch size
        sampler=test_sampler,
        collate_fn=test_dataloader.collate_fn,
        num_workers=test_dataloader.num_workers,
    )

    for test_batch in tqdm(
        eval_loader,
        desc="Eval: ",
        disable=not is_main_process(rank),
        position=0,
    ):
        # Mixed-source batches carry a per-sample reward-applicability mask.
        prompts, prompt_metadata, reward_masks = test_batch
        prompt_embeds, pooled_prompt_embeds = compute_text_embeddings(
            prompts, text_encoders, tokenizers, max_sequence_length=128, device=device
        )
        current_batch_size = len(prompt_embeds)
        if current_batch_size < len(sample_neg_prompt_embeds):  # Handle last batch
            current_sample_neg_prompt_embeds = sample_neg_prompt_embeds[:current_batch_size]
            current_sample_neg_pooled_prompt_embeds = sample_neg_pooled_prompt_embeds[:current_batch_size]
        else:
            current_sample_neg_prompt_embeds = sample_neg_prompt_embeds
            current_sample_neg_pooled_prompt_embeds = sample_neg_pooled_prompt_embeds

        with torch_autocast(enabled=(config.mixed_precision in ["fp16", "bf16"]), dtype=mixed_precision_dtype):
            with torch.no_grad():
                images, _, _ = pipeline_with_logprob(
                    pipeline,
                    prompt_embeds=prompt_embeds,
                    pooled_prompt_embeds=pooled_prompt_embeds,
                    negative_prompt_embeds=current_sample_neg_prompt_embeds,
                    negative_pooled_prompt_embeds=current_sample_neg_pooled_prompt_embeds,
                    num_inference_steps=config.sample.eval_num_steps,
                    guidance_scale=config.sample.guidance_scale,
                    output_type="pt",
                    height=config.resolution,
                    width=config.resolution,
                    noise_level=config.sample.noise_level,
                    deterministic=True,
                    solver="flow",
                    model_type="sd3",
                )

        rewards_future = executor.submit(
            reward_fn, images, prompts, prompt_metadata, reward_masks, only_strict=False
        )
        time.sleep(0)
        rewards, reward_metadata = rewards_future.result()

        for key, value in rewards.items():
            rewards_tensor = torch.as_tensor(value, device=device).float()
            gathered_value = gather_tensor_to_all(rewards_tensor, world_size)
            all_rewards[key].append(gathered_value.numpy())

    if is_main_process(rank):
        final_rewards = {key: np.concatenate(value_list) for key, value_list in all_rewards.items()}

        images_to_log = images.cpu()
        prompts_to_log = prompts

        with tempfile.TemporaryDirectory() as tmpdir:
            num_samples_to_log = min(15, len(images_to_log))
            for idx in range(num_samples_to_log):
                image = images_to_log[idx].float()
                pil = Image.fromarray((image.numpy().transpose(1, 2, 0) * 255).astype(np.uint8))
                pil = pil.resize((config.resolution, config.resolution))
                pil.save(os.path.join(tmpdir, f"{idx}.jpg"))

            sampled_prompts_log = [prompts_to_log[i] for i in range(num_samples_to_log)]
            sampled_rewards_log = [{k: final_rewards[k][i] for k in final_rewards} for i in range(num_samples_to_log)]

            wandb.log(
                {
                    "step": global_step,
                    "eval_images": [
                        wandb.Image(
                            os.path.join(tmpdir, f"{idx}.jpg"),
                            caption=f"{prompt:.1000} | "
                            + " | ".join(f"{k}: {v:.2f}" for k, v in reward.items() if v != -10),
                        )
                        for idx, (prompt, reward) in enumerate(zip(sampled_prompts_log, sampled_rewards_log))
                    ],
                    **{
                        f"eval_reward_{key}": np.nanmean(value[value != -10])
                        for key, value in final_rewards.items()
                        if np.any(np.isfinite(value[value != -10]))
                    },
                }
            )

    if config.train.ema and ema is not None:
        ema.copy_temp_to(transformer_trainable_parameters)

    if world_size > 1:
        dist.barrier()


def save_ckpt(
    save_dir, transformer_ddp, global_step, rank, ema, transformer_trainable_parameters, config, optimizer, scaler,
    mtl_opt=None,
):
    if is_main_process(rank):
        save_root = os.path.join(save_dir, "checkpoints", f"checkpoint-{global_step}")
        save_root_lora = os.path.join(save_root, "lora")
        os.makedirs(save_root_lora, exist_ok=True)

        model_to_save = transformer_ddp.module

        if config.train.ema and ema is not None:
            ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)

        model_to_save.save_pretrained(save_root_lora)  # For LoRA/PEFT models

        torch.save(optimizer.state_dict(), os.path.join(save_root, "optimizer.pt"))
        if scaler is not None:
            torch.save(scaler.state_dict(), os.path.join(save_root, "scaler.pt"))
        if mtl_opt is not None:
            state_filename = getattr(mtl_opt, "state_filename", "mgda_state.pt")
            torch.save(mtl_opt.state_dict(), os.path.join(save_root, state_filename))
        if wandb.run is not None:
            with open(os.path.join(save_root, "wandb_run_id.txt"), "w", encoding="utf-8") as handle:
                handle.write(wandb.run.id + "\n")

        if config.train.ema and ema is not None:
            ema.copy_temp_to(transformer_trainable_parameters)
        logger.info(f"Saved checkpoint to {save_root}")


def main(_, training_mode="stb"):
    """Train SD3.5 with DiffusionNFT and gradient-level multi-objective balancing.

    training_mode:
      "stb"  -- STB (Smooth Then Balance): per-objective gradient EMA followed by
                preference-anchored min-norm balancing (flow_grpo.stb.STB).
      "mgda" -- MGDA baseline with coefficient EMA and amortized refresh
                (flow_grpo.mgda.MGDA).
    """
    config = FLAGS.config

    if training_mode not in {"stb", "mgda"}:
        raise ValueError(f"Unknown training mode: {training_mode}")
    configured_method = getattr(config, "mtl_method", "")
    if configured_method != training_mode:
        raise ValueError(
            f"{training_mode!r} entrypoint requires config.mtl_method={training_mode!r}, "
            f"got {configured_method!r}"
        )
    if not getattr(config, "masked_rewards", False):
        raise ValueError("Five-reward training requires sample-level reward masks")
    if config.prompt_fn != "mixed":
        raise NotImplementedError("Only the mixed-source prompt dataset is supported")

    # --- Distributed Setup ---
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])

    setup_distributed(rank, local_rank, world_size)
    device = torch.device(f"cuda:{local_rank}")

    # A new tracking run may still restore all model/optimizer/MTL training state.
    new_wandb_run = os.environ.get("STB_WANDB_NEW_RUN", "0") == "1"
    if new_wandb_run:
        os.environ.pop("WANDB_RUN_ID", None)
        os.environ.pop("WANDB_RESUME", None)
    wandb_run_id = os.environ.get("WANDB_RUN_ID", "").strip()
    if not new_wandb_run and not wandb_run_id and config.resume_from:
        wandb_id_path = os.path.join(config.resume_from, "wandb_run_id.txt")
        if os.path.isfile(wandb_id_path):
            with open(wandb_id_path, "r", encoding="utf-8") as handle:
                wandb_run_id = handle.read().strip()

    unique_id = datetime.datetime.now().strftime("%Y.%m.%d_%H.%M.%S")
    if not wandb_run_id:
        if not config.run_name:
            config.run_name = unique_id
        else:
            config.run_name += "_" + unique_id

    # --- WandB Init (only on main process) ---
    if is_main_process(rank):
        log_dir = os.path.join(config.logdir, config.run_name)
        os.makedirs(log_dir, exist_ok=True)
        wandb.init(
            project=os.environ.get("WANDB_PROJECT", "stb"),
            name=None if wandb_run_id else config.run_name,
            id=wandb_run_id or None,
            resume="never" if new_wandb_run else ("must" if wandb_run_id else None),
            config=config.to_dict(),
            dir=log_dir,
        )
        wandb.define_metric("step")
        wandb.define_metric("*", step_metric="step")
    logger.info(f"\n{config}")

    set_seed(config.seed, rank)  # Pass rank for different seeds per process

    # --- Mixed Precision Setup ---
    mixed_precision_dtype = None
    if config.mixed_precision == "fp16":
        mixed_precision_dtype = torch.float16
    elif config.mixed_precision == "bf16":
        mixed_precision_dtype = torch.bfloat16

    enable_amp = mixed_precision_dtype is not None
    scaler = GradScaler(enabled=enable_amp)

    # --- Load pipeline and models ---
    pipeline = StableDiffusion3Pipeline.from_pretrained(config.pretrained.model)
    pipeline.vae.requires_grad_(False)
    pipeline.text_encoder.requires_grad_(False)
    pipeline.text_encoder_2.requires_grad_(False)
    pipeline.text_encoder_3.requires_grad_(False)
    pipeline.transformer.requires_grad_(not config.use_lora)
    text_encoders = [pipeline.text_encoder, pipeline.text_encoder_2, pipeline.text_encoder_3]
    tokenizers = [pipeline.tokenizer, pipeline.tokenizer_2, pipeline.tokenizer_3]
    pipeline.safety_checker = None
    pipeline.set_progress_bar_config(
        position=1,
        disable=not is_main_process(rank),
        leave=False,
        desc="Timestep",
        dynamic_ncols=True,
    )

    text_encoder_dtype = mixed_precision_dtype if enable_amp else torch.float32

    pipeline.vae.to(device, dtype=torch.float32)  # VAE usually fp32
    pipeline.text_encoder.to(device, dtype=text_encoder_dtype)
    pipeline.text_encoder_2.to(device, dtype=text_encoder_dtype)
    pipeline.text_encoder_3.to(device, dtype=text_encoder_dtype)

    transformer = pipeline.transformer.to(device)

    if config.use_lora:
        target_modules = [
            "attn.add_k_proj",
            "attn.add_q_proj",
            "attn.add_v_proj",
            "attn.to_add_out",
            "attn.to_k",
            "attn.to_out.0",
            "attn.to_q",
            "attn.to_v",
        ]
        transformer_lora_config = LoraConfig(
            r=32, lora_alpha=64, init_lora_weights="gaussian", target_modules=target_modules
        )
        if config.train.lora_path:
            transformer = PeftModel.from_pretrained(
                transformer, config.train.lora_path, is_trainable=True
            )
            transformer.set_adapter("default")
        else:
            transformer = get_peft_model(transformer, transformer_lora_config)
        transformer.add_adapter("old", transformer_lora_config)
        transformer.set_adapter("default")
    transformer_ddp = DDP(transformer, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    transformer_ddp.module.set_adapter("default")
    transformer_trainable_parameters = list(filter(lambda p: p.requires_grad, transformer_ddp.module.parameters()))
    transformer_ddp.module.set_adapter("old")
    old_transformer_trainable_parameters = list(filter(lambda p: p.requires_grad, transformer_ddp.module.parameters()))
    transformer_ddp.module.set_adapter("default")

    if config.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # --- Optimizer ---
    optimizer_cls = torch.optim.AdamW

    optimizer = optimizer_cls(
        transformer_trainable_parameters,  # Use params from original model for optimizer
        lr=config.train.learning_rate,
        betas=(config.train.adam_beta1, config.train.adam_beta2),
        weight_decay=config.train.adam_weight_decay,
        eps=config.train.adam_epsilon,
    )
    # Gradient-level multi-objective optimizer (STB or the MGDA baseline). Objective
    # gradients are captured per reward and synchronized globally inside the optimizer.
    if mixed_precision_dtype == torch.float16:
        raise ValueError("Gradient-level multi-objective training requires bf16 or fp32; fp16 is not supported")
    common_mtl_args = dict(
        reward_names=list(config.reward_fn.keys()),
        params=transformer_trainable_parameters,
        device=device,
        normalize=getattr(config, "mtl_normalize", True),
        rescale=getattr(config, "mtl_rescale", True),
        floor=getattr(config, "mtl_grad_norm_floor", 1e-6),
        refresh_interval=getattr(config, "mtl_refresh_interval", 10),
        ema_decay=getattr(config, "mtl_ema_decay", 0.7),
        gradient_diagnostics=getattr(config, "mtl_gradient_diagnostics", False),
    )
    if training_mode == "mgda":
        from flow_grpo.mgda import MGDA

        mtl_opt = MGDA(**common_mtl_args)
    else:  # "stb"
        from flow_grpo.stb import STB

        mtl_opt = STB(
            **common_mtl_args,
            lamda=getattr(config, "mtl_anchor_lambda", 0.3),
            anchor_weights=getattr(config, "mtl_anchor_weights", None),
            gradient_momentum=getattr(config, "mtl_gradient_momentum", 0.0),
        )
    mtl_opt.reset()

    # --- Datasets and Dataloaders ---
    reward_names = list(config.reward_fn.keys())
    train_dataset = MixedPromptDataset(config.datasets, reward_names, "train")
    test_dataset = MixedPromptDataset(
        config.datasets,
        reward_names,
        "test",
        max_prompts_per_source=getattr(
            config, "eval_prompts_per_source", None
        ),
        subset_seed=getattr(config, "eval_subset_seed", config.seed),
    )

    train_sampler = BalancedMixedKRepeatSampler(
        dataset=train_dataset,
        batch_size=config.sample.train_batch_size,  # This is per-GPU batch size
        k=config.sample.num_image_per_prompt,
        num_replicas=world_size,
        rank=rank,
        seed=config.seed,
        ratios=tuple(getattr(config, "mix_ratios", (1, 1, 1))),
    )
    train_dataloader = DataLoader(
        train_dataset, batch_sampler=train_sampler, num_workers=0, collate_fn=train_dataset.collate_fn, pin_memory=True
    )

    test_sampler = (
        DistributedSampler(test_dataset, num_replicas=world_size, rank=rank, shuffle=False) if world_size > 1 else None
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=config.sample.test_batch_size,  # Per-GPU
        sampler=test_sampler,  # Use distributed sampler for eval
        collate_fn=test_dataset.collate_fn,
        num_workers=0,
        pin_memory=True,
    )

    # --- Prompt Embeddings ---
    neg_prompt_embed, neg_pooled_prompt_embed = compute_text_embeddings(
        [""], text_encoders, tokenizers, max_sequence_length=128, device=device
    )
    sample_neg_prompt_embeds = neg_prompt_embed.repeat(config.sample.train_batch_size, 1, 1)
    train_neg_prompt_embeds = neg_prompt_embed.repeat(config.train.batch_size, 1, 1)
    sample_neg_pooled_prompt_embeds = neg_pooled_prompt_embed.repeat(config.sample.train_batch_size, 1)
    train_neg_pooled_prompt_embeds = neg_pooled_prompt_embed.repeat(config.train.batch_size, 1)

    # Group-relative advantages need several images per prompt.
    assert config.sample.num_image_per_prompt > 1 and config.per_prompt_stat_tracking

    executor = futures.ThreadPoolExecutor(max_workers=8)  # Async reward computation

    # Train!
    samples_per_epoch = config.sample.train_batch_size * world_size * config.sample.num_batches_per_epoch
    total_train_batch_size = config.train.batch_size * world_size * config.train.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num Epochs = {config.num_epochs}")
    logger.info(f"  Sample batch size per device = {config.sample.train_batch_size}")
    logger.info(f"  Train batch size per device = {config.train.batch_size}")
    logger.info(f"  Gradient Accumulation steps = {config.train.gradient_accumulation_steps}")
    logger.info("")
    logger.info(f"  Total number of samples per epoch = {samples_per_epoch}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_train_batch_size}")
    logger.info(f"  Number of gradient updates per inner epoch = {samples_per_epoch // total_train_batch_size}")
    logger.info(f"  Number of inner epochs = {config.train.num_inner_epochs}")

    reward_fn = flow_grpo.rewards.masked_multi_score(device, config.reward_fn)
    eval_reward_fn = flow_grpo.rewards.masked_multi_score(device, config.reward_fn)

    # --- Resume from checkpoint ---
    first_epoch = 0
    global_step = 0
    if config.resume_from:
        logger.info(f"Resuming from {config.resume_from}")
        # Assuming checkpoint dir contains lora, optimizer.pt, scaler.pt
        lora_path = os.path.join(config.resume_from, "lora")
        if os.path.exists(lora_path):  # Check if it's a PEFT model save
            transformer_ddp.module.load_adapter(lora_path, adapter_name="default", is_trainable=True)
            transformer_ddp.module.load_adapter(lora_path, adapter_name="old", is_trainable=False)
        else:  # Try loading full state dict if it's not a PEFT save structure
            model_ckpt_path = os.path.join(config.resume_from, "transformer_model.pt")  # Or specific name
            if os.path.exists(model_ckpt_path):
                transformer_ddp.module.load_state_dict(torch.load(model_ckpt_path, map_location=device))

        opt_path = os.path.join(config.resume_from, "optimizer.pt")
        if os.path.exists(opt_path):
            optimizer.load_state_dict(torch.load(opt_path, map_location=device))

        scaler_path = os.path.join(config.resume_from, "scaler.pt")
        if os.path.exists(scaler_path) and enable_amp:
            scaler.load_state_dict(torch.load(scaler_path, map_location=device))
        state_filename = getattr(mtl_opt, "state_filename", "mgda_state.pt")
        mtl_state_path = os.path.join(config.resume_from, state_filename)
        if os.path.exists(mtl_state_path):
            mtl_opt.load_state_dict(torch.load(mtl_state_path, map_location=device))
            logger.info("Restored gradient-MTL alpha EMA from %s", mtl_state_path)

        # Extract epoch and step from checkpoint name, e.g., "checkpoint-1000" -> global_step = 1000
        try:
            global_step = int(os.path.basename(config.resume_from).split("-")[-1])
            updates_per_epoch = (
                samples_per_epoch
                // total_train_batch_size
                * config.train.num_inner_epochs
            )
            if updates_per_epoch <= 0:
                raise ValueError("optimizer updates per epoch must be positive")
            first_epoch = global_step // updates_per_epoch
            logger.info("Resumed global_step to %s.", global_step)
            logger.info(
                "Resumed epoch index to %s (%s optimizer update(s) per epoch).",
                first_epoch,
                updates_per_epoch,
            )
        except ValueError:
            logger.warning(
                f"Could not parse global_step from checkpoint name: {config.resume_from}. Starting global_step from 0."
            )
            global_step = 0

    actual_learning_rate = apply_configured_learning_rate(
        optimizer, config.train, global_step
    )
    logger.info(
        "Actual optimizer learning rate at step %d: %.8g (config override=%s)",
        global_step,
        actual_learning_rate,
        getattr(config.train, "enforce_config_learning_rate", False),
    )

    ema = None
    if config.train.ema:
        ema = EMAModuleWrapper(transformer_trainable_parameters, decay=0.9, update_step_interval=1, device=device)

    num_train_timesteps = int(config.sample.num_steps * config.train.timestep_fraction)

    logger.info("***** Running training *****")

    train_iter = iter(train_dataloader)
    optimizer.zero_grad()

    for src_param, tgt_param in zip(
        transformer_trainable_parameters, old_transformer_trainable_parameters, strict=True
    ):
        tgt_param.data.copy_(src_param.detach().data)
        assert src_param is not tgt_param

    # Resume configs store the number of *remaining* epochs. Keep a local loop
    # counter for that duration while exposing the absolute epoch everywhere
    # else (sampler seeds, eval/save cadence, progress bars, and WandB).
    for local_epoch in range(config.num_epochs):
        epoch = first_epoch + local_epoch
        if hasattr(train_sampler, "set_epoch"):
            train_sampler.set_epoch(epoch)

        # SAMPLING
        pipeline.transformer.eval()
        samples_data_list = []

        for i in tqdm(
            range(config.sample.num_batches_per_epoch),
            desc=f"Epoch {epoch}: sampling",
            disable=not is_main_process(rank),
            position=0,
        ):
            transformer_ddp.module.set_adapter("default")
            train_sampler.set_epoch(epoch * config.sample.num_batches_per_epoch + i)

            prompts, prompt_metadata, reward_masks = next(train_iter)
            reward_masks = reward_masks.to(device)

            prompt_embeds, pooled_prompt_embeds = compute_text_embeddings(
                prompts, text_encoders, tokenizers, max_sequence_length=128, device=device
            )
            prompt_ids = tokenizers[0](
                prompts, padding="max_length", max_length=256, truncation=True, return_tensors="pt"
            ).input_ids.to(device)

            if i == 0 and epoch % config.eval_freq == 0 and not config.debug:
                eval_fn(
                    pipeline,
                    test_dataloader,
                    text_encoders,
                    tokenizers,
                    config,
                    device,
                    rank,
                    world_size,
                    global_step,
                    eval_reward_fn,
                    executor,
                    mixed_precision_dtype,
                    ema,
                    transformer_trainable_parameters,
                )

            if i == 0 and epoch % config.save_freq == 0 and is_main_process(rank) and not config.debug:
                save_ckpt(
                    config.save_dir,
                    transformer_ddp,
                    global_step,
                    rank,
                    ema,
                    transformer_trainable_parameters,
                    config,
                    optimizer,
                    scaler,
                    mtl_opt,
                )

            transformer_ddp.module.set_adapter("old")
            with torch_autocast(enabled=enable_amp, dtype=mixed_precision_dtype):
                with torch.no_grad():
                    images, latents, _ = pipeline_with_logprob(
                        pipeline,
                        prompt_embeds=prompt_embeds,
                        pooled_prompt_embeds=pooled_prompt_embeds,
                        negative_prompt_embeds=sample_neg_prompt_embeds[: len(prompts)],
                        negative_pooled_prompt_embeds=sample_neg_pooled_prompt_embeds[: len(prompts)],
                        num_inference_steps=config.sample.num_steps,
                        guidance_scale=config.sample.guidance_scale,
                        output_type="pt",
                        height=config.resolution,
                        width=config.resolution,
                        noise_level=config.sample.noise_level,
                        deterministic=config.sample.deterministic,
                        solver=config.sample.solver,
                        model_type="sd3",
                    )
            transformer_ddp.module.set_adapter("default")

            latents = torch.stack(latents, dim=1)
            timesteps = pipeline.scheduler.timesteps.repeat(len(prompts), 1).to(device)

            rewards_future = executor.submit(
                reward_fn, images, prompts, prompt_metadata, reward_masks, only_strict=True
            )
            time.sleep(0)

            samples_data_list.append(
                {
                    "prompt_ids": prompt_ids,
                    "prompt_embeds": prompt_embeds,
                    "pooled_prompt_embeds": pooled_prompt_embeds,
                    "timesteps": timesteps,
                    "next_timesteps": torch.concatenate([timesteps[:, 1:], torch.zeros_like(timesteps[:, :1])], dim=1),
                    "latents_clean": latents[:, -1],
                    "reward_masks": reward_masks,
                    "rewards_future": rewards_future,  # Store future
                }
            )

        for sample_item in tqdm(
            samples_data_list, desc="Waiting for rewards", disable=not is_main_process(rank), position=0
        ):
            rewards, reward_metadata = sample_item["rewards_future"].result()
            sample_item["rewards"] = {k: torch.as_tensor(v, device=device).float() for k, v in rewards.items()}
            del sample_item["rewards_future"]

        # Collate samples
        collated_samples = {
            k: (
                torch.cat([s[k] for s in samples_data_list], dim=0)
                if not isinstance(samples_data_list[0][k], dict)
                else {sk: torch.cat([s[k][sk] for s in samples_data_list], dim=0) for sk in samples_data_list[0][k]}
            )
            for k in samples_data_list[0].keys()
        }

        # Logging images (main process)
        if epoch % 10 == 0 and is_main_process(rank):
            images_to_log = images.cpu()  # from last sampling batch on this rank
            prompts_to_log = prompts  # from last sampling batch on this rank
            rewards_to_log = collated_samples["rewards"]["avg"][-len(images_to_log) :].cpu()

            with tempfile.TemporaryDirectory() as tmpdir:
                num_to_log = min(15, len(images_to_log))
                for idx in range(num_to_log):  # log first N
                    img_data = images_to_log[idx].float()  # bf16 -> f32; numpy() rejects BFloat16
                    pil = Image.fromarray((img_data.numpy().transpose(1, 2, 0) * 255).astype(np.uint8))
                    pil = pil.resize((config.resolution, config.resolution))
                    pil.save(os.path.join(tmpdir, f"{idx}.jpg"))

                wandb.log(
                    {
                        "step": global_step,
                        "images": [
                            wandb.Image(
                                os.path.join(tmpdir, f"{idx}.jpg"),
                                caption=f"{prompts_to_log[idx]:.100} | avg: {rewards_to_log[idx]:.2f}",
                            )
                            for idx in range(num_to_log)
                        ],
                    }
                )
        collated_samples["rewards"]["avg"] = (
            collated_samples["rewards"]["avg"].unsqueeze(1).repeat(1, num_train_timesteps)
        )

        # Gather rewards across processes
        gathered_rewards_dict = {}
        for key, value_tensor in collated_samples["rewards"].items():
            gathered_rewards_dict[key] = gather_tensor_to_all(value_tensor, world_size).numpy()

        if is_main_process(rank):  # logging
            wandb.log(
                {
                    "step": global_step,
                    "epoch": epoch,
                    **{
                        f"reward_{k}": np.nanmean(v)
                        for k, v in gathered_rewards_dict.items()
                        if "_strict_accuracy" not in k and "_accuracy" not in k
                        and np.any(np.isfinite(v))
                    },
                }
            )

        prompt_ids_all = gather_tensor_to_all(collated_samples["prompt_ids"], world_size)
        prompts_all_decoded = pipeline.tokenizer.batch_decode(
            prompt_ids_all.cpu().numpy(), skip_special_tokens=True
        )

        # Each reward owns an independent group-normalized advantage. Reward masks exclude
        # inapplicable samples from both statistics and the corresponding policy gradient.
        reward_masks_all = gather_tensor_to_all(collated_samples["reward_masks"], world_size).numpy().astype(bool)
        per_reward_advantages = []
        valid_count_log = {}
        for reward_index, reward_name in enumerate(config.reward_fn.keys()):
            tracker = PerPromptStatTracker(config.sample.global_std)
            valid = reward_masks_all[:, reward_index]
            reward_values = gathered_rewards_dict[reward_name]
            if reward_values.ndim > 1:
                reward_values = reward_values[:, 0]
            reward_advantage = np.zeros(len(prompts_all_decoded), dtype=np.float64)
            if np.any(valid):
                reward_advantage[valid] = tracker.update(
                    np.asarray(prompts_all_decoded)[valid], reward_values[valid]
                )
            per_reward_advantages.append(reward_advantage)
            valid_count_log[f"mtl_valid_count_{reward_name}"] = int(valid.sum())
            valid_count_log[f"mtl_valid_fraction_{reward_name}"] = float(valid.mean())
        advantages = np.stack(per_reward_advantages, axis=1)
        if is_main_process(rank):
            wandb.log({"step": global_step, **valid_count_log})

        # Distribute advantages back to processes
        samples_per_gpu = collated_samples["timesteps"].shape[0]
        if advantages.ndim == 1:
            advantages = advantages[:, None]

        if advantages.shape[0] == world_size * samples_per_gpu:
            collated_samples["advantages"] = torch.from_numpy(
                advantages.reshape(world_size, samples_per_gpu, -1)[rank]
            ).to(device)
        else:
            assert False

        if is_main_process(rank):
            logger.info(f"Advantages mean: {collated_samples['advantages'].abs().mean().item()}")

        del collated_samples["rewards"]
        del collated_samples["prompt_ids"]

        num_batches = config.sample.num_batches_per_epoch * config.sample.train_batch_size // config.train.batch_size

        filtered_samples = collated_samples

        # Masked objectives use one optimizer window per epoch so global
        # valid-set denominators remain exact.
        if config.train.num_inner_epochs != 1 or num_batches != config.train.gradient_accumulation_steps:
            raise ValueError(
                "Masked mixed-data training requires exactly one optimizer update per epoch"
            )
        global_valid_counts = filtered_samples["reward_masks"].sum(dim=0).to(torch.float32)
        dist.all_reduce(global_valid_counts, op=dist.ReduceOp.SUM)
        if torch.any(global_valid_counts <= 0):
            raise RuntimeError(
                "balanced mixed-data batch has an objective with no valid samples: "
                f"{global_valid_counts.tolist()}"
            )

        total_batch_size_filtered, num_timesteps_filtered = filtered_samples["timesteps"].shape

        # TRAINING
        transformer_ddp.train()  # Sets DDP model and its submodules to train mode.

        # Total number of backward passes before an optimizer step
        effective_grad_accum_steps = config.train.gradient_accumulation_steps * num_train_timesteps

        current_accumulated_steps = 0  # Counter for backward passes
        gradient_update_times = 0

        for inner_epoch in range(config.train.num_inner_epochs):
            perm = torch.randperm(total_batch_size_filtered, device=device)
            shuffled_filtered_samples = {k: v[perm] for k, v in filtered_samples.items()}

            perms_time = torch.stack(
                [torch.randperm(num_timesteps_filtered, device=device) for _ in range(total_batch_size_filtered)]
            )
            for key in ["timesteps", "next_timesteps"]:
                shuffled_filtered_samples[key] = shuffled_filtered_samples[key][
                    torch.arange(total_batch_size_filtered, device=device)[:, None], perms_time
                ]

            training_batch_size = total_batch_size_filtered // num_batches

            samples_batched_list = []
            for k_batch in range(num_batches):
                batch_dict = {}
                start = k_batch * training_batch_size
                end = (k_batch + 1) * training_batch_size
                for key, val_tensor in shuffled_filtered_samples.items():
                    batch_dict[key] = val_tensor[start:end]
                samples_batched_list.append(batch_dict)

            info_accumulated = defaultdict(list)  # For accumulating stats over one grad acc cycle

            for i, train_sample_batch in tqdm(
                list(enumerate(samples_batched_list)),
                desc=f"Epoch {epoch}.{inner_epoch}: training",
                position=0,
                disable=not is_main_process(rank),
            ):
                current_micro_batch_size = len(train_sample_batch["prompt_embeds"])

                if config.sample.guidance_scale > 1.0:
                    embeds = torch.cat(
                        [train_neg_prompt_embeds[:current_micro_batch_size], train_sample_batch["prompt_embeds"]]
                    )
                    pooled_embeds = torch.cat(
                        [
                            train_neg_pooled_prompt_embeds[:current_micro_batch_size],
                            train_sample_batch["pooled_prompt_embeds"],
                        ]
                    )
                else:
                    embeds = train_sample_batch["prompt_embeds"]
                    pooled_embeds = train_sample_batch["pooled_prompt_embeds"]

                # Loop over timesteps for this micro-batch
                for j_idx, j_timestep_orig_idx in tqdm(
                    enumerate(range(num_train_timesteps)),
                    desc="Timestep",
                    position=1,
                    leave=False,
                    disable=not is_main_process(rank),
                ):
                    assert j_idx == j_timestep_orig_idx
                    x0 = train_sample_batch["latents_clean"]

                    t = train_sample_batch["timesteps"][:, j_idx] / 1000.0

                    t_expanded = t.view(-1, *([1] * (len(x0.shape) - 1)))

                    noise = torch.randn_like(x0.float())

                    xt = (1 - t_expanded) * x0 + t_expanded * noise

                    with torch_autocast(enabled=enable_amp, dtype=mixed_precision_dtype):
                        transformer_ddp.module.set_adapter("old")
                        with torch.no_grad():
                            # prediction v
                            old_prediction = transformer_ddp(
                                hidden_states=xt,
                                timestep=train_sample_batch["timesteps"][:, j_idx],
                                encoder_hidden_states=embeds,
                                pooled_projections=pooled_embeds,
                                return_dict=False,
                            )[0].detach()
                        transformer_ddp.module.set_adapter("default")

                        # prediction v
                        # Call the unwrapped module: objective gradients are synchronized
                        # manually by the multi-objective optimizer instead of DDP hooks.
                        forward_prediction = transformer_ddp.module(
                            hidden_states=xt,
                            timestep=train_sample_batch["timesteps"][:, j_idx],
                            encoder_hidden_states=embeds,
                            pooled_projections=pooled_embeds,
                            return_dict=False,
                        )[0]

                        with torch.no_grad():  # Reference model part
                            # For LoRA, disable adapter.
                            if config.use_lora:
                                with transformer_ddp.module.disable_adapter():
                                    ref_forward_prediction = transformer_ddp(
                                        hidden_states=xt,
                                        timestep=train_sample_batch["timesteps"][:, j_idx],
                                        encoder_hidden_states=embeds,
                                        pooled_projections=pooled_embeds,
                                        return_dict=False,
                                    )[0]
                                transformer_ddp.module.set_adapter("default")
                            else:  # Full model - this requires a frozen copy of the model
                                assert False
                    loss_terms = {}
                    loss_terms["x0_norm"] = torch.mean(x0**2).detach()
                    loss_terms["x0_norm_max"] = torch.max(x0**2).detach()
                    loss_terms["old_deviate"] = torch.mean((forward_prediction - old_prediction) ** 2).detach()
                    loss_terms["old_deviate_max"] = torch.max((forward_prediction - old_prediction) ** 2).detach()
                    positive_prediction = config.beta * forward_prediction + (1 - config.beta) * old_prediction.detach()
                    implicit_negative_prediction = (
                        1.0 + config.beta
                    ) * old_prediction.detach() - config.beta * forward_prediction

                    # adaptive weighting
                    x0_prediction = xt - t_expanded * positive_prediction
                    with torch.no_grad():
                        weight_factor = (
                            torch.abs(x0_prediction.double() - x0.double())
                            .mean(dim=tuple(range(1, x0.ndim)), keepdim=True)
                            .clip(min=0.00001)
                        )
                    positive_loss = ((x0_prediction - x0) ** 2 / weight_factor).mean(dim=tuple(range(1, x0.ndim)))
                    negative_x0_prediction = xt - t_expanded * implicit_negative_prediction
                    with torch.no_grad():
                        negative_weight_factor = (
                            torch.abs(negative_x0_prediction.double() - x0.double())
                            .mean(dim=tuple(range(1, x0.ndim)), keepdim=True)
                            .clip(min=0.00001)
                        )
                    negative_loss = ((negative_x0_prediction - x0) ** 2 / negative_weight_factor).mean(
                        dim=tuple(range(1, x0.ndim))
                    )

                    advantage_columns = [
                        train_sample_batch["advantages"][:, reward_index]
                        for reward_index in range(len(config.reward_fn))
                    ]
                    processed_advantages = []
                    policy_losses = []
                    policy_loss_sums = []
                    policy_valid_counts = []
                    unweighted_policy_losses = []
                    for reward_index, advantages_clip in enumerate(advantage_columns):
                        advantages_clip = torch.clamp(
                            advantages_clip, -config.train.adv_clip_max, config.train.adv_clip_max
                        )
                        if hasattr(config.train, "adv_mode"):
                            if config.train.adv_mode == "positive_only":
                                advantages_clip = torch.clamp(advantages_clip, 0, config.train.adv_clip_max)
                            elif config.train.adv_mode == "negative_only":
                                advantages_clip = torch.clamp(advantages_clip, -config.train.adv_clip_max, 0)
                            elif config.train.adv_mode == "one_only":
                                advantages_clip = torch.where(
                                    advantages_clip > 0,
                                    torch.ones_like(advantages_clip),
                                    torch.zeros_like(advantages_clip),
                                )
                            elif config.train.adv_mode == "binary":
                                advantages_clip = torch.sign(advantages_clip)
                        processed_advantages.append(advantages_clip)
                        normalized = (advantages_clip / config.train.adv_clip_max) / 2.0 + 0.5
                        reward_probability = torch.clamp(normalized, 0, 1)
                        reward_loss = (
                            reward_probability * positive_loss / config.beta
                            + (1.0 - reward_probability) * negative_loss / config.beta
                        )
                        scaled_reward_loss = reward_loss * config.train.adv_clip_max
                        valid = train_sample_batch["reward_masks"][:, reward_index]
                        valid_count = valid.sum()
                        # An empty local shard contributes a differentiable zero; other ranks
                        # still contribute and all ranks enter collectives in the same order.
                        reward_loss_sum = scaled_reward_loss[valid].sum()
                        unweighted_loss_sum = reward_loss[valid].sum()
                        denominator = valid_count.clamp_min(1).to(reward_loss.dtype)
                        policy_losses.append(reward_loss_sum / denominator)
                        policy_loss_sums.append(reward_loss_sum)
                        policy_valid_counts.append(valid_count)
                        unweighted_policy_losses.append(unweighted_loss_sum / denominator)

                    policy_loss = torch.stack(policy_losses).mean()

                    loss = policy_loss
                    loss_terms["policy_loss"] = policy_loss.detach()
                    loss_terms["unweighted_policy_loss"] = torch.stack(unweighted_policy_losses).mean().detach()

                    kl_div_loss = ((forward_prediction - ref_forward_prediction) ** 2).mean(
                        dim=tuple(range(1, x0.ndim))
                    )

                    kl_loss = torch.mean(kl_div_loss)
                    loss += config.train.beta * kl_loss
                    kl_div_loss = torch.mean(kl_div_loss)
                    loss_terms["kl_div_loss"] = torch.mean(kl_div_loss).detach()
                    loss_terms["kl_div"] = torch.mean(
                        ((forward_prediction - ref_forward_prediction) ** 2).mean(dim=tuple(range(1, x0.ndim)))
                    ).detach()
                    loss_terms["old_kl_div"] = torch.mean(
                        ((old_prediction - ref_forward_prediction) ** 2).mean(dim=tuple(range(1, x0.ndim)))
                    ).detach()

                    loss_terms["total_loss"] = loss.detach()

                    # Bypass DDP gradient hooks and synchronize complete optimizer-window
                    # gradients manually in the multi-objective optimizer. This avoids
                    # rank-local solutions of the coefficient problem.
                    refresh_now = mtl_opt.is_refresh(global_step)
                    if refresh_now:
                        # Refresh step: one backward per objective (sum over locally valid
                        # samples, with its count) plus one for the KL regularizer.
                        for reward_index in range(len(policy_losses)):
                            policy_loss_sums[reward_index].backward(retain_graph=True)
                            mtl_opt.capture_reward(
                                reward_index,
                                sample_count=float(policy_valid_counts[reward_index]),
                            )
                        kl_loss.backward()
                        mtl_opt.capture_kl()
                    else:
                        # Amortized step: the NFT objective is affine in the advantage, so
                        # fuse objectives with the cached coefficients and backpropagate the
                        # complete cached objective (policy + KL) exactly once.
                        alpha_cached = mtl_opt.cached_alpha().to(processed_advantages[0].dtype)
                        # Exact one-backward realization of
                        # sum_k alpha_k mean_{i:mask_ik} loss_ik. The optimizer later
                        # averages W*B*T captured calls, so W*B/N_k compensates
                        # for each objective's distinct global valid-sample count.
                        calls_per_timestep = world_size * config.train.gradient_accumulation_steps
                        fused_policy_loss = sum(
                            alpha_cached[index]
                            * (calls_per_timestep / global_valid_counts[index])
                            * policy_loss_sums[index]
                            for index in range(len(policy_loss_sums))
                        )
                        cached_total_loss = fused_policy_loss + config.train.beta * kl_loss
                        cached_total_loss.backward()
                        mtl_opt.capture_fused()
                    current_accumulated_steps += 1

                    for k_info, v_info in loss_terms.items():
                        info_accumulated[k_info].append(v_info)

                    if current_accumulated_steps % effective_grad_accum_steps == 0:
                        if mtl_opt.is_refresh(global_step):
                            should_step, mtl_info = mtl_opt.solve_write(config.train.beta)
                        else:
                            should_step, mtl_info = mtl_opt.reduce_fused_write()
                        grad_norm_before_clip = torch.nn.utils.clip_grad_norm_(
                            transformer_ddp.module.parameters(),
                            config.train.max_grad_norm,
                        )
                        step_learning_rate = apply_configured_learning_rate(
                            optimizer, config.train, global_step
                        )
                        if step_learning_rate != actual_learning_rate:
                            logger.info(
                                "LR at step %d: %.8g", global_step, step_learning_rate
                            )
                            actual_learning_rate = step_learning_rate
                        optimizer_info = {
                            "learning_rate": step_learning_rate,
                            "grad_norm_before_clip": float(grad_norm_before_clip),
                            "grad_clip_scale": float(
                                torch.clamp(
                                    config.train.max_grad_norm
                                    / (grad_norm_before_clip + 1e-6),
                                    max=1.0,
                                )
                            ),
                        }
                        if not should_step:
                            logger.warning(
                                "Gradient MTL produced no finite active direction; skipping optimizer step"
                            )
                        else:
                            optimizer.step()
                        gradient_update_times += int(should_step)
                        optimizer.zero_grad()
                        mtl_opt.reset()

                        log_info = {
                            k: torch.mean(torch.stack(v_list)).item()
                            for k, v_list in info_accumulated.items()
                        }
                        info_tensor = torch.tensor(
                            [log_info[k] for k in sorted(log_info.keys())],
                            device=device,
                        )
                        dist.all_reduce(info_tensor, op=dist.ReduceOp.AVG)
                        reduced_log_info = {
                            k: info_tensor[ki].item()
                            for ki, k in enumerate(sorted(log_info.keys()))
                        }
                        if is_main_process(rank):
                            wandb.log(
                                {
                                    "step": global_step,
                                    "gradient_update_times": gradient_update_times,
                                    "epoch": epoch,
                                    "inner_epoch": inner_epoch,
                                    **mtl_info,
                                    **optimizer_info,
                                    **reduced_log_info,
                                }
                            )

                        global_step += 1  # gradient step
                        info_accumulated = defaultdict(list)  # Reset for next accumulation cycle

                if (
                    config.train.ema
                    and ema is not None
                    and (current_accumulated_steps % effective_grad_accum_steps == 0)
                ):
                    ema.step(transformer_trainable_parameters, global_step)

        if world_size > 1:
            dist.barrier()

        with torch.no_grad():
            decay = return_decay(global_step, config.decay_type)
            for src_param, tgt_param in zip(
                transformer_trainable_parameters, old_transformer_trainable_parameters, strict=True
            ):
                tgt_param.data.copy_(tgt_param.detach().data * decay + src_param.detach().clone().data * (1.0 - decay))

    # Final save: the periodic save (epoch % save_freq) is taken at the START of an epoch, BEFORE that
    # epoch's gradient update, so the last epoch's update is otherwise never checkpointed. Save the true
    # final weights here (distinct checkpoint-{global_step}, higher step than the last periodic one).
    if is_main_process(rank) and not config.debug:
        save_ckpt(
            config.save_dir,
            transformer_ddp,
            global_step,
            rank,
            ema,
            transformer_trainable_parameters,
            config,
            optimizer,
            scaler,
            mtl_opt,
        )

    if is_main_process(rank):
        wandb.finish()
    cleanup_distributed()
