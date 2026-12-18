"""Shared DiffusionNFT configuration helpers (SD3.5-Medium)."""

import imp
import os

base = imp.load_source("base", os.path.join(os.path.dirname(__file__), "base.py"))

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Local SD3.5-Medium in diffusers layout (transformer / vae / text_encoder x3 /
# tokenizer x3 / scheduler). Defaults to ./pretrained/stable-diffusion-3.5-medium.
LOCAL_SD35 = os.environ.get(
    "STB_SD35_PATH", os.path.join(_REPO_ROOT, "pretrained", "stable-diffusion-3.5-medium")
)

# Root directory for wandb runs and LoRA checkpoints.
LOG_ROOT = os.environ.get("STB_LOG_ROOT", "./logs")


def get_config(name):
    return globals()[name]()


def apply_resume(config, env_var):
    """Resume from ``$env_var`` (a ``.../checkpoints/checkpoint-<step>`` directory).

    One optimizer update is performed per epoch, so the remaining number of
    epochs is ``num_epochs - <step>``.
    """
    resume_from = os.environ.get(env_var, "")
    if resume_from:
        checkpoint_name = os.path.basename(os.path.normpath(resume_from))
        try:
            completed_steps = int(checkpoint_name.rsplit("-", 1)[1])
        except (IndexError, ValueError) as exc:
            raise ValueError(
                f"{env_var} must end in checkpoint-<step>: {resume_from}"
            ) from exc
        config.resume_from = resume_from
        config.num_epochs = max(0, config.num_epochs - completed_steps)
    return config


def _get_config(base_model="sd3", n_gpus=1, gradient_step_per_epoch=1, dataset="pickscore", reward_fn={}, name=""):
    config = base.get_config()
    assert base_model in ["sd3"]
    assert dataset in ["pickscore", "ocr", "geneval"]

    config.base_model = base_model
    config.dataset = os.path.join(os.getcwd(), f"dataset/{dataset}")
    if base_model == "sd3":
        config.pretrained.model = "stabilityai/stable-diffusion-3.5-medium"
        config.sample.num_steps = 10
        config.sample.eval_num_steps = 40
        config.sample.guidance_scale = 4.5
        config.resolution = 512
        config.train.beta = 0.0001
        config.sample.noise_level = 0.7
        bsz = 9

    config.sample.num_image_per_prompt = 24
    num_groups = 48

    while True:
        if bsz < 1:
            assert False, "Cannot find a proper batch size."
        if (
            num_groups * config.sample.num_image_per_prompt % (n_gpus * bsz) == 0
            and bsz * n_gpus % config.sample.num_image_per_prompt == 0
        ):
            n_batch_per_epoch = num_groups * config.sample.num_image_per_prompt // (n_gpus * bsz)
            if n_batch_per_epoch % gradient_step_per_epoch == 0:
                config.sample.train_batch_size = bsz
                config.sample.num_batches_per_epoch = n_batch_per_epoch
                config.train.batch_size = config.sample.train_batch_size
                config.train.gradient_accumulation_steps = (
                    config.sample.num_batches_per_epoch // gradient_step_per_epoch
                )
                break
        bsz -= 1

    # special design, the test set has a total of 1018/2212/2048 for ocr/geneval/pickscore, to make gpu_num*bs*n as close as possible to it, because when the number of samples cannot be divided evenly by the number of cards, multi-card will fill the last batch to ensure each card has the same number of samples, affecting gradient synchronization.
    config.sample.test_batch_size = 14 if dataset == "geneval" else 16
    if n_gpus > 32:
        config.sample.test_batch_size = config.sample.test_batch_size // 2

    config.prompt_fn = "geneval" if dataset == "geneval" else "general_ocr"

    config.run_name = f"nft_{base_model}_{name}"
    config.save_dir = f"logs/nft/{base_model}/{name}"
    config.reward_fn = reward_fn

    config.decay_type = 1
    config.beta = 1.0
    config.train.adv_mode = "all"

    config.sample.guidance_scale = 1.0
    config.sample.deterministic = True
    config.sample.solver = "dpm2"
    return config
