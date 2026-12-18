"""STB (Smooth Then Balance) configurations: masked five-reward joint training.

Rewards: geneval, ocr, pickscore, clipscore, hpsv2. Prompts are drawn from the
pickscore / geneval / ocr prompt sets in a 1:1:1 ratio; geneval and ocr rewards
are only applied to prompts of their own source (sample-level reward masks).
"""

import imp
import os


common = imp.load_source("stb_config_common", os.path.join(os.path.dirname(__file__), "common.py"))

FIVE_REWARDS = {
    "geneval": 1.0,
    "ocr": 1.0,
    "pickscore": 1.0,
    "clipscore": 1.0,
    "hpsv2": 1.0,
}


def get_config(name):
    return globals()[name]()


def _stb_5reward(gradient_momentum, n_gpus):
    config = common._get_config(
        base_model="sd3",
        n_gpus=n_gpus,
        gradient_step_per_epoch=1,
        dataset="pickscore",  # Replaced by the three prompt roots below.
        reward_fn=dict(FIVE_REWARDS),
        name=f"stb_5reward_{n_gpus}gpu",
    )
    dataset_root = os.path.join(os.getcwd(), "dataset")
    config.datasets = {
        "pickscore": os.path.join(dataset_root, "pickscore"),
        "geneval": os.path.join(dataset_root, "geneval"),
        "ocr": os.path.join(dataset_root, "ocr"),
    }
    config.prompt_fn = "mixed"
    config.masked_rewards = True
    config.mix_ratios = [1, 1, 1]
    config.eval_prompts_per_source = 100
    config.eval_subset_seed = 2026

    # 16 GPUs: 144 global samples per sampling batch over eight batches.
    # 8/12 GPUs: 72 global samples over sixteen batches. Every layout uses
    # 1,152 rollout samples (48 prompts x 24 images) and one optimizer update
    # per epoch.
    if n_gpus == 16:
        local_batch_size = 9
        num_batches_per_epoch = 8
    elif n_gpus == 12:
        local_batch_size = 6
        num_batches_per_epoch = 16
    elif n_gpus == 8:
        local_batch_size = 9
        num_batches_per_epoch = 16
    else:
        raise ValueError(f"unsupported STB GPU count: {n_gpus}")
    config.sample.train_batch_size = local_batch_size
    config.train.batch_size = local_batch_size
    config.sample.num_batches_per_epoch = num_batches_per_epoch
    config.train.gradient_accumulation_steps = num_batches_per_epoch

    # --- STB hyperparameters ---
    config.mtl_method = "stb"
    config.mtl_normalize = True
    config.mtl_rescale = True
    config.mtl_grad_norm_floor = 0.0
    config.mtl_refresh_interval = 10  # H: coefficient refresh interval
    config.mtl_ema_decay = 0.7  # zeta: coefficient EMA
    config.mtl_anchor_lambda = 0.3  # lambda: preference-anchor strength
    config.mtl_anchor_weights = [0.2] * 5  # p: uniform preference
    config.mtl_gradient_momentum = float(gradient_momentum)  # mu: objective-gradient EMA
    config.mtl_gradient_diagnostics = True

    config.mixed_precision = "bf16"
    config.train.learning_rate = 3e-4
    config.sample.num_steps = 40
    config.sample.eval_num_steps = 40
    config.beta = 0.1
    config.decay_type = 1
    # One optimizer update per epoch -> 2,000 training steps.
    config.num_epochs = 2000
    config.eval_freq = 30
    config.save_freq = 30
    config.pretrained.model = common.LOCAL_SD35
    config.logdir = common.LOG_ROOT

    momentum_tag = f"mu{gradient_momentum:g}" if gradient_momentum else "nosmooth"
    name = f"stb_5reward_{momentum_tag}_{n_gpus}gpu"
    config.run_name = f"nft_sd3_{name}"
    config.save_dir = os.path.join(common.LOG_ROOT, "nft", "sd3", name)
    return common.apply_resume(config, "STB_RESUME_FROM")


# --- STB (paper setting: mu = 0.9) ---
def stb_5reward_16gpu():
    """STB, 16 GPUs (main paper setting)."""
    return _stb_5reward(gradient_momentum=0.9, n_gpus=16)


def stb_5reward_12gpu():
    """STB, 12 GPUs (same rollout budget per epoch)."""
    return _stb_5reward(gradient_momentum=0.9, n_gpus=12)


def stb_5reward_8gpu():
    """STB, 8 GPUs (same rollout budget per epoch)."""
    return _stb_5reward(gradient_momentum=0.9, n_gpus=8)


# --- Ablation: balance only, no objective-gradient smoothing (mu = 0) ---
def stb_nosmooth_5reward_16gpu():
    return _stb_5reward(gradient_momentum=0.0, n_gpus=16)


def stb_nosmooth_5reward_12gpu():
    return _stb_5reward(gradient_momentum=0.0, n_gpus=12)


def stb_nosmooth_5reward_8gpu():
    return _stb_5reward(gradient_momentum=0.0, n_gpus=8)
