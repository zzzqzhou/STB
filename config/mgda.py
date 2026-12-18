"""MGDA baseline configurations: masked five-reward joint training.

Same rewards, prompt mixture, rollout layout and optimization hyperparameters as
config/stb.py, but the multi-objective step is plain min-norm MGDA with
coefficient EMA and amortized refresh (no gradient smoothing, no preference anchor).
"""

import imp
import os


common = imp.load_source("mgda_config_common", os.path.join(os.path.dirname(__file__), "common.py"))

FIVE_REWARDS = {
    "geneval": 1.0,
    "ocr": 1.0,
    "pickscore": 1.0,
    "clipscore": 1.0,
    "hpsv2": 1.0,
}


def get_config(name):
    return globals()[name]()


def _mgda_5reward(n_gpus):
    config = common._get_config(
        base_model="sd3",
        n_gpus=n_gpus,
        gradient_step_per_epoch=1,
        dataset="pickscore",  # Replaced by the three prompt roots below.
        reward_fn=dict(FIVE_REWARDS),
        name=f"mgda_5reward_{n_gpus}gpu",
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

    # Identical to the STB layouts: 8 GPUs use a global batch of 72 over 16
    # batches; 16 GPUs use 144 over eight. Both process 1,152 rollout samples
    # and perform one optimizer update per epoch.
    if n_gpus == 8:
        config.sample.train_batch_size = 9
        config.train.batch_size = 9
        config.sample.num_batches_per_epoch = 16
        config.train.gradient_accumulation_steps = 16
    elif n_gpus == 16:
        config.sample.train_batch_size = 9
        config.train.batch_size = 9
        config.sample.num_batches_per_epoch = 8
        config.train.gradient_accumulation_steps = 8
    else:
        raise ValueError(f"unsupported MGDA GPU count: {n_gpus}")

    config.mtl_method = "mgda"
    config.mtl_normalize = True
    config.mtl_rescale = True
    config.mtl_grad_norm_floor = 0.0
    config.mtl_refresh_interval = 10
    config.mtl_ema_decay = 0.7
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
    name = f"mgda_5reward_{n_gpus}gpu"
    config.run_name = f"nft_sd3_{name}"
    config.save_dir = os.path.join(common.LOG_ROOT, "nft", "sd3", name)
    return common.apply_resume(config, "MGDA_RESUME_FROM")


def mgda_5reward_16gpu():
    """MGDA baseline, 16 GPUs."""
    return _mgda_5reward(n_gpus=16)


def mgda_5reward_8gpu():
    """MGDA baseline, 8 GPUs."""
    return _mgda_5reward(n_gpus=8)
