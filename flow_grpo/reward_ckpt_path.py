import os

# Directory holding the reward-model checkpoints (see README). Defaults to ./reward_ckpts.
CKPT_PATH = os.environ.get(
    "STB_REWARD_CKPT_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reward_ckpts"),
)
