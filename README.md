# Smooth Then Balance: Gradient Smoothing and Preference Anchoring for Multi-Objective Diffusion RL

<div class="is-size-5 publication-authors" align="center">
  <span class="author-block">
    <a>Ziqi Zhou</a><sup>1</sup>,&nbsp;
  </span>
  <span class="author-block">
    <a>Xin Li</a><sup>2</sup>,&nbsp;
  </span>
  <span class="author-block">
    <a>Haibo Yang</a><sup>1</sup>,&nbsp;
  </span>
  <span class="author-block">
    <a>Xumin Liu</a><sup>1</sup>,&nbsp;
  </span>
  <span class="author-block">
    <a>Zhiqiang Tao</a><sup>1</sup>
  </span>
</div>

<div class="is-size-5 publication-authors" align="center">
  <span class="author-block"><sup>1</sup>Rochester Institute of Technology,&nbsp;</span>
  <span class="author-block"><sup>2</sup>Bosch Center for Artificial Intelligence</span>
</div>

<h5 align="center">

[![Conference](https://img.shields.io/badge/ICLR-2027-8A2BE2.svg)](https://iclr.cc/)
[![GitHub](https://img.shields.io/github/stars/zzzqzhou/STB.svg?style=social)](https://github.com/zzzqzhou/STB)
[![HF](https://img.shields.io/badge/Model-blue?logo=huggingface)](https://huggingface.co/Ericzhourit/STB-SD3.5-Medium)
</h5>

<p align="center">
  <img src="assets/overview.png" alt="Overview of STB: rollout sampling and reward calculation, gradient smoothing, preference-anchored balancing, and policy update" width="75%">
</p>

## Overview

**STB (Smooth Then Balance)** is a gradient-level method for multi-objective diffusion reinforcement learning, which fine-tunes one diffusion model on several rewards at once. Gradient-based methods such as MGDA avoid hand-tuned reward weights, but in diffusion RL the reward gradients are estimated from few sampled images and are noisy, and MGDA can leave some rewards with almost no weight. STB first **smooths** each reward gradient with an exponential moving average, and then **balances** the smoothed gradients with a preference anchor that guarantees every reward a minimum weight. On five-reward fine-tuning of SD3.5-Medium (GenEval, OCR, PickScore, CLIPScore, HPSv2.1), STB outperforms MGDA on all eight evaluation metrics. This repository contains STB and the MGDA baseline, which follows [MARBLE](https://github.com/aim-uofa/MARBLE), under the same training pipeline.

## 🤖 Usage

+ Environment

Our Python environment follows [MARBLE](https://github.com/aim-uofa/MARBLE) and [DiffusionNFT](https://github.com/NVlabs/DiffusionNFT). We recommend using Conda and an NVIDIA GPU with a CUDA 12.x driver.

```bash
git clone https://github.com/zzzqzhou/STB.git
cd STB

conda create -n stb python=3.10.16 -y
conda activate stb

pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu126
pip install -e .
```

## Model Download

To avoid redundant downloads during multi-GPU training, please pre-download the required models in advance.

**Models**
* **SD3.5-M**: `stabilityai/stable-diffusion-3.5-medium`, expected at `./pretrained/stable-diffusion-3.5-medium` (override with `STB_SD35_PATH`)
* **STB LoRA (for evaluation)**: [`Ericzhourit/STB-SD3.5-Medium`](https://huggingface.co/Ericzhourit/STB-SD3.5-Medium)

```bash
hf download stabilityai/stable-diffusion-3.5-medium --local-dir ./pretrained/stable-diffusion-3.5-medium
hf download Ericzhourit/STB-SD3.5-Medium --local-dir ./pretrained/STB-SD3.5-Medium
```

The STB LoRA can also be used directly with `diffusers`. Sample without classifier-free guidance (`guidance_scale=1.0`), with 40 steps at 512 x 512:

```python
import torch
from diffusers import StableDiffusion3Pipeline
from peft import PeftModel

pipe = StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-medium", torch_dtype=torch.float16
)
pipe.transformer = PeftModel.from_pretrained(pipe.transformer, "Ericzhourit/STB-SD3.5-Medium")
pipe.to("cuda")
image = pipe("a photo of a red apple and a green banana", num_inference_steps=40,
             guidance_scale=1.0, height=512, width=512).images[0]
```

## Reward Preparation

Our supported reward models include [GenEval](https://github.com/djghosh13/geneval), [OCR](https://github.com/PaddlePaddle/PaddleOCR), [PickScore](https://github.com/yuvalkirstain/PickScore), [ClipScore](https://github.com/openai/CLIP), [HPSv2.1](https://github.com/tgxs002/HPSv2), [Aesthetic](https://github.com/christophschuhmann/improved-aesthetic-predictor), [ImageReward](https://github.com/zai-org/ImageReward) and [UnifiedReward](https://github.com/CodeGoat24/UnifiedReward). The first five are training rewards, and the last three are used for evaluation only.

### Reward Environments

```bash
# GenEval
pip install -U openmim
mim install mmengine
git clone https://github.com/open-mmlab/mmcv.git
cd mmcv; git checkout 1.x
MMCV_WITH_OPS=1 FORCE_CUDA=1 pip install -e . -v
cd ..

git clone https://github.com/open-mmlab/mmdetection.git
cd mmdetection; git checkout 2.x
pip install -e . -v
cd ..

pip install open-clip-torch clip-benchmark

# OCR
pip install paddlepaddle-gpu==2.6.2
pip install paddleocr==2.9.1
pip install python-Levenshtein

# HPSv2.1
pip install hpsv2x==1.2.0

# ImageReward
pip install image-reward
pip install git+https://github.com/openai/CLIP.git

# UnifiedReward (evaluation on DrawBench only), scored through the llava package of a local clone
git clone https://github.com/CodeGoat24/UnifiedReward.git   # or set STB_UNIFIEDREWARD_REPO
```

### Reward Checkpoints

Reward checkpoints are read from `./reward_ckpts` (override with `STB_REWARD_CKPT_DIR`). Models that are not found there are loaded from the Hugging Face Hub.

```bash
mkdir -p reward_ckpts && cd reward_ckpts
# GenEval detector
wget https://download.openmmlab.com/mmdetection/v2.0/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco_20220504_001756-743b7d99.pth
# HPSv2.1
wget https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K/resolve/main/open_clip_pytorch_model.bin
wget https://huggingface.co/xswu/HPSv2/resolve/main/HPS_v2.1_compressed.pt
# Aesthetic
wget https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/refs/heads/main/sac+logos+ava1-l14-linearMSE.pth
cd ..
```

## Training

The default configurations `config/stb.py` and `config/mgda.py` are set for 16 GPUs (the paper setting), and 8-GPU variants with the same rollout budget are provided. Datasets follow the [Flow-GRPO](https://github.com/yifan123/flow_grpo) splits and are included in `dataset/`. Training mixes Pick-a-Pic, GenEval and OCR prompts 1:1:1.

```bash
export WANDB_API_KEY=...        # or WANDB_MODE=offline

# STB, single node with 8 GPUs
torchrun --nproc_per_node=8 scripts/train_stb.py --config config/stb.py:stb_5reward_8gpu

# MGDA baseline, single node with 8 GPUs
torchrun --nproc_per_node=8 scripts/train_mgda.py --config config/mgda.py:mgda_5reward_8gpu

# 16 GPUs (paper setting), for example 2 nodes x 8 GPUs. Run on every node:
NNODES=2 NPROC_PER_NODE=8 NODE_RANK=<0|1> MASTER_ADDR=<address of node 0> \
  bash scripts/launch_stb.sh stb_5reward_16gpu
NNODES=2 NPROC_PER_NODE=8 NODE_RANK=<0|1> MASTER_ADDR=<address of node 0> \
  bash scripts/launch_mgda.sh mgda_5reward_16gpu
```

| Method | Config |
|---|---|
| STB (paper) | `config/stb.py:stb_5reward_{16,12,8}gpu` |
| STB without smoothing (ablation) | `config/stb.py:stb_nosmooth_5reward_{16,12,8}gpu` |
| MGDA baseline | `config/mgda.py:mgda_5reward_{16,8}gpu` |

The STB hyperparameters are set in `config/stb.py`: gradient smoothing `mtl_gradient_momentum=0.9`, anchor strength `mtl_anchor_lambda=0.3`, uniform preference `mtl_anchor_weights`, weight-update interval `mtl_refresh_interval=10` and coefficient EMA `mtl_ema_decay=0.7`. Any field can be overridden on the command line, for example `--config.num_epochs=500`. Logs and checkpoints are written to `./logs` (override with `STB_LOG_ROOT`). To resume, set `STB_RESUME_FROM` (or `MGDA_RESUME_FROM`) to a `.../checkpoints/checkpoint-<step>` directory.

## Evaluation

We provide inference scripts for loading LoRA checkpoints and running evaluation. GenEval and OCR are evaluated on their test prompts, and the model-based metrics (PickScore, CLIPScore, HPSv2.1, Aesthetic, ImageReward, UnifiedReward) on DrawBench.

```bash
# <ckpt>: a training checkpoint directory (containing lora/) or a LoRA directory such as ./pretrained/STB-SD3.5-Medium
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/eval_geneval.sh   <ckpt>
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/eval_ocr.sh       <ckpt>
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/eval_drawbench.sh <ckpt>
```

Results are written to `./eval_results/<ckpt name>/<dataset>/average_scores.json` (override the root with `STB_EVAL_ROOT`).

## 💐 Acknowledgement

This project is built upon [MARBLE](https://github.com/aim-uofa/MARBLE), [DiffusionNFT](https://github.com/NVlabs/DiffusionNFT), and [Flow-GRPO](https://github.com/yifan123/flow_grpo). We thank the authors for their open-source contributions.

## License

This implementation builds on [MARBLE](https://github.com/aim-uofa/MARBLE) and [DiffusionNFT](https://github.com/NVlabs/DiffusionNFT). Original copyright notices and the Apache-2.0 license are retained (see `LICENSE`).

## Citation

If you find STB useful for your research or projects, we would greatly appreciate it if you could cite the following paper:
```
@inproceedings{zhou2027stb,
  title={Smooth Then Balance: Gradient Smoothing and Preference Anchoring for Multi-Objective Diffusion RL},
  author={Zhou, Ziqi and Li, Xin and Yang, Haibo and Liu, Xumin and Tao, Zhiqiang},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027}
}
```
