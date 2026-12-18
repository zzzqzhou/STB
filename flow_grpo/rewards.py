from PIL import Image
import io
import numpy as np
import torch
from collections import defaultdict


def jpeg_incompressibility():
    def _fn(images, prompts, metadata):
        if isinstance(images, torch.Tensor):
            images = (images * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
            images = images.transpose(0, 2, 3, 1)  # NCHW -> NHWC
        images = [Image.fromarray(image) for image in images]
        buffers = [io.BytesIO() for _ in images]
        for image, buffer in zip(images, buffers):
            image.save(buffer, format="JPEG", quality=95)
        sizes = [buffer.tell() / 1000 for buffer in buffers]
        return np.array(sizes), {}

    return _fn


def jpeg_compressibility():
    jpeg_fn = jpeg_incompressibility()

    def _fn(images, prompts, metadata):
        rew, meta = jpeg_fn(images, prompts, metadata)
        return -rew / 500, meta

    return _fn


def aesthetic_score(device):
    from flow_grpo.aesthetic_scorer import AestheticScorer

    scorer = AestheticScorer(dtype=torch.float32, device=device)

    def _fn(images, prompts, metadata):
        if isinstance(images, torch.Tensor):
            images = (images * 255).round().clamp(0, 255).to(torch.uint8)
        else:
            images = images.transpose(0, 3, 1, 2)  # NHWC -> NCHW
            images = torch.tensor(images, dtype=torch.uint8)
        scores = scorer(images)
        return scores, {}

    return _fn


def clip_score(device):
    from flow_grpo.clip_scorer import ClipScorer

    scorer = ClipScorer(device=device)

    def _fn(images, prompts, metadata):
        if not isinstance(images, torch.Tensor):
            images = images.transpose(0, 3, 1, 2)  # NHWC -> NCHW
            images = torch.tensor(images, dtype=torch.uint8) / 255.0
        scores = scorer(images, prompts)
        return scores, {}

    return _fn


def hpsv2_score(device):
    from flow_grpo.hpsv2_scorer import HPSv2Scorer

    scorer = HPSv2Scorer(dtype=torch.float32, device=device)

    def _fn(images, prompts, metadata):
        if not isinstance(images, torch.Tensor):
            images = images.transpose(0, 3, 1, 2)  # NHWC -> NCHW
            images = torch.tensor(images, dtype=torch.uint8) / 255.0
        scores = scorer(images, prompts)
        return scores, {}

    return _fn


def pickscore_score(device):
    from flow_grpo.pickscore_scorer import PickScoreScorer

    scorer = PickScoreScorer(dtype=torch.float32, device=device)

    def _fn(images, prompts, metadata):
        if isinstance(images, torch.Tensor):
            images = (images * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
            images = images.transpose(0, 2, 3, 1)  # NCHW -> NHWC
            images = [Image.fromarray(image) for image in images]
        scores = scorer(prompts, images)
        return scores, {}

    return _fn


def imagereward_score(device):
    from flow_grpo.imagereward_scorer import ImageRewardScorer

    scorer = ImageRewardScorer(dtype=torch.float32, device=device)

    def _fn(images, prompts, metadata):
        if isinstance(images, torch.Tensor):
            images = (images * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
            images = images.transpose(0, 2, 3, 1)  # NCHW -> NHWC
            images = [Image.fromarray(image) for image in images]
        prompts = [prompt for prompt in prompts]
        scores = scorer(prompts, images)
        return scores, {}

    return _fn


def geneval_score(device):
    from flow_grpo.gen_eval import load_geneval

    batch_size = 64
    compute_geneval = load_geneval(device)

    def _fn(images, prompts, metadatas, only_strict):
        del prompts
        if isinstance(images, torch.Tensor):
            images = (images * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
            images = images.transpose(0, 2, 3, 1)  # NCHW -> NHWC
        images_batched = np.array_split(images, np.ceil(len(images) / batch_size))
        metadatas_batched = np.array_split(metadatas, np.ceil(len(metadatas) / batch_size))
        all_scores = []
        all_rewards = []
        all_strict_rewards = []
        all_group_strict_rewards = []
        all_group_rewards = []
        for image_batch, metadata_batched in zip(images_batched, metadatas_batched):
            pil_images = [Image.fromarray(image) for image in image_batch]

            data = {
                "images": pil_images,
                "metadatas": list(metadata_batched),
                "only_strict": only_strict,
            }
            scores, rewards, strict_rewards, group_rewards, group_strict_rewards = compute_geneval(**data)

            all_scores += scores
            all_rewards += rewards
            all_strict_rewards += strict_rewards
            all_group_strict_rewards.append(group_strict_rewards)
            all_group_rewards.append(group_rewards)
        all_group_strict_rewards_dict = defaultdict(list)
        all_group_rewards_dict = defaultdict(list)
        for current_dict in all_group_strict_rewards:
            for key, value in current_dict.items():
                all_group_strict_rewards_dict[key].extend(value)
        all_group_strict_rewards_dict = dict(all_group_strict_rewards_dict)

        for current_dict in all_group_rewards:
            for key, value in current_dict.items():
                all_group_rewards_dict[key].extend(value)
        all_group_rewards_dict = dict(all_group_rewards_dict)

        return all_scores, all_rewards, all_strict_rewards, all_group_rewards_dict, all_group_strict_rewards_dict

    return _fn


def ocr_score(device):
    from flow_grpo.ocr import OcrScorer

    scorer = OcrScorer()

    def _fn(images, prompts, metadata):
        if isinstance(images, torch.Tensor):
            images = (images * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
            images = images.transpose(0, 2, 3, 1)  # NCHW -> NHWC
        scores = scorer(images, prompts)
        # change tensor to list
        return scores, {}

    return _fn


def unifiedreward_score_hf(device):
    """UnifiedReward-7b-v1.5 scored in-process via the llava (lmms-lab) package and
    plain torch/SDPA attention (no inference server needed). Returns the raw 1-5
    'Final Score', one per image. Used only by scripts/evaluation.py.
    """
    import os
    import sys
    import re
    import copy

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    # `import llava` comes from a local clone of the UnifiedReward repository
    # (https://github.com/CodeGoat24/UnifiedReward); point STB_UNIFIEDREWARD_REPO at it.
    _repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _uni_repo = os.environ.get("STB_UNIFIEDREWARD_REPO", os.path.join(_repo_root, "UnifiedReward"))
    if _uni_repo not in sys.path:
        sys.path.insert(0, _uni_repo)

    from llava.model.builder import load_pretrained_model
    from llava.mm_utils import process_images, tokenizer_image_token
    from llava.constants import IMAGE_TOKEN_INDEX
    from llava.conversation import conv_templates

    from flow_grpo.reward_ckpt_path import CKPT_PATH

    _model_local = os.path.join(CKPT_PATH, "UnifiedReward-7b-v1.5")
    model_path = _model_local if os.path.exists(_model_local) else "CodeGoat24/UnifiedReward-7b-v1.5"

    CONV_TEMPLATE = "qwen_1_5"
    PATTERN = re.compile(r"Final Score:\s*([0-5](?:\.\d+)?)")
    QUESTION = (
        "<image>\nYou are given a text caption and a generated image based on that caption. "
        "Your task is to evaluate this image based on two key criteria:\n"
        "1. Alignment with the Caption: Assess how well this image aligns with the provided caption. "
        "Consider the accuracy of depicted objects, their relationships, and attributes as described in the caption.\n"
        "2. Overall Image Quality: Examine the visual quality of this image, including clarity, detail preservation, "
        "color accuracy, and overall aesthetic appeal.\n"
        "Extract key elements from the provided text caption, evaluate their presence in the generated image using "
        "the format: 'element (type): value' (where value=0 means not generated, and value=1 means generated), "
        "and assign a score from 1 to 5 after 'Final Score:'.\n"
        "Your task is provided as follows:\nText Caption: [{prompt}]"
    )

    # evaluation.py is DDP (one rank per GPU, but all GPUs stay visible), so pin the whole
    # model to THIS rank's device instead of device_map="auto" (which would shard/collide).
    dev = device if isinstance(device, torch.device) else torch.device(device)
    dev_index = dev.index if dev.index is not None else 0
    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path, None, "llava_qwen",
        device_map={"": dev_index},
        attn_implementation="sdpa",  # torch-native attention; no flash-attn dependency
    )
    model.eval()

    def _fn(images, prompts, metadata):
        if isinstance(images, torch.Tensor):
            images = (images * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
            images = images.transpose(0, 2, 3, 1)  # NCHW -> NHWC
        images = [Image.fromarray(image).convert("RGB").resize((512, 512)) for image in images]

        scores = []
        for image, prompt in zip(images, prompts):
            image_tensor = process_images([image], image_processor, model.config)
            image_tensor = [t.to(dtype=torch.float16, device=dev) for t in image_tensor]

            conv = copy.deepcopy(conv_templates[CONV_TEMPLATE])
            conv.append_message(conv.roles[0], QUESTION.format(prompt=prompt))
            conv.append_message(conv.roles[1], None)
            input_ids = (
                tokenizer_image_token(conv.get_prompt(), tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
                .unsqueeze(0)
                .to(dev)
            )
            with torch.no_grad():
                cont = model.generate(
                    input_ids,
                    images=image_tensor,
                    image_sizes=[image.size],
                    do_sample=False,
                    temperature=0,
                    max_new_tokens=4096,  # matches official inference (needs room for the element breakdown)
                )
            text = tokenizer.batch_decode(cont, skip_special_tokens=True)[0]
            m = PATTERN.search(text)
            scores.append(float(m.group(1)) if m else 0.0)
        return scores, {}

    return _fn


def multi_score(device, score_dict):
    score_functions = {
        "ocr": ocr_score,
        "imagereward": imagereward_score,
        "pickscore": pickscore_score,
        "aesthetic": aesthetic_score,
        "jpeg_compressibility": jpeg_compressibility,
        "unifiedreward": unifiedreward_score_hf,  # in-process llava/SDPA
        "geneval": geneval_score,
        "clipscore": clip_score,
        "hpsv2": hpsv2_score,
    }
    score_fns = {}
    for score_name, weight in score_dict.items():
        score_fns[score_name] = (
            score_functions[score_name](device)
            if "device" in score_functions[score_name].__code__.co_varnames
            else score_functions[score_name]()
        )

    # only_strict is only for geneval. During training, only the strict reward is needed, and non-strict rewards don't need to be computed, reducing reward calculation time.
    def _fn(images, prompts, metadata, only_strict=True):
        total_scores = []
        score_details = {}

        for score_name, weight in score_dict.items():
            if score_name == "geneval":
                scores, rewards, strict_rewards, group_rewards, group_strict_rewards = score_fns[score_name](
                    images, prompts, metadata, only_strict
                )
                score_details["accuracy"] = rewards
                score_details["strict_accuracy"] = strict_rewards
                for key, value in group_strict_rewards.items():
                    score_details[f"{key}_strict_accuracy"] = value
                for key, value in group_rewards.items():
                    score_details[f"{key}_accuracy"] = value
            else:
                scores, rewards = score_fns[score_name](images, prompts, metadata)
            score_details[score_name] = scores
            weighted_scores = [weight * score for score in scores]

            if not total_scores:
                total_scores = weighted_scores
            else:
                total_scores = [total + weighted for total, weighted in zip(total_scores, weighted_scores)]

        score_details["avg"] = total_scores
        return score_details, {}

    return _fn


def masked_multi_score(device, score_dict):
    """Score mixed-source batches while excluding inapplicable rule-based rewards.

    Returned per-reward arrays retain the original batch shape. Invalid entries
    are NaN and must be excluded by the corresponding validity mask; they are
    never interpreted as zero reward.
    """
    score_functions = {
        "ocr": ocr_score,
        "pickscore": pickscore_score,
        "geneval": geneval_score,
        "clipscore": clip_score,
        "hpsv2": hpsv2_score,
    }
    score_fns = {
        name: (
            score_functions[name](device)
            if "device" in score_functions[name].__code__.co_varnames
            else score_functions[name]()
        )
        for name in score_dict
    }
    reward_names = list(score_dict)

    def _numpy(values):
        if isinstance(values, torch.Tensor):
            return values.detach().float().cpu().numpy()
        return np.asarray(values, dtype=np.float32)

    def _select_images(images, indices):
        if isinstance(images, torch.Tensor):
            return images[torch.as_tensor(indices, device=images.device, dtype=torch.long)]
        return np.asarray(images)[indices]

    def _scatter(values, indices, batch_size):
        result = np.full(batch_size, np.nan, dtype=np.float32)
        result[np.asarray(indices, dtype=np.int64)] = _numpy(values).reshape(-1)
        return result

    def _fn(images, prompts, metadata, reward_masks, only_strict=True):
        masks = _numpy(reward_masks).astype(bool)
        if masks.shape != (len(prompts), len(reward_names)):
            raise ValueError(
                f"reward mask shape {masks.shape} does not match "
                f"batch/rewards {(len(prompts), len(reward_names))}"
            )

        score_details = {}
        weighted_total = np.zeros(len(prompts), dtype=np.float32)
        for reward_index, (score_name, weight) in enumerate(score_dict.items()):
            valid_indices = np.flatnonzero(masks[:, reward_index])
            if not len(valid_indices):
                score_details[score_name] = np.full(len(prompts), np.nan, dtype=np.float32)
                # Keep the reward dictionary schema identical across sampling
                # minibatches. With globally balanced mixed prompts, an
                # individual rank/minibatch can legitimately contain no
                # GenEval examples. The collator concatenates every key from
                # the first minibatch, so omitting these diagnostics here
                # otherwise produces a KeyError when a later minibatch is
                # missing GenEval.
                if score_name == "geneval":
                    score_details["accuracy"] = np.full(len(prompts), np.nan, dtype=np.float32)
                    score_details["strict_accuracy"] = np.full(len(prompts), np.nan, dtype=np.float32)
                continue
            selected_images = _select_images(images, valid_indices)
            selected_prompts = [prompts[index] for index in valid_indices]
            selected_metadata = [metadata[index] for index in valid_indices]

            if score_name == "geneval":
                scores, rewards, strict_rewards, group_rewards, group_strict_rewards = score_fns[score_name](
                    selected_images, selected_prompts, selected_metadata, only_strict
                )
                score_details["accuracy"] = _scatter(rewards, valid_indices, len(prompts))
                score_details["strict_accuracy"] = _scatter(strict_rewards, valid_indices, len(prompts))
                # GenEval's per-category dictionaries contain only examples in
                # that category, so they cannot be scattered without category
                # indices. Overall/strict metrics are sufficient for masked
                # joint training and remain correctly aligned to the batch.
            else:
                scores, _ = score_fns[score_name](selected_images, selected_prompts, selected_metadata)

            full_scores = _scatter(scores, valid_indices, len(prompts))
            score_details[score_name] = full_scores
            weighted_total[valid_indices] += float(weight) * full_scores[valid_indices]

        # Used only for image captions/backward-compatible aggregate logging.
        score_details["avg"] = weighted_total
        return score_details, {}

    return _fn

