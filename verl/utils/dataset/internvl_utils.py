import importlib.util
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoConfig

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_START_TOKEN = "<img>"
IMG_END_TOKEN = "</img>"
IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"


def _build_transform(input_size: int) -> T.Compose:
    return T.Compose(
        [
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def _find_closest_aspect_ratio(
    aspect_ratio: float,
    target_ratios: list[tuple[int, int]],
    width: int,
    height: int,
    image_size: int,
) -> tuple[int, int]:
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def _dynamic_preprocess(
    image: Image.Image,
    *,
    image_size: int,
    min_num: int,
    max_num: int,
    use_thumbnail: bool,
) -> list[Image.Image]:
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = sorted(
        {
            (i, j)
            for n in range(min_num, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if min_num <= i * j <= max_num
        },
        key=lambda item: item[0] * item[1],
    )

    target_aspect_ratio = _find_closest_aspect_ratio(
        aspect_ratio,
        target_ratios,
        orig_width,
        orig_height,
        image_size,
    )

    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    resized = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        processed_images.append(resized.crop(box))

    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(image.resize((image_size, image_size)))
    return processed_images


def _flatten_message_content(content) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)

    output = []
    for item in content:
        item_type = item.get("type")
        if item_type == "text":
            output.append(item.get("text", ""))
        elif item_type == "image":
            output.append("<image>")
        elif item_type == "video":
            output.append("<video>")
    return "".join(output)


@lru_cache(maxsize=None)
def is_internvl_model(name_or_path: str) -> bool:
    try:
        config = AutoConfig.from_pretrained(name_or_path, trust_remote_code=True)
    except Exception:
        return False
    return getattr(config, "model_type", None) == "internvl_chat"


@lru_cache(maxsize=None)
def get_internvl_metadata(name_or_path: str) -> dict:
    config = AutoConfig.from_pretrained(name_or_path, trust_remote_code=True)
    image_size = config.force_image_size or config.vision_config.image_size
    patch_size = config.vision_config.patch_size
    num_image_token = int((image_size // patch_size) ** 2 * (config.downsample_ratio**2))

    return {
        "image_size": image_size,
        "num_image_token": num_image_token,
        "min_dynamic_patch": int(getattr(config, "min_dynamic_patch", 1)),
        "max_dynamic_patch": int(getattr(config, "max_dynamic_patch", 12)),
        "use_thumbnail": bool(getattr(config, "use_thumbnail", False)),
        "template": getattr(config, "template", None),
    }


@lru_cache(maxsize=None)
def _load_internvl_conversation(name_or_path: str):
    model_dir = Path(name_or_path)
    if not model_dir.exists():
        return None

    conversation_path = model_dir / "conversation.py"
    if not conversation_path.exists():
        return None

    module_name = f"internvl_conversation_{abs(hash(str(model_dir.resolve())))}"
    spec = importlib.util.spec_from_file_location(module_name, conversation_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.get_conv_template


def _build_internvl_prompt(name_or_path: str, messages: list, num_patches_list: Iterable[int]) -> str:
    metadata = get_internvl_metadata(name_or_path)
    get_conv_template = _load_internvl_conversation(name_or_path)

    if get_conv_template is None:
        prompt_parts = []
        for message in messages:
            role = message["role"]
            content = _flatten_message_content(message["content"])
            if role == "system":
                prompt_parts.append(content)
            elif role == "user":
                prompt_parts.append(f"User: {content}")
            elif role == "assistant":
                prompt_parts.append(f"Assistant: {content}")
        prompt_parts.append("Assistant:")
        prompt = "\n".join(prompt_parts)
    else:
        template = get_conv_template(metadata["template"])
        for message in messages:
            role = message["role"]
            content = _flatten_message_content(message["content"])
            if role == "system":
                template.system_message = content
            elif role == "user":
                template.append_message(template.roles[0], content)
            elif role == "assistant":
                template.append_message(template.roles[1], content)
        template.append_message(template.roles[1], None)
        prompt = template.get_prompt()

    if "<video>" in prompt:
        raise NotImplementedError("InternVL RL dataset path does not support video inputs yet.")

    if "<image>" not in prompt and any(num_patches_list):
        prompt = "<image>\n" + prompt

    for num_patches in num_patches_list:
        image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * metadata["num_image_token"] * num_patches + IMG_END_TOKEN
        prompt = prompt.replace("<image>", image_tokens, 1)
    return prompt


def build_internvl_inputs(name_or_path: str, tokenizer, messages: list, images: list[Image.Image]) -> dict:
    metadata = get_internvl_metadata(name_or_path)
    transform = _build_transform(metadata["image_size"])

    pixel_values_list = []
    num_patches_list = []
    for image in images:
        tiles = _dynamic_preprocess(
            image,
            image_size=metadata["image_size"],
            min_num=metadata["min_dynamic_patch"],
            max_num=metadata["max_dynamic_patch"],
            use_thumbnail=metadata["use_thumbnail"],
        )
        pixel_values_list.append(torch.stack([transform(tile) for tile in tiles]))
        num_patches_list.append(len(tiles))

    prompt = _build_internvl_prompt(name_or_path, messages, num_patches_list)
    model_inputs = tokenizer(prompt, return_tensors="pt")

    output = {
        "prompt": prompt,
        "input_ids": model_inputs["input_ids"],
        "attention_mask": model_inputs["attention_mask"],
    }

    if pixel_values_list:
        pixel_values = torch.cat(pixel_values_list, dim=0)
        output["pixel_values"] = pixel_values
        output["image_flags"] = torch.ones((pixel_values.shape[0], 1), dtype=torch.long)

    return output
