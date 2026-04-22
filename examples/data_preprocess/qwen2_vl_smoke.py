#!/usr/bin/env python3
"""Build a tiny local multimodal parquet dataset for single-GPU smoke tests."""

import argparse
import io
import os

import datasets
from PIL import Image, ImageDraw, ImageFont


INSTRUCTION_FOLLOWING = (
    "You FIRST think about the reasoning process as an internal monologue and then provide the final answer. "
    "The reasoning process MUST BE enclosed within <think> </think> tags. "
    "The final answer MUST BE put in \\boxed{}."
)


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def render_digit_png(text: str) -> bytes:
    image = Image.new("RGB", (256, 256), color=(246, 244, 236))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((20, 20, 236, 236), radius=24, fill=(255, 255, 255), outline=(24, 28, 34), width=5)

    font = load_font(160)
    bbox = draw.textbbox((0, 0), text, font=font)
    x = (256 - (bbox[2] - bbox[0])) / 2
    y = (256 - (bbox[3] - bbox[1])) / 2 - 8
    draw.text((x, y), text, fill=(18, 32, 117), font=font)

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def make_example(split: str, index: int, answer: str, image_bytes: bytes) -> dict:
    prompt = (
        "<image>\n"
        "Read the single large digit shown in the image and answer with that digit only. "
        f"{INSTRUCTION_FOLLOWING}"
    )
    return {
        "data_source": "hiyouga/geometry3k",
        "prompt": [{"role": "user", "content": prompt}],
        "images": [{"bytes": image_bytes}],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": answer},
        "extra_info": {
            "split": split,
            "index": index,
            "answer": answer,
            "question": "Read the single digit in the image.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="/hy-tmp/data/qwen2_vl_smoke")
    args = parser.parse_args()

    output_dir = os.path.abspath(os.path.expanduser(args.output_dir))
    image_dir = os.path.join(output_dir, "images")
    os.makedirs(image_dir, exist_ok=True)

    train_answers = ["3", "7"]
    test_answers = ["5"]

    def build_split(split: str, answers: list[str]) -> datasets.Dataset:
        rows = []
        for index, answer in enumerate(answers):
            image_bytes = render_digit_png(answer)
            with open(os.path.join(image_dir, f"{split}_{index}_{answer}.png"), "wb") as f:
                f.write(image_bytes)
            rows.append(make_example(split=split, index=index, answer=answer, image_bytes=image_bytes))
        return datasets.Dataset.from_list(rows)

    train_dataset = build_split("train", train_answers)
    test_dataset = build_split("test", test_answers)

    train_path = os.path.join(output_dir, "train.parquet")
    test_path = os.path.join(output_dir, "test.parquet")
    train_dataset.to_parquet(train_path)
    test_dataset.to_parquet(test_path)

    print(f"Wrote train dataset to {train_path}")
    print(f"Wrote test dataset to {test_path}")


if __name__ == "__main__":
    main()
