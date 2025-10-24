""" "Does inference on a dataset."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diffsynth import save_video
from diffsynth.utils import ModelConfig
from tqdm import tqdm

from wlp.pipelines.wan_pipelines_new import WanPainterVideoPipeline
from wlp.utils.git import get_git_hash
from wlp.utils.images import load_images_and_filenames_from_folder, pil_resize


def wan_parser():
    parser = argparse.ArgumentParser(description="Inference script.")
    parser.add_argument(
        "--img_folder", type=str, default="", required=True, help="Folder containing reference images."
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="Height of images or videos. Leave `height` and `width` empty to enable dynamic resolution.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=832,
        help="Width of images or videos. Leave `height` and `width` empty to enable dynamic resolution.",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=81,
        help="Number of frames per video. Frames are sampled from the video prefix.",
    )
    parser.add_argument(
        "--reverse_frame_order",
        default=False,
        action="store_true",
        help="Whether to reverse the frame order in the dataset.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="seed for reproduciability.",
    )
    parser.add_argument("--model_paths", type=str, default=None, help="Paths to load models. In JSON format.")
    parser.add_argument(
        "--model_id_with_origin_paths",
        type=str,
        default=None,
        help="Model ID with origin paths, e.g., Wan-AI/Wan2.1-T2V-1.3B:diffusion_pytorch_model*.safetensors. Comma-separated.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to load the model.",
    )
    parser.add_argument("--output_path", type=str, default="./style_transfer", help="Output save path.")
    parser.add_argument("--lora_base_model", type=str, default=None, help="Which model LoRA is added to.")
    parser.add_argument(
        "--progress_steps_embedding",
        type=str,
        default="",
        choices=["", "abl_0", "abl_1"],
        help="How the progress step gets embedded.",
    )
    return parser


if __name__ == "__main__":
    parser = wan_parser()
    args = parser.parse_args()

    model_configs = []
    if args.model_id_with_origin_paths is not None:
        model_id_with_origin_paths = args.model_id_with_origin_paths.split(",")
        model_configs += [
            ModelConfig(model_id=i.split(":")[0], origin_file_pattern=i.split(":")[1], offload_device="cpu")
            for i in model_id_with_origin_paths
        ]

    pipe = WanPainterVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        model_configs=model_configs,
        progress_steps_embedding=args.progress_steps_embedding,
        device=args.device,
    )
    if args.lora_base_model is not None:
        print(f"Loading LoRA from {args.lora_base_model}.")
        pipe.load_lora_directly(lora_checkpoint=args.lora_base_model)
    pipe.enable_vram_management()

    # Save metadata
    metadata = {"git_hash": get_git_hash(), "arguments": vars(args)}
    output_path = Path(args.output_path)
    output_path.mkdir(exist_ok=True, parents=True)
    with open(str(output_path / "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    prompt_list = [
        "<acrylic> Painting process step by step.",
        "<loomis> Painting process step by step.",
        "<oil> Painting process step by step.",
        "<pencil> Painting process step by step.",
    ]
    img_list, filename_list = load_images_and_filenames_from_folder(args.img_folder)
    img_list = [pil_resize(image=img, target_size=(args.width, args.height), pad_input=True) for img in img_list]
    print(f"Found {len(img_list)} images in {args.img_folder}")
    progress_steps_list = np.linspace(0, 1, num=args.num_frames, dtype=np.float32).tolist()
    if args.reverse_frame_order:
        progress_steps_list = progress_steps_list[::-1]
    for img, filename in tqdm(zip(img_list, filename_list), desc="Generating Videos"):
        print(f"Working on {filename}")
        input_image = img

        # Not sure if every filename can be converted to a diretory name
        out_dir = output_path / filename
        out_dir.mkdir(exist_ok=True)

        for prompt in prompt_list:
            video = pipe(
                prompt=prompt,
                input_image=input_image,
                cfg_scale=1.0,
                progress_steps=progress_steps_list,
                seed=args.seed,
            )
            if args.reverse_frame_order:
                progress_steps_list = progress_steps_list[::-1]
                video = video[::-1]
            video_dir = str(out_dir / f"{prompt}.mp4")
            save_video(video, save_path=video_dir, fps=3, quality=5)
