""" "Does inference on a dataset."""

import argparse
import pickle
from pathlib import Path

import torch
from diffsynth.utils import ModelConfig
from tqdm import tqdm

from wlp.dataset.video_pkl_dataset import VideoFrameDataset
from wlp.pipelines.wan_pipelines_new import WanPainterVideoPipeline


def wan_parser():
    parser = argparse.ArgumentParser(description="Inference script.")
    parser.add_argument("--dataset_base_path", type=str, default="", required=True, help="Base path of the dataset.")
    parser.add_argument("--dataset_split", type=str, default="test", required=True, help="Dataset split.")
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
    parser.add_argument("--model_paths", type=str, default=None, help="Paths to load models. In JSON format.")
    parser.add_argument(
        "--model_id_with_origin_paths",
        type=str,
        default=None,
        help="Model ID with origin paths, e.g., Wan-AI/Wan2.1-T2V-1.3B:diffusion_pytorch_model*.safetensors. Comma-separated.",
    )
    parser.add_argument("--output_path", type=str, default="./models", help="Output save path.")
    parser.add_argument("--lora_base_model", type=str, default=None, help="Which model LoRA is added to.")
    parser.add_argument(
        "--progress_steps_embedding",
        type=str,
        default="abl_1",
        choices=["abl_0", "abl_1"],
        help="How the progress step gets embedded.",
    )
    return parser


if __name__ == "__main__":
    parser = wan_parser()
    args = parser.parse_args()
    val_dataset = VideoFrameDataset(
        dataset_dir=args.dataset_base_path,
        max_num_frames=args.num_frames,
        height=args.height,
        width=args.width,
        split=args.dataset_split,
        pad_frames=True,
        add_painting_keywords_to_prompt=True,
    )

    model_configs = []
    if args.model_id_with_origin_paths is not None:
        model_id_with_origin_paths = args.model_id_with_origin_paths.split(",")
        model_configs += [
            ModelConfig(model_id=i.split(":")[0], origin_file_pattern=i.split(":")[1], offload_device="cpu")
            for i in model_id_with_origin_paths
        ]

    pipe = WanPainterVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat_16,
        model_configs=model_configs,
        progress_steps_embedding=args.progress_steps_embedding,
    )
    if args.lora_base_model is not None:
        print(f"Loading LoRA from {args.lora_base_model}.")
        pipe.load_lora_directly(lora_checkpoint=args.lora_base_model)

    output_path = Path(args.output_path)
    for item in tqdm(val_dataset, desc="Generating Videos"):
        prompt = item["prompt"]
        input_image = item["reference_image"]
        progress_steps = item["progress_steps"]
        video = pipe(prompt=prompt, input_image=input_image, cfg_scale=1.0, progress_steps=progress_steps)
        video_dir = Path(item["video_dir"])
        source = video_dir.parts[-2]
        video_url = video_dir.parts[-1]
        out_dir = output_path / source / video_url / "generated_frame_data.pkl"
        out_dir.mkdir(exist_ok=True)

        with open(out_dir, "wb") as f:
            for img in video:
                pickle.dump(img, f)
