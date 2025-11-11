""" "Does inference on a dataset."""

import argparse
import json
import pickle
import random
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from diffsynth.utils import ModelConfig
from PIL import Image
from tqdm import tqdm

from wlp.dataset.video_pkl_dataset import VideoFrameDataset
from wlp.pipelines.wan_pipelines_new import WanPainterVideoPipeline
from wlp.utils.git import get_git_hash
from wlp.utils.images import undo_pil_resize


def wan_parser():
    parser = argparse.ArgumentParser(description="Inference script.")
    parser.add_argument("--dataset_base_path", type=str, default="", required=True, help="Base path of the dataset.")
    parser.add_argument("--dataset_split", type=str, default="test", help="Dataset split.")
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
    parser.add_argument("--output_path", type=str, default="./inference", help="Output save path.")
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
    val_dataset = VideoFrameDataset(
        dataset_dir=args.dataset_base_path,
        max_num_frames=args.num_frames,
        height=args.height,
        width=args.width,
        split=args.dataset_split,
        reverse_frame_order=args.reverse_frame_order,
        return_pil_imgs=True,
        pad_frames=True,
        add_painting_keywords_to_prompt=True,
        add_reference_frame_tag=True,
        frame_sampling_stategy="sample_evenly_spaced_indices",  # If we have more than 81 Frames sample
    )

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
    )
    if args.lora_base_model is not None:
        print(f"Loading LoRA from {args.lora_base_model}.")
        pipe.load_lora_directly(lora_checkpoint=args.lora_base_model)
    pipe.enable_vram_management()

    # Save metadata
    metadata = {"git_hash": get_git_hash(), "arguments": vars(args)}
    output_path = Path(args.output_path)
    output_path.mkdir(exist_ok=True, parents=True)

    # RNG resetting
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    for art_media in ["acrylic", "loomis", "oil", "pencil", "colored pencils"]:
        print()
        print(art_media)
        for item in tqdm(val_dataset, desc=f"Generating Videos for {art_media}"):
            # Just to get the prompt
            # prompt = item["prompt"]

            video_dir = Path(item["video_dir"])
            prompt = f"<{art_media}> " + val_dataset.debug_caption
            for tag in val_dataset._get_all_tags(video_dir=video_dir):
                if art_media in tag:
                    prompt += " " + tag.replace(art_media, "")
            print(prompt)

            input_image = item["reference_image"]
            progress_steps = item["progress_steps"]
            progress_steps_list = [float(ps.item()) for ps in progress_steps]
            video = pipe(prompt=prompt, input_image=input_image, cfg_scale=1.0, progress_steps=progress_steps_list)
            if args.reverse_frame_order:
                # Save it in ascending progress step order
                progress_steps_list = progress_steps_list[::-1]
                video = video[::-1]

            source = video_dir.parts[-2]
            video_url = video_dir.parts[-1]
            out_dir = output_path / art_media / args.dataset_split / source / video_url
            out_dir.mkdir(exist_ok=True, parents=True)

            with open(str(output_path / art_media / args.dataset_split / "metadata.json"), "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2)

            # Since the input frames got resized and padded we want to undo this transfer in the ouptut
            reference_frame_path = Path(item["video_dir"]) / "reference_frame.png"
            try:
                reference_frame = Image.open(reference_frame_path)
                og_size = reference_frame.size
                video = [undo_pil_resize(img, og_size) for img in video]
            except Exception:
                print(
                    f"Was not able to get original size of reference Frame in {str(reference_frame_path)} the output for this video may have a different image size than the input."
                )
                pass

            image_data_list = []
            for image in video:
                buffer = BytesIO()
                image.save(buffer, format="PNG")
                image_data_list.append(buffer.getvalue())

            with open(str(out_dir / "frame_data.pkl"), "wb") as fp:
                pickle.dump(image_data_list, fp, protocol=pickle.HIGHEST_PROTOCOL)

            with open(str(out_dir / "frame_progress.pkl"), "wb") as fp:
                pickle.dump(progress_steps_list, fp, protocol=pickle.HIGHEST_PROTOCOL)
