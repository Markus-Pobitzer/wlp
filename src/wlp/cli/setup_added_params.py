import argparse
from pathlib import Path

import torch
from diffsynth.utils import ModelConfig
from safetensors.torch import save_file

from wlp.pipelines.wan_pipelines_new import WanPainterVideoPipeline


def main(base_path: str, name: str, model_id_string: str):
    """Saves the newly initialitzed parameters such that they can be loaded later."""
    model_configs = []
    model_id_with_origin_paths = model_id_string.split(",")
    model_configs += [
        ModelConfig(model_id=i.split(":")[0], origin_file_pattern=i.split(":")[1], offload_device="cpu")
        for i in model_id_with_origin_paths
    ]

    pipe = WanPainterVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device="cpu", model_configs=model_configs
    )

    tensors = {
        "add_embedding.linear_1.weight": pipe.dit.add_embedding.linear_1.weight,
        "add_embedding.linear_1.bias": pipe.dit.add_embedding.linear_1.bias,
        "add_embedding.linear_2.weight": pipe.dit.add_embedding.linear_2.weight,
        "add_embedding.linear_2.bias": pipe.dit.add_embedding.linear_2.bias,
    }

    bp = Path(base_path)
    bp.mkdir(exist_ok=True, parents=True)
    save_file(tensors, f"{str(bp / name)}.safetensors")  # type: ignore


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Save model tensors to a .safetensors file.")
    parser.add_argument(
        "base_path", default="models/WANPainter/", type=str, help="Directory to save the .safetensors file."
    )
    parser.add_argument(
        "name", default="abl_1", type=str, help="Filename (without extension) for the .safetensors file."
    )
    parser.add_argument(
        "model_id_with_origin_paths",
        default="Wan-AI/Wan2.1-I2V-14B-480P:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.1-I2V-14B-480P:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.1-I2V-14B-480P:Wan2.1_VAE.pth,Wan-AI/Wan2.1-I2V-14B-480P:models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
        type=str,
        help="Model Id to laod the pipeline from.",
    )
    args = parser.parse_args()

    main(args.base_path, args.name, args.model_id_with_origin_paths)
