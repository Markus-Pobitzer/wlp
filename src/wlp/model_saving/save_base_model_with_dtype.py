import argparse

import torch
from diffsynth import load_state_dict
from diffsynth.lora import GeneralLoRALoader
from diffsynth.models import ModelManager
from diffsynth.utils import ModelConfig

from wlp.model_saving.to_safetensor import model_to_safetensor
from wlp.utils.model import remove_prefix_state_dict


def main(
    out_dir,
    model_id_string,
    lora_checkpoint: str = "",
    device="cpu",
    torch_dtype_str="bfloat16",
    remove_prefix="pipe.dit.",
):
    # Convert string to torch dtype
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    torch_dtype = dtype_map.get(torch_dtype_str.lower(), torch.bfloat16)

    # Parse model configs
    model_configs = []
    model_id_with_origin_paths = model_id_string.split(",")
    model_configs += [
        ModelConfig(model_id=i.split(":")[0], origin_file_pattern=i.split(":")[1], offload_device=device)
        for i in model_id_with_origin_paths
    ]

    # Redirect model path
    redirect_dict = {
        "models_t5_umt5-xxl-enc-bf16.pth": "Wan-AI/Wan2.1-T2V-1.3B",
        "Wan2.1_VAE.pth": "Wan-AI/Wan2.1-T2V-1.3B",
        "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth": "Wan-AI/Wan2.1-I2V-14B-480P",
    }
    for model_config in model_configs:
        if model_config.origin_file_pattern is None or model_config.model_id is None:
            continue
        if (
            model_config.origin_file_pattern in redirect_dict
            and model_config.model_id != redirect_dict[model_config.origin_file_pattern]
        ):
            print(
                f"Redirecting ({model_config.model_id}, {model_config.origin_file_pattern}) "
                f"to ({redirect_dict[model_config.origin_file_pattern]}, {model_config.origin_file_pattern})"
            )
            model_config.model_id = redirect_dict[model_config.origin_file_pattern]

    # Load models
    model_manager = ModelManager()
    for model_config in model_configs:
        model_config.download_if_necessary(use_usp=False)
        model_manager.load_model(
            model_config.path,
            device=model_config.offload_device or device,
            torch_dtype=model_config.offload_dtype or torch_dtype,
        )

    # Fetch and save model
    dit = model_manager.fetch_model("wan_video_dit", index=2)
    if lora_checkpoint is not None and lora_checkpoint != "":
        # Load and fuse LoRA
        print(f"Laoding lora: {lora_checkpoint}")
        loader = GeneralLoRALoader(torch_dtype=torch_dtype, device=device)
        lora = load_state_dict(lora_checkpoint, torch_dtype=torch_dtype, device=device)
        lora = remove_prefix_state_dict(lora, remove_prefix)
        loader.load(dit, lora, alpha=1.0)  # type: ignore
    print(f"\nSaving in {torch_dtype_str} ...")
    model_to_safetensor(model=dit, out_dir=out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert and save model to safetensor format.")
    parser.add_argument("--out_dir", required=True, help="Output directory for the safetensor model.")
    parser.add_argument(
        "--model_id_string",
        default="Wan-AI/Wan2.1-I2V-14B-480P:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.1-I2V-14B-480P:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.1-I2V-14B-480P:Wan2.1_VAE.pth,Wan-AI/Wan2.1-I2V-14B-480P:models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
        help="Comma-separated model_id:path pairs.",
    )
    parser.add_argument(
        "--lora_checkpoint", default="", help="Specify LoRA checkpoint from which to load and fuse LoRA weights."
    )
    parser.add_argument("--device", default="cpu", help="Device to load the model on (default: cpu).")
    parser.add_argument("--torch_dtype", default="bfloat16", help="Torch dtype (float32, float16, bfloat16).")
    parser.add_argument(
        "--remove_prefix",
        default="pipe.dit.",
        help="Relevant for LoRA, removes specified prefix in LoRA checkpoint before loading.",
    )

    args = parser.parse_args()
    main(
        out_dir=args.out_dir,
        model_id_string=args.model_id_string,
        lora_checkpoint=args.lora_checkpoint,
        device=args.device,
        torch_dtype_str=args.torch_dtype,
        remove_prefix=args.remove_prefix,
    )
