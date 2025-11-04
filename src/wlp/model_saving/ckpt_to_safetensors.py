import argparse
from typing import Any, Dict

import torch
from safetensors.torch import save_file


def rename_lora_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    Renames keys from a common LoRA format to match the WanTransformer3DModel structure.

    This function adds the 'transformer.' prefix and maps attention/FFN
    layer names.

    Args:
        state_dict (Dict[str, torch.Tensor]): The original state dictionary
                                              from the .ckpt file.

    Returns:
        Dict[str, torch.Tensor]: A new state dictionary with corrected keys.
    """
    print("Renaming LoRA keys to match HuggingFace format ...")
    new_state_dict: Dict[str, torch.Tensor] = {}
    total_renamed = 0

    for key, value in state_dict.items():
        # Start with the original key
        new_key = key

        # 1. Map attention layer names (self_attn -> attn1, cross_attn -> attn2)
        new_key = new_key.replace("self_attn.q", "attn1.to_q")
        new_key = new_key.replace("self_attn.k", "attn1.to_k")
        new_key = new_key.replace("self_attn.v", "attn1.to_v")
        new_key = new_key.replace("self_attn.o", "attn1.to_out.0")
        new_key = new_key.replace("cross_attn.q", "attn2.to_q")
        new_key = new_key.replace("cross_attn.k", "attn2.to_k")
        new_key = new_key.replace("cross_attn.v", "attn2.to_v")
        new_key = new_key.replace("cross_attn.o", "attn2.to_out.0")

        # 2. Map FFN layer names (ffn.0 -> ffn.net.0.proj, ffn.2 -> ffn.net.2)
        # We add dots to be more specific and avoid replacing 'ffn.10' by mistake.
        new_key = new_key.replace("ffn.0.", "ffn.net.0.proj.")
        new_key = new_key.replace("ffn.2.", "ffn.net.2.")

        # 3. Add the 'transformer.' prefix
        if new_key.startswith("blocks."):
            new_key = "transformer." + new_key

        # 4. default
        new_key = new_key.replace(".default", "")

        if new_key != key:
            total_renamed += 1
            # print(f"  {key} -> {new_key}") # Uncomment for debugging

        new_state_dict[new_key] = value

    print(f"Renamed {total_renamed} keys to match WanTransformer3DModel structure.")
    return new_state_dict


def convert_ckpt_to_safetensors(ckpt_path: str, safetensors_path: str, lora_foramt: str = "HuggingFace") -> None:
    """
    Loads a .ckpt (PyTorch checkpoint) file and saves its state dictionary
    as a .safetensors file.

    This function automatically handles checkpoints that might store the
    main state dictionary under a 'state_dict' key.

    Args:
        ckpt_path (str): The file path to the input .ckpt file.
        safetensors_path (str): The file path to save the output
                                .safetensors file.
        lora_foramt (str): If it is HuggingFace, convert to HuggingFace format.
    """
    try:
        # Load the checkpoint file.
        # We use map_location="cpu" to avoid loading directly onto a GPU
        # if the file was saved from a GPU, which is safer.
        print(f"Loading checkpoint from: {ckpt_path}")
        checkpoint: Dict[str, Any] = torch.load(ckpt_path, map_location="cpu")

        # Many checkpoints (like those from PyTorch Lightning) store the
        # actual model weights under a 'state_dict' key.
        # We check if this key exists and use its content if it does.
        # Otherwise, we assume the checkpoint file *is* the state dict.
        state_dict: Dict[str, torch.Tensor]
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
            print("Found 'state_dict' key, extracting it.")
        else:
            state_dict = checkpoint
            print("No 'state_dict' key found, using the root object.")

        if lora_foramt == "HuggingFace":
            state_dict = rename_lora_keys(state_dict)

        # Save the state dictionary as a .safetensors file
        print(f"Saving to .safetensors format at: {safetensors_path}")
        save_file(state_dict, safetensors_path)
        print("Conversion complete!")

    except FileNotFoundError:
        print(f"Error: The file was not found at {ckpt_path}")
    except Exception as e:
        print(f"An error occurred: {e}")


def main():
    """
    Main function to parse command-line arguments and run the conversion.
    """
    parser = argparse.ArgumentParser(description="Convert a PyTorch .ckpt file to .safetensors format.")
    parser.add_argument("ckpt_path", type=str, help="The file path to the input .ckpt file.")
    parser.add_argument("safetensors_path", type=str, help="The file path to save the output .safetensors file.")
    parser.add_argument(
        "--lora_format",
        type=str,
        default="HuggingFace",
        help="The LoRA format to use (e.g., 'HuggingFace'). Default: 'HuggingFace'.",
    )
    args = parser.parse_args()
    convert_ckpt_to_safetensors(args.ckpt_path, args.safetensors_path, args.lora_format)


if __name__ == "__main__":
    main()
