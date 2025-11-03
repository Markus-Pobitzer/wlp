from typing import Any, Dict

import torch
from safetensors.torch import save_file


def convert_ckpt_to_safetensors(ckpt_path: str, safetensors_path: str) -> None:
    """
    Loads a .ckpt (PyTorch checkpoint) file and saves its state dictionary
    as a .safetensors file.

    This function automatically handles checkpoints that might store the
    main state dictionary under a 'state_dict' key.

    Args:
        ckpt_path (str): The file path to the input .ckpt file.
        safetensors_path (str): The file path to save the output
                                .safetensors file.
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

        # Save the state dictionary as a .safetensors file
        print(f"Saving to .safetensors format at: {safetensors_path}")
        save_file(state_dict, safetensors_path)
        print("Conversion complete!")

    except FileNotFoundError:
        print(f"Error: The file was not found at {ckpt_path}")
    except Exception as e:
        print(f"An error occurred: {e}")
