import json
import os
from typing import Dict, List

from safetensors.torch import save_file


def model_to_safetensor(model, out_dir: str, base: str = "diffusion_pytorch_model", num_files: int = 7) -> None:
    """
    Serializes a PyTorch model into the `.safetensors` format by sharding its state dictionary
    across multiple files.

    Args:
        model (torch.nn.Module): The PyTorch model to be serialized.
        out_dir (str): Directory where the `.safetensors` shards and index file will be saved.
        base (str, optional): Base filename used for the shards and index file. Defaults to "diffusion_pytorch_model".
        num_files (int, optional): Number of shards to split the model into. Defaults to 7.

    Process:
        1. Moves model parameters to CPU to ensure compatibility and reduce GPU memory usage.
        2. Calculates the size of each tensor in bytes.
        3. Performs greedy bin-packing to distribute tensors across `num_files` shards, balancing by total byte size.
        4. Saves each shard as a `.safetensors` file using Hugging Face-compatible naming.
        5. Writes an index JSON file mapping each tensor key to its corresponding shard file.

    Output:
        - `num_files` `.safetensors` files saved in `out_dir`.
        - A JSON index file (`<base>.safetensors.index.json`) describing the mapping of tensor keys to shard files.
    """
    # 1) Get state_dict on CPU (important for GPU-trained models)
    model.eval()
    state = model.state_dict()
    state_cpu = {k: v.detach().cpu() for k, v in state.items()}

    # 2) Compute tensor sizes in bytes
    sizes = {k: v.numel() * v.element_size() for k, v in state_cpu.items()}

    # 3) Greedy bin-packing into N shards (balance by bytes)
    keys = sorted(state_cpu.keys(), key=lambda k: sizes[k], reverse=True)
    shards: List[Dict] = [{} for _ in range(num_files)]
    shard_sizes = [0] * num_files

    for k in keys:
        idx = min(range(num_files), key=lambda i: shard_sizes[i])  # least-filled shard
        shards[idx][k] = state_cpu[k]
        shard_sizes[idx] += sizes[k]

    # 4) Save shards
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for i, shard in enumerate(shards):
        # Use HF-style shard names for best compatibility:
        path = os.path.join(out_dir, f"{base}-{i+1:05d}-of-{num_files:05d}.safetensors")
        save_file(shard, path)  # atomic & safe, metadata optional
        paths.append(path)

    # 5) Write an index so loaders know which key lives in which shard
    weight_map = {}
    for i, shard_dict in enumerate(shards):
        fname = os.path.basename(paths[i])
        for k in shard_dict.keys():
            weight_map[k] = fname

    index = {
        "metadata": {
            "total_size": int(sum(sizes.values()))  # bytes (optional but useful)
        },
        "weight_map": weight_map,
    }

    index_path = os.path.join(out_dir, f"{base}.safetensors.index.json")
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)

    print("Saved shards:")
    for p, sz in zip(paths, shard_sizes):
        print(f"{p}  ({sz/1024**3:.2f} GiB)")
    print(f"Index: {index_path}")
