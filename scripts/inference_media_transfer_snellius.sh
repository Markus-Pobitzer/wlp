#!/bin/bash
#SBATCH -J inference
#SBATCH -t 24:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:1
#SBATCH --mem=100G
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH -o slurm_log/slurm-%j.out
#SBATCH -e slurm_log/slurm-%j.err

# Check if both parameters are provided
if [ -z "$1" ] || [ -z "$2" ] || [ -z "$3" ]; then
  echo "Usage: $0 <LORA_CKPT> <DATASET_PATH> <OUT_PATH>"
  exit 1
fi

LORA_CKPT="$1"
DATASET_PATH="$2"
OUT_PATH="$3"

source .venv/bin/activate

# If you need to download the models
# huggingface-cli download Wan-AI/Wan2.1-I2V-14B-480P --local-dir ./models/Wan-AI/Wan2.1-I2V-14B-480P

python src/wlp/cli/dataset_media_transfer_inference.py \
  --dataset_base_path "$DATASET_PATH" \
  --height 480 \
  --width 832 \
  --reverse_frame_order \
  --model_id_with_origin_paths "Wan-AI/Wan2.1-I2V-14B-480P:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.1-I2V-14B-480P:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.1-I2V-14B-480P:Wan2.1_VAE.pth,Wan-AI/Wan2.1-I2V-14B-480P:models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth" \
  --output_path "$OUT_PATH" \
  --progress_steps_embedding "" \
  --lora_base_model "$LORA_CKPT"
