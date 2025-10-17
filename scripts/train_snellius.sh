#!/bin/bash
#SBATCH -J 4GPU
#SBATCH -t 24:00:00
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:4
#SBATCH --mem=320G
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH -o slurm_log/slurm-%j.out
#SBATCH -e slurm_log/slurm-%j.err

# Gives one node with 4 tasks (one for each GPU)
# ntasks-per-node as additional setting as noted
# in the documentation of pytorhc lightning.

source .venv/bin/activate

DEFAULT_DATASET_PATH="/home/tlong/mpobitzer/dataset/video_as_pkl_combined"
# Use first argument if provided, otherwise use default
DATASET_PATH="${1:-$DEFAULT_DATASET_PATH}"

# Print the dataset path being used
echo "Using dataset base path: $DATASET_PATH"

# If you need to download the models and wat to use HF:
# huggingface-cli download Wan-AI/Wan2.1-I2V-14B-480P --local-dir ./models/Wan-AI/Wan2.1-I2V-14B-480P

torchrun --nproc_per_node=4 src/wlp/cli/train_wan_video_new.py \
  --dataset_base_path "$DATASET_PATH" \
  --height 480 \
  --width 832 \
  --reverse_frame_order \
  --model_id_with_origin_paths "Wan-AI/Wan2.1-I2V-14B-480P:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.1-I2V-14B-480P:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.1-I2V-14B-480P:Wan2.1_VAE.pth,Wan-AI/Wan2.1-I2V-14B-480P:models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth" \
  --learning_rate 1e-4 \
  --max_epochs 20 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/Wan2.1-I2V-14B-480P_lora" \
  --lora_base_model "dit" \
  --lora_target_modules "q,k,v,o,ffn.0,ffn.2" \
  --lora_rank 128 \
  --use_gradient_checkpointing \
  --use_gradient_checkpointing_offload \
  --training_strategy "auto" \
  --progress_steps_embedding ""

# If using abl_1:
# --lora_target_modules "q,k,v,o,ffn.0,ffn.2,add_embedding.linear_1,add_embedding.linear_2"
# --progress_steps_embedding "abl_1"
# --progress_step_params_path "./models/WANPainter/abl_1.safetensors"
