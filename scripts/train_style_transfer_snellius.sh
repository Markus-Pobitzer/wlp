#!/bin/bash
#SBATCH -J 4GPU_style_transfer
#SBATCH -t 24:00:00
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --partition=gpu_h100
#SBATCH --gres=gpu:4
#SBATCH --mem=400G
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH -o slurm_log/slurm-%j.out
#SBATCH -e slurm_log/slurm-%j.err


# Usage: ./script.sh <DATASET_PATH> <RESUME_CKPT_PATH> [use_ref_frame_var]

source .venv/bin/activate

DEFAULT_DATASET_PATH="/home/tlong/mpobitzer/dataset/video_as_pkl_combined"

# Use first argument if provided, otherwise use default
DATASET_PATH="${1:-$DEFAULT_DATASET_PATH}"

# Print the dataset path being used
echo "Using dataset base path: $DATASET_PATH"

# If you need to download the models
# huggingface-cli download Wan-AI/Wan2.1-I2V-14B-480P --local-dir ./models/Wan-AI/Wan2.1-I2V-14B-480P

# "wlp-finetune/brib9wlf/checkpoints/epoch=2-step=1720.ckpt"
RESUME_CKPT="$2"
REF_FRAME_VAR=0.0

# Check if second argument is provided
if [ "$3" ]; then
  REF_FRAME_VAR=1.0
fi


torchrun --nproc_per_node=4 src/wlp/cli/train_wan_video_new.py \
  --dataset_base_path "$DATASET_PATH" \
  --height 480 \
  --width 832 \
  --num_frames 81 \
  --reverse_frame_order \
  --model_id_with_origin_paths "Wan-AI/Wan2.1-I2V-14B-480P:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.1-I2V-14B-480P:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.1-I2V-14B-480P:Wan2.1_VAE.pth,Wan-AI/Wan2.1-I2V-14B-480P:models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth" \
  --learning_rate 1e-4 \
  --max_epochs 8 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/Wan2.1-I2V-14B-480P_lora" \
  --lora_base_model "dit" \
  --lora_target_modules "q,k,v,o,ffn.0,ffn.2" \
  --lora_rank 128 \
  --use_gradient_checkpointing \
  --use_gradient_checkpointing_offload \
  --training_strategy "auto" \
  --val_check_interval 1 \
  --progress_steps_embedding "" \
  --add_painting_keywords_to_prompt \
  --add_reference_frame_tag \
  --lora_checkpoint "$RESUME_CKPT" \
  --prob_ref_frame_variation "$REF_FRAME_VAR"
