#!/bin/bash
#SBATCH -p long
#SBATCH -J 4_resume
#SBATCH -t 24:00:00
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --gres=gpu:a100.80:4
#SBATCH --mem=320G
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH -o slurm_log/slurm-%j.out
#SBATCH -e slurm_log/slurm-%j.err

# Gives one node with 4 tasks (one for each GPU)
# ntasks-per-node as additional setting as noted
# in the documentation of pytorhc lightning.


# Usage: ./script.sh <RESUME_CKPT_PATH> [use_ref_frame_var]

source .venv/bin/activate

# If you need to download the models
# huggingface-cli download Wan-AI/Wan2.1-I2V-14B-480P --local-dir ./models/Wan-AI/Wan2.1-I2V-14B-480P

# "wlp-finetune/brib9wlf/checkpoints/epoch=2-step=1720.ckpt"
RESUME_CKPT="$1"
REF_FRAME_VAR=0.0

# Check if second argument is provided
if [ "$2" ]; then
  REF_FRAME_VAR=1.0
fi


torchrun --nproc_per_node=4 src/wlp/cli/train_wan_video_new.py \
  --dataset_base_path /home/markus.pobitzer/dataset/video_as_pkl_combined \
  --height 480 \
  --width 832 \
  --model_id_with_origin_paths "Wan-AI/Wan2.1-I2V-14B-480P:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.1-I2V-14B-480P:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.1-I2V-14B-480P:Wan2.1_VAE.pth,Wan-AI/Wan2.1-I2V-14B-480P:models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth" \
  --learning_rate 1e-4 \
  --max_epochs 20 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/Wan2.1-I2V-14B-480P_lora" \
  --lora_base_model "dit" \
  --lora_target_modules "q,k,v,o,ffn.0,ffn.2,add_embedding.linear_1,add_embedding.linear_2" \
  --lora_rank 64 \
  --use_gradient_checkpointing \
  --use_gradient_checkpointing_offload \
  --training_strategy "auto" \
  --progress_steps_embedding "abl_1" \
  --lora_checkpoint "$RESUME_CKPT" \
  --prob_ref_frame_variation "$REF_FRAME_VAR"

# Right now we only checkpoint the trainable params without the metadata for Lighning therefore following line can not be applied:
#  --resume_ckpt_path "$RESUME_CKPT" \

# DeepSpeed Checkpoint
# --lora_checkpoint "$RESUME_CKPT/checkpoint/mp_rank_00_model_states.pt" \
