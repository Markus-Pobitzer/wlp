#!/bin/bash
#SBATCH -p long
#SBATCH -J wlp_inference
#SBATCH -t 24:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:a100.80:1
#SBATCH --mem=64G
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH -o slurm_log/slurm-%j.out
#SBATCH -e slurm_log/slurm-%j.err

source .venv/bin/activate

# If you need to download the models
# huggingface-cli download Wan-AI/Wan2.1-I2V-14B-480P --local-dir ./models/Wan-AI/Wan2.1-I2V-14B-480P

torchrun --nproc_per_node=4 src/wlp/cli/dataset_inference.py \
  --dataset_base_path /home/markus.pobitzer/dataset/video_as_pkl_combined \
  --height 480 \
  --width 832 \
  --model_id_with_origin_paths "Wan-AI/Wan2.1-I2V-14B-480P:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.1-I2V-14B-480P:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.1-I2V-14B-480P:Wan2.1_VAE.pth,Wan-AI/Wan2.1-I2V-14B-480P:models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth" \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./inference" \
  --progress_steps_embedding "abl_1" \
  --lora_base_model "wlp-finetune/brib9wlf/checkpoints/epoch=2-step=1720.ckpt/checkpoint/mp_rank_00_model_states.pt"
