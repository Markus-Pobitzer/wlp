#!/bin/bash
#SBATCH -p long
#SBATCH -J 2_wlp
#SBATCH -t 24:00:00
#SBATCH -N 1
#SBATCH -n 2
#SBATCH --gres=gpu:a100.80:2
#SBATCH --mem=128G
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=4
#SBATCH -o slurm_log/slurm-%j.out
#SBATCH -e slurm_log/slurm-%j.err


source .venv/bin/activate

# If you need to download the models
# huggingface-cli download Wan-AI/Wan2.1-I2V-14B-480P --local-dir ./models/Wan-AI/Wan2.1-I2V-14B-480P

torchrun --nproc_per_node=2 src/wlp/cli/train_wan_video_new.py \
  --dataset_base_path /home/markus.pobitzer/dataset/video_as_pkl_combined \
  --height 480 \
  --width 832 \
  --model_id_with_origin_paths "Wan-AI/Wan2.1-I2V-14B-480P:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.1-I2V-14B-480P:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.1-I2V-14B-480P:Wan2.1_VAE.pth,Wan-AI/Wan2.1-I2V-14B-480P:models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth" \
  --learning_rate 1e-4 \
  --max_epochs 20 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/Wan2.1-I2V-14B-480P_lora_dual" \
  --lora_base_model "dit" \
  --lora_target_modules "q,k,v,o,ffn.0,ffn.2,add_embedding.linear_1,add_embedding.linear_2" \
  --lora_rank 64 \
  --use_gradient_checkpointing \
  --use_gradient_checkpointing_offload \
  --training_strategy "ddp" \
  --progress_steps_embedding "abl_1" \
  --progress_step_params_path "./models/WANPainter/abl_1.safetensors"
#  --debug
