#!/bin/bash
#SBATCH -p long
#SBATCH -J vace_train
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
# huggingface-cli download Wan-AI/Wan2.1-VACE-1.3B --local-dir ./models/Wan-AI/Wan2.1-VACE-1.3B

# "wlp-finetune/brib9wlf/checkpoints/epoch=2-step=1720.ckpt"
RESUME_CKPT="$1"


# torchrun --nproc_per_node=4 src/wlp/cli/train_vace.py \
torchrun --nproc_per_node=1 src/wlp/cli/train_vace.py \
  --dataset_base_path /home/markus.pobitzer/dataset/video_as_pkl_combined \
  --height 480 \
  --width 832 \
  --model_id_with_origin_paths "Wan-AI/Wan2.1-VACE-1.3B:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.1-VACE-1.3B:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.1-VACE-1.3B:Wan2.1_VAE.pth" \
  --learning_rate 1e-4 \
  --max_epochs 20 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/Wan2.1-VACE-1.3B_lora" \
  --lora_base_model "dit" \
  --lora_target_modules "q,k,v,o,ffn.0,ffn.2,add_embedding.linear_1,add_embedding.linear_2" \
  --lora_rank 64 \
  --use_gradient_checkpointing \
  --training_strategy "auto" \
  --progress_steps_embedding "abl_1" \
  --resume_ckpt_path "$RESUME_CKPT" \
  --lora_checkpoint "$RESUME_CKPT/checkpoint/mp_rank_00_model_states.pt" \
  --prob_ref_frame_variation "$REF_FRAME_VAR" \
  --vace_video_prob 1.0 \
  --vace_ref_image_prob 0.5
