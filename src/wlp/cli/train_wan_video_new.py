import argparse

import lightning as pl
import torch
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.strategies import DeepSpeedStrategy
from torch.utils.data import DataLoader

from wlp.dataset.video_pkl_dataset import VideoFrameDataset
from wlp.train.wan_video_new_train import WanTrainingModule


def wan_parser():
    parser = argparse.ArgumentParser(description="Training script.")
    parser.add_argument("--dataset_base_path", type=str, default="", required=True, help="Base path of the dataset.")
    parser.add_argument(
        "--resume_ckpt_path", type=str, default=None, help="Checkpoint path from which it should be resumed."
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="Height of images or videos. Leave `height` and `width` empty to enable dynamic resolution.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=832,
        help="Width of images or videos. Leave `height` and `width` empty to enable dynamic resolution.",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=81,
        help="Number of frames per video. Frames are sampled from the video prefix.",
    )
    parser.add_argument(
        "--frame_sampling_stategy",
        type=str,
        default="sample_randomly_by_bins",
        help="How to sample frames in the video if it exceeds num_frames.",
    )
    parser.add_argument(
        "--reverse_frame_order",
        default=False,
        action="store_true",
        help="Whether to reverse the frame order in the dataset.",
    )
    parser.add_argument(
        "--data_file_keys", type=str, default="image,video", help="Data file keys in the metadata. Comma-separated."
    )
    parser.add_argument("--model_paths", type=str, default=None, help="Paths to load models. In JSON format.")
    parser.add_argument(
        "--model_id_with_origin_paths",
        type=str,
        default=None,
        help="Model ID with origin paths, e.g., Wan-AI/Wan2.1-T2V-1.3B:diffusion_pytorch_model*.safetensors. Comma-separated.",
    )
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--output_path", type=str, default="./models", help="Output save path.")
    parser.add_argument("--remove_prefix_in_ckpt", type=str, default="pipe.dit.", help="Remove prefix in ckpt.")
    parser.add_argument(
        "--trainable_models", type=str, default=None, help="Models to train, e.g., dit, vae, text_encoder."
    )
    parser.add_argument("--lora_base_model", type=str, default=None, help="Which model LoRA is added to.")
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        default="q,k,v,o,ffn.0,ffn.2,add_embedding.linear_1,add_embedding.linear_2",
        help="Which layers LoRA is added to.",
    )
    parser.add_argument("--lora_rank", type=int, default=32, help="Rank of LoRA.")
    parser.add_argument(
        "--lora_checkpoint",
        type=str,
        default=None,
        help="Path to thae LoRA checkpoint. If provided, LoRA will be loaded from this checkpoint.",
    )
    parser.add_argument("--extra_inputs", default=None, help="Additional model inputs, comma-separated.")
    parser.add_argument(
        "--use_gradient_checkpointing",
        default=False,
        action="store_true",
        help="Whether to use gradient checkpointing.",
    )
    parser.add_argument(
        "--use_gradient_checkpointing_offload",
        default=False,
        action="store_true",
        help="Whether to offload gradient checkpointing to CPU memory.",
    )
    parser.add_argument(
        "--max_timestep_boundary",
        type=float,
        default=1.0,
        help="Max timestep boundary (for mixed models, e.g., Wan-AI/Wan2.2-I2V-A14B).",
    )
    parser.add_argument(
        "--min_timestep_boundary",
        type=float,
        default=0.0,
        help="Min timestep boundary (for mixed models, e.g., Wan-AI/Wan2.2-I2V-A14B).",
    )
    parser.add_argument(
        "--find_unused_parameters",
        default=False,
        action="store_true",
        help="Whether to find unused parameters in DDP.",
    )
    parser.add_argument(
        "--save_steps",
        type=int,
        default=None,
        help="Number of checkpoint saving invervals. If None, checkpoints will be saved every epoch.",
    )
    parser.add_argument("--dataset_num_workers", type=int, default=4, help="Number of workers for data loading.")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay.")
    parser.add_argument(
        "--accumulate_grad_batches",
        type=int,
        default=1,
        help="The number of batches in gradient accumulation.",
    )
    parser.add_argument(
        "--max_epochs",
        type=int,
        default=1,
        help="Number of epochs.",
    )
    parser.add_argument(
        "--training_strategy",
        type=str,
        default="auto",
        choices=["auto", "fsdp", "ddp", "deepspeed_stage_1", "deepspeed_stage_2", "deepspeed_stage_3"],
        help="Training strategy",
    )
    parser.add_argument(
        "--logger",
        type=str,
        default="wandb",
        help="The weight of the LoRA update matrices.",
    )
    parser.add_argument(
        "--val_check_interval",
        type=float,
        default=0.25,
        help="Interval to validate.",
    )
    parser.add_argument(
        "--progress_steps_embedding",
        type=str,
        default="",
        choices=["", "abl_0", "abl_1"],
        help="How the progress step gets embedded.",
    )
    parser.add_argument(
        "--add_painting_keywords_to_prompt",
        default=False,
        action="store_true",
        help="Whether to add the art style keyword: i.e. <loomis>, <oil>.",
    )
    parser.add_argument(
        "--add_reference_frame_tag",
        default=False,
        action="store_true",
        help="Whether to add the tags (descriptions) to the training prompt.",
    )
    parser.add_argument(
        "--mask_loss",
        default=False,
        action="store_true",
        help="If set applies the FlowMatching loss only on the first generated frame.",
    )
    parser.add_argument(
        "--prob_ref_frame_variation",
        type=float,
        default=0.0,
        help="Probability to sample a augmented (variation) of the reference frame.",
    )
    parser.add_argument(
        "--progress_step_params_path",
        type=str,
        default=None,  # "./models/WANPainter/abl_1.safetensors"
        help="Instanciate the parameters from disk, making sure that all instances work with the same values.",
    )
    parser.add_argument("--debug", default=False, action="store_true", help="If it is a debug run.")
    return parser


if __name__ == "__main__":
    parser = wan_parser()
    args = parser.parse_args()
    dataset = VideoFrameDataset(
        dataset_dir=args.dataset_base_path,
        max_num_frames=args.num_frames,
        height=args.height,
        width=args.width,
        frame_sampling_stategy=args.frame_sampling_stategy,
        split="train",
        reverse_frame_order=args.reverse_frame_order,
        pad_frames=True,
        add_painting_keywords_to_prompt=args.add_painting_keywords_to_prompt,
        add_reference_frame_tag=args.add_reference_frame_tag,
        prob_ref_frame_variation=args.prob_ref_frame_variation,
    )
    val_dataset = VideoFrameDataset(
        dataset_dir=args.dataset_base_path,
        max_num_frames=args.num_frames,
        height=args.height,
        width=args.width,
        frame_sampling_stategy=args.frame_sampling_stategy,
        split="test",
        reverse_frame_order=args.reverse_frame_order,
        pad_frames=True,
        add_painting_keywords_to_prompt=args.add_painting_keywords_to_prompt,
        add_reference_frame_tag=args.add_reference_frame_tag,
    )

    train_loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=args.dataset_num_workers,
        persistent_workers=args.dataset_num_workers > 0,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=max(1, args.dataset_num_workers // 2),
        persistent_workers=args.dataset_num_workers > 0,
        pin_memory=True,
    )

    model = WanTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        output_dir=args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        mask_loss=args.mask_loss,
        progress_steps_embedding=args.progress_steps_embedding,
        # Everytime we train from scratch thos parameters get instanciated with different values
        # By saving them explicitly to disk and loading them like this, we can enforce that
        # they stay the same. From my understanding, DDP startegy initializes the model on Rank 0
        # and broadcasts the weights to the other models meaning the newly initialized weights are
        # identical.
        progress_step_params_path=args.progress_step_params_path,
    )
    if args.logger == "wandb":
        wandb_name = "wlp"
        if args.reverse_frame_order:
            wandb_name += "-rev"
        if args.lora_checkpoint is not None:
            wandb_name += "-resume"
        if args.prob_ref_frame_variation > 0:
            wandb_name += f"-prfv={args.prob_ref_frame_variation}"
        # wandb_name += f"-{args.training_strategy}"
        logger = WandbLogger(name=wandb_name, project="wlp-finetune")
    else:
        logger = None

    optimizer = torch.optim.AdamW(model.trainable_modules(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)

    # Train set cotains 688 videos
    ckpt_every_n_train_steps = 344
    if args.debug:
        ckpt_every_n_train_steps = 2

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu",
        devices="auto",
        precision="bf16",
        strategy=args.training_strategy,
        default_root_dir=args.output_path,
        accumulate_grad_batches=args.accumulate_grad_batches,
        callbacks=[
            pl.pytorch.callbacks.ModelCheckpoint(
                save_top_k=-1, every_n_train_steps=ckpt_every_n_train_steps, save_weights_only=True
            )
        ],  # save checkpoints every_n_train_steps
        logger=logger,
        limit_val_batches=1,
        val_check_interval=args.val_check_interval,
        num_sanity_val_steps=1,
    )
    print(f"Current trainer strategy: {type(trainer.strategy).__name__}")
    if isinstance(trainer.strategy, DeepSpeedStrategy):
        # Drastically reduces checkpoint size
        print(f"Setting exclued_frozen_parameters from {trainer.strategy.exclude_frozen_parameters} to True.")
        trainer.strategy.exclude_frozen_parameters = True
        print(f"The exclued_frozen_parameters is now {trainer.strategy.exclude_frozen_parameters}.")
    trainer.fit(model, train_loader, val_dataloaders=val_loader, ckpt_path=args.resume_ckpt_path)
