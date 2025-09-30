import json
import os
import random
from typing import List, Optional

import lightning as pl
import numpy as np
import torch
import wandb
from diffsynth import load_state_dict, save_video
from diffsynth.pipelines.wan_video_new import ModelConfig
from filelock import FileLock
from lightning.pytorch.strategies import DeepSpeedStrategy
from PIL import Image

from wlp.pipelines.wan_pipelines_new import WanPainterVideoPipeline
from wlp.utils.index_sampler import select_indices
from wlp.utils.model import add_lora_to_model, mapping_lora_state_dict, move_state_dict, remove_prefix_state_dict


os.environ["TOKENIZERS_PARALLELISM"] = "false"


class VaceTrainingModule(pl.LightningModule):
    def __init__(
        self,
        model_paths=None,
        model_id_with_origin_paths=None,
        trainable_models=None,
        lora_base_model=None,
        lora_target_modules="q,k,v,o,ffn.0,ffn.2,add_embedding.linear_1,add_embedding.linear_2",
        lora_rank=32,
        lora_checkpoint=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        max_timestep_boundary=1.0,
        min_timestep_boundary=0.0,
        learning_rate=1e-4,
        weight_decay=0,
        output_dir: Optional[str] = None,
        remove_prefix_in_ckpt: str = "pipe.dit.",
        progress_steps_embedding: str = "abl_1",
        vace_video_prob: float = 0.0,
        vace_ref_image_prob: float = 1.0,
        progress_step_params_path: Optional[str] = None,
    ):
        super().__init__()
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.output_dir = output_dir
        self.eval_numb = 0
        self.remove_prefix_in_ckpt = remove_prefix_in_ckpt
        self.progress_steps_embedding = progress_steps_embedding
        self.vace_video_prob = vace_video_prob
        self.vace_ref_image_prob = vace_ref_image_prob
        self.progress_step_params_path = progress_step_params_path
        # Load models
        model_configs = []
        if model_paths is not None:
            model_paths = json.loads(model_paths)
            model_configs += [ModelConfig(path=path) for path in model_paths]
        if model_id_with_origin_paths is not None:
            model_id_with_origin_paths = model_id_with_origin_paths.split(",")
            model_configs += [
                ModelConfig(model_id=i.split(":")[0], origin_file_pattern=i.split(":")[1])
                for i in model_id_with_origin_paths
            ]

        # Sequentially load the pipeline components to reduce peak RAM memory
        lock_path = os.path.join(self.output_dir or ".", ".from_pretrained.lock")
        with FileLock(lock_path):
            self.pipe = WanPainterVideoPipeline.from_pretrained(
                torch_dtype=torch.bfloat16,
                device="cpu",
                model_configs=model_configs,
                progress_steps_embedding=progress_steps_embedding,
                progress_step_params_path=progress_step_params_path,
            )

        # Reset training scheduler
        self.pipe.scheduler.set_timesteps(1000, training=True)

        # Freeze untrainable models
        self.pipe.freeze_except([] if trainable_models is None else trainable_models.split(","))

        # Since the progress step embeddings are not neccessaraly fixed, we load them here explicitly
        # Do this before the LoRA adapters get added otherwise the keys may not match
        if lora_checkpoint is not None:
            # State dict may get loaded twice
            state_dict = load_state_dict(lora_checkpoint)
            if "progress_steps_embedding" in state_dict:
                pse_state_dict = move_state_dict(
                    state_dict["progress_steps_embedding"], device=self.pipe.device, dtype=self.pipe.torch_dtype
                )
                load_result = self.pipe.dit.load_state_dict(pse_state_dict, strict=False)
                num_loaded_keys = len(state_dict["progress_steps_embedding"]) - len(load_result[1])
                print(
                    f"Loaded the progress_steps_embedding keys found in the LoRA checkpoint: {lora_checkpoint}, total {num_loaded_keys} keys"
                )
                if len(load_result[1]) > 0:
                    print(
                        f"Warning, following keys were unexpected when loading the progress_steps_embeddings: {load_result[1]}"
                    )

        # Add LoRA to the base models
        if lora_base_model is not None:
            model = add_lora_to_model(
                getattr(self.pipe, lora_base_model), target_modules=lora_target_modules.split(","), lora_rank=lora_rank
            )
            if lora_checkpoint is not None:
                state_dict = load_state_dict(lora_checkpoint)

                if "module" in state_dict:
                    # Was saved with DeepSpeed
                    state_dict = state_dict["module"]
                state_dict = remove_prefix_state_dict(state_dict, remove_prefix_in_ckpt)
                state_dict = mapping_lora_state_dict(state_dict)
                state_dict = move_state_dict(state_dict, device=self.pipe.device, dtype=self.pipe.torch_dtype)
                load_result = model.load_state_dict(state_dict, strict=False)
                print(f"LoRA checkpoint loaded: {lora_checkpoint}, total {len(state_dict)} keys")
                if len(load_result[1]) > 0:
                    print(f"Warning, LoRA key mismatch! Unexpected keys in LoRA checkpoint: {load_result[1]}")
            setattr(self.pipe, lora_base_model, model)

        # Store other configs
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary

    # ============ FROM DiffusionTrainingModule ==================
    def to(self, *args, **kwargs):
        for name, model in self.named_children():
            model.to(*args, **kwargs)
        return self

    def trainable_modules(self):
        trainable_modules = filter(lambda p: p.requires_grad, self.parameters())
        return trainable_modules

    def trainable_param_names(self):
        trainable_param_names = list(filter(lambda named_param: named_param[1].requires_grad, self.named_parameters()))
        trainable_param_names = {named_param[0] for named_param in trainable_param_names}
        return trainable_param_names

    def export_trainable_state_dict(self, state_dict, remove_prefix=None):
        trainable_param_names = self.trainable_param_names()
        state_dict = {name: param for name, param in state_dict.items() if name in trainable_param_names}
        state_dict = remove_prefix_state_dict(state_dict)
        return state_dict

    # ============ FROM WanTrainingModule ==================

    def forward_preprocess(self, data):
        # Converting the tensor to PIL Images
        data["reference_image"] = Image.fromarray(data["reference_image"].cpu().detach().numpy()[0])
        data["video"] = [Image.fromarray(img.cpu().detach().numpy()[0]) for img in data["video"]]

        # CFG-sensitive parameters
        inputs_posi = {"prompt": data["prompt"]}
        inputs_nega = {}

        vace_video: Optional[List[Image.Image]] = None
        vace_video_mask: Optional[List[Image.Image]] = None
        width, height = data["video"][0].size
        num_frames = len(data["video"])

        if self.vace_video_prob > 0.0 and random.random() < self.vace_video_prob:
            # Select some indices
            selected_indices: List[int] = select_indices(num_frames)

            if len(selected_indices) > 0:
                # Ones for active mask
                white_image = Image.new("RGB", (width, height), (255, 255, 255))
                # Zeros for inactive mask
                black_image = Image.new("RGB", (width, height), (0, 0, 0))

                vace_video = [black_image] * num_frames
                vace_video_mask = [black_image] * num_frames
                for idx in selected_indices:
                    vace_video[idx] = data["video"][idx]
                    vace_video_mask[idx] = white_image

                # TODO: remove
                print(f"selected_indices: {selected_indices}")

        vace_reference_image: Optional[Image.Image] = data["reference_image"]
        if vace_video is not None and random.random() < (1 - self.vace_ref_image_prob):
            vace_reference_image = None

        # CFG-unsensitive parameters
        inputs_shared = {
            # Assume you are using this pipeline for inference,
            # please fill in the input parameters.
            "input_video": data["video"],
            "height": data["video"][0].size[1],
            "width": data["video"][0].size[0],
            "num_frames": len(data["video"]),
            "vace_video": vace_video,
            "vace_video_mask": vace_video_mask,
            "vace_reference_image": vace_reference_image,
            "progress_steps": data["progress_steps"],
            # Please do not modify the following parameters
            # unless you clearly know what this will cause.
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "vace_scale": 1,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
        }

        # Extra inputs
        for extra_input in self.extra_inputs:
            if extra_input == "input_image":
                inputs_shared["input_image"] = data["video"][0]
            elif extra_input == "end_image":
                inputs_shared["end_image"] = data["video"][-1]
            elif extra_input == "reference_image" or extra_input == "vace_reference_image":
                inputs_shared[extra_input] = data[extra_input][0]
            else:
                inputs_shared[extra_input] = data[extra_input]

        # Pipeline units will automatically process the input parameters.
        for unit in self.pipe.units:
            inputs_shared, inputs_posi, inputs_nega = self.pipe.unit_runner(
                unit, self.pipe, inputs_shared, inputs_posi, inputs_nega
            )
        return {**inputs_shared, **inputs_posi}

    def forward(self, data, inputs=None):
        if inputs is None:
            inputs = self.forward_preprocess(data)
        models = {name: getattr(self.pipe, name) for name in self.pipe.in_iteration_models}
        # print("input_latents:", inputs["input_latents"].shape)
        # print("noise:", inputs["noise"].shape)
        # timestep = self.pipe.scheduler.timesteps[0]
        # print("timestep:", timestep)
        # print("video:", len(inputs["input_video"]))
        # print("progress_steps:", inputs["progress_steps"].shape)
        loss = self.pipe.training_loss(**models, **inputs)
        return loss

    # ============ FROM UniAnimate DiT LightningModelForTrain_onestage ==================
    def training_step(self, data):
        loss = self.forward(data=data)
        self.log("loss", loss, on_step=True)
        return loss

    def validation_step(self, batch, batch_idx):
        try:
            # Converting the tensor to PIL Images
            batch["reference_image"] = Image.fromarray(batch["reference_image"].cpu().detach().numpy()[0])
            # batch["video"] = [Image.fromarray(img.cpu().detach().numpy()[0]) for img in batch["video"]]

            prompt = batch["prompt"][0]
            vace_reference_image = batch["reference_image"]
            progress_steps = np.linspace(0, 1, num=81, dtype=np.float32).tolist()
            frame_list = self.pipe(
                prompt=prompt, vace_reference_image=vace_reference_image, progress_steps=progress_steps, cfg_scale=1.0
            )
            save_path = f"video_{self.eval_numb}.mp4"
            if self.output_dir is not None:
                save_path = os.path.join(self.output_dir, save_path)
                os.makedirs(self.output_dir, exist_ok=True)
            self.eval_numb += 1
            save_video(frame_list, save_path=save_path, fps=3, quality=5)
            wandb.log({"video": wandb.Video(save_path, format="mp4")})
        except Exception as e:
            self.print("Encountered following excpetion while validating:", e)

        # Reset training scheduler
        self.pipe.scheduler.set_timesteps(1000, training=True)

    def configure_optimizers(self):
        return torch.optim.AdamW(self.trainable_modules(), lr=self.learning_rate, weight_decay=self.weight_decay)

    def on_save_checkpoint(self, checkpoint):
        # Since we are using Deepspeed it has its own checkpoint saving implemented.
        # It would only append the values from checkpoint.
        checkpoint.clear()

        try:
            if self.progress_steps_embedding == "abl_1":
                # This is more a fail safe in case these parameters got initialized when creating the DiT.
                # The are not part of the WAN checkpoint and therefore may get lost.
                tensors = {
                    "progress_steps_embedding": {
                        "add_embedding.linear_1.weight": self.pipe.dit.add_embedding.linear_1.weight,
                        "add_embedding.linear_1.bias": self.pipe.dit.add_embedding.linear_1.bias,
                        "add_embedding.linear_2.weight": self.pipe.dit.add_embedding.linear_2.weight,
                        "add_embedding.linear_2.bias": self.pipe.dit.add_embedding.linear_2.bias,
                    }
                }
                checkpoint.update(tensors)
        except Exception as e:
            self.print(f"While adding the progress_steps_embedding to the checkpoint something went wrong:{e}.")

        try:
            strategy = self.trainer.strategy
            if not isinstance(strategy, DeepSpeedStrategy):
                # Saving the relevant parts
                lora_state_dict = self.export_trainable_state_dict(
                    self.state_dict(), remove_prefix=self.remove_prefix_in_ckpt
                )
                checkpoint.update(lora_state_dict)
        except Exception as e:
            self.print(
                f"While figuring out if we are usign DeepSpeed and trying to save the trainable parameters something went wrong: {e}."
            )
