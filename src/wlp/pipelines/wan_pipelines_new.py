from typing import List, Literal, Optional, Union

import torch
from diffsynth import load_state_dict
from diffsynth.lora import GeneralLoRALoader
from diffsynth.models import ModelManager
from diffsynth.pipelines.wan_video_new import WanVideoPipeline
from diffsynth.utils import ModelConfig
from PIL import Image
from tqdm import tqdm

from wlp.model.wan_model import WanPainterModel
from wlp.pipelines.fn_wan_video_custom import model_fn_wan_video_custom
from wlp.utils.model import add_lora_to_model, mapping_lora_state_dict, move_state_dict, remove_prefix_state_dict


class WanPainterVideoPipeline(WanVideoPipeline):
    def __init__(self, device="cuda", torch_dtype=torch.float16, tokenizer_path=None):
        super().__init__(device=device, torch_dtype=torch_dtype, tokenizer_path=tokenizer_path)
        self.model_fn = model_fn_wan_video_custom

    def training_loss(self, **inputs):
        max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * self.scheduler.num_train_timesteps)
        min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * self.scheduler.num_train_timesteps)
        timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
        timestep = self.scheduler.timesteps[timestep_id].to(dtype=self.torch_dtype, device=self.device)

        inputs["latents"] = self.scheduler.add_noise(inputs["input_latents"], inputs["noise"], timestep)
        training_target = self.scheduler.training_target(inputs["input_latents"], inputs["noise"], timestep)

        noise_pred = self.model_fn(**inputs, timestep=timestep)

        if inputs.get("mask_loss", False):
            torch_mask = torch.zeros(noise_pred.shape).to(noise_pred.device, dtype=noise_pred.dtype)
            # Only first frame gets influenced by the loss
            # Normally 4 frames are packed into one dimension but first frame takes up one dimension alone.
            torch_mask[:, :, 0, :, :] = 1

            noise_pred *= torch_mask
            training_target *= torch_mask

        loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
        loss = loss * self.scheduler.training_weight(timestep)
        return loss

    @staticmethod
    def from_pretrained(
        torch_dtype: torch.dtype = torch.bfloat16,
        device: Union[str, torch.device] = "cuda",
        model_configs: list[ModelConfig] = [],
        tokenizer_config: ModelConfig = ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/*"),
        redirect_common_files: bool = True,
        use_usp=False,
        progress_steps_embedding: str = "",
        progress_step_params_path: Optional[str] = None,
    ):
        # Redirect model path
        if redirect_common_files:
            redirect_dict = {
                "models_t5_umt5-xxl-enc-bf16.pth": "Wan-AI/Wan2.1-T2V-1.3B",
                "Wan2.1_VAE.pth": "Wan-AI/Wan2.1-T2V-1.3B",
                "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth": "Wan-AI/Wan2.1-I2V-14B-480P",
            }
            for model_config in model_configs:
                if model_config.origin_file_pattern is None or model_config.model_id is None:
                    continue
                if (
                    model_config.origin_file_pattern in redirect_dict
                    and model_config.model_id != redirect_dict[model_config.origin_file_pattern]
                ):
                    print(
                        f"To avoid repeatedly downloading model files, ({model_config.model_id}, {model_config.origin_file_pattern}) is redirected to ({redirect_dict[model_config.origin_file_pattern]}, {model_config.origin_file_pattern}). You can use `redirect_common_files=False` to disable file redirection."
                    )
                    model_config.model_id = redirect_dict[model_config.origin_file_pattern]

        # Initialize pipeline
        pipe = WanPainterVideoPipeline(device=device, torch_dtype=torch_dtype)
        if use_usp:
            pipe.initialize_usp()

        # Download and load models
        model_manager = ModelManager(downloading_priority=["HuggingFace", "ModelScope"])
        for model_config in model_configs:
            model_config.download_if_necessary(use_usp=use_usp)
            model_manager.load_model(
                model_config.path,
                device=model_config.offload_device or device,
                torch_dtype=model_config.offload_dtype or torch_dtype,
            )

        # Load models
        pipe.text_encoder = model_manager.fetch_model("wan_video_text_encoder")
        """
        dit = model_manager.fetch_model("wan_video_dit", index=2)
        if isinstance(dit, list):
            pipe.dit, pipe.dit2 = dit
        else:
            pipe.dit = dit
        """
        # Load the custom DiT
        fetched_model_paths = []
        for model_path, model_name_ in zip(model_manager.model_path, model_manager.model_name):
            if "wan_video_dit" == model_name_:
                fetched_model_paths.append(model_path)
        pipe.dit = WanPainterModel.load_custom_model(  # type: ignore
            model_paths=fetched_model_paths,
            device=device,
            torch_dtype=torch_dtype,
            progress_steps_embedding=progress_steps_embedding,
            progress_step_params_path=progress_step_params_path,
        )

        pipe.vae = model_manager.fetch_model("wan_video_vae")
        pipe.image_encoder = model_manager.fetch_model("wan_video_image_encoder")
        pipe.motion_controller = model_manager.fetch_model("wan_video_motion_controller")
        pipe.vace = model_manager.fetch_model("wan_video_vace")

        # Size division factor
        if pipe.vae is not None:
            pipe.height_division_factor = pipe.vae.upsampling_factor * 2
            pipe.width_division_factor = pipe.vae.upsampling_factor * 2

        # Initialize tokenizer
        tokenizer_config.download_if_necessary(use_usp=use_usp)
        pipe.prompter.fetch_models(pipe.text_encoder)
        pipe.prompter.fetch_tokenizer(tokenizer_config.path)

        # Unified Sequence Parallel
        if use_usp:
            pipe.enable_usp()
        return pipe

    def load_lora_directly(
        self,
        lora_checkpoint,
        alpha: float = 1,
        remove_prefix: Optional[str] = "pipe.dit.",
        progress_steps_embedding_key: Optional[str] = "progress_steps_embedding",
    ):
        """
        Loads a LoRA (Low-Rank Adaptation) checkpoint directly into the model.

        This method initializes a `GeneralLoRALoader` instance and uses it to apply LoRA weights to the model's `dit` submodule.
        It handles optional prefix removal from the checkpoint keys and supports checkpoints saved with DeepSpeed.

        Args:
            lora_checkpoint (str): Path to the LoRA checkpoint file.
            alpha (float, optional): Scaling factor for the LoRA weights. Default is 1.
            remove_prefix (Optional[str], optional): Prefix to remove from the checkpoint keys before loading.
                Useful when the checkpoint was saved with a module prefix (e.g., "pipe.dit."). Default is "pipe.dit.".
            progress_steps_embedding_key (Optional[str], optional): Keys for the progress_steps_embedding weights in the checkpoint.

        Returns:
            None

        Side Effects:
            Updates the weights of the `self.dit` module using the LoRA weights.
            Prints the number of tensors updated.
        """

        loader = GeneralLoRALoader(torch_dtype=self.torch_dtype, device=self.device)
        lora = load_state_dict(lora_checkpoint, torch_dtype=self.torch_dtype, device=self.device)

        # Since the progress step embeddings are not neccessaraly fixed, we load them here explicitly
        if progress_steps_embedding_key is not None and progress_steps_embedding_key in lora:
            pse_state_dict = move_state_dict(
                lora[progress_steps_embedding_key], device=self.device, dtype=self.torch_dtype
            )
            load_result = self.dit.load_state_dict(pse_state_dict, strict=False)  # type: ignore
            print(
                f"Loaded the progress_steps_embedding keys found in the LoRA checkpoint: {lora_checkpoint}, total {len(lora[progress_steps_embedding_key])} keys"
            )
            if len(load_result[1]) > 0:
                print(f"Following keys where unexpected when loading the progress_steps_embeddings: {load_result[1]}")

        if "module" in lora:
            # Was saved with DeepSpeed
            lora = lora["module"]
        lora = remove_prefix_state_dict(lora, remove_prefix)
        loader.load(self.dit, lora, alpha=alpha)  # type: ignore

    def load_lora_with_adapter(
        self,
        lora_checkpoint: str,
        lora_target_modules="q,k,v,o,ffn.0,ffn.2,add_embedding.linear_1,add_embedding.linear_2",
        lora_rank=64,
        remove_prefix: Optional[str] = "pipe.dit.",
        progress_steps_embedding_key: Optional[str] = "progress_steps_embedding",
    ):
        """
        Loads a LoRA (Low-Rank Adaptation) checkpoint into the model using adapter injection.

        This method injects LoRA adapters into specified target modules of the model,
        processes the checkpoint to match expected key formats, and loads the weights
        with relaxed strictness to allow partial matches.

        Args:
            lora_checkpoint (str): Path to the LoRA checkpoint file.
            lora_target_modules (str, optional): Comma-separated list of module names to apply LoRA to.
                Default includes common transformer components like "q,k,v,o,ffn.0,ffn.2,add_embedding.linear_1,add_embedding.linear_2".
            lora_rank (int, optional): Rank of the LoRA decomposition. Default is 64.
            remove_prefix (Optional[str], optional): Prefix to remove from checkpoint keys before loading.
                Useful when the checkpoint was saved with a module prefix. Default is "pipe.dit.".
            progress_steps_embedding_key (Optional[str], optional): Keys for the progress_steps_embedding weights in the checkpoint.

        Returns:
            None

        Side Effects:
            - Updates `self.dit` with LoRA-injected weights.
            - Prints the number of keys loaded and warns about any unexpected keys in the checkpoint.
        """
        state_dict = load_state_dict(lora_checkpoint)
        # Load before the LoRA got added, otherwise the keys may not match
        # Since the progress step embeddings are not neccessaraly fixed, we load them here explicitly
        if progress_steps_embedding_key is not None and progress_steps_embedding_key in state_dict:
            pse_state_dict = move_state_dict(
                state_dict[progress_steps_embedding_key], device=self.device, dtype=self.torch_dtype
            )
            load_result = self.dit.load_state_dict(pse_state_dict, strict=False)  # type: ignore
            print(
                f"Loaded the progress_steps_embedding keys found in the LoRA checkpoint: {lora_checkpoint}, total {len(state_dict[progress_steps_embedding_key])} keys"
            )
            if len(load_result[1]) > 0:
                print(f"Following keys where unexpected when loading the progress_steps_embeddings: {load_result[1]}")

        model = add_lora_to_model(self.dit, target_modules=lora_target_modules.split(","), lora_rank=lora_rank)  # type: ignore

        if "module" in state_dict:
            # Was saved with DeepSpeed
            state_dict = state_dict["module"]
        state_dict = remove_prefix_state_dict(state_dict, remove_prefix)
        state_dict = mapping_lora_state_dict(state_dict)
        state_dict = move_state_dict(state_dict, device=self.device, dtype=self.torch_dtype)
        load_result = model.load_state_dict(state_dict, strict=False)
        self.dit = model  # type: ignore
        print(f"LoRA checkpoint loaded: {lora_checkpoint}, total {len(state_dict)} keys")
        if len(load_result[1]) > 0:
            print(f"Warning, LoRA key mismatch! Unexpected keys in LoRA checkpoint: {load_result[1]}")

    @torch.no_grad()
    def __call__(
        self,
        # Prompt
        prompt: str,
        negative_prompt: Optional[str] = "",
        # Image-to-video
        input_image: Optional[Image.Image] = None,
        # First-last-frame-to-video
        end_image: Optional[Image.Image] = None,
        # Video-to-video
        input_video: Optional[list[Image.Image]] = None,
        denoising_strength: Optional[float] = 1.0,
        # ControlNet
        control_video: Optional[list[Image.Image]] = None,
        reference_image: Optional[Image.Image] = None,
        # Camera control
        camera_control_direction: Optional[
            Literal["Left", "Right", "Up", "Down", "LeftUp", "LeftDown", "RightUp", "RightDown"]
        ] = None,
        camera_control_speed: Optional[float] = 1 / 54,
        camera_control_origin: Optional[tuple] = (
            0,
            0.532139961,
            0.946026558,
            0.5,
            0.5,
            0,
            0,
            1,
            0,
            0,
            0,
            0,
            1,
            0,
            0,
            0,
            0,
            1,
            0,
        ),
        # VACE
        vace_video: Optional[list[Image.Image]] = None,
        vace_video_mask: Optional[Image.Image] = None,
        vace_reference_image: Optional[Image.Image] = None,
        vace_scale: Optional[float] = 1.0,
        # Randomness
        seed: Optional[int] = None,
        rand_device: Optional[str] = "cpu",
        # Shape
        height: Optional[int] = 480,
        width: Optional[int] = 832,
        num_frames=81,
        # Classifier-free guidance
        cfg_scale: Optional[float] = 5.0,
        cfg_merge: Optional[bool] = False,
        # Boundary
        switch_DiT_boundary: Optional[float] = 0.875,
        # Scheduler
        num_inference_steps: Optional[int] = 50,
        sigma_shift: Optional[float] = 5.0,
        # Speed control
        motion_bucket_id: Optional[int] = None,
        # VAE tiling
        tiled: Optional[bool] = True,
        tile_size: Optional[tuple[int, int]] = (30, 52),
        tile_stride: Optional[tuple[int, int]] = (15, 26),
        # Sliding window
        sliding_window_size: Optional[int] = None,
        sliding_window_stride: Optional[int] = None,
        # Teacache
        tea_cache_l1_thresh: Optional[float] = None,
        tea_cache_model_id: Optional[str] = "",
        # Progress Steps
        progress_steps: Optional[List[float]] = None,
        # progress_bar
        progress_bar_cmd=tqdm,
    ):
        # Scheduler
        self.scheduler.set_timesteps(num_inference_steps, denoising_strength=denoising_strength, shift=sigma_shift)

        # progress_steps
        if progress_steps is not None:
            progress_steps = torch.tensor(progress_steps)  # type: ignore

        # Inputs
        inputs_posi = {
            "prompt": prompt,
            "tea_cache_l1_thresh": tea_cache_l1_thresh,
            "tea_cache_model_id": tea_cache_model_id,
            "num_inference_steps": num_inference_steps,
        }
        inputs_nega = {
            "negative_prompt": negative_prompt,
            "tea_cache_l1_thresh": tea_cache_l1_thresh,
            "tea_cache_model_id": tea_cache_model_id,
            "num_inference_steps": num_inference_steps,
        }
        inputs_shared = {
            "input_image": input_image,
            "end_image": end_image,
            "input_video": input_video,
            "denoising_strength": denoising_strength,
            "control_video": control_video,
            "reference_image": reference_image,
            "camera_control_direction": camera_control_direction,
            "camera_control_speed": camera_control_speed,
            "camera_control_origin": camera_control_origin,
            "vace_video": vace_video,
            "vace_video_mask": vace_video_mask,
            "vace_reference_image": vace_reference_image,
            "vace_scale": vace_scale,
            "seed": seed,
            "rand_device": rand_device,
            "height": height,
            "width": width,
            "num_frames": num_frames,
            "cfg_scale": cfg_scale,
            "cfg_merge": cfg_merge,
            "sigma_shift": sigma_shift,
            "motion_bucket_id": motion_bucket_id,
            "tiled": tiled,
            "tile_size": tile_size,
            "tile_stride": tile_stride,
            "sliding_window_size": sliding_window_size,
            "sliding_window_stride": sliding_window_stride,
            "progress_steps": progress_steps,
        }
        for unit in self.units:
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(
                unit, self, inputs_shared, inputs_posi, inputs_nega
            )  # type: ignore

        # Denoise
        self.load_models_to_device(self.in_iteration_models)
        models = {name: getattr(self, name) for name in self.in_iteration_models}
        for progress_id, timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps)):
            # Switch DiT if necessary
            if (
                timestep.item() < switch_DiT_boundary * self.scheduler.num_train_timesteps
                and self.dit2 is not None
                and models["dit"] is not self.dit2
            ):
                self.load_models_to_device(self.in_iteration_models_2)
                models["dit"] = self.dit2

            # Timestep
            timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)

            # Inference
            noise_pred_posi = self.model_fn(**models, **inputs_shared, **inputs_posi, timestep=timestep)
            if cfg_scale != 1.0:
                if cfg_merge:
                    noise_pred_posi, noise_pred_nega = noise_pred_posi.chunk(2, dim=0)
                else:
                    noise_pred_nega = self.model_fn(**models, **inputs_shared, **inputs_nega, timestep=timestep)
                noise_pred = noise_pred_nega + cfg_scale * (noise_pred_posi - noise_pred_nega)
            else:
                noise_pred = noise_pred_posi

            # Scheduler
            inputs_shared["latents"] = self.scheduler.step(
                noise_pred, self.scheduler.timesteps[progress_id], inputs_shared["latents"]
            )
            if "first_frame_latents" in inputs_shared:
                inputs_shared["latents"][:, :, 0:1] = inputs_shared["first_frame_latents"]

        # VACE (TODO: remove it)
        if vace_reference_image is not None:
            inputs_shared["latents"] = inputs_shared["latents"][:, :, 1:]

        # Decode
        self.load_models_to_device(["vae"])
        video = self.vae.decode(
            inputs_shared["latents"], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride
        )
        video = self.vae_output_to_video(video)
        self.load_models_to_device([])

        return video
