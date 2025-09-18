from typing import List, Optional, Tuple

import torch
from diffsynth.models.utils import init_weights_on_device, load_state_dict
from diffsynth.models.wan_video_dit import WanModel, sinusoidal_embedding_1d
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from einops import rearrange


class WanPainterModel(WanModel):
    def __init__(
        self,
        dim: int,
        in_dim: int,
        ffn_dim: int,
        out_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        patch_size: Tuple[int, int, int],
        num_heads: int,
        num_layers: int,
        has_image_input: bool,
        progress_steps_embedding: str,
    ):
        super().__init__(
            dim=dim,
            in_dim=in_dim,
            ffn_dim=ffn_dim,
            out_dim=out_dim,
            text_dim=text_dim,
            freq_dim=freq_dim,
            eps=eps,
            patch_size=patch_size,
            num_heads=num_heads,
            num_layers=num_layers,
            has_image_input=has_image_input,
        )
        self.progress_steps_embedding = progress_steps_embedding

        print(f"Loading WanPainterModel with progress_steps_embedding {progress_steps_embedding}")

        # Progress step embedding
        ts_num_channels = 256
        self.add_time_proj = Timesteps(ts_num_channels, True, 0)
        if progress_steps_embedding == "abl_0":
            # out_dim should be w * h * c
            # w, and h stem from patchify
            # c == dim
            in_channels = 4 * ts_num_channels  # 4 Frames get into one dimension
            out_dim = 16 * 60 * 104  # z_dim * (H // 8) * W // (8)
        else:  # abl_1
            in_channels = ts_num_channels
            out_dim = self.dim
        self.add_embedding = TimestepEmbedding(in_channels, in_channels, out_dim=out_dim)

    @staticmethod
    def load_custom_model(
        model_paths: List[str],
        torch_dtype,
        device,
        model_resource="civitai",
        progress_steps_embedding: str = "abl_1",
        progress_step_params_path: Optional[str] = None,
    ):
        state_dict = {}
        for path in model_paths:
            print("path:", path)
            if isinstance(path, str):
                state_dict.update(load_state_dict(path))
            else:
                for p in path:
                    state_dict.update(load_state_dict(p))

        state_dict_converter = WanModel.state_dict_converter()
        if model_resource == "civitai":
            state_dict_results = state_dict_converter.from_civitai(state_dict)
        elif model_resource == "diffusers":
            state_dict_results = state_dict_converter.from_diffusers(state_dict)
        if isinstance(state_dict_results, tuple):
            model_state_dict, extra_kwargs = state_dict_results
            print(f"        This model is initialized with extra kwargs: {extra_kwargs}")
        else:
            model_state_dict, extra_kwargs = state_dict_results, {}

        # If progress_step_params_path is set we try to load this additional parameters
        # We do it like this since diffsynth uses hashes on the state dict to map to model configs
        # Making it cumbersome to add some parameters to the model while keeping the config
        if progress_step_params_path is not None:
            try:
                model_state_dict.update(load_state_dict(progress_step_params_path))
                print(f"Successfully loaded progress step params from {progress_step_params_path}.")
            except Exception as e:
                print(f"Was not able to load parameters from {progress_step_params_path}: {e}")

        torch_dtype = torch.float32 if extra_kwargs.get("upcast_to_float32", False) else torch_dtype
        with init_weights_on_device():
            model = WanPainterModel(**extra_kwargs, progress_steps_embedding=progress_steps_embedding)
        if hasattr(model, "eval"):
            model = model.eval()
        missing_keys, unexpected_keys = model.load_state_dict(model_state_dict, strict=False, assign=True)
        if len(missing_keys) > 0:
            print(f"Following keys are missing from the model: {missing_keys}")
            print(
                "This should only be the case when initializing the new parameters for the first time. If this happens during inference something went wrong."
            )
        if len(unexpected_keys) > 0:
            print(f"Unexpected keys found while loading the model: {unexpected_keys}")

        if model.add_embedding.linear_1.weight.device.type == "meta":
            model.add_embedding.linear_1 = model.add_embedding.linear_1.to_empty(device=device)
            model.add_embedding.linear_1.reset_parameters()

        if model.add_embedding.linear_2.weight.device.type == "meta":
            model.add_embedding.linear_2 = model.add_embedding.linear_2.to_empty(device=device)
            model.add_embedding.linear_2.reset_parameters()

        model = model.to(dtype=torch_dtype, device=device)
        return model

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        clip_feature: Optional[torch.Tensor] = None,
        y: Optional[torch.Tensor] = None,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
        progress_steps: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        raise ValueError("The Models forward pass should not be called, use the pipeline for inference.")
        t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))
        t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
        context = self.text_embedding(context)

        if self.has_image_input:
            x = torch.cat([x, y], dim=1)  # (b, c_x + c_y, f, h, w)
            clip_embdding = self.img_emb(clip_feature)
            context = torch.cat([clip_embdding, context], dim=1)

        x, (f, h, w) = self.patchify(x)
        c = x.shape[-1]
        print(f"x: {x.shape}")
        print(f"(f, h, w): {f}, {h}, {w}")
        if progress_steps is not None:
            print(f"x.device: {x.device}")
            print(f"x.dtype: {x.dtype}")
            print(f"progress_steps: {progress_steps.shape}")
            print(f"progress_steps: {progress_steps}")
            print(f"progress_steps.device: {progress_steps.device}")
            B_p, F_p = progress_steps.shape
            progress_steps = progress_steps.view(-1)
            print(f"progress_steps: {progress_steps.shape}")
            progress_steps = self.add_time_proj(progress_steps).to(x.dtype)
            print(f"progress_steps: {progress_steps.shape}")
            progress_steps = progress_steps.view(B_p, F_p, -1)
            print(f"progress_steps: {progress_steps.shape}    {progress_steps.dtype}")
            progress_steps = self.add_embedding(progress_steps)
            print(f"progress_steps: {progress_steps.shape}")
            condition = rearrange(progress_steps, "b f (h w c) -> b (f h w) c", h=h, w=w, c=c).contiguous().to(x)
            print(f"condition: {condition.shape}")
            x = condition + x

        freqs = (
            torch.cat(
                [
                    self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
                    self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                    self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
                ],
                dim=-1,
            )
            .reshape(f * h * w, 1, -1)
            .to(x.device)
        )

        def create_custom_forward(module):
            def custom_forward(*inputs):
                return module(*inputs)

            return custom_forward

        for block in self.blocks:
            if self.training and use_gradient_checkpointing:
                if use_gradient_checkpointing_offload:
                    with torch.autograd.graph.save_on_cpu():
                        x = torch.utils.checkpoint.checkpoint(
                            create_custom_forward(block),
                            x,
                            context,
                            t_mod,
                            freqs,
                            use_reentrant=False,
                        )
                else:
                    x = torch.utils.checkpoint.checkpoint(
                        create_custom_forward(block),
                        x,
                        context,
                        t_mod,
                        freqs,
                        use_reentrant=False,
                    )
            else:
                x = block(x, context, t_mod, freqs)

        x = self.head(x, t)
        x = self.unpatchify(x, (f, h, w))
        return x
