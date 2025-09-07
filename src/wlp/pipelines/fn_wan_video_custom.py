from typing import Optional

import torch
from diffsynth.models.wan_video_dit import sinusoidal_embedding_1d
from diffsynth.models.wan_video_motion_controller import WanMotionControllerModel
from diffsynth.models.wan_video_vace import VaceWanModel
from diffsynth.pipelines.wan_video_new import TeaCache, TemporalTiler_BCTHW
from einops import rearrange

from wlp.model.wan_model import WanPainterModel


def abl_0(
    x: torch.Tensor,
    dit: WanPainterModel,
    progress_steps: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Adds the progress step to the latent x before x gets concatendated and patchified."""
    if progress_steps is not None:
        # F = 81 # F % 4 == 1
        progress_steps = progress_steps.to(x.device)  # [B, F]
        ps_shape = progress_steps.shape
        if len(ps_shape) == 2:
            B_p, F_p = ps_shape
            # We need number frames to be divisible by 4
            skip = F_p % 4
            ps_shape = progress_steps[:, skip:]
            F_p = F_p - skip
        elif len(ps_shape) == 1:
            B_p, F_p = 1, ps_shape[0]
            # We need number frames to be divisible by 4
            skip = F_p % 4
            ps_shape = progress_steps[skip:]
            F_p = F_p - skip
        else:
            raise ValueError(f"Unexpected tensor shape for progress_steps: {ps_shape}")

        progress_steps = progress_steps.view(-1)
        progress_steps = dit.add_time_proj(progress_steps).to(dtype=x.dtype, device=x.device)
        progress_steps = progress_steps.view(B_p, F_p, -1)  # [B, F, D_add]
        # print(f"progress_steps: {progress_steps.shape}    {progress_steps.dtype}")
        progress_steps = rearrange(progress_steps, "b (f m) d -> b f (m d)", m=4)
        if progress_steps.shape[1] < x.shape[2]:
            ps_shape = progress_steps.shape
            cat_ps = torch.ones((ps_shape[0], x.shape[2] - ps_shape[1], *ps_shape[2:])).to(progress_steps)
            progress_steps = torch.cat([cat_ps, progress_steps], dim=1)  # [B, F // 4 + 1, 1024]
        # print("progress_steps:", progress_steps.shape)
        progress_steps = dit.add_embedding(progress_steps)  # [B, F // 4 + 1, 99840]
        # print(f"progress_steps: {progress_steps.shape}")
        progress_steps = rearrange(
            progress_steps, "b f (z h w) -> b z f h w", z=x.shape[1], h=x.shape[3], w=x.shape[4]
        )
        x = x + progress_steps

    return x


def abl_1(
    context: torch.Tensor,
    dit: WanPainterModel,
    progress_steps: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Concatenates the progress step with the context (prompt and clip embedding)."""
    if progress_steps is not None:
        progress_steps = progress_steps.to(context.device)  # [B, F]
        ps_shape = progress_steps.shape
        if len(ps_shape) == 2:
            B_p, F_p = ps_shape
        elif len(ps_shape) == 1:
            B_p, F_p = 1, ps_shape[0]
        else:
            raise ValueError(f"Unexpected tensor shape for progress_steps: {ps_shape}")

        progress_steps = progress_steps.view(-1)
        progress_steps = dit.add_time_proj(progress_steps).to(dtype=context.dtype, device=context.device)
        progress_steps = progress_steps.view(B_p, F_p, -1)  # [B, F, D_add]
        progress_steps = dit.add_embedding(progress_steps)  # [B, F, dit.dim]
        context = torch.cat([progress_steps, context], dim=1)

    return context


def model_fn_wan_video_custom(
    dit: WanPainterModel,
    motion_controller: WanMotionControllerModel = None,  # type: ignore
    vace: VaceWanModel = None,  # type: ignore
    latents: torch.Tensor = None,  # type: ignore
    timestep: torch.Tensor = None,  # type: ignore
    context: torch.Tensor = None,  # type: ignore
    clip_feature: Optional[torch.Tensor] = None,
    y: Optional[torch.Tensor] = None,
    reference_latents=None,
    vace_context=None,
    vace_scale=1.0,
    tea_cache: TeaCache = None,  # type: ignore
    use_unified_sequence_parallel: bool = False,
    motion_bucket_id: Optional[torch.Tensor] = None,
    sliding_window_size: Optional[int] = None,
    sliding_window_stride: Optional[int] = None,
    cfg_merge: bool = False,
    use_gradient_checkpointing: bool = False,
    use_gradient_checkpointing_offload: bool = False,
    control_camera_latents_input=None,
    fuse_vae_embedding_in_latents: bool = False,
    progress_steps: Optional[torch.Tensor] = None,
    **kwargs,
):
    if sliding_window_size is not None and sliding_window_stride is not None:
        model_kwargs = {
            "dit": dit,
            "motion_controller": motion_controller,
            "vace": vace,
            "latents": latents,
            "timestep": timestep,
            "context": context,
            "clip_feature": clip_feature,
            "y": y,
            "reference_latents": reference_latents,
            "vace_context": vace_context,
            "vace_scale": vace_scale,
            "tea_cache": tea_cache,
            "use_unified_sequence_parallel": use_unified_sequence_parallel,
            "motion_bucket_id": motion_bucket_id,
        }
        return TemporalTiler_BCTHW().run(
            model_fn_wan_video_custom,
            sliding_window_size,
            sliding_window_stride,
            latents.device,
            latents.dtype,
            model_kwargs=model_kwargs,
            tensor_names=["latents", "y"],
            batch_size=2 if cfg_merge else 1,
        )

    if use_unified_sequence_parallel:
        import torch.distributed as dist
        from xfuser.core.distributed import get_sequence_parallel_rank, get_sequence_parallel_world_size, get_sp_group

    # Timestep
    if dit.seperated_timestep and fuse_vae_embedding_in_latents:
        timestep = torch.concat(
            [
                torch.zeros((1, latents.shape[3] * latents.shape[4] // 4), dtype=latents.dtype, device=latents.device),
                torch.ones(
                    (latents.shape[2] - 1, latents.shape[3] * latents.shape[4] // 4),
                    dtype=latents.dtype,
                    device=latents.device,
                )
                * timestep,
            ]
        ).flatten()
        t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep).unsqueeze(0))
        if use_unified_sequence_parallel and dist.is_initialized() and dist.get_world_size() > 1:
            t_chunks = torch.chunk(t, get_sequence_parallel_world_size(), dim=1)
            t_chunks = [
                torch.nn.functional.pad(chunk, (0, 0, 0, t_chunks[0].shape[1] - chunk.shape[1]), value=0)
                for chunk in t_chunks
            ]
            t = t_chunks[get_sequence_parallel_rank()]
        t_mod = dit.time_projection(t).unflatten(2, (6, dit.dim))
    else:
        t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep))
        t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim))

    # Motion Controller
    if motion_bucket_id is not None and motion_controller is not None:
        t_mod = t_mod + motion_controller(motion_bucket_id).unflatten(1, (6, dit.dim))
    context = dit.text_embedding(context)

    # z_dim = H * W // (8 * 8 * 4)
    x = latents  # [B, z_dim, F // 4 + 1, H // 8, W // 8] --> [1, 16, F // 4 + 1, 60, 104]
    if dit.progress_steps_embedding == "abl_0":
        x = abl_0(x=x, dit=dit, progress_steps=progress_steps)

    # Merged cfg
    if x.shape[0] != context.shape[0]:
        x = torch.concat([x] * context.shape[0], dim=0)
    if timestep.shape[0] != context.shape[0]:
        timestep = torch.concat([timestep] * context.shape[0], dim=0)

    # print(f"x: {x.shape}")
    # Image Embedding
    # y = cat[Mask, EmbeddedImages] --> [B, 4 + z_dim, F // 4 + 1, H // 8, W // 8] --> [1, 20, F // 4 + 1, 60, 104]
    # Mask = [B, 4, F // 4, H // 8, W // 8] --> [1, 4, F // 4 + ???, 60, 104]
    # EmbeddedImages = [B, z_dim, F // 4 + 1, H // 8, W // 8]
    if y is not None and dit.require_vae_embedding:
        x = torch.cat([x, y], dim=1)  # [B, 4 + 2 * z_dim, F // 4 + 1, H // 8, W // 8] --> [1, 36, F // 4 + 1, 60, 104]
    if clip_feature is not None and dit.require_clip_embedding:
        clip_embdding = dit.img_emb(clip_feature)
        context = torch.cat([clip_embdding, context], dim=1)
    if dit.progress_steps_embedding == "abl_1":
        context = abl_1(context=context, dit=dit, progress_steps=progress_steps)

    # Add camera control
    x, (f, h, w) = dit.patchify(x, control_camera_latents_input)
    """
    c = x.shape[-1]
    print(f"x: {x.shape}") # [B, (F // 4 + 1) * H // 16 * W // 16, ??? ()]
    print(f"(f, h, w): {f}, {h}, {w}")
    if progress_steps is not None:
        progress_steps = progress_steps.to(x.device) # [B, F]
        print(f"x.device: {x.device}")
        print(f"x.dtype: {x.dtype}")
        print(f"progress_steps: {progress_steps.shape}")
        print(f"progress_steps: {progress_steps}")
        print(f"progress_steps.device: {progress_steps.device}")
        ps_shape = progress_steps.shape
        if len(ps_shape) == 2:
            B_p, F_p = ps_shape
        elif len(ps_shape) == 1:
            B_p, F_p = 1, ps_shape[0]
        else:
            raise ValueError(f"Unexpected tensor shape for progress_steps: {ps_shape}")

        progress_steps = progress_steps.view(-1)
        print(f"progress_steps: {progress_steps.shape}")
        progress_steps = dit.add_time_proj(progress_steps).to(dtype=x.dtype, device=x.device)
        print(f"progress_steps: {progress_steps.shape}")
        progress_steps = progress_steps.view(B_p, F_p, -1) # [B, F, D_add]
        print(f"progress_steps: {progress_steps.shape}    {progress_steps.dtype}")
        progress_steps = dit.add_embedding(progress_steps) # [B, ]
        print(f"progress_steps: {progress_steps.shape}")
        condition = rearrange(progress_steps, 'b f (h w c) -> b (f h w) c', h=h, w=w, c=c).contiguous().to(x)
        print(f"condition: {condition.shape}")
        x = condition + x
    """

    # Reference image
    if reference_latents is not None:
        if len(reference_latents.shape) == 5:
            reference_latents = reference_latents[:, :, 0]
        reference_latents = dit.ref_conv(reference_latents).flatten(2).transpose(1, 2)
        x = torch.concat([reference_latents, x], dim=1)
        f += 1

    freqs = (
        torch.cat(
            [
                dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
                dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
            ],
            dim=-1,
        )
        .reshape(f * h * w, 1, -1)
        .to(x.device)
    )

    # TeaCache
    if tea_cache is not None:
        tea_cache_update = tea_cache.check(dit, x, t_mod)
    else:
        tea_cache_update = False

    if vace_context is not None:
        vace_hints = vace(x, vace_context, context, t_mod, freqs)

    # blocks
    if use_unified_sequence_parallel:
        if dist.is_initialized() and dist.get_world_size() > 1:
            chunks = torch.chunk(x, get_sequence_parallel_world_size(), dim=1)
            pad_shape = chunks[0].shape[1] - chunks[-1].shape[1]
            chunks = [
                torch.nn.functional.pad(chunk, (0, 0, 0, chunks[0].shape[1] - chunk.shape[1]), value=0)
                for chunk in chunks
            ]
            x = chunks[get_sequence_parallel_rank()]
    if tea_cache_update:
        x = tea_cache.update(x)
    else:

        def create_custom_forward(module):
            def custom_forward(*inputs):
                return module(*inputs)

            return custom_forward

        for block_id, block in enumerate(dit.blocks):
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
            elif use_gradient_checkpointing:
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
            if vace_context is not None and block_id in vace.vace_layers_mapping:
                current_vace_hint = vace_hints[vace.vace_layers_mapping[block_id]]
                if use_unified_sequence_parallel and dist.is_initialized() and dist.get_world_size() > 1:
                    current_vace_hint = torch.chunk(current_vace_hint, get_sequence_parallel_world_size(), dim=1)[
                        get_sequence_parallel_rank()
                    ]
                    current_vace_hint = torch.nn.functional.pad(
                        current_vace_hint, (0, 0, 0, chunks[0].shape[1] - current_vace_hint.shape[1]), value=0
                    )
                x = x + current_vace_hint * vace_scale
        if tea_cache is not None:
            tea_cache.store(x)

    x = dit.head(x, t)
    if use_unified_sequence_parallel:
        if dist.is_initialized() and dist.get_world_size() > 1:
            x = get_sp_group().all_gather(x, dim=1)
            x = x[:, :-pad_shape] if pad_shape > 0 else x
    # Remove reference latents
    if reference_latents is not None:
        x = x[:, reference_latents.shape[1] :]
        f -= 1
    x = dit.unpatchify(x, (f, h, w))
    return x
