"""ComfyUI integration: model loading, model-management lifecycle and execution."""

from __future__ import annotations

import logging
import math
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from . import config as cfg
from .direct import DirectGrid, DirectRestorer, plan_grid
from .loader import BundleInfo, inspect_checkpoint, load_transformer_state_dict, validate_tables
from .memory import (
    TileMemoryEstimate,
    auto_tile_batch,
    choose_accumulation_device,
    format_bytes,
    is_host_alloc_failure,
    is_oom,
    max_active_accumulators,
    tile_io_bytes,
    transformer_tile_bytes,
)
from .model import KandinskyImageSRTransformer, build_rope, comfy_attention, comfy_operations
from .pipeline import RunOptions, RunStats, TiledRestorer
from .resize import MAX_OUTPUT_SCALE, resize_rgb, target_size, validate_output_scale
from .resolution import (
    RESOLUTION_MODES,
    ResolutionPlan,
    describe_plan,
    describe_size,
    plan_resolution,
    resolve_target,
)
from .tiling import make_grid
from .vae import ImageSRVAE, validate_imagesr_vae

logger = logging.getLogger(__name__)

RESTORATION_MODES = ("calibrated", "direct_fractional")
RECONSTRUCTIONS = ("latent", "residual")
WEIGHT_DTYPES = ("default", "bf16", "fp32")
VAE_DTYPES = ("default", "bf16", "fp32")
ACCUMULATION_MODES = ("auto", "cpu", "gpu")
_DTYPE_NAMES = {"bf16": torch.bfloat16, "fp32": torch.float32}


@dataclass
class KandinskySRModel:
    """Loaded ImageSR transformer under ComfyUI model management.

    The VAE is not part of this object: a FLUX.1 VAE from ComfyUI's Load VAE node is
    passed to :func:`upscale`. For the official bundle, its bundled VAE is loaded
    lazily on first use when no VAE is connected.
    """

    name: str
    bundle: BundleInfo
    transformer: KandinskyImageSRTransformer
    patcher: object  # comfy.model_patcher.ModelPatcher
    weight_dtype: torch.dtype
    vae_dtype_choice: str = "default"
    _bundled_vae: object = field(default=None, repr=False)

    @property
    def config(self) -> cfg.TransformerConfig:
        return self.bundle.transformer_config

    @property
    def has_bundled_vae(self) -> bool:
        return self.bundle.vae_path is not None

    def bundled_vae(self) -> object:
        """The bundle's own VAE (``comfy.sd.VAE``), loaded on first use."""
        if self.bundle.vae_path is None:
            raise ValueError(
                "this Kandinsky ImageSR checkpoint has no bundled VAE: connect the FLUX.1 VAE "
                "(ae.safetensors from a Load VAE node) to the upscale node's vae input"
            )
        if self._bundled_vae is None:
            import comfy.model_management as mm

            self._bundled_vae = _load_vae(self.bundle, _resolve_vae_dtype(self.vae_dtype_choice, mm.vae_device()))
        return self._bundled_vae

    def __repr__(self) -> str:
        return f"KandinskySRModel({self.name!r}, {self.bundle.kind}, weights={self.weight_dtype})"


def _resolve_weight_dtype(choice: str, device: torch.device, params: int) -> torch.dtype:
    import comfy.model_management as mm

    if choice in _DTYPE_NAMES:
        return _DTYPE_NAMES[choice]
    if choice != "default":
        raise ValueError(f"weight_dtype must be one of {WEIGHT_DTYPES}, got {choice!r}")
    dtype = mm.unet_dtype(device, model_params=params, supported_dtypes=[torch.bfloat16, torch.float32])
    if dtype not in (torch.bfloat16, torch.float32):
        # A global --fp16-unet/--fp8-*-unet flag selected a precision this model is not
        # qualified for; fall back to the best supported one.
        fallback = torch.bfloat16 if mm.should_use_bf16(device, model_params=params) else torch.float32
        logger.warning("Kandinsky ImageSR: global UNet dtype %s is unsupported, using %s", dtype, fallback)
        dtype = fallback
    return dtype


def _resolve_vae_dtype(choice: str, device: torch.device) -> torch.dtype | None:
    if choice in _DTYPE_NAMES:
        return _DTYPE_NAMES[choice]
    if choice != "default":
        raise ValueError(f"vae_dtype must be one of {VAE_DTYPES}, got {choice!r}")
    import comfy.model_management as mm

    dtype = mm.vae_dtype(device, [torch.bfloat16, torch.float32])
    if dtype not in (torch.bfloat16, torch.float32):
        logger.warning("Kandinsky ImageSR: global VAE dtype %s is unsupported, using float32", dtype)
        dtype = torch.float32
    return dtype


def _load_vae(bundle: BundleInfo, dtype: torch.dtype) -> object:
    import comfy.diffusers_convert
    import comfy.model_management as mm
    import comfy.sd
    from safetensors.torch import load_file

    state = load_file(str(bundle.vae_path), device="cpu")
    expected = set(comfy.diffusers_convert.convert_vae_state_dict(dict(state)).keys())
    vae = comfy.sd.VAE(sd=state, dtype=dtype, device=mm.vae_device())
    del state
    model_keys = set(vae.first_stage_model.state_dict().keys())
    missing = sorted(model_keys - expected)
    if missing or vae.latent_channels != cfg.LATENT_CHANNELS:
        raise cfg.BundleError(f"VAE is not a FLUX autoencoder; missing weights: {missing[:5]}")
    validate_imagesr_vae(vae)
    return vae


def load_model(
    path: str | Path,
    name: str,
    weight_dtype: str = "default",
    vae_dtype: str = "default",
    patcher: str = "standard",
) -> KandinskySRModel:
    """Load a single-file checkpoint or an official bundle directory.

    ``vae_dtype`` applies to the bundled VAE of an official bundle (loaded lazily).
    ``patcher="dynamic"`` selects ComfyUI's dynamic-VRAM ``ModelPatcherDynamic``; it
    is not exposed in the nodes and exists for qualification on supported GPUs.
    """
    import comfy.model_management as mm
    import comfy.model_patcher

    bundle = inspect_checkpoint(path)
    config = bundle.transformer_config
    load_device = mm.get_torch_device()
    offload_device = mm.unet_offload_device()
    params = sum(int(torch.Size(info.shape).numel()) for info in bundle.tensors.values())
    dtype = _resolve_weight_dtype(weight_dtype, load_device, params)
    if vae_dtype not in VAE_DTYPES:
        raise ValueError(f"vae_dtype must be one of {VAE_DTYPES}, got {vae_dtype!r}")

    with torch.device("meta"):
        model = KandinskyImageSRTransformer(
            config, dtype=dtype, operations=comfy_operations(), attention=comfy_attention
        )
    # In BF16 mode the reference computes the modulation projections from BF16 copies
    # of their FP32 weights (autocast rounds weight and bias on every call). Storing
    # that same rounding once gives identical results and saves ~1.2 GB; FP32 mode
    # keeps them in FP32. The baked tables always stay FP32.
    state = load_transformer_state_dict(bundle, dtype, modulation_dtype=dtype)
    validate_tables(state, config)
    result = model.load_state_dict(state, strict=True, assign=True)
    if result.missing_keys or result.unexpected_keys:  # strict=True raises; kept as a guard
        raise cfg.BundleError(f"transformer weight mismatch: {result}")
    del state
    model.requires_grad_(False)
    model.eval()
    leftovers = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if leftovers:
        raise cfg.BundleError(f"transformer tensors were not loaded: {leftovers[:5]}")
    if hasattr(mm, "archive_model_dtypes"):
        mm.archive_model_dtypes(model)
    if patcher == "standard":
        model_patcher = comfy.model_patcher.ModelPatcher(model, load_device=load_device, offload_device=offload_device)
    elif patcher == "dynamic":
        dynamic = getattr(comfy.model_patcher, "ModelPatcherDynamic", None)
        try:
            import comfy.memory_management as memory_management
        except ImportError:  # ComfyUI releases without dynamic VRAM
            memory_management = None
        if dynamic is None or not getattr(memory_management, "aimdo_enabled", False):
            raise RuntimeError("dynamic VRAM is not available in this ComfyUI installation")
        model_patcher = dynamic(model, load_device=load_device, offload_device=offload_device)
    else:
        raise ValueError(f"patcher must be 'standard' or 'dynamic', got {patcher!r}")

    logger.info("Kandinsky ImageSR loaded %s (%s): transformer %s on %s", name, bundle.kind, dtype, load_device)
    return KandinskySRModel(name, bundle, model, model_patcher, dtype, vae_dtype)


def resolve_vae(model: KandinskySRModel, vae: object | None) -> object:
    """The VAE to use: a connected one (validated) or the bundle's own."""
    if vae is None:
        return model.bundled_vae()
    validate_imagesr_vae(vae)
    return vae


class _ComfyBackend:
    def __init__(self, model: KandinskySRModel, vae: object, rope: torch.Tensor) -> None:
        self.model = model
        self.compute_device = model.patcher.load_device
        self.rope = rope
        # Reads the shared VAE's model, device and dtype; never changes them.
        self.vae = ImageSRVAE(vae.first_stage_model, model.bundle.vae_scaling_factor, vae.device, vae.vae_dtype)

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.vae.encode(pixels)

    def transform(self, latents: torch.Tensor, timestep_index: int) -> torch.Tensor:
        return self.model.transformer(latents.to(self.compute_device), timestep_index, rope=self.rope)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return self.vae.decode(latents)


def estimate_tile_memory(model: KandinskySRModel, vae: object) -> TileMemoryEstimate:
    c = model.config
    t, s = c.tile_size, c.baked_latent_size
    return TileMemoryEstimate(
        vae_encode=int(vae.memory_used_encode((1, 3, t, t), vae.vae_dtype)),
        vae_decode=int(vae.memory_used_decode((1, c.out_visual_dim, s, s), vae.vae_dtype)),
        transformer=transformer_tile_bytes(c.num_tokens, c.model_dim, c.ff_dim, c.num_heads, model.weight_dtype),
        io=tile_io_bytes(t, s, c.in_visual_dim),
    )


def validate_image(image: torch.Tensor) -> None:
    if not isinstance(image, torch.Tensor) or image.ndim != 4:
        raise ValueError("image must be a ComfyUI IMAGE tensor shaped (batch, height, width, channels)")
    if image.shape[-1] not in (3, 4):
        raise ValueError(f"image must have 3 (RGB) or 4 (RGBA) channels, got {image.shape[-1]}")
    if image.shape[0] < 1 or image.shape[1] < 1 or image.shape[2] < 1:
        raise ValueError(f"image is empty: {tuple(image.shape)}")
    if not image.is_floating_point():
        raise ValueError(f"image must be a floating point tensor, got {image.dtype}")
    if not bool(torch.isfinite(image).all()):
        raise ValueError("image contains NaN or infinite values")


def upscale(
    model: KandinskySRModel,
    image: torch.Tensor,
    upscale_factor: int,
    creativity: int,
    overlap: float = cfg.DEFAULT_OVERLAP,
    tile_batch_size: int = 0,
    accumulation_device: str = "auto",
    vae: object | None = None,
    output_scale: float = 0.0,
    restoration_mode: str = "calibrated",
    correction_strength: float = 1.0,
    reconstruction: str = "latent",
    resolution_mode: str = "scale_factor",
    target_megapixels: float = 4.0,
    target_edge: int = 2048,
    target_width: int = 2048,
    target_height: int = 2048,
    fit_mode: str = "pad",
    oversized_input_policy: str = "downsample",
    at_target_policy: str = "passthrough",
    large_upscale_policy: str = "error",
) -> tuple[torch.Tensor, RunStats]:
    """Super-resolve a ComfyUI IMAGE batch. ``tile_batch_size=0`` selects automatically.

    ``vae`` is a FLUX.1 ``comfy.sd.VAE`` (e.g. from Load VAE); without it the
    official bundle's own VAE is used. ``upscale_factor`` is the native
    restoration scale (2 or 4). ``output_scale`` 0 returns the native size;
    otherwise the restored image is resized to ``round_half_up(input *
    output_scale)`` (see :mod:`.resize`), with ``1 <= output_scale <=
    upscale_factor``.

    ``restoration_mode="direct_fractional"`` instead restores directly at the
    requested size (``1 <= output_scale <= 4``; see :mod:`.direct`), using the
    timesteps of the ``upscale_factor`` calibration family. Exactly the family's
    native size uses the native grid.

    ``correction_strength`` scales the flow update, ``z - s * t * v``, while the
    transformer stays conditioned on ``t``; 0 skips the transformer (VAE round
    trip only). ``reconstruction="residual"`` returns ``tile + decode(z_sr) -
    decode(z_lq)`` (an extra VAE decode per tile) instead of ``decode(z_sr)``; with
    strength 0 that is the sampled input itself, returned without VAE work.

    ``resolution_mode`` other than ``"scale_factor"`` derives the output size from
    the input instead of ``output_scale`` (which is then ignored), using only the
    settings of the selected mode and the policy that applies to the input (see
    :mod:`.resolution`): ``target_megapixels``, ``target_longest_edge``,
    ``target_shortest_edge`` (``target_edge``) or ``target_dimensions``
    (``target_width``, ``target_height``, ``fit_mode``), with
    ``oversized_input_policy``, ``at_target_policy`` and ``large_upscale_policy``.
    """
    import comfy.model_management as mm

    validate_image(image)
    timestep = cfg.resolve_timestep(upscale_factor, creativity)
    index = model.config.timestep_index(timestep)
    if restoration_mode not in RESTORATION_MODES:
        raise ValueError(f"restoration_mode must be one of {RESTORATION_MODES}, got {restoration_mode!r}")
    if reconstruction not in RECONSTRUCTIONS:
        raise ValueError(f"reconstruction must be one of {RECONSTRUCTIONS}, got {reconstruction!r}")
    strength = validate_correction_strength(correction_strength)
    direct = restoration_mode == "direct_fractional"
    if resolution_mode not in RESOLUTION_MODES:
        raise ValueError(f"resolution_mode must be one of {RESOLUTION_MODES}, got {resolution_mode!r}")
    targeted = resolution_mode != "scale_factor"
    if not targeted:
        scale = validate_output_scale(output_scale, upscale_factor, MAX_OUTPUT_SCALE if direct else None)
    if isinstance(tile_batch_size, bool) or not isinstance(tile_batch_size, int) or tile_batch_size < 0:
        raise ValueError(f"tile_batch_size must be 0 (auto) or a positive integer, got {tile_batch_size!r}")
    if accumulation_device not in ACCUMULATION_MODES:
        raise ValueError(f"accumulation_device must be one of {ACCUMULATION_MODES}, got {accumulation_device!r}")
    restoration = _Restoration(
        direct=direct,
        family=upscale_factor,
        creativity=creativity,
        timestep=timestep,
        index=index,
        strength=strength,
        reconstruction=reconstruction,
        overlap=overlap,
        tile_batch_size=tile_batch_size,
        accumulation_device=accumulation_device,
    )
    if targeted:
        batch, height, width, _ = image.shape
        geometry = resolve_target(
            height,
            width,
            resolution_mode,
            target_megapixels=target_megapixels,
            target_edge=target_edge,
            target_width=target_width,
            target_height=target_height,
            fit_mode=fit_mode,
        )
        plan = plan_resolution(
            geometry,
            restoration_mode=restoration_mode,
            family=upscale_factor,
            oversized_input_policy=oversized_input_policy,
            at_target_policy=at_target_policy,
            large_upscale_policy=large_upscale_policy,
        )
        return _execute_plan(model, image, vae, plan, restoration)

    batch, height, width, channels = image.shape
    alpha = image[..., 3:4] if channels == 4 else None
    rgb = image[..., :3]
    final_size = target_size(height, width, scale, upscale_factor)
    if direct:
        grid = plan_grid(height, width, final_size, upscale_factor, model.config.tile_size, overlap)
    else:
        grid = make_grid(height, width, upscale_factor, model.config.tile_size, overlap)
    # Exactly the restored size (also when a fractional scale rounds to it): no resize at all.
    resize = final_size != (grid.out_height, grid.out_width)

    vae = resolve_vae(model, vae)
    if resize:
        final = f"final output {final_size[1]}x{final_size[0]} ({scale.normalize()}x, antialiased bicubic resize)"
    else:
        final = "no final resize"
    output, stats = _run_restoration(
        model,
        vae,
        rgb,
        grid,
        restoration,
        post_bytes=resize_working_bytes(batch, grid, final_size, channels) if resize else 0,
        scale_text=f"{scale.normalize()}x" if isinstance(grid, DirectGrid) else "",
        final_text=final,
    )
    if resize:
        stats.resampling.append(f"final resize to {describe_size(final_size)} (antialiased bicubic)")

    out_dtype = mm.intermediate_dtype() if hasattr(mm, "intermediate_dtype") else torch.float32
    stats.output_size = final_size
    if resize:

        def assemble(native: torch.Tensor) -> torch.Tensor:
            return _finish_resized(native, alpha, final_size, out_dtype, mm.throw_exception_if_processing_interrupted)

    else:

        def assemble(native: torch.Tensor) -> torch.Tensor:
            return _finish_output(native, alpha, grid, out_dtype)

    def on_fallback() -> None:
        stats.assembly_fallback = True
        mm.soft_empty_cache()

    try:
        if resize:
            mm.throw_exception_if_processing_interrupted()
        final = assemble_output(output, assemble, final_size, on_oom=on_fallback)
    except BaseException as error:
        # The propagated traceback keeps this frame alive: release the native
        # restoration here, and the locals of the finished assembly frames.
        output = None
        traceback.clear_frames(error.__traceback__)
        raise
    return final, stats


@dataclass(frozen=True)
class _Restoration:
    """Validated restoration settings shared by every restoration stage."""

    family: int
    creativity: int
    timestep: float
    index: int
    strength: float
    reconstruction: str
    overlap: float
    tile_batch_size: int
    accumulation_device: str
    direct: bool = False


def _restoration_text(settings: _Restoration) -> str:
    mode = "direct fractional restoration" if settings.direct else "calibrated restoration"
    return (
        f"{mode} ({settings.family}x calibration family, creativity {settings.creativity}, correction strength "
        f"{settings.strength:g}, {settings.reconstruction} reconstruction)"
    )


def _execute_plan(
    model: KandinskySRModel, image: torch.Tensor, vae: object | None, plan: ResolutionPlan, settings: _Restoration
) -> tuple[torch.Tensor, RunStats]:
    """Run a target-resolution plan: bypass, conventional resize or one restoration stage, then the canvas.

    Branches without a restoration load and run no model (the VAE is not even
    resolved); a passthrough without a canvas operation returns ``image`` itself.
    """
    import comfy.model_management as mm

    geometry = plan.geometry
    interrupt = mm.throw_exception_if_processing_interrupted
    logger.info("Kandinsky ImageSR: %s", describe_plan(plan, _restoration_text(settings)))
    canvas = geometry.canvas_size
    batch, height, width, channels = image.shape
    if plan.branch == "keep_original" or (plan.branch == "passthrough" and plan.crop_after is None and not plan.pad):
        stats = RunStats(
            resolution_mode=geometry.mode, target_size=canvas, plan_branch=plan.branch, model_bypassed=True
        )
        stats.output_size = (height, width)
        return image, stats

    alpha = image[..., 3:4] if channels == 4 else None
    rgb = image[..., :3]
    out_dtype = mm.intermediate_dtype() if hasattr(mm, "intermediate_dtype") else torch.float32
    description = "assemble the output"

    if plan.restore is None:
        stats = RunStats(
            resolution_mode=geometry.mode, target_size=canvas, plan_branch=plan.branch, model_bypassed=True
        )
        resize_to = plan.reduce_to
        if resize_to is not None:
            stats.resampling.append(
                f"resize {describe_size((height, width))} -> {describe_size(resize_to)} (antialiased bicubic)"
            )
        # passthrough keeps the input's values and dtype; a resize produces the usual output dtype
        dtype = image.dtype if resize_to is None else out_dtype

        def assemble_bypass(source: torch.Tensor) -> torch.Tensor:
            # passthrough keeps alpha as it is; a resize always resamples (and clamps) it
            return _compose(source, alpha, geometry, resize_to, dtype, interrupt, normalize_alpha=False)

        def on_bypass_fallback() -> None:
            stats.assembly_fallback = True
            mm.soft_empty_cache()

        interrupt()
        final = assemble_output(rgb, assemble_bypass, canvas, on_oom=on_bypass_fallback, description=description)
        stats.output_size = canvas
        return final, stats

    vae = resolve_vae(model, vae)
    stage = plan.restore
    # The restored RGB batch already is the final image: no alpha, resize, crop or
    # padding. It is returned as it is (dtype conversion only), like the
    # scale_factor path, instead of being copied into a new canvas.
    direct_output = alpha is None and plan.resize_to is None and plan.crop_after is None and not plan.pad
    resampling = []
    source = rgb
    try:
        if plan.reduce_to is not None:
            interrupt()
            source = _reduce_input(rgb, plan.reduce_to, interrupt)
            resampling.append(
                f"reduce {describe_size((height, width))} -> {describe_size(plan.reduce_to)} (antialiased bicubic, "
                "before restoration)"
            )
        if plan.crop_before is not None:
            top, left, crop_h, crop_w = plan.crop_before
            source = source[:, top : top + crop_h, left : left + crop_w]
        if tuple(source.shape[1:3]) != stage.source:
            raise RuntimeError(f"internal error: restoration input {tuple(source.shape[1:3])} != {stage.source}")
        grid = _stage_grid(model, stage, settings)
        output, stats = _run_restoration(
            model,
            vae,
            source,
            grid,
            settings,
            post_bytes=0 if direct_output else _target_post_bytes(batch, grid, plan, channels),
            scale_text=_direct_scale_text(grid),
            final_text=_after_restoration_text(plan),
        )
    except BaseException as error:
        source = None  # the traceback keeps this frame alive: release the reduced input
        traceback.clear_frames(error.__traceback__)
        raise
    source = None
    stats.resolution_mode, stats.target_size, stats.plan_branch = geometry.mode, canvas, plan.branch
    stats.resampling[:0] = resampling
    resize_to = plan.resize_to
    if resize_to is not None:
        kind = "bicubic enlargement beyond the restoration range" if plan.branch == "restore_then_resize" else "resize"
        stats.resampling.append(
            f"{kind} {describe_size(stats.restoration_size)} -> {describe_size(resize_to)} (antialiased bicubic)"
        )

    if direct_output and tuple(output.shape[1:3]) != canvas:
        raise RuntimeError(f"internal error: restored {tuple(output.shape[1:3])} for a {canvas} target")

    def assemble(native: torch.Tensor) -> torch.Tensor:
        if direct_output:
            return _finish_output(native, None, grid, out_dtype)
        # restored images get the alpha treatment of the scale_factor path: resampled and clamped
        return _compose(native, alpha, geometry, resize_to, out_dtype, interrupt, normalize_alpha=True)

    def on_fallback() -> None:
        stats.assembly_fallback = True
        mm.soft_empty_cache()

    try:
        interrupt()
        final = assemble_output(output, assemble, canvas, on_oom=on_fallback, description=description)
    except BaseException as error:
        output = None  # release the restoration (see upscale)
        traceback.clear_frames(error.__traceback__)
        raise
    stats.output_size = canvas
    return final, stats


def _stage_grid(model: KandinskySRModel, stage, settings: _Restoration):
    (height, width), tile = stage.source, model.config.tile_size
    if settings.direct:
        return plan_grid(
            height, width, stage.output, settings.family, tile, settings.overlap, stage.virtual, stage.offset
        )
    if stage.output != (settings.family * height, settings.family * width):
        raise RuntimeError(f"internal error: calibrated stage {stage} is not a native restoration")
    return make_grid(height, width, settings.family, tile, settings.overlap)


def _direct_scale_text(grid) -> str:
    if not isinstance(grid, DirectGrid):
        return ""
    sy, sx = grid.virtual_height / grid.height, grid.virtual_width / grid.width
    text = f"{sx:.4f}x" if f"{sx:.4f}" == f"{sy:.4f}" else f"{sx:.4f}x horizontal, {sy:.4f}x vertical"
    if (grid.virtual_height, grid.virtual_width) != (grid.out_height, grid.out_width):
        text += (
            f", {grid.out_width}x{grid.out_height} window at x={grid.offset_left}, y={grid.offset_top} of "
            f"{grid.virtual_width}x{grid.virtual_height}"
        )
    return text


def _after_restoration_text(plan: ResolutionPlan) -> str:
    steps = []
    if plan.resize_to is not None:
        kind = "bicubic enlargement (not generative)" if plan.branch == "restore_then_resize" else "antialiased resize"
        steps.append(f"{kind} to {describe_size(plan.resize_to)}")
    if plan.crop_after is not None:
        steps.append(f"crop to {describe_size(plan.geometry.canvas_size)}")
    if plan.pad:
        steps.append(f"pad to {describe_size(plan.geometry.canvas_size)}")
    return "then " + ", ".join(steps) if steps else "no final resize"


def _target_post_bytes(batch: int, grid, plan: ResolutionPlan, channels: int) -> int:
    """Device memory of the canvas assembly beyond the restored output (FP32 bound).

    The canvas batch, plus the larger of the per-image resize working set (NCHW
    copy, separable intermediate, resized image) or the alpha batch (copy and
    resized copy at the content size).
    """
    canvas_h, canvas_w = plan.geometry.canvas_size
    content_h, content_w = plan.geometry.content_size
    canvas = batch * canvas_h * canvas_w * channels * 4
    per_image = 0
    if plan.resize_to is not None:
        rh, rw = plan.resize_to
        per_image = 3 * 4 * (grid.out_height * grid.out_width + grid.out_height * rw + rh * rw)
    alpha = 2 * batch * content_h * content_w * 4 if channels == 4 else 0
    return canvas + max(per_image, alpha)


def _reduce_input(rgb: torch.Tensor, size: tuple[int, int], interrupt) -> torch.Tensor:
    """Antialiased bicubic reduction of the RGB batch to ``size`` (FP32), image by image.

    Runs where the input lives; out of device memory, it is repeated in system memory.
    """
    import comfy.model_management as mm

    def reduce(source: torch.Tensor) -> torch.Tensor:
        out = torch.empty(source.shape[0], *size, 3, dtype=torch.float32, device=source.device)
        for index in range(source.shape[0]):
            interrupt()
            out[index].copy_(resize_rgb(source[index : index + 1], size)[0])
        return out

    return assemble_output(
        rgb, reduce, size, on_oom=mm.soft_empty_cache, description="reduce the input before restoration"
    )


def _resize_alpha(alpha: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """BHWC alpha resized bilinearly to ``size`` (antialiased when a side shrinks), clamped, FP32."""
    reduce = size[0] < alpha.shape[1] or size[1] < alpha.shape[2]
    source = alpha.movedim(-1, 1).to(torch.float32)
    resized = F.interpolate(source, size=size, mode="bilinear", align_corners=False, antialias=reduce)
    return resized.clamp_(0.0, 1.0).movedim(1, -1)


def _place(dst: torch.Tensor, src: torch.Tensor, geometry) -> None:
    """Copy the content-space image ``src`` ``(h, w, c)`` into the canvas image ``dst``.

    ``src`` already of canvas size is copied; otherwise the crop window is taken
    from it, or it is placed at the padding offset.
    """
    if src.shape[:2] == dst.shape[:2]:
        dst.copy_(src)
        return
    top, left = geometry.offset
    if geometry.fit == "crop":
        window = src[top : top + dst.shape[0], left : left + dst.shape[1]]
        if window.shape[:2] != dst.shape[:2]:
            raise RuntimeError(f"internal error: crop window {tuple(window.shape)} for a {tuple(dst.shape)} canvas")
        dst.copy_(window)
    elif geometry.fit == "pad":
        target = dst[top : top + src.shape[0], left : left + src.shape[1]]
        if target.shape[:2] != src.shape[:2]:
            raise RuntimeError(f"internal error: {tuple(src.shape)} content does not fit {tuple(dst.shape)}")
        target.copy_(src)
    else:
        raise RuntimeError(f"internal error: {tuple(src.shape)} image for a {tuple(dst.shape)} canvas")


def _compose(
    rgb: torch.Tensor,
    alpha: torch.Tensor | None,
    geometry,
    resize_to: tuple[int, int] | None,
    dtype: torch.dtype,
    interrupt,
    normalize_alpha: bool,
) -> torch.Tensor:
    """The final canvas from an RGB batch: optional resize, then crop or pad, then alpha.

    Works on ``rgb``'s device (so an out-of-memory retry in system memory does no
    accelerator work). Alpha is resized bilinearly from the original to the
    content size and clamped to [0, 1] (as on the scale_factor path), then cropped
    or padded like the image; the padding border is zero (transparent). Without
    ``normalize_alpha`` (passthrough) alpha of the content size is copied unchanged.
    For ``crop``, alpha is resized to the whole content (cover) size before the
    window is taken.
    """
    device = rgb.device
    canvas_h, canvas_w = geometry.canvas_size
    channels = 3 if alpha is None else 4
    pad = geometry.fit == "pad" and geometry.content_size != geometry.canvas_size
    allocate = torch.zeros if pad else torch.empty
    canvas = allocate(rgb.shape[0], canvas_h, canvas_w, channels, dtype=dtype, device=device)
    for index in range(rgb.shape[0]):
        interrupt()
        image = rgb[index] if resize_to is None else resize_rgb(rgb[index : index + 1], resize_to)[0]
        _place(canvas[index, ..., :3], image, geometry)
        del image
    if alpha is not None:
        source = alpha.to(device)
        if normalize_alpha or tuple(source.shape[1:3]) != geometry.content_size:
            source = _resize_alpha(source, geometry.content_size)
        for index in range(rgb.shape[0]):
            _place(canvas[index, ..., 3:], source[index], geometry)
        del source
    return canvas


def _run_restoration(
    model: KandinskySRModel,
    vae: object,
    rgb: torch.Tensor,
    grid,
    settings: _Restoration,
    *,
    post_bytes: int,
    scale_text: str,
    final_text: str,
) -> tuple[torch.Tensor, RunStats]:
    """Restore the RGB batch ``rgb`` on ``grid``: the FP32 output on ComfyUI's intermediate device and the stats.

    ``post_bytes`` is the device memory needed next to a device-resident output
    after the restoration (final resize, canvas); ``scale_text`` describes a
    direct restoration's scale and ``final_text`` what follows the restoration.
    """
    import comfy.model_management as mm
    import comfy.utils

    upscale_factor, creativity, timestep = settings.family, settings.creativity, settings.timestep
    strength, reconstruction = settings.strength, settings.reconstruction
    tile_batch_size, accumulation_device = settings.tile_batch_size, settings.accumulation_device
    batch, height, width = rgb.shape[:3]
    total_tiles = batch * grid.num_tiles
    estimate = estimate_tile_memory(model, vae)
    per_tile = estimate.per_tile
    if isinstance(grid, DirectGrid):
        per_tile += grid.sample_bytes()
    if reconstruction == "residual":
        per_tile += 2 * 3 * 4 * grid.tile_size**2  # sampled tile and second decode kept together
    acc_bytes = grid.accumulation_bytes()

    def live_accumulator_bytes(tiles: int) -> int:
        return max_active_accumulators(tiles, grid.num_tiles, batch) * acc_bytes

    device = model.patcher.load_device
    intermediate = mm.intermediate_device()
    # The FP32 RGB output lives on ComfyUI's intermediate device for the whole run
    # (on the GPU with --gpu-only), next to the tile working memory.
    on_device = device.type != "cpu" and _same_device(intermediate, device)
    output_bytes = output_buffer_bytes(batch, grid) if on_device else 0
    # The final resize runs after the tile working memory is released, next to the
    # native output: reserve whichever phase needs more.
    resize_bytes = post_bytes if on_device else 0

    # Reserve working memory only for tiles that can actually run in one batch.
    requested = min(tile_batch_size, total_tiles) if tile_batch_size > 0 else 1
    gpu_acc = live_accumulator_bytes(requested) if accumulation_device == "gpu" else 0
    working = max(requested * per_tile + gpu_acc, resize_bytes)
    # With no correction the transformer is never evaluated, so it is not loaded; residual
    # reconstruction without correction returns the sampled input and needs no VAE either.
    passthrough = strength == 0.0 and reconstruction == "residual"
    patchers = [] if passthrough else [vae.patcher] if strength == 0.0 else [model.patcher, vae.patcher]
    mm.load_models_gpu(patchers, memory_required=working + output_bytes)

    reserved = mm.extra_reserved_memory() if hasattr(mm, "extra_reserved_memory") else 0
    free = mm.get_free_memory(device) - output_bytes if device.type != "cpu" else 0
    if tile_batch_size > 0:
        batch_size = requested
    elif device.type == "cpu":
        batch_size = 1
    else:
        extra = live_accumulator_bytes if accumulation_device == "gpu" else None
        batch_size = auto_tile_batch(free, reserved, per_tile, total_tiles, extra_bytes=extra)
    acc_device = choose_accumulation_device(
        accumulation_device, device, live_accumulator_bytes(batch_size), free - reserved - batch_size * per_tile
    )
    correction = (
        f"correction strength {strength:g}, applied flow coefficient {strength * timestep:g}"
        + (", residual reconstruction" if reconstruction == "residual" else "")
        + (
            " (sampled input returned unchanged; no VAE or transformer evaluation)"
            if passthrough
            else " (no transformer evaluation)"
            if strength == 0.0
            else ""
        )
    )
    if isinstance(grid, DirectGrid):
        restoration = (
            f"direct fractional restoration at {scale_text} (uncalibrated; {upscale_factor}x calibration "
            f"family, creativity {creativity}, conditioning timestep {timestep}, {correction})"
        )
    else:
        restoration = (
            f"native restoration ({upscale_factor}x, creativity {creativity}, t={timestep}"
            + ("" if strength == 1.0 and reconstruction == "latent" else f", {correction}")
            + ")"
        )
    logger.info(
        "Kandinsky ImageSR: %d image(s) %dx%d -> %dx%d %s, %s; "
        "%d tiles (%dx%d grid), tile batch %d (~%s per tile), accumulator %s on %s",
        batch,
        width,
        height,
        grid.out_width,
        grid.out_height,
        restoration,
        final_text,
        total_tiles,
        grid.cols,
        grid.rows,
        batch_size,
        format_bytes(per_tile),
        format_bytes(acc_bytes),
        acc_device,
    )

    pbar = comfy.utils.ProgressBar(total_tiles)
    options = RunOptions(
        timestep=timestep,
        timestep_index=settings.index,
        tile_batch_size=batch_size,
        accumulation_device=acc_device,
        output_device=intermediate,
        interrupt=mm.throw_exception_if_processing_interrupted,
        progress=pbar.update,
        on_oom=lambda _size: mm.soft_empty_cache(),
        correction_strength=strength,
        residual=reconstruction == "residual",
    )
    rope = build_rope(model.config, device)
    try:
        with torch.no_grad():
            restorer = DirectRestorer if isinstance(grid, DirectGrid) else TiledRestorer
            output, stats = restorer(_ComfyBackend(model, vae, rope), grid).run(rgb, options)
    finally:
        del rope
    stats.restoration_size = (grid.out_height, grid.out_width)
    return output, stats


def validate_correction_strength(value: object) -> float:
    """A finite number in [0, 1]; nothing is clamped."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"correction_strength must be a number, got {type(value).__name__} {value!r}")
    strength = float(value)
    if not math.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise ValueError(f"correction_strength must lie in [0, 1], got {value!r}")
    return strength


def _same_device(a: torch.device, b: torch.device) -> bool:
    a, b = torch.device(a), torch.device(b)
    if a.type != b.type:
        return False
    if a.type == "cpu":
        return True
    current = torch.cuda.current_device() if a.type == "cuda" and torch.cuda.is_available() else 0
    return (current if a.index is None else a.index) == (current if b.index is None else b.index)


def output_buffer_bytes(batch: int, grid) -> int:
    """FP32 RGB output batch."""
    return batch * grid.out_height * grid.out_width * 3 * 4


class OutputAssemblyError(RuntimeError):
    """The restored image could not be assembled into the final output (out of memory)."""


def _out_of_memory(error: BaseException) -> bool:
    return is_oom(error) or is_host_alloc_failure(error)


def assemble_output(
    output: torch.Tensor, assemble, size: tuple[int, int], on_oom=None, description: str | None = None
) -> torch.Tensor:
    """``assemble(output)``; on out-of-memory on an accelerator, again in system memory.

    The native restoration is never rerun: only the assembly step (alpha, final
    resize, dtype conversion) is retried, from the already restored ``output``,
    which is moved to system memory as part of the retry. ``assemble`` must do
    all its work on ``output``'s device. Errors other than running out of device
    or system memory propagate unchanged.
    """
    images = output.shape[0]
    failure = None
    try:
        return assemble(output)
    except Exception as error:
        if not _out_of_memory(error):
            raise
        traceback.clear_frames(error.__traceback__)
        failure = error if output.device.type == "cpu" else None
    if failure is None:  # outside the except block, so the failed attempt's tensors are released
        logger.warning("Kandinsky ImageSR: out of memory while assembling the output; finishing in system memory")
        if on_oom is not None:
            on_oom()
        try:
            output = output.cpu()
            return assemble(output)
        except Exception as error:
            if not _out_of_memory(error):
                raise
            traceback.clear_frames(error.__traceback__)
            failure = error
    output = None  # the exception below references this frame
    height, width = size
    if description is not None:
        raise OutputAssemblyError(
            f"Kandinsky ImageSR: there is not enough system memory to {description} ({images} image(s) of "
            f"{width}x{height}). Free system memory, process fewer images at once, or choose a smaller target."
        ) from failure
    raise OutputAssemblyError(
        f"Kandinsky ImageSR: the restoration finished, but there is not enough system memory to assemble the "
        f"{width}x{height} output of {images} image(s). Free system memory, process fewer images at once, "
        "or choose a smaller output_scale."
    ) from failure


def resize_working_bytes(batch: int, grid, size: tuple[int, int], channels: int) -> int:
    """Device memory of the final resize beyond the native output (FP32 bound).

    The final batch, plus the larger of: for the image being resized, its
    contiguous NCHW copy, the separable filter's intermediate and the resized
    result; or, with alpha, the alpha batch resized to the final size.
    """
    height, width = size
    final = batch * height * width * channels * 4
    per_image = 3 * 4 * (grid.out_height * grid.out_width + grid.out_height * width + height * width)
    alpha = batch * height * width * 4 if channels == 4 else 0
    return final + max(per_image, alpha)


def _finish_resized(
    output: torch.Tensor,
    alpha: torch.Tensor | None,
    size: tuple[int, int],
    out_dtype: torch.dtype,
    interrupt,
) -> torch.Tensor:
    """Resize the native RGB output to ``size`` one image at a time and append alpha.

    Alpha is resized directly from the original image to ``size`` (bilinear, as
    on the native path); it never passes through the native resolution.
    """
    channels = 3 if alpha is None else 4
    final = torch.empty(output.shape[0], *size, channels, dtype=out_dtype, device=output.device)
    for index in range(output.shape[0]):
        interrupt()
        final[index, ..., :3].copy_(resize_rgb(output[index : index + 1], size)[0])
    if alpha is not None:
        # on the output's device, so a fallback to system memory does no GPU work
        source = alpha.movedim(-1, 1).to(device=output.device, dtype=torch.float32)
        resized = F.interpolate(source, size=size, mode="bilinear", align_corners=False)
        final[..., 3:].copy_(resized.clamp_(0.0, 1.0).movedim(1, -1))
        del resized
    return final


def _finish_output(output: torch.Tensor, alpha: torch.Tensor | None, grid, out_dtype: torch.dtype) -> torch.Tensor:
    if alpha is not None:
        # Alpha is not part of the generative model: resize it bilinearly to the
        # exact output size and append it unchanged in meaning.
        # On the output's device (a no-op when the image is already there), so a
        # fallback to system memory does no GPU work.
        resized = F.interpolate(
            alpha.movedim(-1, 1).to(output.device).float(),
            size=(grid.out_height, grid.out_width),
            mode="bilinear",
            align_corners=False,
        ).clamp_(0.0, 1.0)
        output = torch.cat([output, resized.movedim(1, -1).to(output)], dim=-1)
        del resized
    if output.dtype != out_dtype:
        output = output.to(out_dtype)
    return output
