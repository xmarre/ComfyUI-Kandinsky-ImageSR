"""ComfyUI nodes for Kandinsky ImageSR 2.0."""

from __future__ import annotations

import dataclasses
import logging

from comfy_api.latest import ComfyExtension, io
from typing_extensions import override

from .kandinsky_sr import config as cfg
from .kandinsky_sr.loader import discover_bundles, is_single_file_checkpoint
from .kandinsky_sr.resolution import (
    AT_TARGET_POLICIES,
    FIT_MODES,
    LARGE_UPSCALE_POLICIES,
    OVERSIZED_POLICIES,
    RESOLUTION_MODES,
)
from .kandinsky_sr.runtime import (
    ACCUMULATION_MODES,
    RECONSTRUCTIONS,
    RESTORATION_MODES,
    VAE_DTYPES,
    WEIGHT_DTYPES,
    KandinskySRModel,
    load_model,
    upscale,
)

logger = logging.getLogger(__name__)

#: Connection type produced by the loader. A different node pack uses the generic name
#: "KANDINSKY_SR_MODEL" for an incompatible object, so the loader outputs a
#: package-specific type that cannot be wired into that pack's nodes.
MODEL_TYPE = "KANDINSKY_IMAGESR_MODEL"
#: Type name used by earlier versions of these nodes; still accepted by the upscale
#: input so saved workflows keep their links. Foreign objects arriving this way are
#: rejected with an explicit error.
LEGACY_MODEL_TYPE = "KANDINSKY_SR_MODEL"
KandinskySRModelType = io.Custom(MODEL_TYPE)
KandinskySRModelInputType = io.Custom(f"{MODEL_TYPE},{LEGACY_MODEL_TYPE}")

NO_MODEL = "(no Kandinsky ImageSR checkpoint found)"
FACTOR_OPTIONS = {"2x": 2, "4x": 4}
#: Largest target side offered by the widgets (ComfyUI's ``MAX_RESOLUTION``).
MAX_TARGET_SIDE = 16384
CATEGORY = "image/upscaling/Kandinsky ImageSR"


_SCHEMA_FIELDS = {f.name for f in dataclasses.fields(io.Schema)} if dataclasses.is_dataclass(io.Schema) else set()


def _schema(**kwargs) -> io.Schema:
    """Build a schema, dropping optional fields older ComfyUI releases do not know."""
    optional = ("search_aliases",)
    return io.Schema(**{k: v for k, v in kwargs.items() if k not in optional or k in _SCHEMA_FIELDS})


def _search_roots() -> list[str]:
    import folder_paths

    return list(folder_paths.get_folder_paths("diffusion_models"))


def discover_models() -> dict[str, str]:
    """Single-file checkpoints (listed first) and official bundle folders.

    Single files come from ComfyUI's ``diffusion_models`` file list (all configured
    paths, nested folders included); only their safetensors headers are read, and
    the result is cached per file. Bundles are folders found directly in a
    ``diffusion_models`` root or one level below it.
    """
    import folder_paths

    models: dict[str, str] = {}
    for name in folder_paths.get_filename_list("diffusion_models"):
        if not name.lower().endswith(".safetensors"):
            continue
        path = folder_paths.get_full_path("diffusion_models", name)
        if path and is_single_file_checkpoint(path):
            models[name] = path
    for name, path in discover_bundles(_search_roots()).items():
        models.setdefault(name, str(path))
    return models


def _model_names() -> list[str]:
    return list(discover_models()) or [NO_MODEL]


class KandinskyImageSRLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return _schema(
            node_id="KandinskyImageSRLoader",
            display_name="Kandinsky ImageSR Loader",
            category=CATEGORY,
            description=(
                "Loads the Kandinsky ImageSR 2.0 transformer from models/diffusion_models: the single-file checkpoint "
                "kandinsky_imagesr_2.0.safetensors (use it with the FLUX.1 VAE from Load VAE) or the unmodified "
                "Hugging Face bundle folder. The checkpoint is validated tensor by tensor before any weights are read."
            ),
            search_aliases=["kandinsky", "imagesr", "super resolution", "upscale", "restoration"],
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=_model_names(),
                    tooltip=(
                        "Single-file checkpoint (kandinsky_imagesr_2.0.safetensors) or official bundle folder in "
                        "models/diffusion_models or a configured extra path. Only Kandinsky ImageSR checkpoints are "
                        "listed."
                    ),
                ),
                io.Combo.Input(
                    "weight_dtype",
                    options=list(WEIGHT_DTYPES),
                    default="default",
                    tooltip=(
                        "Transformer precision. 'default' picks bf16 on hardware that supports it and fp32 otherwise. "
                        "bf16 reproduces the official mixed-precision inference (conditioning tables stay fp32). fp32 "
                        "doubles weight memory and is mainly useful on GPUs without bf16 support."
                    ),
                ),
                io.Combo.Input(
                    "vae_dtype",
                    options=list(VAE_DTYPES),
                    default="default",
                    tooltip=(
                        "Precision of the official bundle's own VAE, used only when no VAE is connected to the "
                        "upscale node. 'default' follows ComfyUI's VAE precision selection (bf16 or fp32)."
                    ),
                ),
            ],
            outputs=[KandinskySRModelType.Output(display_name="sr_model")],
        )

    @classmethod
    def execute(cls, model_name: str, weight_dtype: str, vae_dtype: str) -> io.NodeOutput:
        models = discover_models()
        if model_name not in models:
            raise ValueError(
                f"Kandinsky ImageSR checkpoint {model_name!r} was not found. Place kandinsky_imagesr_2.0.safetensors "
                "(https://huggingface.co/hmdlsk/Kandinsky-ImageSR-2.0-ComfyUI) or the official bundle folder "
                "(https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) in ComfyUI/models/diffusion_models/, "
                "then refresh."
            )
        model = load_model(models[model_name], model_name, weight_dtype=weight_dtype, vae_dtype=vae_dtype)
        return io.NodeOutput(model)


class KandinskyImageSRUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return _schema(
            node_id="KandinskyImageSRUpscale",
            display_name="Kandinsky ImageSR Upscale",
            category=CATEGORY,
            description=(
                "One-step generative super-resolution and restoration with Kandinsky ImageSR 2.0, in fixed "
                "1024x1024 model tiles (one transformer evaluation per tile) blended with boundary-aware Hann "
                "windows. The output size is a scale of the input (resolution_mode scale_factor: by default exactly "
                "2x or 4x, or output_scale) or is derived from every input automatically (target megapixels, "
                "longest or shortest edge, or exact dimensions). calibrated mode restores at the native 2x/4x scale "
                "and resizes the result; direct_fractional restores directly at the output size."
            ),
            search_aliases=["kandinsky", "imagesr", "super resolution", "upscale", "restore"],
            inputs=[
                KandinskySRModelInputType.Input("sr_model"),
                io.Image.Input("image"),
                io.Combo.Input(
                    "upscale_factor",
                    options=list(FACTOR_OPTIONS),
                    default="2x",
                    display_name="native scale / calibration family",
                    tooltip=(
                        "One of the model's two calibrated scales; it selects the calibrated timestep table, i.e. "
                        "what each creativity value means. calibrated mode also restores at this scale (512 px input "
                        "tiles at 2x, 256 px at 4x, 1024 px output tiles) and resizes afterwards. direct_fractional "
                        "restores at the requested output size and uses this only for the timesteps. With "
                        "resolution_mode scale_factor and output_scale 0, the output is this scale."
                    ),
                ),
                io.Int.Input(
                    "creativity",
                    default=cfg.DEFAULT_CREATIVITY,
                    min=0,
                    max=cfg.MAX_CREATIVITY,
                    step=1,
                    tooltip=(
                        "Calibrated restoration strength (0-8; 4 is the official default). Higher values correct the "
                        "input more aggressively: more reconstructed texture and detail, but also more change to "
                        "existing content, including faces and fine structure. Higher is not automatically better; "
                        "use low values when fidelity to the input matters."
                    ),
                ),
                io.Float.Input(
                    "overlap",
                    default=cfg.DEFAULT_OVERLAP,
                    min=cfg.MIN_OVERLAP,
                    max=cfg.MAX_OVERLAP,
                    step=0.01,
                    tooltip=(
                        "Fraction of each input tile shared with its neighbour (official default 0.25). Larger "
                        "overlap blends seams over a wider band but increases the number of tiles."
                    ),
                ),
                io.Int.Input(
                    "tile_batch_size",
                    default=0,
                    min=0,
                    max=64,
                    step=1,
                    tooltip=(
                        "Tiles processed together. 0 = automatic (sized from free VRAM after the models are loaded, "
                        "at most 8). On out-of-memory the batch is halved and retried without duplicating work."
                    ),
                ),
                io.Combo.Input(
                    "accumulation_device",
                    options=list(ACCUMULATION_MODES),
                    default="auto",
                    tooltip=(
                        "Where the FP32 blend buffer (12 bytes per output pixel) lives. 'auto' uses the GPU only when "
                        "it fits comfortably in free VRAM, otherwise system RAM."
                    ),
                ),
                io.Vae.Input(
                    "vae",
                    optional=True,
                    tooltip=(
                        "FLUX.1 VAE (ae.safetensors from Load VAE). Required for the single-file checkpoint; optional "
                        "for the official bundle, whose own VAE is used when nothing is connected. The connected VAE "
                        "is used as is and not modified."
                    ),
                ),
                io.Float.Input(
                    "output_scale",
                    default=0.0,
                    min=0.0,
                    max=4.0,
                    step=0.01,
                    optional=True,
                    tooltip=(
                        "resolution_mode scale_factor only (ignored by the target modes). "
                        "Final size relative to the input. 0 = native restoration size. Otherwise 1.0 up to the "
                        "native restoration scale (e.g. 1.0 = restore without enlarging, 1.2 = 1.2x): the image is "
                        "restored at the native scale and the finished result is resized with antialiased bicubic "
                        "resampling to round(input size x output_scale). Restoration cost and creativity behaviour "
                        "are those of the native scale. Values above 2 require the 4x native scale. In "
                        "direct_fractional mode it instead sets the size the model restores at directly (1.0-4.0)."
                    ),
                ),
                io.Combo.Input(
                    "restoration_mode",
                    options=list(RESTORATION_MODES),
                    default="calibrated",
                    optional=True,
                    tooltip=(
                        "calibrated: restore at the native 2x/4x scale the model was calibrated for, then resize to "
                        "the requested size (full native cost). direct_fractional (uncalibrated): restore directly "
                        "at the requested size, so the number of model evaluations follows the output size (e.g. 49 "
                        "instead of 144 tiles for 4576 px at 1.2x); the calibration family only selects which "
                        "calibrated timesteps are reused. Recommended for the target resolution modes."
                    ),
                ),
                io.Float.Input(
                    "correction_strength",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    optional=True,
                    tooltip=(
                        "Multiplier of the model's correction: z - strength * t * v. The model is still conditioned "
                        "on the creativity timestep t; only the size of the applied update changes. 1.0 (default) = "
                        "the official full correction. Lower values apply less of the correction and stay closer to "
                        "the bicubic input. 0 skips the transformer (VAE round trip only; with residual "
                        "reconstruction the bicubic input is returned without running either model)."
                    ),
                ),
                io.Combo.Input(
                    "reconstruction",
                    options=list(RECONSTRUCTIONS),
                    default="latent",
                    optional=True,
                    tooltip=(
                        "latent: decode the corrected latent (official). residual: add only the decoded effect of "
                        "the correction to the bicubic input, decode(z_sr) - decode(z_lq), which cancels the VAE's "
                        "own reconstruction loss (most useful for clean, uncompressed inputs); costs one extra VAE "
                        "decode per tile."
                    ),
                ),
                io.Combo.Input(
                    "resolution_mode",
                    options=list(RESOLUTION_MODES),
                    default="scale_factor",
                    optional=True,
                    tooltip=(
                        "How the output size is chosen. scale_factor: output_scale x the input (0 = native 2x/4x). "
                        "target_megapixels: about target_megapixels million pixels, aspect ratio kept. "
                        "target_longest_edge / target_shortest_edge: that side becomes exactly target_edge, aspect "
                        "ratio kept. target_dimensions: exactly target_width x target_height (see fit_mode). The "
                        "target modes are computed for every image, so one setting handles inputs of any size; only "
                        "target_dimensions gives every image the same width and height."
                    ),
                ),
                io.Float.Input(
                    "target_megapixels",
                    default=4.0,
                    min=0.01,
                    max=256.0,
                    step=0.01,
                    optional=True,
                    tooltip=(
                        "target_megapixels mode: output size in millions of pixels (each side rounded to whole "
                        "pixels, aspect ratio kept). Ignored by the other modes."
                    ),
                ),
                io.Int.Input(
                    "target_edge",
                    default=2048,
                    min=1,
                    max=MAX_TARGET_SIDE,
                    step=1,
                    optional=True,
                    tooltip=(
                        "target_longest_edge / target_shortest_edge modes: length in pixels of that side. Ignored by "
                        "the other modes."
                    ),
                ),
                io.Int.Input(
                    "target_width",
                    default=2048,
                    min=1,
                    max=MAX_TARGET_SIDE,
                    step=1,
                    optional=True,
                    tooltip="target_dimensions mode: final width in pixels. Ignored by the other modes.",
                ),
                io.Int.Input(
                    "target_height",
                    default=2048,
                    min=1,
                    max=MAX_TARGET_SIDE,
                    step=1,
                    optional=True,
                    tooltip="target_dimensions mode: final height in pixels. Ignored by the other modes.",
                ),
                io.Combo.Input(
                    "fit_mode",
                    options=list(FIT_MODES),
                    default="pad",
                    optional=True,
                    tooltip=(
                        "target_dimensions mode: how the image fills the canvas. pad: scaled to fit inside, centred, "
                        "black border (transparent for RGBA), nothing is cut off. crop: scaled to cover the canvas, "
                        "centred, the excess is cut off (direct_fractional restores only the visible part). stretch: "
                        "width and height scaled independently; distorts faces and objects, and restoration at "
                        "unequal scales is uncalibrated."
                    ),
                ),
                io.Combo.Input(
                    "oversized_input_policy",
                    options=list(OVERSIZED_POLICIES),
                    default="downsample",
                    optional=True,
                    tooltip=(
                        "Target modes, when the target is smaller than the input. downsample: antialiased bicubic "
                        "reduction only, no model work. downsample_restore: reduce, then restore at that size (1x) "
                        "with the selected settings. keep_original: return the input unchanged (the output then does "
                        "not meet the target)."
                    ),
                ),
                io.Combo.Input(
                    "at_target_policy",
                    options=list(AT_TARGET_POLICIES),
                    default="passthrough",
                    optional=True,
                    tooltip=(
                        "Target modes, when the input already has the target size. passthrough: returned unchanged "
                        "(no model work, no resampling; pad/crop still apply). restore: restored at 1x with the "
                        "selected settings."
                    ),
                ),
                io.Combo.Input(
                    "large_upscale_policy",
                    options=list(LARGE_UPSCALE_POLICIES),
                    default="error",
                    optional=True,
                    tooltip=(
                        "Target modes, when the target needs more enlargement than the restoration supports (4x for "
                        "direct_fractional, the calibration family's scale for calibrated). error: stop with an "
                        "explanation. restore_then_resize: restore at the largest supported scale, then enlarge the "
                        "rest with ordinary bicubic interpolation (not generative)."
                    ),
                ),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(
        cls,
        sr_model: KandinskySRModel,
        image,
        upscale_factor: str,
        creativity: int,
        overlap: float,
        tile_batch_size: int,
        accumulation_device: str,
        vae=None,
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
    ) -> io.NodeOutput:
        if not isinstance(sr_model, KandinskySRModel):
            origin = type(sr_model).__module__
            raise TypeError(
                f"sr_model must come from the 'Kandinsky ImageSR Loader' node of this package; received "
                f"{type(sr_model).__name__} from {origin!r}, which is another node pack's model object and cannot "
                "be used here."
            )
        if upscale_factor not in FACTOR_OPTIONS:
            raise ValueError(f"upscale_factor must be one of {list(FACTOR_OPTIONS)}, got {upscale_factor!r}")
        output, _stats = upscale(
            sr_model,
            image,
            FACTOR_OPTIONS[upscale_factor],
            int(creativity),
            overlap=float(overlap),
            tile_batch_size=int(tile_batch_size),
            accumulation_device=accumulation_device,
            vae=vae,
            output_scale=output_scale,
            restoration_mode=restoration_mode,
            correction_strength=correction_strength,
            reconstruction=reconstruction,
            resolution_mode=resolution_mode,
            target_megapixels=target_megapixels,
            target_edge=target_edge,
            target_width=target_width,
            target_height=target_height,
            fit_mode=fit_mode,
            oversized_input_policy=oversized_input_policy,
            at_target_policy=at_target_policy,
            large_upscale_policy=large_upscale_policy,
        )
        return io.NodeOutput(output)


class KandinskyImageSRExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [KandinskyImageSRLoader, KandinskyImageSRUpscale]


async def comfy_entrypoint() -> KandinskyImageSRExtension:
    return KandinskyImageSRExtension()
