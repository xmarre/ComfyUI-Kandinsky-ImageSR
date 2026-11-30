"""Target-resolution planning: the exact output geometry for one input size.

Pure integer arithmetic, independent of ComfyUI, the model and any tensor, so
the plan can be computed (and tested) before anything is loaded or allocated.

Resolution modes (``H x W`` input, all results at least 1 pixel):

``scale_factor``
    The existing ``output_scale`` behaviour; not planned here.
``target_megapixels``
    ``P = round_half_up(megapixels * 10**6)`` pixels; the nominal scale is
    ``s = sqrt(P / (H * W))`` and each side is ``round_half_up(side * s)``,
    evaluated exactly (``round_half_up(sqrt(P * H / W))`` with integer square
    roots), so float noise cannot move a dimension. The product differs from
    ``P`` by at most ``(h + w) / 2 + 1/4`` pixels (rounding of each side by at
    most half a pixel) -- unless a side's exact value is below one half and is
    raised to the 1-pixel minimum (extremely thin inputs, e.g. 65536x1 at 0.01
    MP gives 25600x1); the result then exceeds ``P``.
``target_longest_edge`` / ``target_shortest_edge``
    The longest (shortest) side is exactly ``target_edge``; the other side is
    ``round_half_up(side * target_edge / reference_side)``. Square inputs give
    a square output.
``target_dimensions``
    The final canvas is exactly ``target_width x target_height``. ``fit_mode``:

    * ``pad`` -- the image is scaled uniformly to fit inside the canvas (the
      limiting side equals the canvas side exactly, the other side is rounded
      half up) and centred; the remaining border is zero (black, and fully
      transparent for RGBA). Odd border remainders go to the bottom/right.
    * ``crop`` -- the image is scaled uniformly to cover the canvas, centred,
      and the excess is removed (content is lost). Odd remainders are removed
      from the bottom/right.
    * ``stretch`` -- both sides are scaled independently to the canvas
      (distorts the image; must be chosen explicitly).

Relation of the scaled content to the input (``content`` = the uniformly scaled
image before padding or cropping, or the stretched image):

* ``at_target``: identical integer size;
* ``oversized``: no side grows and at least one shrinks;
* ``enlarge``: no side shrinks and at least one grows;
* ``mixed``: one side grows while the other shrinks (only possible with
  ``stretch``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from fractions import Fraction

RESOLUTION_MODES = (
    "scale_factor",
    "target_megapixels",
    "target_longest_edge",
    "target_shortest_edge",
    "target_dimensions",
)
FIT_MODES = ("pad", "crop", "stretch")
OVERSIZED_POLICIES = ("downsample", "downsample_restore", "keep_original")
AT_TARGET_POLICIES = ("passthrough", "restore")
LARGE_UPSCALE_POLICIES = ("error", "restore_then_resize")

#: Largest output side accepted from a target calculation (a guard against
#: degenerate inputs such as a 1-pixel-high image with a megapixel target).
MAX_DIMENSION = 65536
#: Largest pixel count accepted from a target calculation.
MAX_PIXELS = 1 << 30
#: Largest direct restoration factor per side (the established direct range).
MAX_DIRECT_SCALE = 4


class ResolutionError(ValueError):
    """An invalid or unsupported target-resolution request."""


@dataclass(frozen=True)
class TargetGeometry:
    """The authoritative integer geometry of one target-resolution request (``(height, width)`` pairs)."""

    mode: str
    input_size: tuple[int, int]
    #: The resampled image: uniformly scaled (cover size for ``crop``) or stretched.
    content_size: tuple[int, int]
    #: The final output size.
    canvas_size: tuple[int, int]
    #: ``pad``: position of the content in the canvas; ``crop``: position of the canvas in the content.
    offset: tuple[int, int] = (0, 0)
    fit: str = "none"
    #: Human readable request, e.g. ``target_megapixels=4``.
    request: str = ""

    @property
    def relation(self) -> str:
        (h, w), (ch, cw) = self.input_size, self.content_size
        if (ch, cw) == (h, w):
            return "at_target"
        if ch <= h and cw <= w:
            return "oversized"
        if ch >= h and cw >= w:
            return "enlarge"
        return "mixed"

    @property
    def scale(self) -> tuple[float, float]:
        """Effective ``(vertical, horizontal)`` scale of the content relative to the input."""
        return self.content_size[0] / self.input_size[0], self.content_size[1] / self.input_size[1]


def _round_half_up(fraction: Fraction) -> int:
    return math.floor(fraction + Fraction(1, 2))


def _sqrt_round_half_up(value: Fraction) -> int:
    """``round_half_up(sqrt(value))`` for ``value >= 0``, exactly.

    ``n = floor(sqrt(v) + 1/2)`` is the largest ``n`` with ``(2n - 1)**2 <= 4v``,
    and since ``(2n - 1)**2`` is an integer that is ``<= floor(4v)``.
    """
    k = math.isqrt(math.floor(4 * value))
    return (k + 1) // 2


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ResolutionError(f"{name} must be a number, got {type(value).__name__} {value!r}")
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        raise ResolutionError(f"{name} must be a whole number of pixels, got {value!r}")
    number = int(value)
    if number < 1:
        raise ResolutionError(f"{name} must be at least 1, got {value!r}")
    if number > MAX_DIMENSION:
        raise ResolutionError(f"{name} must not exceed {MAX_DIMENSION}, got {value!r}")
    return number


def target_pixels(megapixels: object) -> int:
    """``round_half_up(megapixels * 10**6)`` as an integer pixel count, validated."""
    if isinstance(megapixels, bool) or not isinstance(megapixels, (int, float)):
        raise ResolutionError(f"target_megapixels must be a number, got {type(megapixels).__name__} {megapixels!r}")
    try:
        value = float(megapixels)
    except OverflowError as error:
        raise ResolutionError(f"target_megapixels must not exceed {MAX_PIXELS / 1e6:g}, got {megapixels!r}") from error
    if not math.isfinite(value) or value <= 0:
        raise ResolutionError(f"target_megapixels must be a positive finite number, got {megapixels!r}")
    if value * 1e6 > MAX_PIXELS:
        raise ResolutionError(f"target_megapixels must not exceed {MAX_PIXELS / 1e6:g}, got {megapixels!r}")
    try:
        pixels = int((Decimal(repr(value)) * 1_000_000).to_integral_value(rounding=ROUND_HALF_UP))
    except InvalidOperation as error:  # pragma: no cover - guarded by the checks above
        raise ResolutionError(f"invalid target_megapixels {megapixels!r}") from error
    if pixels < 1:
        raise ResolutionError(f"target_megapixels {megapixels!r} is less than one pixel")
    return pixels


def _check_size(size: tuple[int, int], what: str, geometry_text: str) -> tuple[int, int]:
    h, w = size
    if h > MAX_DIMENSION or w > MAX_DIMENSION or h * w > MAX_PIXELS:
        raise ResolutionError(
            f"{geometry_text} gives a {what} of {w}x{h}, beyond the supported maximum "
            f"({MAX_DIMENSION} pixels per side, {MAX_PIXELS / 1e6:g} megapixels)"
        )
    return max(1, h), max(1, w)


def resolve_target(
    height: int,
    width: int,
    mode: str,
    *,
    target_megapixels: object = 4.0,
    target_edge: object = 2048,
    target_width: object = 2048,
    target_height: object = 2048,
    fit_mode: str = "pad",
) -> TargetGeometry:
    """The integer target geometry of an ``height x width`` input; only the selected mode's settings are read."""
    if isinstance(height, bool) or isinstance(width, bool) or min(int(height), int(width)) < 1:
        raise ResolutionError(f"input must be at least 1x1, got {width}x{height}")
    h, w = int(height), int(width)
    if mode == "target_megapixels":
        pixels = target_pixels(target_megapixels)
        request = f"target_megapixels={float(target_megapixels):g}"
        content = (_sqrt_round_half_up(Fraction(pixels * h, w)), _sqrt_round_half_up(Fraction(pixels * w, h)))
        content = _check_size(content, "size", f"{request} for a {w}x{h} input")
        return TargetGeometry(mode, (h, w), content, content, request=request)
    if mode in ("target_longest_edge", "target_shortest_edge"):
        edge = _positive_int("target_edge", target_edge)
        request = f"{mode}={edge}"
        reference = max(h, w) if mode == "target_longest_edge" else min(h, w)
        content = (
            edge if h == reference else _round_half_up(Fraction(h * edge, reference)),
            edge if w == reference else _round_half_up(Fraction(w * edge, reference)),
        )
        content = _check_size(content, "size", f"{request} for a {w}x{h} input")
        return TargetGeometry(mode, (h, w), content, content, request=request)
    if mode == "target_dimensions":
        canvas = (_positive_int("target_height", target_height), _positive_int("target_width", target_width))
        _check_size(canvas, "canvas", f"target_dimensions={canvas[1]}x{canvas[0]}")
        if fit_mode not in FIT_MODES:
            raise ResolutionError(f"fit_mode must be one of {FIT_MODES}, got {fit_mode!r}")
        request = f"target_dimensions={canvas[1]}x{canvas[0]}, fit_mode={fit_mode}"
        ch, cw = canvas
        if fit_mode == "stretch":
            return TargetGeometry(mode, (h, w), canvas, canvas, fit="stretch", request=request)
        sy, sx = Fraction(ch, h), Fraction(cw, w)
        scale = min(sy, sx) if fit_mode == "pad" else max(sy, sx)
        content = (
            ch if scale == sy else _round_half_up(h * scale),
            cw if scale == sx else _round_half_up(w * scale),
        )
        content = _check_size(content, "scaled image", f"{request} for a {w}x{h} input")
        if fit_mode == "pad":
            offset = ((ch - content[0]) // 2, (cw - content[1]) // 2)
        else:
            offset = ((content[0] - ch) // 2, (content[1] - cw) // 2)
        return TargetGeometry(mode, (h, w), content, canvas, offset=offset, fit=fit_mode, request=request)
    if mode == "scale_factor":
        raise ResolutionError("scale_factor mode uses output_scale and is not a target-resolution mode")
    raise ResolutionError(f"resolution_mode must be one of {RESOLUTION_MODES}, got {mode!r}")


# ----------------------------------------------------------------------------- execution plan


@dataclass(frozen=True)
class RestoreStage:
    """One restoration: ``source`` -> ``output`` (both ``(height, width)``).

    ``virtual``/``offset`` describe a region restoration: ``output`` is the window
    at ``offset`` of the image restored to ``virtual`` (fill-with-crop restores
    only the visible canvas). ``virtual`` equals ``output`` otherwise.
    """

    source: tuple[int, int]
    output: tuple[int, int]
    virtual: tuple[int, int]
    offset: tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class ResolutionPlan:
    """What to execute for one input, in order (all sizes ``(height, width)``).

    1. ``reduce_to``: antialiased bicubic reduction of the input (no model);
    2. ``crop_before``: crop window ``(top, left, height, width)`` of the image
       at that point (no resampling);
    3. ``restore``: one restoration stage;
    4. ``resize_to``: conventional bicubic resize of the result (enlargement
       beyond the restoration range, or the calibrated mode's final resize);
    5. ``crop_after`` / ``pad``: the canvas operation (``pad`` places the image
       at ``geometry.offset`` in a zero canvas).

    ``branch`` names the policy outcome: ``restore``, ``restore_then_resize``,
    ``downsample``, ``downsample_restore``, ``passthrough``, ``restore_at_target``
    or ``keep_original`` (the input is returned unchanged, violating the target).
    """

    geometry: TargetGeometry
    branch: str
    reduce_to: tuple[int, int] | None = None
    crop_before: tuple[int, int, int, int] | None = None
    restore: RestoreStage | None = None
    resize_to: tuple[int, int] | None = None
    crop_after: tuple[int, int, int, int] | None = None
    pad: bool = False

    @property
    def output_size(self) -> tuple[int, int]:
        return self.geometry.input_size if self.branch == "keep_original" else self.geometry.canvas_size

    @property
    def uses_model(self) -> bool:
        return self.restore is not None


def _crop_window(geometry: TargetGeometry) -> tuple[int, int, int, int] | None:
    if geometry.fit != "crop" or geometry.content_size == geometry.canvas_size:
        return None
    return (*geometry.offset, *geometry.canvas_size)


def large_upscale_message(
    geometry: TargetGeometry, source: tuple[int, int], limit: int, mode_text: str, extra: str = ""
) -> str:
    (sh, sw), (ch, cw) = source, geometry.content_size
    return (
        f"Kandinsky ImageSR: {geometry.request} needs {sw}x{sh} -> {cw}x{ch}, a {max(ch / sh, cw / sw):.4g}x "
        f"enlargement (input {geometry.input_size[1]}x{geometry.input_size[0]}); {mode_text} restores at most "
        f"{limit}x. Set large_upscale_policy to 'restore_then_resize' (restore at {limit}x, then enlarge the rest "
        f"with ordinary bicubic interpolation){extra}, choose a smaller target, or use a larger input."
    )


def plan_resolution(
    geometry: TargetGeometry,
    *,
    restoration_mode: str,
    family: int,
    oversized_input_policy: str = "downsample",
    at_target_policy: str = "passthrough",
    large_upscale_policy: str = "error",
) -> ResolutionPlan:
    """The execution plan for ``geometry``; only the policy that applies to it is validated.

    Every buffer the plan materialises (reduced input, restoration output --
    including a calibrated native intermediate --, resized image, canvas) is
    checked against :data:`MAX_DIMENSION` and :data:`MAX_PIXELS` here, before any
    model is resolved or memory allocated. A region plan's virtual size is not
    materialised for RGB (only the window is restored) and is the already checked
    content size.
    """
    plan = _plan(
        geometry,
        restoration_mode=restoration_mode,
        family=family,
        oversized_input_policy=oversized_input_policy,
        at_target_policy=at_target_policy,
        large_upscale_policy=large_upscale_policy,
    )
    text = f"{geometry.request} for a {describe_size(geometry.input_size)} input ({plan.branch})"
    if plan.reduce_to is not None:
        _check_size(plan.reduce_to, "reduced input", text)
    if plan.restore is not None:
        _check_size(plan.restore.output, "restoration size", text)
    if plan.resize_to is not None:
        _check_size(plan.resize_to, "resized image", text)
    return plan


def _plan(
    geometry: TargetGeometry,
    *,
    restoration_mode: str,
    family: int,
    oversized_input_policy: str = "downsample",
    at_target_policy: str = "passthrough",
    large_upscale_policy: str = "error",
) -> ResolutionPlan:
    """The execution plan for ``geometry``; only the policy that applies to it is validated.

    Direct restoration restores between ``1x`` and :data:`MAX_DIRECT_SCALE` per
    side at the planned geometry. The calibrated mode restores at ``family`` x
    the (reduced) input and resizes to the content size; enlargements beyond
    ``family`` x follow ``large_upscale_policy``.
    """
    relation = geometry.relation
    crop = _crop_window(geometry)
    pad = geometry.fit == "pad" and geometry.content_size != geometry.canvas_size
    direct = restoration_mode == "direct_fractional"
    content = geometry.content_size

    def restore_stage(source: tuple[int, int], target: tuple[int, int], region: bool) -> RestoreStage:
        if region and crop is not None:
            return RestoreStage(source, geometry.canvas_size, target, (crop[0], crop[1]))
        return RestoreStage(source, target, target)

    if relation == "oversized":
        _check_policy("oversized_input_policy", oversized_input_policy, OVERSIZED_POLICIES)
        if oversized_input_policy == "keep_original":
            return ResolutionPlan(geometry, "keep_original")
        if oversized_input_policy == "downsample":
            return ResolutionPlan(geometry, "downsample", reduce_to=content, crop_after=crop, pad=pad)
        # reduce, crop to the visible canvas (no resampling), then restore at 1x
        size = geometry.canvas_size if crop is not None else content
        return ResolutionPlan(
            geometry,
            "downsample_restore",
            reduce_to=content,
            crop_before=crop,
            restore=_unit_stage(size, direct, family),
            resize_to=None if direct else size,
            pad=pad,
        )
    if relation == "at_target":
        _check_policy("at_target_policy", at_target_policy, AT_TARGET_POLICIES)
        if at_target_policy == "passthrough":
            return ResolutionPlan(geometry, "passthrough", crop_after=crop, pad=pad)
        size = geometry.canvas_size if crop is not None else content
        return ResolutionPlan(
            geometry,
            "restore_at_target",
            crop_before=crop,
            restore=_unit_stage(size, direct, family),
            resize_to=None if direct else size,
            pad=pad,
        )

    # enlarge or mixed
    h, w = geometry.input_size
    if direct:
        # A side that shrinks (stretch only) is reduced first with antialiasing, so
        # the direct sampler only ever enlarges.
        source = (min(h, content[0]), min(w, content[1]))
        reduce_to = source if source != (h, w) else None
        limit, mode_text = MAX_DIRECT_SCALE, "direct_fractional restoration"
    else:
        source, reduce_to = (h, w), None
        limit, mode_text = family, f"calibrated restoration with the {family}x family"
    exceeds = content[0] > limit * source[0] or content[1] > limit * source[1]
    if exceeds:
        _check_policy("large_upscale_policy", large_upscale_policy, LARGE_UPSCALE_POLICIES)
        if large_upscale_policy == "error":
            extra = ""
            if not direct and family < 4:
                extra = ", select the 4x calibration family or direct_fractional restoration"
            raise ResolutionError(large_upscale_message(geometry, source, limit, mode_text, extra))
        if direct:
            bounded = (min(content[0], limit * source[0]), min(content[1], limit * source[1]))
            stage = RestoreStage(source, bounded, bounded)
        else:
            native = (family * h, family * w)
            stage = RestoreStage(source, native, native)
        return ResolutionPlan(
            geometry,
            "restore_then_resize",
            reduce_to=reduce_to,
            restore=stage,
            resize_to=content,
            crop_after=crop,
            pad=pad,
        )
    if direct:
        stage = restore_stage(source, content, True)
        return ResolutionPlan(geometry, "restore", reduce_to=reduce_to, restore=stage, pad=pad)
    native = (family * h, family * w)
    return ResolutionPlan(
        geometry,
        "restore",
        restore=RestoreStage(source, native, native),
        resize_to=None if native == content else content,
        crop_after=crop,
        pad=pad,
    )


def _unit_stage(size: tuple[int, int], direct: bool, family: int) -> RestoreStage:
    """Restoration without enlargement: direct 1x, or calibrated native restoration (resized back afterwards)."""
    if direct:
        return RestoreStage(size, size, size)
    native = (family * size[0], family * size[1])
    return RestoreStage(size, native, native)


def _check_policy(name: str, value: str, options: tuple[str, ...]) -> None:
    if value not in options:
        raise ResolutionError(f"{name} must be one of {options}, got {value!r}")


def describe_size(size: tuple[int, int]) -> str:
    return f"{size[1]}x{size[0]}"


def describe_plan(plan: ResolutionPlan, restoration: str) -> str:
    """One log line for ``plan``; ``restoration`` names the restoration (mode, family, creativity, strength)."""
    g = plan.geometry
    (ch, cw), (sy, sx) = g.content_size, g.scale
    parts = [
        g.request,
        f"input {describe_size(g.input_size)} -> {describe_size(plan.output_size)}",
        f"{plan.output_size[0] * plan.output_size[1] / 1e6:.3f} MP",
    ]
    if plan.branch != "keep_original":
        uniform = f"{sx:.4f}" == f"{sy:.4f}"
        scale = f"{sx:.4f}x" if uniform else f"{sx:.4f}x horizontal, {sy:.4f}x vertical"
        parts.append(f"effective scale {scale}")
    if g.fit == "pad" and g.content_size != g.canvas_size:
        parts.append(f"fit_mode=pad: content {cw}x{ch} centred at x={g.offset[1]}, y={g.offset[0]}, zero border")
    elif g.fit == "crop" and g.content_size != g.canvas_size:
        parts.append(f"fit_mode=crop: content {cw}x{ch}, window at x={g.offset[1]}, y={g.offset[0]} kept")
    elif g.fit == "stretch":
        parts.append("fit_mode=stretch: aspect ratio not preserved")
    none = "no restoration, 0 transformer evaluations"
    stage = plan.restore
    canvas = []
    if plan.crop_after is not None:
        canvas.append(f"crop to {describe_size(g.canvas_size)}")
    if plan.pad:
        canvas.append(f"pad to {describe_size(g.canvas_size)}")
    tail = "".join(f", then {step}" for step in canvas)
    if plan.branch == "keep_original":
        parts.append(f"oversized_input_policy=keep_original: input returned unchanged (target not applied; {none})")
    elif plan.branch == "downsample":
        parts.append(f"oversized_input_policy=downsample: antialiased bicubic resize{tail} ({none})")
    elif plan.branch == "passthrough":
        parts.append(f"at_target_policy=passthrough: no resampling{tail} ({none})")
    else:
        steps = []
        if plan.reduce_to is not None:
            steps.append(f"antialiased bicubic reduction to {describe_size(plan.reduce_to)}")
        if plan.crop_before is not None:
            steps.append(f"crop to {describe_size(plan.crop_before[2:])}")
        target = describe_size(stage.output)
        if stage.virtual != stage.output:
            target += f" (window of a {describe_size(stage.virtual)} restoration)"
        steps.append(f"{restoration} {describe_size(stage.source)} -> {target}")
        if plan.resize_to is not None:
            kind = (
                "conventional bicubic enlargement (not generative)"
                if plan.branch == "restore_then_resize"
                else "antialiased bicubic resize"
            )
            steps.append(f"{kind} to {describe_size(plan.resize_to)}")
        steps += canvas
        prefix = {
            "restore_then_resize": "large_upscale_policy=restore_then_resize: ",
            "downsample_restore": "oversized_input_policy=downsample_restore: ",
            "restore_at_target": "at_target_policy=restore: ",
        }.get(plan.branch, "")
        parts.append(prefix + ", then ".join(steps))
    return "; ".join(parts)
