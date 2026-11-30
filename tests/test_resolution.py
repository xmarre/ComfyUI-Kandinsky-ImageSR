"""Target-resolution planning (pure integer geometry; no ComfyUI, model or tensors)."""

from __future__ import annotations

import math
from fractions import Fraction

import pytest

from kandinsky_sr.direct import DirectGrid, plan_grid
from kandinsky_sr.resolution import (
    MAX_DIMENSION,
    ResolutionError,
    describe_plan,
    plan_resolution,
    resolve_target,
    target_pixels,
)

FOLDER = [(960, 640), (1024, 1024), (1080, 1920), (1357, 1361), (4576, 4576)]  # (height, width)


def mp(h, w, megapixels=4.0):
    return resolve_target(h, w, "target_megapixels", target_megapixels=megapixels)


def plan(geometry, mode="direct_fractional", family=2, **policies):
    return plan_resolution(geometry, restoration_mode=mode, family=family, **policies)


# ----------------------------------------------------------------------------- geometry


@pytest.mark.parametrize(
    "size,expected",
    [((960, 640), (2449, 1633)), ((1024, 1024), (2000, 2000)), ((1080, 1920), (1500, 2667)),
     ((1357, 1361), (1997, 2003)), ((4576, 4576), (2000, 2000))],
)  # fmt: skip
def test_megapixel_targets_of_the_folder_examples(size, expected):
    g = mp(*size)
    assert g.content_size == g.canvas_size == expected
    assert g.offset == (0, 0) and g.fit == "none"


def _exact_round_half_up_sqrt(value: Fraction) -> int:
    n = math.isqrt(math.floor(value))
    while Fraction(2 * n + 1, 2) ** 2 <= value:
        n += 1
    while n > 0 and Fraction(2 * n - 1, 2) ** 2 > value:
        n -= 1
    return n


@pytest.mark.parametrize("megapixels", [0.01, 0.25, 1.0, 1.5, 2.37, 4.0, 12.0, 100.0])
@pytest.mark.parametrize("h,w", [(1, 1), (1, 9), (7, 1), (3, 5), (333, 777), (1000, 1001), (2048, 2049), (31, 4096)])
def test_megapixel_sides_are_exactly_rounded_and_within_the_rounding_bound(megapixels, h, w):
    pixels = target_pixels(megapixels)
    if max(math.sqrt(pixels * h / w), math.sqrt(pixels * w / h)) > MAX_DIMENSION + 1:
        with pytest.raises(ResolutionError, match="beyond the supported maximum"):
            mp(h, w, megapixels)
        return
    g = mp(h, w, megapixels)
    ch, cw = g.content_size
    # each side is round_half_up(side * sqrt(P / (H * W))), evaluated exactly
    assert ch == max(1, _exact_round_half_up_sqrt(Fraction(pixels * h, w)))
    assert cw == max(1, _exact_round_half_up_sqrt(Fraction(pixels * w, h)))
    # rounding each side by at most half a pixel: |h*w - P| <= (h_ideal + w_ideal)/2 + 1/4,
    # unless a side was raised to the 1-pixel minimum
    if min(_exact_round_half_up_sqrt(Fraction(pixels * h, w)), _exact_round_half_up_sqrt(Fraction(pixels * w, h))):
        ideal_h, ideal_w = math.sqrt(pixels * h / w), math.sqrt(pixels * w / h)
        assert abs(ch * cw - pixels) <= (ideal_h + ideal_w) / 2 + 0.25 + 1e-9
    # aspect ratio kept to within the rounding of the shorter side
    assert abs(cw / ch - w / h) <= (w / h) * (0.5 / min(ch, cw)) * 2 + 1e-12 or min(ch, cw) == 1


def test_megapixel_rounding_boundaries_are_exact_not_float():
    # 1000x1000 at 1.000001 MP -> s = 1.0000005: 1000.0005 rounds down
    assert mp(1000, 1000, 1.000001).content_size == (1000, 1000)
    # an exact half: P*H/W = (n + 1/2)^2 -> rounds up.  H = W = 2, P = 25: sqrt(25) = 5 exactly,
    # H = 1, W = 4, P = 25 * 4 / ... use P*H/W = 6.25 -> sqrt = 2.5 -> 3
    g = resolve_target(1, 4, "target_megapixels", target_megapixels=25e-6)
    assert target_pixels(25e-6) == 25 and g.content_size == (3, 10)  # sqrt(6.25)=2.5 -> 3, sqrt(100) = 10
    # widget float noise does not move the pixel count
    assert target_pixels(4.000000000000001) == target_pixels(4.0) == 4_000_000
    assert target_pixels(0.1 + 0.2) == 300_000


def test_megapixel_scale_direction_matches_the_relation():
    for h, w in FOLDER:
        g = mp(h, w)
        relation = "oversized" if h * w > 4_000_000 else "enlarge" if h * w < 4_000_000 else "at_target"
        assert g.relation == relation


@pytest.mark.parametrize(
    "size,mode,edge,expected",
    [
        ((960, 640), "target_longest_edge", 2048, (2048, 1365)),
        ((1080, 1920), "target_longest_edge", 2048, (1152, 2048)),
        ((1024, 1024), "target_longest_edge", 2048, (2048, 2048)),
        ((960, 640), "target_shortest_edge", 1024, (1536, 1024)),
        ((1080, 1920), "target_shortest_edge", 1080, (1080, 1920)),
        ((4576, 4576), "target_longest_edge", 5491, (5491, 5491)),
        ((3, 2), "target_longest_edge", 2, (2, 1)),  # 1.333 -> 1
        ((2, 3), "target_longest_edge", 4, (3, 4)),  # 2.667 -> 3
        ((4, 2), "target_longest_edge", 3, (3, 2)),  # 1.5 -> 2 (half up)
    ],
)
def test_edge_targets(size, mode, edge, expected):
    g = resolve_target(*size, mode, target_edge=edge)
    assert g.content_size == g.canvas_size == expected


@pytest.mark.parametrize("h,w", [(1, 1), (1, 5000), (5000, 1), (7, 3), (3, 7), (999, 1001), (4097, 4095)])
@pytest.mark.parametrize("edge", [1, 2, 17, 1024, 2048, 9999])
def test_selected_edge_is_exact_and_never_zero(h, w, edge):
    longest = resolve_target(h, w, "target_longest_edge", target_edge=edge).content_size
    assert max(longest) == edge and min(longest) >= 1
    if max(h, w) * edge / min(h, w) > MAX_DIMENSION + 1:
        with pytest.raises(ResolutionError, match="beyond the supported maximum"):
            resolve_target(h, w, "target_shortest_edge", target_edge=edge)
    else:
        shortest = resolve_target(h, w, "target_shortest_edge", target_edge=edge).content_size
        assert min(shortest) == edge


def test_extremely_thin_shortest_edge_is_rejected_before_any_allocation():
    with pytest.raises(ResolutionError, match="beyond the supported maximum"):
        resolve_target(1, 5000, "target_shortest_edge", target_edge=9999)
    with pytest.raises(ResolutionError, match="beyond the supported maximum"):
        resolve_target(1, 100000, "target_megapixels", target_megapixels=200.0)


@pytest.mark.parametrize(
    "size,fit,content,offset",
    [
        ((960, 640), "pad", (2048, 1365), (0, 341)),  # portrait: 683 px border, odd pixel right
        ((1080, 1920), "pad", (1152, 2048), (448, 0)),
        ((1024, 1024), "pad", (2048, 2048), (0, 0)),
        ((960, 640), "crop", (3072, 2048), (512, 0)),
        ((1080, 1920), "crop", (2048, 3641), (0, 796)),  # 3640.9 -> 3641, odd excess bottom/right
        ((960, 640), "stretch", (2048, 2048), (0, 0)),
    ],
)
def test_exact_dimensions_fit_modes(size, fit, content, offset):
    g = resolve_target(*size, "target_dimensions", target_width=2048, target_height=2048, fit_mode=fit)
    assert g.canvas_size == (2048, 2048) and g.content_size == content and g.offset == offset
    if fit == "pad":
        assert content[0] <= 2048 and content[1] <= 2048 and 2048 in content
        assert g.offset == ((2048 - content[0]) // 2, (2048 - content[1]) // 2)
    elif fit == "crop":
        assert content[0] >= 2048 and content[1] >= 2048 and 2048 in content
        assert g.offset == ((content[0] - 2048) // 2, (content[1] - 2048) // 2)


@pytest.mark.parametrize("h,w", [(1, 1), (1, 777), (777, 1), (5, 3), (1000, 999)])
@pytest.mark.parametrize("canvas", [(1, 1), (3, 1000), (1000, 3), (512, 768)])
@pytest.mark.parametrize("fit", ["pad", "crop"])
def test_fit_keeps_the_aspect_ratio_and_the_canvas(h, w, canvas, fit):
    cover = max(Fraction(canvas[0], h), Fraction(canvas[1], w))
    if fit == "crop" and max(h, w) * cover > MAX_DIMENSION + 1:
        with pytest.raises(ResolutionError, match="beyond the supported maximum"):
            resolve_target(h, w, "target_dimensions", target_width=canvas[1], target_height=canvas[0], fit_mode=fit)
        return
    g = resolve_target(h, w, "target_dimensions", target_width=canvas[1], target_height=canvas[0], fit_mode=fit)
    (ch, cw), (th, tw) = g.content_size, g.canvas_size
    assert (th, tw) == canvas and ch >= 1 and cw >= 1
    scale = (min if fit == "pad" else max)(Fraction(th, h), Fraction(tw, w))
    # the limiting side is exact, the other is round_half_up(side * scale)
    assert ch == (th if scale == Fraction(th, h) else max(1, math.floor(h * scale + Fraction(1, 2))))
    assert cw == (tw if scale == Fraction(tw, w) else max(1, math.floor(w * scale + Fraction(1, 2))))
    top, left = g.offset
    if fit == "pad":
        assert top >= 0 and top + ch <= th and left >= 0 and left + cw <= tw
    else:
        assert top >= 0 and top + th <= ch and left >= 0 and left + tw <= cw


@pytest.mark.parametrize(
    "mode,kwargs,message",
    [
        ("target_megapixels", {"target_megapixels": 0}, "positive"),
        ("target_megapixels", {"target_megapixels": -1.0}, "positive"),
        ("target_megapixels", {"target_megapixels": float("nan")}, "positive"),
        ("target_megapixels", {"target_megapixels": float("inf")}, "positive"),
        ("target_megapixels", {"target_megapixels": "4"}, "number"),
        ("target_megapixels", {"target_megapixels": True}, "number"),
        ("target_megapixels", {"target_megapixels": 1e-7}, "less than one pixel"),
        ("target_megapixels", {"target_megapixels": 1e9}, "must not exceed"),
        ("target_longest_edge", {"target_edge": 0}, "at least 1"),
        ("target_shortest_edge", {"target_edge": -5}, "at least 1"),
        ("target_longest_edge", {"target_edge": 12.5}, "whole number"),
        ("target_longest_edge", {"target_edge": float("nan")}, "whole number"),
        ("target_longest_edge", {"target_edge": MAX_DIMENSION + 1}, "must not exceed"),
        ("target_longest_edge", {"target_edge": 10**400}, "must not exceed"),
        ("target_megapixels", {"target_megapixels": 10**400}, "must not exceed"),
        ("target_longest_edge", {"target_edge": 2048.0}, None),
        ("target_dimensions", {"target_width": 0}, "target_width"),
        ("target_dimensions", {"target_height": None}, "target_height"),
        ("target_dimensions", {"fit_mode": "zoom"}, "fit_mode"),
        ("scale_factor", {}, "not a target-resolution mode"),
        ("target_area", {}, "resolution_mode"),
    ],
)
def test_invalid_targets(mode, kwargs, message):
    if message is None:  # a float holding a whole number is accepted
        assert max(resolve_target(100, 80, mode, **kwargs).content_size) == 2048
        return
    with pytest.raises(ResolutionError, match=message):
        resolve_target(100, 80, mode, **kwargs)


def test_only_the_selected_modes_settings_are_validated():
    junk = {"target_megapixels": float("nan"), "target_edge": -1, "target_width": 0, "target_height": "x"}
    assert resolve_target(10, 10, "target_megapixels", **{**junk, "target_megapixels": 0.0004}).content_size == (20, 20)
    assert resolve_target(10, 10, "target_longest_edge", **{**junk, "target_edge": 30}).content_size == (30, 30)
    g = resolve_target(10, 10, "target_dimensions", **{**junk, "target_width": 5, "target_height": 6})
    assert g.canvas_size == (6, 5)


def test_fit_mode_is_ignored_outside_exact_dimensions():
    assert resolve_target(10, 10, "target_longest_edge", target_edge=30, fit_mode="bogus").fit == "none"


# ----------------------------------------------------------------------------- plans


def test_folder_plans_with_one_configuration():
    branches = [plan(mp(h, w), large_upscale_policy="restore_then_resize").branch for h, w in FOLDER]
    assert branches == ["restore", "restore", "restore", "restore", "downsample"]
    p = plan(mp(1357, 1361))
    assert p.restore.source == (1357, 1361) and p.restore.output == p.restore.virtual == (1997, 2003)
    assert p.reduce_to is None and p.resize_to is None and p.output_size == (1997, 2003)


def test_oversized_policies():
    g = mp(4576, 4576)
    down = plan(g)
    assert (down.branch, down.reduce_to, down.restore, down.uses_model) == ("downsample", (2000, 2000), None, False)
    keep = plan(g, oversized_input_policy="keep_original")
    assert keep.branch == "keep_original" and keep.output_size == (4576, 4576) and not keep.uses_model
    dr = plan(g, oversized_input_policy="downsample_restore")
    assert dr.reduce_to == (2000, 2000) and dr.restore.source == dr.restore.output == (2000, 2000)
    # only target-resolution tiles: 3x3 at overlap 0.25 for 2000 px
    grid = plan_grid(*dr.restore.source, dr.restore.output, 2, 1024, 0.25)
    assert isinstance(grid, DirectGrid) and grid.num_tiles == 9
    cal = plan(g, mode="calibrated", oversized_input_policy="downsample_restore")
    assert cal.restore.source == (2000, 2000) and cal.restore.output == (4000, 4000) and cal.resize_to == (2000, 2000)
    with pytest.raises(ResolutionError, match="oversized_input_policy"):
        plan(g, oversized_input_policy="shrink")


def test_at_target_policies_use_integer_geometry():
    g = mp(2000, 2000)
    assert g.relation == "at_target"
    assert plan(g).branch == "passthrough" and not plan(g).uses_model
    r = plan(g, at_target_policy="restore")
    assert r.branch == "restore_at_target" and r.restore.source == r.restore.output == (2000, 2000)
    # a scale that is not exactly 1 but rounds to the input size is still at the target
    near = mp(2000, 2000, 4.0001)
    assert near.relation == "at_target" and near.scale == (1.0, 1.0)
    with pytest.raises(ResolutionError, match="at_target_policy"):
        plan(g, at_target_policy="skip")


def test_irrelevant_policies_are_not_validated():
    enlarge = mp(1000, 1000, 2.0)
    assert plan(enlarge, oversized_input_policy="?", at_target_policy="?", large_upscale_policy="?").branch == "restore"
    assert plan(mp(4576, 4576), at_target_policy="?", large_upscale_policy="?").branch == "downsample"
    assert plan(mp(2000, 2000), oversized_input_policy="?", large_upscale_policy="?").branch == "passthrough"


def test_large_upscale_policies():
    g = mp(256, 256)
    assert g.content_size == (2000, 2000) and g.scale == (7.8125, 7.8125)
    with pytest.raises(ResolutionError) as info:
        plan(g)
    message = str(info.value)
    for part in ("256x256 -> 2000x2000", "7.812", "at most 4x", "restore_then_resize", "target_megapixels=4"):
        assert part in message
    p = plan(g, large_upscale_policy="restore_then_resize")
    assert p.restore.output == (1024, 1024) and p.resize_to == (2000, 2000) and p.output_size == (2000, 2000)
    # with the 4x family the bounded stage is exactly the native 4x grid
    assert not isinstance(plan_grid(256, 256, p.restore.output, 4, 1024, 0.25), DirectGrid)
    # calibrated: the family's scale is the limit
    cal = plan(mp(800, 800), mode="calibrated", family=2, large_upscale_policy="restore_then_resize")
    assert cal.restore.output == (1600, 1600) and cal.resize_to == (2000, 2000)
    with pytest.raises(ResolutionError, match="at most 2x.*select the 4x calibration family"):
        plan(mp(800, 800), mode="calibrated", family=2)
    assert plan(mp(800, 800), mode="calibrated", family=4).resize_to == (2000, 2000)
    with pytest.raises(ResolutionError, match="large_upscale_policy"):
        plan(g, large_upscale_policy="multistage")


def test_exactly_four_times_is_within_the_direct_range():
    g = resolve_target(500, 400, "target_longest_edge", target_edge=2000)
    assert g.content_size == (2000, 1600) and plan(g).branch == "restore"


def test_crop_restores_only_the_visible_window():
    g = resolve_target(1080, 1920, "target_dimensions", target_width=1200, target_height=1200, fit_mode="crop")
    p = plan(g)
    stage = p.restore
    assert (stage.source, stage.output, stage.virtual, stage.offset) == (
        (1080, 1920), (1200, 1200), (1200, 2133), (0, 466)
    )  # fmt: skip
    assert p.crop_after is None and not p.pad
    grid = plan_grid(*stage.source, stage.output, 2, 1024, 0.25, stage.virtual, stage.offset)
    full = plan_grid(*stage.source, stage.virtual, 2, 1024, 0.25)
    assert (grid.rows, grid.cols) == (2, 2) and (full.rows, full.cols) == (2, 3)
    # identical input coordinates to the full cover image
    assert grid.source_coordinates(0, 5, 1).tolist() == full.source_coordinates(466, 5, 1).tolist()
    assert grid.source_coordinates(0, 5, 0).tolist() == full.source_coordinates(0, 5, 0).tolist()
    # the calibrated mode restores everything, resizes to the cover size and crops
    cal = plan(g, mode="calibrated")
    assert cal.resize_to == (1200, 2133) and cal.crop_after == (0, 466, 1200, 1200)


def test_pad_restores_the_content_and_pads_afterwards():
    g = resolve_target(960, 640, "target_dimensions", target_width=2048, target_height=2048, fit_mode="pad")
    p = plan(g)
    assert p.restore.output == (2048, 1365) and p.pad and p.output_size == (2048, 2048)


def test_crop_and_pad_of_oversized_and_at_target_inputs():
    crop = resolve_target(3000, 2000, "target_dimensions", target_width=1000, target_height=1000, fit_mode="crop")
    assert crop.relation == "oversized" and crop.content_size == (1500, 1000)
    dr = plan(crop, oversized_input_policy="downsample_restore")
    # reduce, crop (no resampling), then restore only the canvas
    assert dr.reduce_to == (1500, 1000) and dr.crop_before == (250, 0, 1000, 1000)
    assert dr.restore.source == dr.restore.output == (1000, 1000)
    assert plan(crop).crop_after == (250, 0, 1000, 1000)
    same = resolve_target(1000, 600, "target_dimensions", target_width=1000, target_height=1000, fit_mode="pad")
    assert same.relation == "at_target"
    passthrough = plan(same)
    assert passthrough.branch == "passthrough" and passthrough.pad and passthrough.reduce_to is None


def test_stretch_reduces_a_shrinking_side_before_direct_restoration():
    g = resolve_target(500, 1000, "target_dimensions", target_width=800, target_height=1000, fit_mode="stretch")
    assert g.relation == "mixed"
    p = plan(g)
    assert p.reduce_to == (500, 800) and p.restore.source == (500, 800) and p.restore.output == (1000, 800)
    grid = plan_grid(*p.restore.source, p.restore.output, 2, 1024, 0.25)
    assert grid.virtual_height / grid.height == 2.0 and grid.virtual_width / grid.width == 1.0
    # calibrated: native restoration, then one anisotropic antialiased resize
    cal = plan(g, mode="calibrated")
    assert cal.reduce_to is None and cal.restore.output == (1000, 2000) and cal.resize_to == (1000, 800)
    # both sides enlarged by different factors: one direct restoration
    both = resolve_target(500, 500, "target_dimensions", target_width=600, target_height=1500, fit_mode="stretch")
    assert plan(both).reduce_to is None and plan(both).restore.output == (1500, 600)


def test_family_size_target_uses_the_native_grid():
    g = mp(1000, 1000)
    assert g.content_size == (2000, 2000)
    p = plan(g)
    assert not isinstance(plan_grid(*p.restore.source, p.restore.output, 2, 1024, 0.25), DirectGrid)


def test_reference_counts_from_the_specification():
    edge = plan(resolve_target(4576, 4576, "target_longest_edge", target_edge=5491))
    assert edge.restore.output == (5491, 5491)
    assert plan_grid(4576, 4576, (5491, 5491), 2, 1024, 0.25).num_tiles == 49
    assert plan(mp(4576, 4576)).restore is None


def test_describe_plan_mentions_the_branch_and_the_geometry():
    text = describe_plan(plan(mp(4576, 4576)), "direct")
    assert "target_megapixels=4" in text and "4576x4576 -> 2000x2000" in text and "0 transformer evaluations" in text
    text = describe_plan(plan(mp(256, 256), large_upscale_policy="restore_then_resize"), "direct")
    assert "not generative" in text and "256x256 -> 1024x1024" in text
    pad = resolve_target(960, 640, "target_dimensions", target_width=2048, target_height=2048, fit_mode="pad")
    text = describe_plan(plan(pad), "direct")
    assert "content 1365x2048" in text and "pad to 2048x2048" in text


def test_materialised_stage_sizes_are_guarded_not_only_the_target():
    """16000x16000 at 256 MP is at the target; calibrated 4x restoration at 1x would need a 64000x64000 buffer."""
    g = mp(16000, 16000, 256.0)
    assert g.relation == "at_target"
    with pytest.raises(ResolutionError, match=r"restoration size of 64000x64000.*beyond the supported maximum"):
        plan(g, mode="calibrated", family=4, at_target_policy="restore")
    # the same request restored directly needs only the 16000x16000 target buffers
    assert plan(g, at_target_policy="restore").restore.output == (16000, 16000)
    # an oversized input reduced and restored the calibrated way: the 4x intermediate is checked too
    big = mp(20000, 20000, 256.0)
    with pytest.raises(ResolutionError, match="restoration size"):
        plan(big, mode="calibrated", family=4, oversized_input_policy="downsample_restore")
    # a 3x calibrated enlargement within the target limit (900 MP) needs a 40000x40000 native 4x buffer
    target = resolve_target(10000, 10000, "target_longest_edge", target_edge=30000)
    with pytest.raises(ResolutionError, match=r"restoration size of 40000x40000"):
        plan(target, mode="calibrated", family=4)
    assert plan(target).restore.output == (30000, 30000)  # direct: only the target


def test_megapixel_bound_does_not_hold_when_a_side_is_raised_to_one_pixel():
    """Documented exception: a side whose exact value rounds to 0 is raised to 1 pixel."""
    g = resolve_target(1, 65536, "target_megapixels", target_megapixels=0.01)
    assert g.content_size == (1, 25600)  # sqrt(10000 / 65536) = 0.39 -> 1, sqrt(10000 * 65536) = 25600
    assert 25600 - 10_000 > (0.39 + 25600) / 2 + 0.25  # far outside the rounding bound
