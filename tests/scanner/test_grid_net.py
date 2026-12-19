"""SD-194: the grid pitch from a learned line map (the network is replaced by a map drawn here)."""

import numpy as np

from ecgscan.config import load_yaml
from ecgscan.contract.models import WARNING_CODES
from ecgscan.geometry.grid_net import estimate_grid_from_net
from ecgscan.i18n import strings

CFG = {"enabled": True, "target_long_px": 3000.0, "min_px_per_mm": 4.0, "max_px_per_mm": 30.0}


def _line_map(shape, pitch_px: float) -> np.ndarray:
    """A grid's line probability: a 1-mm line every ``pitch_px``, a stronger 5-mm line every fifth."""
    h, w = shape[:2]
    p = np.full((h, w), 0.02, np.float32)
    for i, x in enumerate(np.arange(5.0, w, pitch_px)):
        p[:, int(x)] = 0.95 if i % 5 == 0 else 0.6
    for i, y in enumerate(np.arange(5.0, h, pitch_px)):
        p[int(y), :] = 0.95 if i % 5 == 0 else 0.6
    return p


def test_the_pitch_comes_back_in_the_photos_own_pixels():
    photo = np.full((1500, 2250, 3), 200, np.uint8)             # 2250 px long: resized x1.333 to 3000
    k = 3000.0 / 2250
    est = estimate_grid_from_net(photo, CFG, probability=lambda small: _line_map(small.shape, 10.0))
    assert est is not None and est.channel.startswith("net:")
    assert abs(est.px_per_mm - 10.0 / k) < 0.05 * 10.0 / k       # 7.5 px/mm on the photo, whatever the map's scale


def test_nothing_without_the_switch_or_the_model_or_a_grid():
    photo = np.full((1000, 1500, 3), 200, np.uint8)
    assert estimate_grid_from_net(photo, {**CFG, "enabled": False}, probability=lambda s: _line_map(s.shape, 10.0)) is None
    assert estimate_grid_from_net(photo, {**CFG, "model": "models/no_such/grid_unet.onnx", "sha256": None}) is None
    flat = estimate_grid_from_net(photo, CFG, probability=lambda s: np.full(s.shape[:2], 0.02, np.float32))
    assert flat is None or flat.confidence < 0.3


def test_the_switch_is_off_and_the_warning_is_known_and_translated():
    assert load_yaml("pipeline")["geometry"]["grid_net"]["enabled"] is False
    assert "GRID_FROM_NET" in WARNING_CODES
    for lang in ("ru", "uz"):
        assert strings(lang)["warning.GRID_FROM_NET"].strip()
