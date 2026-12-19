"""Regression checks for the layout shared by the simulator and headset."""
import numpy as np
import pytest

from scripts.teleoperation.vr_media.frame_source import AtlasPublisher, atlas_layout, read_latest


@pytest.mark.parametrize("quality, size", [
    ("sd", (960, 720)), ("balanced", (1440, 1080)), ("hd", (1920, 1440)),
])
def test_atlas_layout_and_latest_frame(tmp_path, quality, size):
    layout = atlas_layout(quality)
    assert (layout["width"], layout["height"]) == size
    colors = [(10, 40, 80), (20, 100, 30), (200, 20, 30), (100, 60, 200)]
    images = []
    for (x, y, width, height), color in zip(layout["regions"].values(), colors):
        assert all(value % 2 == 0 for value in (x, y, width, height))
        assert x + width <= size[0] and y + height <= size[1]
        images.append(np.full((height, width, 3), color, dtype=np.uint8))
    publisher = AtlasPublisher(tmp_path / "atlas", quality=quality)
    publisher.publish(((1, 1, 1, 1), images))
    sequence, timestamp, pixels = read_latest(publisher.path)
    assert pixels.shape == (size[1], size[0], 3)
    for (x, y, width, height), color in zip(layout["regions"].values(), colors):
        assert np.all(pixels[y:y + height, x:x + width] == color)
    assert read_latest(publisher.path, (sequence, timestamp)) is None
    publisher.publish(((1, 1, 1, 1), images))
    assert read_latest(publisher.path)[:2] == (sequence, timestamp)
    publisher.reset()
    assert read_latest(publisher.path) is None


def test_overview_disabled_keeps_fourth_region_black(tmp_path):
    layout = atlas_layout("sd")
    publisher = AtlasPublisher(tmp_path / "atlas", quality="sd")
    images = [np.full((h, w, 3), 128, dtype=np.uint8)
              for x, y, w, h in list(layout["regions"].values())[:3]]
    publisher.publish(((1, 1, 1), images))
    _, _, pixels = read_latest(publisher.path)
    x, y, w, h = layout["regions"]["overview"]
    assert np.all(pixels[y:y+h, x:x+w] == 0)
