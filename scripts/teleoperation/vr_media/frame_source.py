"""Latest-frame exchange across Isaac and host Python environments."""
import os
import struct
import time
from pathlib import Path

import numpy as np

HEADER = struct.Struct("!4sQQHH")
DEFAULT_PATH = "/dev/shm/xlevr-rgb-atlas"


def atlas_layout(quality="hd"):
    """Pixel rectangles, in top-left image coordinates, shared with WebXR."""
    scale = {"sd": 1, "balanced": 1.5, "hd": 2}[quality]
    regions = {
        "panorama": (0, 0, 960, 480),
        "front": (0, 480, 320, 240),
        "wrist": (320, 480, 224, 224),
        "overview": (544, 480, 416, 234),
    }
    return {
        "width": int(960 * scale),
        "height": int(720 * scale),
        "codec": {"sd": "avc1.42C01F", "balanced": "avc1.42C028", "hd": "avc1.42C032"}[quality],
        "bitrate": {"sd": 4_000_000, "balanced": 8_000_000, "hd": 12_000_000}[quality],
        # Even rectangle edges avoid sharing chroma samples with adjacent regions.
        "regions": {name: tuple(int(value * scale) // 2 * 2 for value in rect) for name, rect in regions.items()},
    }


class AtlasPublisher:
    def __init__(self, path=DEFAULT_PATH, *, quality="hd"):
        self.path = Path(path)
        self.temp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        self.sequence = 0
        self.last_frames = None
        self.layout = atlas_layout(quality)
        self.canvas = np.zeros((self.layout["height"], self.layout["width"], 3), dtype=np.uint8)

    def publish(self, snapshot):
        if snapshot is None:
            return
        frames, rgb = snapshot
        if self.last_frames == frames:
            return
        import cv2
        width, height = self.layout["width"], self.layout["height"]
        canvas = self.canvas
        for frame, (x, y, w, h) in zip(rgb, self.layout["regions"].values()):
            if frame.shape[:2] != (h, w):
                frame = cv2.resize(frame, (w, h))
            canvas[y:y + h, x:x + w] = frame
        self.sequence += 1
        try:
            fd = os.open(self.temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(fd, "wb") as output:
                output.write(HEADER.pack(b"XVR2", self.sequence, time.monotonic_ns(), width, height))
                output.write(memoryview(canvas).cast("B"))
            os.replace(self.temp, self.path)
        finally:
            self.temp.unlink(missing_ok=True)
        self.last_frames = frames

    def reset(self):
        self.last_frames = None
        self.path.unlink(missing_ok=True)

    close = reset


def read_latest(path, last=None):
    """Read full pixels only when a fresh frame identifier is available."""
    try:
        with Path(path).open("rb") as source:
            header = source.read(HEADER.size)
            if len(header) != HEADER.size:
                return None
            magic, sequence, timestamp, width, height = HEADER.unpack(header)
            if (magic != b"XVR2" or (width, height) not in {(960, 720), (1440, 1080), (1920, 1440)}
                    or time.monotonic_ns() - timestamp > 500_000_000
                    or (sequence, timestamp) == last):
                return None
            data = source.read(width * height * 3 + 1)
    except FileNotFoundError:
        return None
    if len(data) != width * height * 3:
        return None
    return sequence, timestamp, np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
