"""Standalone USB WebRTC sender and synthetic video diagnostics."""
import argparse
import asyncio
import os
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from aiohttp import web
import aioice.ice
from aiortc import RTCConfiguration, RTCPeerConnection, RTCRtpSender, RTCSessionDescription, VideoStreamTrack
from av import VideoFrame, CodecContext
import struct
from frame_source import DEFAULT_PATH, atlas_layout, read_latest
from jetson_encoder import JetsonEncoder, jetson_gstreamer

ROOT = Path(__file__).resolve().parent
WEB_UI = ROOT.parents[2] / "source/rl_training/rl_training/xtrainer_utils/XLeVR/web-ui"


class TestTrack(VideoStreamTrack):
    """Moving pattern with four distinct image regions."""

    def __init__(self, quality="hd"):
        super().__init__()
        self.layout = atlas_layout(quality)
        self.started = time.monotonic()
        self.sequence = 0

    async def recv(self):
        await asyncio.sleep(max(0, self.started + self.sequence / 15 - time.monotonic()))
        width, height = self.layout["width"], self.layout["height"]
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        pano_height = self.layout["regions"]["panorama"][3]
        for i, color in enumerate(((60, 90, 180), (30, 170, 80), (180, 80, 30), (160, 50, 140))):
            rgb[:pano_height, i * width // 4:(i + 1) * width // 4] = color
        for name, color in (("front", (40, 180, 240)), ("wrist", (240, 160, 30)), ("overview", (40, 180, 80))):
            x, y, w, h = self.layout["regions"][name]
            rgb[y:y + h, x:x + w] = color
        x = self.sequence * 26 % (width - 48)
        rgb[pano_height // 3:2 * pano_height // 3, x:x + 48] = 255
        frame = VideoFrame.from_ndarray(rgb, format="rgb24")
        frame.pts = int((time.monotonic() - self.started) * 90000)
        frame.time_base = Fraction(1, 90000)
        self.sequence += 1
        return frame


class CameraTrack(VideoStreamTrack):
    def __init__(self, path):
        super().__init__()
        self.path = path
        self.started = time.monotonic_ns()
        self.last = None

    async def recv(self):
        while True:
            latest = await asyncio.to_thread(read_latest, self.path, self.last)
            if latest is not None:
                self.last = latest[:2]
                frame = VideoFrame.from_ndarray(latest[2], format="rgb24")
                frame.pts = max(0, (latest[1] - self.started) * 90000 // 1000000000)
                frame.time_base = Fraction(1, 90000)
                return frame
            await asyncio.sleep(0.01)


def make_encoder(name, width, height):
    """Open a low-latency encoder sized to the actual published atlas."""
    bitrate = {960: 4_000_000, 1440: 8_000_000, 1920: 12_000_000}[width]
    if name == "jetson":
        return JetsonEncoder(width, height, bitrate)
    encoder = CodecContext.create(name, "w")
    encoder.width, encoder.height = width, height
    encoder.pix_fmt = "yuv420p"
    encoder.time_base = Fraction(1, 90000)
    encoder.framerate = Fraction(15)
    encoder.bit_rate = bitrate
    encoder.gop_size = 15
    encoder.max_b_frames = 0
    encoder.options = ({"preset": "p3", "tune": "ull", "profile": "baseline",
                        "zerolatency": "1", "forced-idr": "1", "repeat_headers": "1"}
                       if name == "h264_nvenc" else
                       {"preset": "ultrafast", "tune": "zerolatency", "profile": "baseline",
                        "x264-params": "repeat-headers=1:scenecut=0"})
    encoder.open()
    return encoder


async def create_app(args):
    relay_ip = os.environ.get("XLEVR_RELAY_IP")
    if relay_ip:
        aioice.ice.get_host_addresses = lambda use_ipv4, use_ipv6: [relay_ip]
    peers = set()
    lock = asyncio.Lock()

    async def config(request):
        if args.no_turn:
            return web.json_response({"iceServers": [], "layout": atlas_layout(args.quality)})
        return web.json_response({"iceServers": [{"urls": f"turn:127.0.0.1:{args.turn_port}?transport=tcp",
                                                  "username": args.user, "credential": args.password}], "layout": atlas_layout(args.quality)})

    async def offer(request):
        async with lock:
            for old in list(peers):
                await old.close()
                peers.discard(old)
            pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
            peers.add(pc)

            @pc.on("connectionstatechange")
            async def on_state():
                print("Peer:", pc.connectionState, flush=True)
                if pc.connectionState == "failed":
                    await pc.close()
                    peers.discard(pc)

            try:
                body = await request.json()
                await pc.setRemoteDescription(RTCSessionDescription(sdp=body["sdp"], type="offer"))
                track = TestTrack(args.quality) if args.test else CameraTrack(args.frame_path)
                pc.addTrack(track)
                codecs = [codec for codec in RTCRtpSender.getCapabilities("video").codecs
                          if codec.mimeType == "video/H264" and codec.parameters.get("packetization-mode") == "1"]
                for transceiver in pc.getTransceivers():
                    transceiver.setCodecPreferences(codecs)
                await pc.setLocalDescription(await pc.createAnswer())
                return web.json_response({"type": "answer", "sdp": pc.localDescription.sdp})
            except Exception:
                await pc.close()
                peers.discard(pc)
                raise

    async def h264(request):
        ws = web.WebSocketResponse(max_msg_size=1024)
        await ws.prepare(request)
        track = TestTrack(args.quality) if args.test else CameraTrack(args.frame_path)
        encoder = None
        async def monitor():
            async for message in ws:
                pass
        reader = asyncio.create_task(monitor())
        try:
            while not ws.closed and not reader.done():
                try:
                    frame = await asyncio.wait_for(track.recv(), 1)
                except asyncio.TimeoutError:
                    continue
                if encoder is None or (encoder.width, encoder.height) != (frame.width, frame.height):
                    if isinstance(encoder, JetsonEncoder):
                        await asyncio.to_thread(encoder.close)
                    encoder = await asyncio.to_thread(make_encoder, args.encoder, frame.width, frame.height)
                packets = await asyncio.to_thread(encoder.encode, frame)
                for packet in packets:
                    if isinstance(encoder, JetsonEncoder):
                        payload = struct.pack("!BQ", int(packet.keyframe), packet.timestamp_us) + packet.data
                    else:
                        timestamp = int(packet.pts * packet.time_base * 1_000_000)
                        payload = struct.pack("!BQ", int(packet.is_keyframe), timestamp) + bytes(packet)
                    await asyncio.wait_for(ws.send_bytes(payload), 0.5)
        except (ConnectionError, asyncio.TimeoutError):
            pass
        finally:
            reader.cancel()
            if isinstance(encoder, JetsonEncoder):
                await asyncio.to_thread(encoder.close)
            track.stop()
            await ws.close()
        return ws

    async def close(app):
        await asyncio.gather(*(peer.close() for peer in list(peers)))

    app = web.Application(client_max_size=128 * 1024)
    app.router.add_get("/", lambda request: web.FileResponse(ROOT / "probe.html"))
    app.router.add_get("/config", config)
    app.router.add_get("/h264_receiver.js", lambda request: web.FileResponse(WEB_UI / "h264_receiver.js"))
    app.router.add_post("/offer", offer)
    app.router.add_get("/h264", h264)
    app.on_shutdown.append(close)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8444)
    parser.add_argument("--turn-port", type=int, default=3478)
    parser.add_argument("--user", default="xlevr")
    parser.add_argument("--password", required=True)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--quality", choices=("sd", "balanced", "hd"), default="hd", help="Synthetic test atlas quality")
    parser.add_argument("--no-turn", action="store_true")
    parser.add_argument("--encoder", choices=("auto", "h264_nvenc", "libx264", "jetson"), default="auto")
    parser.add_argument("--frame-path", default=DEFAULT_PATH)
    args = parser.parse_args()
    if args.encoder == "auto":
        args.encoder = "jetson" if Path("/etc/nv_tegra_release").exists() else "h264_nvenc"
    if args.encoder == "jetson":
        jetson_gstreamer()
    print(f"H.264 encoder: {args.encoder}", flush=True)
    web.run_app(create_app(args), host="127.0.0.1", port=args.port)
