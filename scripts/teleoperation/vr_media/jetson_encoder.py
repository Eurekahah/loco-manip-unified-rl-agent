"""Low-latency Jetson H.264 encoder using the JetPack GStreamer plugins."""
from dataclasses import dataclass


@dataclass(frozen=True)
class EncodedFrame:
    data: bytes
    timestamp_us: int
    keyframe: bool


def jetson_gstreamer():
    try:
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
    except (ImportError, ValueError) as exc:
        raise RuntimeError("Jetson encoding requires python3-gi and GStreamer; use the JetPack system Python or a venv with system site packages") from exc
    Gst.init(None)
    for plugin in ("appsrc", "nvvidconv", "nvv4l2h264enc", "h264parse", "appsink"):
        if Gst.ElementFactory.find(plugin) is None:
            raise RuntimeError(f"Missing GStreamer element {plugin}; install the JetPack multimedia/GStreamer packages")
    return Gst


class JetsonEncoder:
    def __init__(self, width, height, bitrate):
        self.width = width
        self.height = height
        self.gst = gst = jetson_gstreamer()
        # I420 is supplied by PyAV; nvvidconv uploads it to the encoder's NVMM buffers.
        self.pipeline = gst.parse_launch(
            f"appsrc name=source is-live=true format=time block=true "
            f"caps=video/x-raw,format=I420,width={width},height={height},framerate=15/1 ! "
            "nvvidconv ! video/x-raw(memory:NVMM),format=NV12 ! "
            f"nvv4l2h264enc bitrate={bitrate} control-rate=1 profile=0 "
            "iframeinterval=15 idrinterval=15 insert-sps-pps=true num-B-Frames=0 maxperf-enable=true ! "
            "h264parse config-interval=-1 ! video/x-h264,stream-format=byte-stream,alignment=au ! "
            "appsink name=sink sync=false max-buffers=2"
        )
        self.source = self.pipeline.get_by_name("source")
        self.sink = self.pipeline.get_by_name("sink")
        self.bus = self.pipeline.get_bus()
        if self.pipeline.set_state(gst.State.PLAYING) == gst.StateChangeReturn.FAILURE:
            self.close()
            raise RuntimeError("Could not start Jetson H.264 encoder")

    def encode(self, frame):
        gst = self.gst
        timestamp_us = int(frame.pts * frame.time_base * 1_000_000)
        pixels = frame.to_ndarray(format="yuv420p").tobytes()
        buffer = gst.Buffer.new_allocate(None, len(pixels), None)
        buffer.fill(0, pixels)
        buffer.pts = timestamp_us * 1000
        buffer.duration = gst.SECOND // 15
        if self.source.emit("push-buffer", buffer) != gst.FlowReturn.OK:
            raise RuntimeError("Jetson H.264 encoder rejected input frame")
        # No B frames or lookahead: one complete access unit per submitted frame.
        sample = self.sink.emit("try-pull-sample", 2 * gst.SECOND)
        if sample is None:
            error = self.bus.pop_filtered(gst.MessageType.ERROR)
            if error is not None:
                details, debug = error.parse_error()
                raise RuntimeError(f"Jetson H.264 encoder failed: {details}: {debug}")
            raise RuntimeError("Jetson H.264 encoder timed out waiting for an access unit")
        output = sample.get_buffer()
        return [EncodedFrame(output.extract_dup(0, output.get_size()), timestamp_us,
                             not output.has_flags(gst.BufferFlags.DELTA_UNIT))]

    def close(self):
        self.pipeline.set_state(self.gst.State.NULL)
