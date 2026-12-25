#!/usr/bin/env python3
"""People analytics on the IQ-9075 with the QIM SDK (IMSDK) Python API.

One pipeline, one YAML file per scene (configs/*.yaml): queue, waiting room, door,
cash desk, gate, fitting-room corridor. Runs inside the QIM SDK 2.1 container. Every
heavy stage is a native IMSDK element:

    source -> decode -> tee -+-> queue ------------------------------> qtivcomposer -> encode/display
                             |                                          ^ (GPU blend)
                             +-> qtimlvconverter -> qtimltflite (NPU)    |
                                 -> qtimlpostprocess -> qtiobjtracker    |
                                 -> appsink ==> Python ==> appsrc -> videoconvert (overlay layer)

Python reads the tracked boxes (a few hundred bytes of metadata per frame), runs the
scene's zones and lines (scene.py), and draws only a transparent overlay layer (hud.py).
qtivcomposer blends that layer onto the video on the GPU, so video pixels never pass
through the CPU. `--overlay native` lets qtivoverlay draw IMSDK's standard boxes instead.

Outputs: the annotated video; with --events, events.jsonl (every event) and a JPEG
snapshot per notable event; with --mqtt, tracks, events and a once-a-second status.
--log writes the raw tracker output per frame, which replay.py re-runs offline.

Examples (inside the container):
    python3 people_app.py --scene configs/queue.yaml --input clip.mp4 --output out.mp4
    python3 people_app.py --scene configs/door.yaml --input camera --display
"""

from __future__ import annotations

import argparse
import fcntl
import glob
import json
import os
import re
import struct
import sys
import time
import traceback

import gi
gi.require_version("Gst", "1.0")
gi.require_version("GstVideo", "1.0")
from gi.repository import Gst, GstVideo  # noqa: E402

from qimsdk import (AppSink, AppSrc, Buffer, ImsdkGstLogMode, ImsdkLogLevel, Pipeline,
                    SetImsdkGstLogMode, SetImsdkLogLevel, TextFilter, VideoFilter)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import imsdk_meta as meta  # noqa: E402
from scene import PeopleMonitor, SceneConfig  # noqa: E402
import hud as hudmod  # noqa: E402

SAMPLES = os.path.expanduser("/home/qimsdk/Downloads/qimsdk_samples")
DEFAULT_MODEL = f"{SAMPLES}/models/yolox_quantized.tflite"
DEFAULT_LABELS = f"{SAMPLES}/labels/yolox.json"

def _querycap(path: str) -> tuple[str, bool]:
    """VIDIOC_QUERYCAP: (card name, is a video-capture node)."""
    VIDIOC_QUERYCAP = 0x80685600            # _IOR('V', 0, struct v4l2_capability)
    CAP_VIDEO_CAPTURE, CAP_DEVICE_CAPS = 0x1, 0x80000000
    buf = bytearray(104)
    fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)
    try:
        fcntl.ioctl(fd, VIDIOC_QUERYCAP, buf)
    finally:
        os.close(fd)
    card = bytes(buf[16:48]).split(b"\0")[0].decode(errors="replace")
    caps, dev_caps = struct.unpack_from("<II", buf, 84)
    eff = dev_caps if caps & CAP_DEVICE_CAPS else caps
    return card, bool(eff & CAP_VIDEO_CAPTURE)


def find_webcam() -> str:
    """First USB (UVC) capture node. Works inside the container, which has no
    /sys/class/video4linux; skips Qualcomm's camera-stack nodes."""
    nodes = sorted(glob.glob("/dev/video*"), key=lambda d: int(d[10:] or 0))
    for dev in nodes:
        try:
            card, capture = _querycap(dev)
        except OSError:
            continue
        if capture and card not in ("cam-req-mgr", "cam_sync") \
                and dev not in ("/dev/video32", "/dev/video33"):
            print(f"camera: {dev} ({card})", flush=True)
            return dev
    raise SystemExit("no USB webcam found (plug it in before starting the container)")


def write_jpeg(buf: Gst.Buffer, caps: Gst.Caps, path: str) -> bool:
    """Write an overlaid NV12 frame (hardware buffers may be padded) as a JPEG."""
    import cv2
    import numpy as np
    info = GstVideo.VideoInfo.new_from_caps(caps)
    w, h = info.width, info.height
    strides, offsets = list(info.stride[:2]), list(info.offset[:2])
    vm = GstVideo.buffer_get_video_meta(buf)
    if vm is not None:                      # hardware buffers carry their real layout
        strides, offsets = list(vm.stride[:2]), list(vm.offset[:2])
    ok, mi = buf.map(Gst.MapFlags.READ)
    if not ok:
        return False
    try:
        d = np.frombuffer(mi.data, np.uint8)
        y = d[offsets[0]:offsets[0] + strides[0] * h].reshape(h, strides[0])[:, :w]
        uv = d[offsets[1]:offsets[1] + strides[1] * (h // 2)].reshape(h // 2, strides[1])[:, :w]
        bgr = cv2.cvtColor(np.vstack([y, uv]), cv2.COLOR_YUV2BGR_NV12)
    finally:
        buf.unmap(mi)
    return bool(cv2.imwrite(path, bgr, [cv2.IMWRITE_JPEG_QUALITY, 90]))


class Snapper:
    """Pad probe on qtivoverlay's output: idle until asked, then saves one frame.

    A tee + sink after the overlay would be simpler, but it changes buffer
    allocation upstream and qtivoverlay then fails ("does not have FD memory").
    """

    DELAY_NS = 500_000_000      # let the overlay show the new state first

    def __init__(self, pad: Gst.Pad):
        self.pad = pad
        self.pending: list[tuple[int, str]] = []
        pad.add_probe(Gst.PadProbeType.BUFFER, self._probe)

    def request(self, pts_ns: int, path: str) -> None:
        self.pending.append((pts_ns + self.DELAY_NS, path))

    def _probe(self, pad, info):
        if self.pending:
            buf = info.get_buffer()
            due = [p for p in self.pending if buf.pts >= p[0]]
            for item in due:
                self.pending.remove(item)
                try:
                    write_jpeg(buf, pad.get_current_caps(), item[1])
                except Exception:
                    traceback.print_exc()
        return Gst.PadProbeReturn.OK


class EventWriter:
    """events.jsonl for every event; JSON + JPEG per alert / removal."""

    SNAPSHOT_EVENTS = {"tailgate", "dwell_over", "over_capacity"}

    def __init__(self, outdir: str | None, source: str):
        self.outdir = outdir
        self.source = source
        self.snapper: Snapper | None = None
        self.mqtt = None              # (qtimsgpub element, topic prefix) when --mqtt is set
        self.redis = None             # appsrc feeding qtiredissink (events channel)
        self.last_status = None
        self.count = 0
        self.f = None
        if outdir:
            os.makedirs(outdir, exist_ok=True)
            self.f = open(os.path.join(outdir, "events.jsonl"), "w")

    def handle(self, events: list[dict], frame_idx: int, pts_ns: int) -> None:
        for e in events:
            e["source"] = self.source
            e["frame"] = frame_idx
            print("EVENT", json.dumps(e), flush=True)
            msg = json.dumps(e)
            if self.mqtt:              # IMSDK's own MQTT client publishes the event
                element, prefix = self.mqtt
                element.emit("add-publish", f"{prefix}/events", msg)
            if self.redis is not None:
                self.redis.emit("push-buffer", Gst.Buffer.new_wrapped(msg.encode()))
            if not self.f:
                continue
            self.f.write(json.dumps(e) + "\n")
            self.f.flush()
            if e["event"] in self.SNAPSHOT_EVENTS:
                self.count += 1
                who = e.get("track", e.get("zone", e.get("line", "")))
                stem = f"{self.count:03d}_{e['event']}_{who}"
                with open(os.path.join(self.outdir, stem + ".json"), "w") as jf:
                    json.dump(e, jf, indent=2)
                if self.snapper:
                    self.snapper.request(pts_ns, os.path.join(self.outdir, stem + ".jpg"))

    def status(self, t: float, status: dict) -> None:
        """Once a second (video time): the scene's counts, for dashboards (MQTT)."""
        if not self.mqtt or (self.last_status is not None and t - self.last_status < 1.0):
            return
        self.last_status = t
        element, prefix = self.mqtt
        element.emit("add-publish", f"{prefix}/status", json.dumps(status))

    def close(self) -> None:
        if self.f:
            self.f.close()


class MetadataBridge:
    """appsink callback: parse -> analytics -> rewrite -> appsrc, one buffer per frame."""

    def __init__(self, appsrc: AppSrc, monitor: PeopleMonitor, writer: EventWriter,
                 log_path: str | None, caps_pad=None, hud: "hudmod.Hud | None" = None,
                 live: bool = False):
        self.appsrc = appsrc
        self.monitor = monitor
        self.writer = writer
        self.log = open(log_path, "w") if log_path else None
        self.fps_log, self.fps_at = None, 0.0
        self.caps_pad = caps_pad      # to read the frame size once
        self.hud = hud                # None: native mode (push metadata to qtimetamux)
        self.camera = hud.camera if hud is not None else "CAM 01"
        self.live = live
        self.frames = 0
        self.t0 = None
        self.render_ms = 0.0
        self.visible = True           # H toggles the overlay
        self.hints = None             # key strip, live display only
        self.last_pts = 0
        self._blank = None

    def __call__(self, buf: Buffer) -> None:
        # AppSink turns an exception into a silent flow ERROR, and the muxer/composer
        # would then wait forever for this frame. Print it and push something neutral
        # (the tracker's metadata unchanged, or an empty layer) so the video keeps flowing.
        try:
            self._handle(buf)
        except Exception:
            traceback.print_exc()
            raw = buf.get_raw_buffer()
            if self.hud is not None:
                data = bytes(self.hud.w * self.hud.h * 4)
            else:
                data = raw.extract_dup(0, raw.get_size())
            self._push(data, raw)

    def _push(self, data: bytes, raw) -> None:
        # Gst.Buffer.new_wrapped copies the bytes into a fresh buffer; keep the
        # source timestamps so the muxer/composer and the encoder stay in step.
        gb = Gst.Buffer.new_wrapped(data)
        gb.pts, gb.duration = raw.pts, raw.duration
        self.appsrc.push_buffer(Buffer(gst_buffer=gb))

    def _handle(self, buf: Buffer) -> None:
        raw = buf.get_raw_buffer()
        # Copy the payload out; qimsdk's Buffer.data() returns a view that is
        # already unmapped by the time it reaches us.
        data = raw.extract_dup(0, raw.get_size())
        frame = meta.parse(data)
        if self.t0 is None:
            self.t0 = time.monotonic()
            self._set_aspect()
        self.frames += 1
        if self.fps_log and (self.frames == 1 or time.time() - self.fps_at >= 1):
            self.fps_at = time.time()
            self.fps_log.write(f"{self.fps_at:.3f},{self.frames}\n")
        if self.log:      # raw tracker output, before our relabelling (replay.py input)
            self.log.write(json.dumps({
                "pts": raw.pts, "ts": frame.timestamp_ns,
                "boxes": [[b.track_id, b.label, round(b.confidence, 1),
                           round(b.x, 4), round(b.y, 4), round(b.w, 4), round(b.h, 4)]
                          for b in frame.boxes]}) + "\n")
        t = (raw.pts if raw.pts != Gst.CLOCK_TIME_NONE else frame.timestamp_ns) / 1e9
        events = self.monitor.update(t, frame)
        self.writer.handle(events, self.frames, raw.pts)
        self.writer.status(t, self.monitor.status())
        if self.hud is None:
            self._push(meta.serialize(frame), raw)
            return
        t0 = time.perf_counter()
        self.last_pts = raw.pts
        if not self.visible:
            if self._blank is None:
                self._blank = bytes(self.hud.w * self.hud.h * 4)
            self._push(self._blank, raw)
            return
        clock = time.strftime("%H:%M:%S") if self.live else hudmod.clock_text(t)
        layer = self.hud.render_straight(self.monitor.scene(), clock=clock, hints=self.hints)
        self._push(layer.tobytes(), raw)
        self.render_ms += (time.perf_counter() - t0) * 1000

    def _set_aspect(self) -> None:
        caps = self.caps_pad.get_current_caps() if self.caps_pad else None
        if caps:
            # GStreamer 1.26's Python overrides wrap structures; the caps string
            # is the portable way to read two integers.
            cs = caps.to_string()
            m = [re.search(rf"{k}=\(int\)(\d+)", cs) for k in ("width", "height")]
            w, h = (int(x.group(1)) if x else 0 for x in m)
            if w and h:
                self.monitor.set_aspect(w / h)
                print(f"frame: {w}x{h}", flush=True)

    def close(self) -> None:
        for f in (self.log, self.fps_log):
            if f:
                f.close()


class Keys:
    """Keyboard for the live display. waylandsink doesn't forward key presses, so a
    thread reads the keyboards directly from /dev/input (Linux evdev; the container
    gets read access in start_container.sh). Keys act whichever window has focus."""

    EV_KEY = 1
    CODES = {16: "q", 1: "escape", 35: "h", 25: "p"}   # linux/input-event-codes.h

    def __init__(self, pipeline, bridge, args):
        self.pipeline, self.bridge, self.args = pipeline, bridge, args
        self.exit_code = 0
        bridge.hints = [("Q", "Quit"), ("H", "Hide overlay"), ("P", "Snapshot")]
        import threading
        threading.Thread(target=self._evdev_loop, daemon=True).start()

    def _evdev_loop(self):
        import select
        fmt = "llHHi"                   # struct input_event on 64-bit: timeval, type, code, value
        size = struct.calcsize(fmt)
        fds, last_scan = {}, 0.0
        while True:
            if time.monotonic() - last_scan > 2.0:      # pick up keyboards plugged in later
                last_scan = time.monotonic()
                for path in glob.glob("/dev/input/event*"):
                    if path not in fds.values():
                        try:
                            fds[os.open(path, os.O_RDONLY | os.O_NONBLOCK)] = path
                        except OSError:
                            pass
            if not fds:
                time.sleep(1.0)
                continue
            ready, _, _ = select.select(list(fds), [], [], 0.5)
            for fd in ready:
                try:
                    data = os.read(fd, size * 64)
                except OSError:                          # unplugged
                    os.close(fd)
                    fds.pop(fd, None)
                    continue
                for i in range(0, len(data) - size + 1, size):
                    _, _, etype, code, value = struct.unpack_from(fmt, data, i)
                    if etype == self.EV_KEY and value == 1 and code in self.CODES:
                        self.on_key(self.CODES[code])

    def probe(self, pad, info):
        ev = info.get_event()
        if ev.type == Gst.EventType.NAVIGATION and \
                GstVideo.Navigation.event_get_type(ev) == GstVideo.NavigationEventType.KEY_PRESS:
            ok, key = GstVideo.Navigation.event_parse_key_event(ev)
            if ok:
                self.on_key(key.lower())
        return Gst.PadProbeReturn.OK

    def on_key(self, key):
        if key in ("q", "escape"):
            self._stop(0)
        elif key == "h":
            self.bridge.visible = not self.bridge.visible
        elif key == "p":
            w = self.bridge.writer
            if w.snapper and w.outdir:
                path = os.path.join(w.outdir, time.strftime("snapshot_%Y%m%d_%H%M%S.jpg"))
                w.snapper.request(self.bridge.last_pts - w.snapper.DELAY_NS, path)
                print("snapshot:", path, flush=True)

    def _stop(self, code):
        self.exit_code = code
        # EOS from a fresh thread: this one belongs to the video sink.
        import threading
        threading.Thread(target=self.pipeline.stop, daemon=True).start()


def delegate_options(args) -> str:
    """QNN delegate options as a GstStructure string. The IQ-9075 has two NPU cores;
    --npu-core picks one per process, so several cameras can be split across both.
    --perf-mode 1 (burst) raises the NPU clock; the delegate's default keeps it low."""
    opts = ["backend_type=htp"]
    if args.npu_core is not None:
        opts.append(f"htp_device_id=(string){args.npu_core}")
    if args.perf_mode is not None:
        opts.append(f"htp_performance_mode=(string){args.perf_mode}")
    return "QNNExternalDelegate," + ",".join(opts) + ";"


def video_size(args) -> tuple[int, int, str]:
    """Frame size and rate, known before the pipeline starts (the layer's caps need them)."""
    if args.input == "camera" or args.input.startswith("/dev/video"):
        return args.width, args.height, "30/1"
    import cv2
    cap = cv2.VideoCapture(args.input)
    w, h, fps = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), \
        cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not (w and h):
        raise SystemExit(f"cannot read the frame size of {args.input}")
    return w, h, f"{int(round(fps * 1000))}/1000" if fps else "30/1"


def build_pipeline(args, bridge_factory):
    """bridge_factory(appsrc, caps_pad) -> MetadataBridge."""
    p = Pipeline("people")
    hud_mode = args.overlay == "hud"

    # --- source -------------------------------------------------------------
    live = args.input == "camera" or args.input.startswith("/dev/video")
    if live:
        dev = find_webcam() if args.input == "camera" else args.input
        (p.add("v4l2src", "src", "device", dev)
          # MJPG: USB webcams only reach 30 FPS at 720p+ in MJPG, not raw YUYV.
          .add("capsfilter", "camcaps", "caps", Gst.Caps.from_string(
              f"image/jpeg,width={args.width},height={args.height},framerate=30/1"))
          .add("jpegdec", "jdec")
          # jpegdec writes I420 to system memory; the ML converter needs NV12 in
          # dmabuf (FD) memory. videoconvert -> NV12 on the CPU, then
          # qtivtransform copies into hardware buffers (it rejects I420).
          .add("videoconvert", "cpuconv", "n-threads", 4)
          .add("capsfilter", "cpunv12", "caps",
               Gst.Caps.from_string("video/x-raw,format=NV12"))
          .add("qtivtransform", "conv"))
        trunk = ["src", "camcaps", "jdec", "cpuconv", "cpunv12", "conv"]
    else:
        (p.add("filesrc", "src", "location", args.input)
          .add("qtdemux", "demux")
          .add("h264parse", "parse")
          # Relabels "progressive-high" H.264 (common in phone and stock clips) as plain
          # High, which the hardware decoder lists; set per file in on_pad() below.
          .add("capssetter", "fixprofile", "caps", Gst.Caps.from_string("video/x-h264"))
          .add("v4l2h264dec", "dec", "capture-io-mode", 4, "output-io-mode", 4))
        trunk = ["parse", "fixprofile", "dec"]   # src -> demux is linked below
    p.add_stream_filter("nv12", VideoFilter().format("NV12"))
    p.add("tee", "split")
    trunk += ["nv12", "split"]

    # --- ML branch: preprocess -> NPU -> postprocess -> tracker -> Python ----
    (p.add("queue", "qml")
      .add("qtimlvconverter", "pre")
      .add("queue", "qinf")
      .add("qtimltflite", "infer", "model", args.model, "delegate", "external",
           "external-delegate-path", "libQnnTFLiteDelegate.so",
           "external-delegate-options", delegate_options(args))
      .add("queue", "qpost")
      # results: qtimlpostprocess keeps only the 5 most confident detections per
      # frame unless told otherwise; a queue of eight loses three people. 50 is the max.
      .add("qtimlpostprocess", "post", "module", "yolov8", "labels", args.labels,
           "settings", json.dumps({"confidence": args.confidence}),
           "results", args.max_results, "bbox-stabilization", args.stabilize)
      .add_stream_filter("mltext", TextFilter())
      .add("qtiobjtracker", "tracker", "algo", "bytetrack"))

    appsrc = (AppSrc("meta_out")
              .set("is-live", False, "block", True, "stream-type", 0)
              .set("format", AppSrc.Format.TIME))
    bridge = None   # created below, once the tee exists to read the frame size
    appsink = (AppSink("meta_in")
               .set("emit-signals", True, "sync", False, "max-buffers", 0, "drop", False,
                    # No preroll wait: appsink only emits samples in PLAYING, and the
                    # video sink cannot preroll until Python has fed qtimetamux.
                    "async", False)
               .set_buffer_consumer(lambda b: bridge(b)))
    p.add(appsink).add(appsrc)
    bridge = bridge_factory(appsrc, p.get("split").get_raw().get_static_pad("sink"))

    # --- display branch -------------------------------------------------------
    if hud_mode:
        # Video into the composer's first input; Python's overlay layer into the second.
        # videoconvert copies the layer from Python's memory into a hardware buffer
        # the composer can blend (qtivcomposer and qtivtransform reject plain memory).
        (p.add("queue", "qvid")
          .add("capsfilter", "lcaps", "caps", Gst.Caps.from_string("video/x-raw,format=RGBA"))
          .add("videoconvert", "lconv", "n-threads", 4)
          .add("queue", "qlayer")
          .add("qtivcomposer", "mix")
          .add("capsfilter", "mixcaps", "caps", Gst.Caps.from_string("video/x-raw,format=NV12")))
        head = ["mix", "mixcaps"]
    else:
        # Frames wait in qtimetamux for their metadata; qtivoverlay draws the boxes.
        p.add("queue", "qvid").add("qtimetamux", "mux").add("qtivoverlay", "overlay")
        head = ["mux", "overlay"]
    if args.display:
        p.add("waylandsink", "sink", "fullscreen", True, "async", False,
              # A live preview shows frames as soon as they're ready; syncing them to
              # the clock dropped most of them as late (7.8 vs 24.5 FPS measured).
              "sync", live and args.sync)
        tail = ["sink"]
    else:
        (p.add("queue", "qenc")
          # File input: import the decoder's dmabufs (zero copy). Camera frames
          # from qtivtransform can't be queued that way, so the encoder copies (4).
          .add("v4l2h264enc", "enc", "capture-io-mode", 4,
               "output-io-mode", 4 if live else 5)
          .add("h264parse", "encparse")
          .add("mp4mux", "mp4")
          .add("filesink", "sink", "location", args.output, "async", False))
        tail = ["qenc", "enc", "encparse", "mp4", "sink"]

    if not live:
        # qtdemux adds a pad per stream once it has read the file. Link only the video:
        # with an audio track (most phone and stock clips) a plain link can pick the
        # audio pad, and the pipeline stops with "not-linked" before the first frame.
        p.link("src", "demux")
        parse_sink = p.get("parse").get_raw().get_static_pad("sink")
        fix_el = p.get("fixprofile").get_raw()

        def on_pad(_demux, pad):
            if not pad.get_name().startswith("video") or parse_sink.is_linked():
                return
            caps = pad.get_current_caps()
            if caps and "progressive-high" in caps.to_string():
                # v4l2h264dec accepts baseline, main, high and constrained-high only;
                # progressive-high is High with one constraint flag set, so it decodes.
                fix_el.set_property(
                    "caps", Gst.Caps.from_string("video/x-h264,profile=(string)high"))
            pad.link(parse_sink)
        p.get("demux").get_raw().connect("pad-added", on_pad)
    p.link(*trunk)
    src_el = p.get("meta_out").get_raw()
    if hud_mode:
        w, h, fps = args.size
        src_el.set_property("caps", Gst.Caps.from_string(
            f"video/x-raw,format=BGRA,width={w},height={h},framerate={fps}"))
        p.link("split", "qvid", "mix")                 # sink_0: the video
        p.link("meta_out", "lconv", "lcaps", "qlayer", "mix")   # sink_1: the layer
    else:
        p.link("split", "qvid", "mux")
        # Pipeline.link() would aim appsrc at metamux's (already linked) video pad;
        # link it by hand to a data_%u request pad, where metadata belongs.
        src_el.set_property("caps", Gst.Caps.from_string("text/x-raw,format=utf8"))
        if not src_el.link_pads("src", p.get("mux").get_raw(), "data_%u"):
            raise RuntimeError("could not link appsrc to qtimetamux data pad")
    p.link(*head, *tail)
    ml_chain = ["split", "qml", "pre", "qinf", "infer", "qpost", "post", "mltext", "tracker"]
    if args.mqtt or args.redis:
        # Messaging, in IMSDK elements. The tracker's output is split: one copy goes to
        # Python, the other through qtimlmetaparser (JSON, class names kept) to Redis
        # and/or MQTT, every frame, without touching Python. Python adds the events
        # (and an MQTT status message once a second).
        (p.add("tee", "ttee")
          .add("queue", "qjson", "leaky", 2, "max-size-buffers", 30)
          .add("qtimlmetaparser", "tojson", "module", "json")
          .add("tee", "jtee"))
        p.link(*ml_chain, "ttee", "meta_in")
        p.link("ttee", "qjson", "tojson", "jtee")
        if args.redis:
            host, _, port = args.redis.partition(":")
            rkw = ("host", host, "port", int(port or 6379), "sync", False, "async", False)
            ev = (AppSrc("redis_ev")
                  .set("is-live", True, "format", AppSrc.Format.TIME, "do-timestamp", True))
            (p.add("queue", "qredis")
              .add("qtiredissink", "redis_tracks", "channel", f"{args.redis_channel}:tracks", *rkw)
              .add(ev)
              .add("qtiredissink", "redis_events", "channel", f"{args.redis_channel}:events", *rkw))
            p.link("jtee", "qredis", "redis_tracks")
            ev_el = p.get("redis_ev").get_raw()
            ev_el.set_property("caps", Gst.Caps.from_string("text/x-raw,format=utf8"))
            if not ev_el.link(p.get("redis_events").get_raw()):
                raise RuntimeError("could not link the Redis events source")
            bridge.writer.redis = ev_el
        if args.mqtt:
            host, _, port = args.mqtt.partition(":")
            conf = f"/tmp/people_mqtt_{args.topic_id}.conf"
            with open(conf, "w") as f:
                f.write(f"mqtt_version = MQTTV311\nid = people-{args.topic_id}-{os.getpid()}\nqos = 1\n")
            (p.add("queue", "qmqtt")
              .add("qtimsgpub", "msgpub", "protocol", "mqtt", "host", host,
                   "port", int(port or 1883), "topic", f"{args.mqtt_topic}/tracks",
                   "config", conf, "async", False, "sync", False))
            p.link("jtee", "qmqtt", "msgpub")
            bridge.writer.mqtt = (p.get("msgpub").get_raw(), args.mqtt_topic)
    else:
        p.link(*ml_chain, "meta_in")
    def on_eos(*_):
        appsrc.end_of_stream()
        if bridge.writer.redis is not None:
            bridge.writer.redis.emit("end-of-stream")
    appsink.set_eos_handler(on_eos)
    if args.snapshots:
        bridge.writer.snapper = Snapper(p.get(head[-1]).get_raw().get_static_pad("src"))
    keys = None
    if args.display and hud_mode:
        keys = Keys(p, bridge, args)
        p.get("sink").get_raw().get_static_pad("sink").add_probe(
            Gst.PadProbeType.EVENT_UPSTREAM, keys.probe)
    return p, bridge, keys


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True, help="scene file, e.g. configs/queue.yaml")
    ap.add_argument("--input", required=True, help="video file (.mp4/.mov, H.264), "
                    "'camera' (first USB webcam) or /dev/videoN")
    ap.add_argument("--output", default="people_out.mp4", help="annotated MP4 path")
    ap.add_argument("--display", action="store_true", help="show on screen instead of MP4")
    ap.add_argument("--sync", action="store_true",
                    help="sync live display to the clock (default off: lowest latency)")
    ap.add_argument("--events", default="",
                    help="folder for events.jsonl and event snapshots ('' = none)")
    ap.add_argument("--overlay", choices=["hud", "native"], default="hud",
                    help="hud: our overlay layer, GPU-composited (default); "
                         "native: IMSDK's qtivoverlay boxes")
    ap.add_argument("--camera-name", default=None, help="label in the overlay's corner "
                    "(default: the scene file's camera)")
    ap.add_argument("--mqtt", metavar="HOST[:PORT]",
                    help="publish tracks, events and status to this MQTT broker (qtimsgpub)")
    ap.add_argument("--mqtt-topic", default=None,
                    help="topic prefix (default: people/<scene name>)")
    ap.add_argument("--redis", metavar="HOST[:PORT]",
                    help="publish tracks and events to Redis pub/sub (qtiredissink)")
    ap.add_argument("--redis-channel", default=None,
                    help="channel prefix (default: people:<scene name>)")
    ap.add_argument("--no-snapshots", dest="snapshots", action="store_false",
                    help="no JPEG snapshots")
    ap.add_argument("--log", help="raw per-frame tracker output (JSONL), for replay.py")
    ap.add_argument("--fps-log", help="clock time and frames so far, once a second (CSV), "
                    "for all_at_once.py")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--labels", default=DEFAULT_LABELS)
    ap.add_argument("--confidence", type=float, default=None,
                    help="detector threshold in percent (default: the scene file's)")
    ap.add_argument("--max-results", type=int, default=50,
                    help="detections kept per frame by qtimlpostprocess (its default is 5)")
    ap.add_argument("--npu-core", type=int, choices=[0, 1], default=None,
                    help="NPU core for this stream (default: the delegate's choice)")
    ap.add_argument("--perf-mode", type=int, default=None,
                    help="QNN HTP performance mode (1 = burst; default: the delegate's)")
    ap.add_argument("--stabilize", action="store_true",
                    help="qtimlpostprocess bbox-stabilization (smooths box jitter)")
    ap.add_argument("--width", type=int, default=1280, help="camera capture width")
    ap.add_argument("--height", type=int, default=720, help="camera capture height")
    ap.add_argument("--verbose", action="store_true",
                    help="IMSDK debug logging (includes per-frame NPU timings)")
    args = ap.parse_args()

    cfg = SceneConfig.load(args.scene)
    for problem in cfg.edge_problems():
        print(f"warning: {problem}", file=sys.stderr)
    if args.camera_name:
        cfg.camera = args.camera_name
    if args.confidence is None:
        args.confidence = cfg.confidence
    args.topic_id = re.sub(r"[^a-z0-9]+", "-", cfg.name.lower()).strip("-")
    if args.mqtt_topic is None:
        args.mqtt_topic = f"people/{args.topic_id}"
    if args.redis_channel is None:
        args.redis_channel = f"people:{args.topic_id}"
    # The App Builder logs GStreamer at debug level by default (tens of MB per run).
    # Its default "ImsdkLog" mode also forces per-frame LOG output from every qti
    # element; plain GStreamer logging at warning level keeps a long demo's log small.
    if not args.verbose:
        SetImsdkGstLogMode(ImsdkGstLogMode.GstLog)
    SetImsdkLogLevel(ImsdkLogLevel.Debug if args.verbose else ImsdkLogLevel.Warning)

    writer = EventWriter(args.events or None, os.path.basename(args.input))
    live = args.input == "camera" or args.input.startswith("/dev/video")
    args.size = video_size(args)
    hud = hudmod.Hud(args.size[0], args.size[1], camera=cfg.camera) \
        if args.overlay == "hud" else None

    def factory(appsrc, caps_pad):
        return MetadataBridge(appsrc, PeopleMonitor(cfg), writer, args.log, caps_pad,
                              hud=hud, live=live)

    pipeline, bridge, keys = build_pipeline(args, factory)
    if args.fps_log:
        bridge.fps_log = open(args.fps_log, "w")
    # Ctrl-C sends EOS through both branches so the MP4 is finalized, not truncated.
    pipeline.eos(True)
    t0 = time.monotonic()
    try:
        pipeline.execute()
    finally:
        writer.close()
        bridge.close()
        wall = time.monotonic() - t0
        print(f"frames={bridge.frames} wall={wall:.1f}s "
              f"end-to-end={bridge.frames / wall if wall else 0:.1f} FPS"
              + (f" overlay={bridge.render_ms / max(1, bridge.frames):.1f} ms/frame"
                 if hud else ""), flush=True)
    if keys and keys.exit_code:
        sys.exit(keys.exit_code)


if __name__ == "__main__":
    main()
