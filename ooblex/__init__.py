"""Turn a Python function into a live VDO.Ninja video processor."""

import asyncio
import logging
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from queue import SimpleQueue
from threading import Thread
from time import monotonic_ns

import numpy as np
from aiortc import VideoStreamTrack
from aiortc.mediastreams import VIDEO_TIME_BASE, MediaStreamError
from av import VideoFrame
from vdoninja import DEFAULT_HOST, StreamNotYetAvailable, VDONinja, sanitize_stream_id

log = logging.getLogger("ooblex")


class _FrameWorker:
    """Keep model and GL state on one thread without blocking interpreter exit."""

    def __init__(self, transform):
        self.transform = transform
        self.jobs = SimpleQueue()
        # ThreadPoolExecutor joins even stalled callbacks at interpreter exit.
        self.thread = Thread(target=self._run, name="ooblex", daemon=True)

    async def process(self, frame):
        if self.thread.ident is None:
            self.thread.start()
        # serve() awaits each result before submitting another frame.
        result = Future()
        self.jobs.put((frame, result))
        return await asyncio.wrap_future(result)

    def _run(self):
        for frame, result in iter(self.jobs.get, None):
            if result.set_running_or_notify_cancel():
                try:
                    result.set_result(self.transform(frame))
                except StopIteration as exc:
                    # asyncio futures cannot carry StopIteration.
                    error = RuntimeError("processor raised StopIteration")
                    result.set_exception(error.with_traceback(exc.__traceback__))
                except BaseException as exc:  # noqa: BLE001 - propagate to the awaiting task
                    result.set_exception(exc)
            del frame, result

    def stop(self):
        self.jobs.put(None)


class _Output(VideoStreamTrack):
    """The SDK attaches this same track to every viewer's RTP sender."""

    def __init__(self, wake):
        super().__init__()
        self.wake = wake
        self.waiters = set()
        self.start = monotonic_ns()

    def publish(self, pixels):
        # Keep a continuous clock even if the camera reconnects with new timestamps.
        pts = (monotonic_ns() - self.start) * 90000 // 1_000_000_000
        for waiter in self.waiters:
            if not waiter.done():
                waiter.set_result((pixels, pts))
        self.waiters.clear()

    async def recv(self):
        if self.readyState != "live":
            raise MediaStreamError
        waiter = asyncio.get_running_loop().create_future()
        self.waiters.add(waiter)
        self.wake.set()
        try:
            pixels, pts = await waiter
        finally:
            self.waiters.discard(waiter)
        # Each encoder owns its frame. Slow viewers skip ahead independently.
        frame = VideoFrame.from_ndarray(pixels, format="bgr24")
        frame.pts, frame.time_base = pts, VIDEO_TIME_BASE
        return frame

    def stop(self, *, shutdown=False):
        # Closing one aiortc sender must not end the track for the other viewers.
        if shutdown:
            super().stop()
            for waiter in self.waiters:
                if not waiter.done():
                    waiter.set_exception(MediaStreamError())
            self.waiters.clear()


@dataclass
class VideoProcessor:
    """Process the latest BGR frame when a viewer can receive the result."""

    source: str
    output: str
    process: Callable[[np.ndarray], np.ndarray | dict | None]
    password: str | bool | None = None
    host: str = DEFAULT_HOST
    lan: bool = False
    data_only: bool = False

    def __post_init__(self):
        for name in (self.source, self.output):
            if not name or sanitize_stream_id(name) != name:
                raise ValueError("Use 1–64 letters, numbers or underscores per stream ID")
        if self.source == self.output:
            raise ValueError("Input and output stream IDs must be different")

    def run(self):
        """Run until Ctrl-C. Use await serve() inside an existing event loop."""
        try:
            asyncio.run(self.serve())
        except KeyboardInterrupt:
            pass

    def _transform(self, frame):
        result = self.process(frame.to_ndarray(format="bgr24"))
        if result is None:
            return None
        if self.data_only:
            if not isinstance(result, dict):
                raise TypeError("A data-only processor must return a dictionary or None")
            return result
        if (
            not isinstance(result, np.ndarray)
            or result.dtype != np.uint8
            or result.ndim != 3
            or result.shape[2] != 3
            or not result.size
        ):
            raise TypeError("Return a uint8 BGR image (height, width, 3) or None")
        # H.264 with 4:2:0 chroma needs even dimensions. Preserve the whole crop.
        height, width = result.shape[:2]
        if height % 2 or width % 2:
            padded = np.pad(result, ((0, height % 2), (0, width % 2), (0, 0)), mode="edge")
            return np.ascontiguousarray(padded)
        # Detach from any scratch buffer the callback reuses on its next call.
        return result.copy(order="C")

    async def serve(self):
        options = {"turn": False, "stun_servers": []} if self.lan else {}
        reader = VDONinja(self.host, password=self.password, view_retry_interval=10, **options)
        writer = VDONinja(self.host, password=self.password, **options)
        ready = asyncio.Event()
        output = _Output(ready)
        worker = _FrameWorker(self._transform)
        latest = None
        active = None
        failure = None

        def has_viewer():
            # A signaling peer can still be negotiating or have video disabled.
            if not self.data_only and not output.waiters:
                return False
            for peer in writer.peers():
                conn = writer.connection(peer, "publisher")
                if conn and (conn.control_open if self.data_only else conn.allow_video):
                    return True
            return False

        async def receive(event):
            nonlocal active, latest
            track = event.track
            if track.kind != "video":
                return
            active = track
            log.info("Receiving %s", self.source)
            try:
                while active is track:
                    frame = await track.recv()
                    if active is not track:
                        break
                    latest = (track, frame)
                    ready.set()
            except MediaStreamError:
                if active is track:
                    active = None
                    log.info("Waiting for %s to return", self.source)

        def signaling_event(event):
            nonlocal failure
            if event.type == "reconnectFailed" or "already in use" in event.message.lower():
                failure = ConnectionError(event.message)
                ready.set()
            else:
                log.warning("%s", event.message)

        reader.on("track", receive)
        if self.data_only:
            writer.on("dataChannelOpen", lambda event: ready.set())
        for sdk in (reader, writer):
            sdk.on("alert", signaling_event)
            sdk.on("reconnectFailed", signaling_event)
            sdk.on("error", lambda e: log.warning("%s (%s)", e.message, e.error))

        try:
            await reader.connect()
            await writer.connect()
            if self.data_only:
                await writer.announce(self.output)
            else:
                await writer.publish([output], self.output)
            log.info("Publishing %s, waiting for %s", self.output, self.source)
            try:
                await reader.view(self.source, audio=False, downloads=False, timeout=5)
            except StreamNotYetAvailable:
                log.info("Still waiting for the camera")

            while True:
                await ready.wait()
                ready.clear()
                if failure:
                    raise failure
                if latest is None or not has_viewer():
                    continue
                track, frame = latest
                latest = None
                if track is not active:
                    continue
                result = await worker.process(frame)
                if result is None or track is not active:
                    continue
                if self.data_only:
                    writer.send_data(result)
                else:
                    output.publish(result)
        finally:
            worker.stop()
            output.stop(shutdown=True)
            await asyncio.gather(reader.disconnect(), writer.disconnect())
