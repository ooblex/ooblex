"""Turn a Python function into a live VDO.Ninja video processor."""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import monotonic_ns
from typing import Callable

import numpy as np
from aiortc import VideoStreamTrack
from aiortc.mediastreams import MediaStreamError, VIDEO_TIME_BASE
from av import VideoFrame
from vdoninja import DEFAULT_HOST, StreamNotYetAvailable, VDONinja, sanitize_stream_id

log = logging.getLogger("ooblex")


class _Output(VideoStreamTrack):
    """The SDK attaches this same track to every viewer's RTP sender."""

    def __init__(self):
        super().__init__()
        self.ready = asyncio.Event()
        self.start = monotonic_ns()

    def publish(self, pixels):
        self.pixels = pixels
        # Keep a continuous clock even if the camera reconnects with new timestamps.
        self.pts = (monotonic_ns() - self.start) * 90000 // 1_000_000_000
        self.ready.set()
        self.ready = asyncio.Event()

    async def recv(self):
        await self.ready.wait()
        # Each encoder owns its frame. Slow viewers skip ahead independently.
        frame = VideoFrame.from_ndarray(self.pixels, format="bgr24")
        frame.pts, frame.time_base = self.pts, VIDEO_TIME_BASE
        return frame

    def stop(self, *, shutdown=False):
        # Closing one aiortc sender must not end the track for the other viewers.
        if shutdown:
            super().stop()


@dataclass
class VideoProcessor:
    """Call process on the latest BGR frame while the output has a peer."""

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
        # Detach from any scratch buffer the callback reuses on its next call.
        return result.copy(order="C")

    async def serve(self):
        options = {"turn": False, "stun_servers": []} if self.lan else {}
        reader = VDONinja(self.host, password=self.password, view_retry_interval=10, **options)
        writer = VDONinja(self.host, password=self.password, **options)
        output = _Output()
        ready = asyncio.Event()
        latest = None
        active = None
        failure = None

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

            # One worker keeps model state and the GPU context on the same thread.
            loop = asyncio.get_running_loop()
            with ThreadPoolExecutor(max_workers=1) as worker:
                while True:
                    await ready.wait()
                    ready.clear()
                    if failure:
                        raise failure
                    track, frame = latest
                    if track is not active or not writer.peers():
                        continue
                    result = await loop.run_in_executor(worker, self._transform, frame)
                    if result is None or track is not active:
                        continue
                    if self.data_only:
                        writer.send_data(result)
                    else:
                        output.publish(result)
        finally:
            await asyncio.gather(reader.disconnect(), writer.disconnect())
            output.stop(shutdown=True)
