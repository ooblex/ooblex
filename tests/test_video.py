"""Exercise decoded pixels over local WebRTC. No camera, account or cloud services."""

import asyncio
import threading
import time
import unittest
from contextlib import suppress

import numpy as np
from aiortc import VideoStreamTrack
from aiortc.codecs.h264 import H264Encoder
from aiortc.mediastreams import VIDEO_TIME_BASE
from av import VideoFrame
from vdoninja import VDONinja
from vdoninja.signalserver import serve

from ooblex import VideoProcessor


class Camera(VideoStreamTrack):
    async def recv(self):
        pts, base = await self.next_timestamp()
        pixels = np.zeros((180, 320, 3), np.uint8)
        pixels[:, :160] = (20, 50, 160)
        # Eight vertical bars carry a frame counter across both video codecs.
        for bit in range(8):
            if (pts // 3000) & (1 << bit):
                pixels[:64, bit * 40 : (bit + 1) * 40] = 255
        video = VideoFrame.from_ndarray(pixels, format="bgr24")
        video.pts, video.time_base = pts, base
        return video


class ProcessorTest(unittest.TestCase):
    def test_feedback_loop(self):
        with self.assertRaises(ValueError):
            VideoProcessor("cam", "cam", lambda x: x)

    def test_odd_crop_preserves_edges_and_encodes_h264(self):
        pixels = np.arange(180 * 320 * 3, dtype=np.uint8).reshape(180, 320, 3)
        source = VideoFrame.from_ndarray(pixels, format="bgr24")
        processor = VideoProcessor("camera", "result", lambda frame: frame[:-1, :-1])
        padded = processor._transform(source)
        self.assertEqual(padded.shape, pixels.shape)
        np.testing.assert_array_equal(padded[:-1, :-1], pixels[:-1, :-1])
        np.testing.assert_array_equal(padded[-1], padded[-2])
        np.testing.assert_array_equal(padded[:, -1], padded[:, -2])

        video = VideoFrame.from_ndarray(padded, format="bgr24")
        video.pts, video.time_base = 0, VIDEO_TIME_BASE
        packets, _ = H264Encoder().encode(video)
        self.assertTrue(packets)


class LiveTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        server = await serve("127.0.0.1", 0)
        self.addAsyncCleanup(server.wait_closed)
        self.addCleanup(server.close)
        self.host = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        self.camera = await self.peer()
        await self.camera.publish([Camera()], "camera")

    async def peer(self):
        peer = VDONinja(self.host, turn=False, stun_servers=[], password="local test")
        self.addAsyncCleanup(peer.disconnect)
        await peer.connect()
        return peer

    def start(self, process, **options):
        processor = VideoProcessor(
            "camera", "result", process, password="local test", host=self.host, lan=True, **options
        )
        task = asyncio.create_task(processor.serve())

        async def stop():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

        self.addAsyncCleanup(stop)
        return task

    async def watch(self):
        viewer = await self.peer()
        tracks = asyncio.Queue()
        viewer.on("track", lambda event: tracks.put_nowait(event.track))
        await viewer.view("result", audio=False, timeout=5)
        return viewer, await asyncio.wait_for(tracks.get(), 5)

    async def test_cancellation_disconnects_while_callback_is_busy(self):
        started = asyncio.Event()
        release = threading.Event()
        finished = threading.Event()
        loop = asyncio.get_running_loop()

        def blocked(frame):
            loop.call_soon_threadsafe(started.set)
            release.wait(5)  # Bound the test even if shutdown regresses.
            finished.set()
            return frame

        task = self.start(blocked)
        try:
            await self.watch()
            await asyncio.wait_for(started.wait(), 5)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertFalse(finished.is_set())
        finally:
            release.set()

    async def test_video_disabled_does_not_run_filter(self):
        called = threading.Event()

        def process(frame):
            called.set()
            return frame

        self.start(process)
        viewer = await self.peer()
        connected = asyncio.Event()
        viewer.on("dataChannelOpen", lambda event: connected.set())
        await viewer.view("result", audio=False, video=False, timeout=5)
        await asyncio.wait_for(connected.wait(), 5)
        self.assertFalse(await asyncio.to_thread(called.wait, 0.3))
        _, video = await self.watch()
        await asyncio.wait_for(video.recv(), 5)
        self.assertTrue(called.is_set())

    async def test_dropped_frame_then_callback_error(self):
        calls = 0

        def process(frame):
            nonlocal calls
            calls += 1
            if calls == 1:
                return
            raise ValueError("filter failed")

        processor = VideoProcessor(
            "camera", "result", process, password="local test", host=self.host, lan=True
        )
        async with asyncio.timeout(5):
            task = asyncio.create_task(processor.serve())
            try:
                await self.watch()
                with self.assertRaisesRegex(ValueError, "filter failed"):
                    await task
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self.assertEqual(calls, 2)

    async def test_slow_filter_skips_frames_and_never_sends_original(self):
        def invert(frame):
            time.sleep(0.10)
            return 255 - frame

        self.start(invert)
        _, video = await self.watch()
        ids = []
        for _ in range(8):
            frame = await asyncio.wait_for(video.recv(), 5)
            pixels = frame.to_ndarray(format="bgr24")
            self.assertGreater(pixels[120, 230].mean(), 215)
            ids.append(sum(1 << bit for bit in range(8) if pixels[30, 20 + bit * 40].mean() < 75))
        self.assertGreater((ids[-1] - ids[0]) % 256, 12, ids)

    async def test_two_viewers_and_source_restart(self):
        self.start(lambda bgr: bgr[:, ::-1])
        first, a = await self.watch()
        _, b = await self.watch()

        async def check(track):
            frame = await asyncio.wait_for(track.recv(), 8)
            image = frame.to_ndarray(format="bgr24")
            self.assertLess(image[120, 50].mean(), 20)
            self.assertGreater(image[120, 230, 2], 120)
            return frame.pts

        await asyncio.gather(check(a), check(b))
        await first.disconnect()
        last = await check(b)
        await self.camera.disconnect()
        replacement = await self.peer()
        await replacement.publish([Camera()], "camera")
        async with asyncio.timeout(10):
            while await check(b) - last < 90000:
                pass

    async def test_metadata_without_output_video(self):
        count = 0

        def measure(frame):
            nonlocal count
            count += 1
            return {"width": frame.shape[1], "count": count}

        self.start(measure, data_only=True)
        viewer = await self.peer()
        results = asyncio.Queue()
        tracks = []
        viewer.on("dataReceived", lambda event: results.put_nowait(event.data))
        viewer.on("track", tracks.append)
        await viewer.view("result", timeout=5)
        self.assertEqual(await asyncio.wait_for(results.get(), 5), {"width": 320, "count": 1})
        self.assertFalse(tracks)

    async def test_output_id_in_use(self):
        processor = VideoProcessor(
            "other", "camera", lambda x: x, password="local test", host=self.host, lan=True
        )
        other = await self.peer()
        await other.publish([Camera()], "other")
        with self.assertRaisesRegex(ConnectionError, "already in use"):
            await asyncio.wait_for(processor.serve(), 8)
