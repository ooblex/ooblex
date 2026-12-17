"""Exercise decoded pixels over local WebRTC. No camera, account or cloud services."""

import asyncio
import time
import unittest
from contextlib import suppress

import numpy as np
from aiortc import VideoStreamTrack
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
                pixels[:64, bit * 40:(bit + 1) * 40] = 255
        video = VideoFrame.from_ndarray(pixels, format="bgr24")
        video.pts, video.time_base = pts, base
        return video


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
        processor = VideoProcessor("camera", "result", process, password="local test",
                                   host=self.host, lan=True, **options)
        task = asyncio.create_task(processor.serve())

        async def stop():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        self.addAsyncCleanup(stop)

    async def watch(self):
        viewer = await self.peer()
        tracks = asyncio.Queue()
        viewer.on("track", lambda event: tracks.put_nowait(event.track))
        await viewer.view("result", audio=False, timeout=5)
        return viewer, await asyncio.wait_for(tracks.get(), 5)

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
            ids.append(sum(1 << bit for bit in range(8)
                           if pixels[30, 20 + bit * 40].mean() < 75))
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
        self.start(lambda frame: {"width": frame.shape[1]}, data_only=True)
        viewer = await self.peer()
        results = asyncio.Queue()
        tracks = []
        viewer.on("dataReceived", lambda event: results.put_nowait(event.data))
        viewer.on("track", tracks.append)
        await viewer.view("result", timeout=5)
        self.assertEqual(await asyncio.wait_for(results.get(), 5), {"width": 320})
        self.assertFalse(tracks)

    def test_feedback_loop(self):
        with self.assertRaises(ValueError):
            VideoProcessor("cam", "cam", lambda x: x)

    async def test_output_id_in_use(self):
        processor = VideoProcessor("other", "camera", lambda x: x, password="local test",
                                   host=self.host, lan=True)
        other = await self.peer()
        await other.publish([Camera()], "other")
        with self.assertRaisesRegex(ConnectionError, "already in use"):
            await asyncio.wait_for(processor.serve(), 8)
