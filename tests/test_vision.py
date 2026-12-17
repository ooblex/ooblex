"""A loopback stand-in for a vision model. No GPU or external service required."""

import base64
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import av
import numpy as np

from ooblex.vision import Describe


class VisionServer(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.request_body = body
        self.server.request_path = self.path
        if body["model"] == "unavailable":
            self.send_error(503)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"choices":[{"message":{"content":"Loopback observation"}}]}')

    def log_message(self, *args):
        pass


def background(test, handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
    thread.start()
    test.addCleanup(server.server_close)
    test.addCleanup(thread.join)
    test.addCleanup(server.shutdown)
    return server


class VisionTest(unittest.TestCase):
    def test_resize_sample_and_describe(self):
        server = background(self, VisionServer)
        describe = Describe(server.server_port, "test", "What changed?", 10)
        frame = np.full((720, 1280, 3), (23, 140, 211), dtype=np.uint8)
        result = describe(frame)
        self.assertEqual(result["text"], "Loopback observation")
        self.assertIsNone(describe(frame))
        self.assertEqual(server.request_path, "/v1/chat/completions")
        body = server.request_body
        self.assertEqual(body["model"], "test")
        prompt, image = body["messages"][0]["content"]
        self.assertEqual(prompt["text"], "What changed?")
        url = image["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/jpeg;base64,"))
        packet = av.Packet(base64.b64decode(url.split(",")[1]))
        decoded = av.CodecContext.create("mjpeg", "r").decode(packet)[0].to_ndarray(format="bgr24")
        self.assertEqual(decoded.shape, (360, 640, 3))
        np.testing.assert_allclose(decoded[100, 100], frame[0, 0], atol=6)

    def test_server_failure_backs_off(self):
        server = background(self, VisionServer)
        describe = Describe(server.server_port, "unavailable", "Describe.", 0.1)
        frame = np.zeros((32, 32, 3), np.uint8)
        with self.assertLogs("ooblex", "WARNING"):
            result = describe(frame)
        self.assertEqual(result["type"], "ooblex.error")
        self.assertIsNone(describe(frame))
