"""Stream observations from a loopback vision server to the Ooblex playground."""

import argparse
import base64
import json
import logging
from fractions import Fraction
from http.client import HTTPConnection, HTTPException
from time import monotonic

import av
from vdoninja import DEFAULT_HOST, VDONinjaError

from . import VideoProcessor, log

TASKS = {
    "describe": "Describe the visible scene in one short sentence.",
    "read": "Transcribe the visible text, preserving numbers. Say 'No text' if none is legible.",
    "coach": "Give one brief, actionable suggestion about camera framing, focus or lighting. "
    "Say 'Ready' if the shot is already clear and well composed.",
    "objects": "List up to five visible objects as a short comma-separated list.",
}


def jpeg(frame):
    """Fit a BGR image into a 640 pixel square without enlarging it."""
    height, width = frame.shape[:2]
    scale = min(1, 640 / max(width, height))
    video = av.VideoFrame.from_ndarray(frame, format="bgr24").reformat(
        width=max(2, int(width * scale / 2) * 2),
        height=max(2, int(height * scale / 2) * 2),
        format="yuvj420p",
    )
    codec = av.CodecContext.create("mjpeg", "w")
    codec.width, codec.height = video.width, video.height
    codec.pix_fmt = "yuvj420p"
    codec.time_base = Fraction(1, 1)
    return b"".join(bytes(packet) for packet in codec.encode(video) + codec.encode(None))


class Describe:
    """One request in flight. The worker picks up the newest frame after each response."""

    def __init__(self, port, model, prompt, interval):
        self.port = port
        self.model = model
        self.prompt = prompt
        self.interval = interval
        self.next_request = 0

    def __call__(self, frame):
        start = monotonic()
        if start < self.next_request:
            return None
        self.next_request = start + self.interval
        url = "data:image/jpeg;base64," + base64.b64encode(jpeg(frame)).decode("ascii")
        content = [
            {"type": "text", "text": self.prompt},
            {"type": "image_url", "image_url": {"url": url}},
        ]
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 128,
            "stream": False,
        }
        # Only the operator running this CLI chooses the port, prompt and model.
        client = HTTPConnection("127.0.0.1", self.port, timeout=45)
        try:
            client.request(
                "POST",
                "/v1/chat/completions",
                json.dumps(body),
                {"Content-Type": "application/json"},
            )
            response = client.getresponse()
            if response.status != 200:
                raise ValueError(f"model server returned HTTP {response.status}")
            choice = json.loads(response.read(1_048_576))["choices"][0]
            text = choice["message"]["content"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError("model returned no text")
        except (OSError, HTTPException, ValueError, KeyError, TypeError, IndexError) as exc:
            log.warning("Local vision request failed: %s", exc)
            self.next_request = monotonic() + max(5, self.interval)
            return {"type": "ooblex.error", "text": "Check the model server and Python console."}
        finally:
            client.close()
        return {
            "type": "ooblex.observation",
            "text": text.strip()[:600],
            "elapsed_ms": round((monotonic() - start) * 1000),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", required=True, help="video stream ID")
    parser.add_argument("--push", required=True, help="result stream ID")
    parser.add_argument("--model", required=True, help="vision model ID on the local server")
    parser.add_argument("--port", type=int, default=8001, help="HTTP port on 127.0.0.1")
    parser.add_argument("--task", choices=TASKS, default="describe")
    parser.add_argument("--prompt", help="custom question overriding the task")
    parser.add_argument(
        "--interval", type=float, default=2, help="minimum seconds between requests"
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="signaling WebSocket URL")
    parser.add_argument("--lan", action="store_true", help="disable hosted STUN and TURN")
    args = parser.parse_args()
    if not 0.1 <= args.interval <= 3600 or not 1 <= args.port <= 65535:
        parser.error("Use an interval of 0.1–3600 seconds and a port of 1–65535.")
    logging.basicConfig(format="%(message)s")
    log.setLevel(logging.INFO)
    try:
        VideoProcessor(
            args.view,
            args.push,
            Describe(args.port, args.model, args.prompt or TASKS[args.task], args.interval),
            data_only=True,
            host=args.host,
            lan=args.lan,
        ).run()
    except (OSError, VDONinjaError, ValueError) as exc:
        parser.exit(1, f"ooblex-vision: {exc}\n")


if __name__ == "__main__":
    main()
