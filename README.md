# Ooblex

Run a Python function on a live video stream. Send video from a phone, a browser or [Raspberry Ninja](https://github.com/steveseguin/raspberry_ninja). Run Ooblex on your laptop or a remote GPU machine. Open the processed stream in OBS or another browser.

## Quick start

From this checkout with Python 3.11 or newer, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
ooblex
```

1. Open the **Camera** link on the device sending video. Start sharing the camera.
2. Open the **Viewer** link in a browser or paste it into an OBS Browser Source.
3. Hold up something with text. The default effect flips the picture horizontally.
4. Press Ctrl+C in the terminal to stop.

Both links get random stream IDs. Keep them private. To use a custom password, set `OOBLEX_PASSWORD` before starting Ooblex. The links will prompt for it. The machine running Ooblex receives and decodes the video. This version processes video only.

Already publishing from Raspberry Ninja or VDO.Ninja? Use its stream ID as the input and choose a different output ID. Replace the example names below with your own.

```sh
ooblex --view camera1 --push camera1_processed
```

The output is available at `https://vdo.ninja/?view=camera1_processed`. Add `&password` if you set one. Start with 640×360 and VP8 or H.264. The [Python Ninja SDK](https://github.com/steveseguin/ninjasdk/tree/main/python) uses aiortc for media. Each viewer adds a video encoder and an outbound stream.

## Write a processor

```python
from ooblex import VideoProcessor

def process(frame):
    return 255 - frame

VideoProcessor(source="camera1", output="negative", process=process).run()
```

[Run this example](examples/negative.py) with `python examples/negative.py INPUT_ID OUTPUT_ID`. Replace the subtraction with your own code. Load expensive models once. Pass a custom password to the Python API with `password=...`. Inside an async program, use `await processor.serve()`.

- Your function receives a NumPy array of BGR pixels, shape `(height, width, 3)`, type `uint8`. This matches OpenCV and Raspberry Ninja's framebuffer examples.
- Return a BGR image or `None` to drop a frame. For H.264 compatibility, Ooblex rounds odd image dimensions up to the next even number by repeating the last row or column. It never substitutes the original on a dropped frame or a processing error.
- Video processing starts when a viewer requests frames. One worker thread runs your function once per selected frame, shared by all viewers. While it is busy, each incoming frame replaces the previous waiting frame.
- For detections or measurements, use `data_only=True` and return a small JSON-compatible dictionary. Processing starts when a viewer's data channel opens. Viewers receive SDK `dataReceived` events without encoding video. See [brightness.py](examples/brightness.py).
- Cancelling `serve()` disconnects the streams immediately. A callback already running may finish in the background, and Ooblex discards its result. The worker is a daemon thread, so it can stop mid-callback when Python exits. Keep essential cleanup in your application's shutdown code.

## Try low-light enhancement

```sh
python -m pip install '.[gpu]'
ooblex --effect night
```

Point the camera into a dim room. The [shader](ooblex/night.py) smooths noise across similar pixels and successive frames, then lifts shadows. Motion reduces the contribution from older frames. It needs OpenGL 3.3 and uses EGL on Linux. Check the renderer printed when the viewer connects. A software renderer such as llvmpipe will use the CPU. Video decoding and encoding still use the CPU.

## Local development

The default configuration uses VDO.Ninja signaling and the SDK's STUN/TURN defaults. For a local SDK setup, run `python -m vdoninja.signalserver --host 127.0.0.1` and point all SDK peers at `ws://127.0.0.1:8080`. Use `ooblex --host ws://127.0.0.1:8080 --lan --view camera1 --push result`. The `--lan` option disables STUN and TURN on Ooblex. Raspberry Ninja's custom `--server` mode expects a different signaling protocol from this test server.

Run the tests with `python -m unittest discover -s tests -v`. They send synthetic video over local WebRTC connections and check the decoded result. Set `OOBLEX_TEST_GL=1` to include the optional OpenGL test.

## History

Steve Seguin started Ooblex in 2018. Git tags `classic` and `expanded` preserve the [original pipeline](https://github.com/ooblex/ooblex/tree/8583e6c) and the [later services](https://github.com/ooblex/ooblex/tree/a63d718). Ooblex is [Apache-2.0 licensed](LICENSE).
