# Ooblex

**Live video, audio and AI across devices.** Use a browser as a processor, send the result to OBS, or connect a vision model on your own machine. Built by Steve Seguin with the [VDO.Ninja SDK](https://sdk.vdo.ninja/).

[Open the playground](https://ooblex.com/) · [Guides](https://ooblex.com/guide.html) · [Agent instructions](https://ooblex.com/llms.txt) · [CI](https://github.com/ooblex/ooblex/actions/workflows/ci.yml)

[![The Ooblex playground drawing a face mesh on a video sample](docs/assets/preview.jpg)](https://ooblex.com/)

## Quick start

Try [auto-framing](https://ooblex.com/?effect=frame&voice=voice&gain=-3). No app installation, account, API key or VPS is needed. The sample runs locally in the browser. You choose when to connect devices.

1. Choose **Use camera**, **Connect phone**, or load a clip under **Video source**.
2. Switch effects. Face mesh and auto-framing use MediaPipe in a worker. Low light, edges and original run without inference.
3. Enable a microphone or incoming audio under **Audio**. Adjust gain and try the voice filter.
4. Select **Output → Start sharing**. Copy the viewer link into an OBS Browser Source or open the [monitor](https://ooblex.com/monitor.html) to see the processed video and live measurements. Keep the tab visible.

Keep live links and IDs private. VDO.Ninja handles signaling and may relay WebRTC traffic through TURN. A preset copied under **Build** shares only settings.

## Connect an existing vision model

Run a vision-capable, OpenAI-compatible server on the same machine as the Python peer. The [Arcane example](https://ooblex.com/guide.html#model) uses port 8001. You can keep the HTTP endpoint on loopback.

1. Install Ooblex on that machine using the Python instructions below.
2. Open **Vision model** in the playground, set the server's model ID and port, then start the separate video feed.
3. Run the generated `ooblex-vision` command. Optionally append `--prompt "Which tool is on the mat?" --interval 3`.

The browser sends unfiltered video without audio over WebRTC. Python samples a JPEG, calls the local model and returns a short observation to the browser over a data channel. A slow model can skip frames while video continues. Each request contains a single still. No conversation history is sent.

## Python quick start

Run a Python function on a live stream from a phone, browser or [Raspberry Ninja](https://github.com/steveseguin/raspberry_ninja). The Python processor handles video. Audio processing is available in the browser.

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

Both links get random stream IDs. Keep them private. To use a custom password, set `OOBLEX_PASSWORD` before starting Ooblex. The links will prompt for it. The machine running Ooblex receives and decodes the video.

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

## Static site and agent development

The [playground](docs/index.html) and [receiver](docs/monitor.html) run directly from `docs/`. There is no build step. Open http://127.0.0.1:8000 after starting

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Give a coding agent [llms.txt](docs/llms.txt) for the preset format, event schema, extension points and test instructions. Use HTTPS for camera access on other devices. Remove `docs/CNAME` when deploying a copy on your own domain. The bundled sample, fonts, SDK and model have [separate credits and terms](docs/credits.txt).

## Local development

The default configuration uses VDO.Ninja signaling and the SDK's STUN/TURN defaults. For a local SDK setup, run `python -m vdoninja.signalserver --host 127.0.0.1` and point all SDK peers at `ws://127.0.0.1:8080`. Use `ooblex --host ws://127.0.0.1:8080 --lan --view camera1 --push result`. The `--lan` option disables STUN and TURN on Ooblex. Raspberry Ninja's custom `--server` mode expects a different signaling protocol from this test server.

Run the tests with `python -m unittest discover -s tests -v`. They send synthetic video over local WebRTC connections and check the decoded result. Set `OOBLEX_TEST_GL=1` to include the optional OpenGL tests. For the browser suite, install Playwright with `python -m pip install playwright` and set `OOBLEX_TEST_WEB=1 OOBLEX_BROWSER=chrome` with Chrome installed. The tests use synthetic capture devices, local signaling and an HTTP stand-in for the vision model.

## History

Steve Seguin started Ooblex in 2018. Earlier commits preserve the [original pipeline](https://github.com/ooblex/ooblex/tree/8583e6c) and the [later services](https://github.com/ooblex/ooblex/tree/a63d718). Ooblex is [Apache-2.0 licensed](LICENSE).
