const width = 1280,
  height = 720;
const surface = (w, h, read = false) => {
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  return canvas.getContext("2d", { alpha: false, willReadFrequently: read });
};

export function videoProcessor(video, preview, report, status) {
  const source = surface(width, height);
  const ctx = preview.getContext("2d", { alpha: false });
  const sample = surface(640, 360, true);
  const edgePixels = sample.createImageData(640, 360);
  const tones = Uint8Array.from({ length: 256 }, (_, i) => Math.round((4 * i) / (1 + (3 * i) / 255)));
  let effect,
    epoch = 0,
    worker,
    loaded = false,
    failed = false,
    busy = false;
  let points = [],
    edges,
    ms = 0,
    crop,
    lastTime = -1,
    mark = performance.now(),
    frames = 0,
    fps = 0;
  const tracks = () => effect === "mesh" || effect === "frame";

  // Demo only. The offline file contains the same model's output for this exact clip.
  // Uint16 layout: edge count, edge index pairs, then 478 normalized xy pairs per frame.
  let recorded;
  const isSample = () => !video.srcObject && video.getAttribute("src") === "assets/studio.mp4";
  function samplePoints() {
    if (!recorded || !isSample()) return [];
    const frame = Math.min(219, Math.floor(video.currentTime * 25));
    const offset = frame * 478 * 2;
    return Array.from({ length: 478 }, (_, i) => ({
      x: recorded[offset + 2 * i] / 65535,
      y: recorded[offset + 2 * i + 1] / 65535,
    }));
  }
  async function fail(error) {
    console.warn("Face tracker unavailable", error);
    failed = true;
    worker?.terminate();
    points = [];
    ms = 0;
    if (tracks()) status("Tracking unavailable · try another effect");
    try {
      const response = await fetch(new URL("assets/sample-mesh.bin", import.meta.url));
      if (!response.ok) return;
      const words = new Uint16Array(await response.arrayBuffer());
      if (words.length !== 1 + words[0] * 2 + 220 * 478 * 2) return;
      edges = Array.from({ length: words[0] }, (_, i) => [words[2 * i + 1], words[2 * i + 2]]);
      recorded = words.subarray(1 + words[0] * 2);
      draw();
    } catch (error) {
      console.warn("Sample mesh unavailable", error);
    }
  }

  function init() {
    if (worker || failed) return;
    try {
      worker = new Worker(new URL("tracker.js", import.meta.url));
      worker.onerror = fail;
      worker.onmessage = ({ data }) => {
        if (data.error) return fail(data.error);
        if (data.edges) {
          edges = data.edges;
          loaded = true;
          if (tracks() && video.readyState >= 2) detect();
          return;
        }
        busy = false;
        if (!tracks()) return;
        if (data.epoch !== epoch) {
          if (video.paused && video.readyState >= 2) detect();
          return;
        }
        points = data.points;
        ms = data.ms;
        status(points.length ? "" : "Looking for a face…");
        if (video.paused) render();
      };
    } catch (error) {
      fail(error);
    }
  }

  async function detect() {
    if (busy || failed || !loaded) return;
    busy = true;
    const id = epoch;
    try {
      sample.drawImage(source.canvas, 0, 0, 640, 360);
      const image = await createImageBitmap(sample.canvas);
      worker.postMessage({ image, epoch: id }, [image]);
    } catch (error) {
      fail(error);
    }
  }

  function bounds() {
    let l = width,
      t = height,
      r = 0,
      b = 0;
    for (const p of points) {
      l = Math.min(l, p.x * width);
      t = Math.min(t, p.y * height);
      r = Math.max(r, p.x * width);
      b = Math.max(b, p.y * height);
    }
    return { l, t, r, b };
  }

  function mesh() {
    ctx.lineWidth = 1.05;
    ctx.beginPath();
    for (const [i, j] of edges) {
      ctx.moveTo(points[i].x * width, points[i].y * height);
      ctx.lineTo(points[j].x * width, points[j].y * height);
    }
    ctx.strokeStyle = "rgba(195,255,249,.44)";
    ctx.stroke();
    ctx.fillStyle = "rgba(232,255,251,.92)";
    for (const p of points) {
      ctx.beginPath();
      ctx.arc(p.x * width, p.y * height, 2, 0, 2 * Math.PI);
      ctx.fill();
    }
    const { l, t, r, b } = bounds();
    ctx.strokeStyle = "#c3fff2";
    ctx.lineWidth = 3;
    ctx.beginPath();
    for (const x of [l - 26, r + 26])
      for (const y of [t - 25, b + 25]) {
        ctx.moveTo(x + (x < l ? 32 : -32), y);
        ctx.lineTo(x, y);
        ctx.lineTo(x, y + (y < t ? 32 : -32));
      }
    ctx.stroke();
  }

  function reframe() {
    const { l, t, r, b } = bounds();
    const h = points.length ? Math.min(height, Math.max(240, (b - t) * 1.26)) : height;
    const w = (h * width) / height;
    const target = [
      Math.max(0, Math.min(width - w, (l + r - w) / 2)),
      Math.max(0, Math.min(height - h, (t + b - h) / 2)),
      w,
      h,
    ];
    if (!crop) crop = target;
    crop = crop.map((v, i) => v + 0.2 * (target[i] - v));
    ctx.drawImage(source.canvas, ...crop, 0, 0, width, height);
  }

  function pixels() {
    sample.drawImage(source.canvas, 0, 0, 640, 360);
    const image = sample.getImageData(0, 0, 640, 360),
      data = image.data;
    if (effect === "night") {
      for (let i = 0; i < data.length; i += 4) {
        data[i] = tones[data[i]];
        data[i + 1] = tones[data[i + 1]];
        data[i + 2] = tones[data[i + 2]];
      }
      sample.putImageData(image, 0, 0);
    } else {
      const out = edgePixels.data;
      for (let i = 0; i < data.length - 2560; i += 4) {
        const v =
          2 *
          Math.max(
            Math.abs(data[i] - data[i + 4]) + Math.abs(data[i] - data[i + 2560]),
            Math.abs(data[i + 1] - data[i + 5]) + Math.abs(data[i + 1] - data[i + 2561]),
          );
        out[i] = 4 + v;
        out[i + 1] = 10 + v * 2;
        out[i + 2] = 14 + v * 1.8;
        out[i + 3] = 255;
      }
      sample.putImageData(edgePixels, 0, 0);
    }
    ctx.drawImage(sample.canvas, 0, 0, width, height);
  }

  function render() {
    const t = performance.now();
    if (effect === "frame") reframe();
    else if (effect === "night" || effect === "edges") pixels();
    else {
      ctx.drawImage(source.canvas, 0, 0);
      if (effect === "mesh" && points.length) mesh();
    }
    if (!tracks()) ms = performance.now() - t;
    const tracking = !tracks()
      ? "off"
      : failed
        ? points.length
          ? "sample"
          : "unavailable"
        : loaded
          ? "live"
          : "loading";
    report(fps, ms, points.length, tracking);
  }

  function draw() {
    if (video.readyState < 2 || !video.videoWidth) return;
    const scale = Math.min(width / video.videoWidth, height / video.videoHeight);
    const w = video.videoWidth * scale,
      h = video.videoHeight * scale;
    source.fillRect(0, 0, width, height);
    source.drawImage(video, (width - w) / 2, (height - h) / 2, w, h);
    if (tracks()) {
      if (failed) {
        points = samplePoints();
        status(points.length ? "" : "Tracking unavailable · try another effect");
      } else detect();
    }
    render();
  }

  function tick(now) {
    if (video.readyState >= 2 && video.currentTime !== lastTime) {
      lastTime = video.currentTime;
      frames++;
      if (now - mark >= 1000) {
        fps = Math.round((frames * 1000) / (now - mark));
        mark = now;
        frames = 0;
      }
      draw();
    }
    if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(tick);
    else requestAnimationFrame(tick);
  }
  video.addEventListener("loadeddata", draw);
  video.addEventListener("seeked", draw);
  tick(performance.now());
  return {
    raw: source.canvas,
    reset() {
      epoch++;
      points = [];
      crop = null;
      fps = 0;
      ms = 0;
      frames = 0;
      mark = performance.now();
      lastTime = -1;
      source.fillRect(0, 0, width, height);
      ctx.fillRect(0, 0, width, height);
    },
    select(value) {
      effect = value;
      epoch++;
      crop = null;
      points = [];
      ms = 0;
      status(
        tracks()
          ? failed
            ? "Tracking unavailable · try another effect"
            : loaded
              ? "Looking for a face…"
              : "Loading local face model…"
          : "",
      );
      if (tracks()) init();
      draw();
    },
  };
}
