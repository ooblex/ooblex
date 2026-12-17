// Classic worker because MediaPipe's Wasm loader uses importScripts.
const base = new URL("vendor/vision/", self.location.href);
async function load() {
  if (!new OffscreenCanvas(1, 1).getContext("webgl2")) throw new Error("WebGL 2 unavailable");
  const { FaceLandmarker, FilesetResolver } = await import(new URL("vision_bundle.mjs", base));
  const files = await FilesetResolver.forVisionTasks(new URL("wasm", base).href);
  const tracker = await FaceLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetPath: new URL("face_landmarker.task", base).href },
    runningMode: "VIDEO",
    numFaces: 1,
    minFaceDetectionConfidence: 0.45,
  });
  const edges = new Set();
  for (const { start, end } of FaceLandmarker.FACE_LANDMARKS_TESSELATION) {
    edges.add(Math.min(start, end) * 500 + Math.max(start, end));
  }
  self.onmessage = ({ data: { image, epoch } }) => {
    try {
      const t = performance.now();
      const detection = tracker.detectForVideo(image, t);
      postMessage({ epoch, points: detection.faceLandmarks[0] || [], ms: performance.now() - t });
    } catch (error) {
      postMessage({ error: error.message });
    } finally {
      image.close();
    }
  };
  postMessage({ edges: Array.from(edges, (key) => [Math.floor(key / 500), key % 500]) });
}
load().catch((error) => postMessage({ error: error.message }));
