import { videoProcessor } from "./video.js";
import { audioProcessor } from "./audio.js";
import qrcode from "./vendor/qrcode.mjs";

const $ = (id) => document.getElementById(id);
const all = (selector) => document.querySelectorAll(selector);
const video = $("input"),
  panel = $("panel");
const params = new URLSearchParams(location.search);
const effects = Array.from(all("[data-effect]"), (b) => b.dataset.effect);
let effect = effects.includes(params.get("effect")) ? params.get("effect") : "mesh";
let source = "sample",
  recipe = "link",
  localCamera,
  fileUrl,
  pending,
  remote,
  output,
  inference,
  resultPeer;
let ticket = 0,
  lastEvent = 0,
  timeout;
const randomID = () => crypto.randomUUID().replaceAll("-", "");
const icon = (name) =>
  '<svg class="icon" aria-hidden="true"><use href="assets/icons.svg#' + name + '"/></svg>';
for (const i of all("[data-icon]")) i.outerHTML = icon(i.dataset.icon);
function notice(text) {
  if (panel.open) {
    $("problem").textContent = text;
    $("problem").hidden = !text;
  } else {
    $("toast").textContent = text;
    $("toast").hidden = !text;
    clearTimeout(timeout);
    timeout = setTimeout(() => ($("toast").hidden = true), 5000);
  }
}
function handle(id, action) {
  $(id).onclick = async () => {
    try {
      notice("");
      await action();
    } catch (error) {
      notice(error.message);
    }
  };
}
function open(id) {
  for (const section of all("dialog section")) section.hidden = section.id !== id;
  $("title").textContent = $(id).dataset.title;
  $("problem").hidden = true;
  panel.setAttribute("aria-labelledby", "title");
  if (!panel.open) panel.showModal();
  panel.scrollTop = 0;
}
for (const button of all("[data-open]"))
  button.onclick = () => {
    const id = button.dataset.open;
    if (id === "phone") phone();
    else open(id);
  };
handle("close", () => panel.close());
panel.addEventListener("close", () => {
  cancelInput();
});
panel.addEventListener("click", (e) => {
  if (e.target !== panel) return;
  const r = panel.getBoundingClientRect();
  if (e.clientX < r.left || e.clientY < r.top || e.clientX > r.right || e.clientY > r.bottom) panel.close();
});
async function copy(button, text) {
  try {
    await navigator.clipboard.writeText(text);
    const prev = button.innerHTML;
    button.disabled = true;
    button.textContent = "Copied";
    setTimeout(() => {
      button.innerHTML = prev;
      button.disabled = false;
    }, 1400);
  } catch {
    window.prompt("Copy this text", text);
  }
}
for (const button of all("[data-copy]")) button.onclick = () => copy(button, $(button.dataset.copy).value);

const audio = audioProcessor(video, $("meter"), silence);
const processor = videoProcessor(
  video,
  $("preview"),
  (fps, ms, count, tracking) => {
    const stats = $("stats");
    const cost =
      tracking === "sample"
        ? "Recorded mesh"
        : tracking === "unavailable"
          ? "No WebGL"
          : ms.toFixed(1) + " ms";
    const label = video.paused ? "Paused · " + cost : (fps ? fps + " FPS" : "– FPS") + "  /  " + cost;
    if (stats.textContent !== label) stats.textContent = label;
    // Result packets are small, optional and paced independently of the video.
    if (performance.now() - lastEvent >= 250) {
      lastEvent = performance.now();
      const data = {
        type: "ooblex.frame",
        version: 1,
        effect,
        fps,
        tracking,
        landmarks: count,
        audioLevel: Math.round($("meter").value * 100) / 100,
      };
      if (output?.active) output.sdk.sendData(data);
      window.dispatchEvent(new CustomEvent("ooblex:frame", { detail: data }));
    }
  },
  (message) => {
    if ($("status").textContent !== message) $("status").textContent = message;
    $("status").hidden = !message;
  },
);
function select(value) {
  effect = value;
  for (const item of all("[data-effect]"))
    item.setAttribute("aria-pressed", item.dataset.effect === effect);
  processor.select(effect);
  showRecipe();
}
for (const item of all("[data-effect]")) item.onclick = () => select(item.dataset.effect);
const time = (value) => Math.floor(value / 60) + ":" + String(Math.floor(value % 60)).padStart(2, "0");
function player() {
  const live = !!video.srcObject;
  for (const id of ["seek", "duration", "play"]) $(id).hidden = live;
  $("clock").textContent = live ? "LIVE" : time(video.currentTime);
  if (!live && Number.isFinite(video.duration)) {
    $("duration").textContent = time(video.duration);
    $("seek").value = video.currentTime / video.duration || 0;
    $("seek").style.setProperty("--value", 100 * $("seek").value + "%");
  }
}
function playButton() {
  $("play").innerHTML = icon(video.paused ? "play" : "pause");
  $("play").setAttribute("aria-label", video.paused ? "Play video" : "Pause video");
  if (video.paused) $("stats").textContent = "Paused";
}
video.onplay = video.onpause = playButton;
video.ontimeupdate = video.onloadedmetadata = player;
$("seek").oninput = () => {
  if (Number.isFinite(video.duration)) video.currentTime = $("seek").value * video.duration;
};
handle("play", () => (video.paused ? video.play() : video.pause()));
handle("full", async () => {
  if (document.fullscreenElement) await document.exitFullscreen();
  else if ($("screen").requestFullscreen) await $("screen").requestFullscreen();
  else $("screen").classList.toggle("expanded");
});
document.onfullscreenchange = () =>
  ($("full").innerHTML = icon(document.fullscreenElement ? "minimize" : "maximize"));
function sync() {
  $("soundLabel").textContent = audio.name || "Add microphone";
  $("soundState").textContent = audio.name
    ? audio.name + " enabled. Changing the audio source stops sharing."
    : "Audio is off. Start audio before sending to OBS.";
  $("embedded").disabled = source === "sample" || source === "camera";
  $("silence").disabled = !audio.name;
  $("sendLabel").textContent = output
    ? output.active
      ? "Sharing live"
      : "Connecting…"
    : "Send to OBS or browser";
  $("sendState").textContent = audio.name
    ? "Video with " + audio.name.toLowerCase()
    : "Video only · audio is off";
  $("visionLabel").textContent = inference ? "Video enabled" : "Connect local AI";
  $("shared").hidden = !output;
  $("publish").hidden = !!output;
  $("modelLive").hidden = !inference;
  $("connectModel").hidden = !!inference;
  $("task").disabled = $("model").disabled = $("port").disabled = !!inference;
  const active = source !== "sample" || output || audio.name || inference;
  document.querySelector(".session").hidden = !active;
  const states = [
    source !== "sample" ? $("sourceLabel").textContent : "",
    audio.name,
    output ? "Sharing output" : "",
    inference ? $("modelState").textContent : "",
  ];
  $("response").textContent = states.filter(Boolean).join(" · ");
  for (const [i, button] of Array.from(all(".patch button")).entries()) {
    button.classList.toggle("active", !![source !== "sample", audio.name, inference, output][i]);
  }
}

function closePeer(peer) {
  if (!peer) return;
  clearInterval(peer.retry);
  peer.media?.getTracks().forEach((t) => t.stop());
  peer.sdk.disconnect().catch(() => {});
}
function cancelInput() {
  ticket++;
  closePeer(pending);
  pending = null;
}
function release() {
  stopModel();
  silence();
  closePeer(remote);
  remote = null;
  localCamera?.getTracks().forEach((track) => track.stop());
  localCamera = null;
  video.pause();
  video.srcObject = null;
  if (fileUrl) URL.revokeObjectURL(fileUrl);
  fileUrl = null;
  processor.reset();
}
function use(kind, label, media, peer) {
  cancelInput();
  release();
  source = kind;
  remote = peer;
  if (kind === "camera") {
    localCamera = media;
    localCamera.getVideoTracks()[0].onended = () => {
      if (localCamera === media) sample();
    };
  }
  if (kind === "file") fileUrl = URL.createObjectURL(media);
  if (kind === "file" || kind === "sample") {
    video.src = fileUrl || "assets/studio.mp4";
  } else {
    video.removeAttribute("src");
    video.srcObject = media;
  }
  video.muted = true;
  $("sourceLabel").textContent = label;
  $("sourceTag").querySelector("span").textContent = label;
  panel.close();
  player();
  sync();
  video.play().catch((error) => {
    if (error.name !== "AbortError") notice("Cannot play this source. Choose another video or camera.");
  });
}
function sample() {
  use("sample", "Sample clip");
}
handle("sample", sample);
handle("reset", sample);
async function webcam() {
  cancelInput();
  const id = ticket;
  const media = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
    audio: false,
  });
  if (id !== ticket) {
    media.getTracks().forEach((track) => track.stop());
    return;
  }
  use("camera", "Camera", media);
}
handle("camera", webcam);
handle("webcam", webcam);
handle("browse", () => $("file").click());
$("file").onchange = () => {
  const file = $("file").files[0];
  if (file) use("file", "Video file", file);
  $("file").value = "";
};
video.onerror = () => {
  if (source === "file") {
    sample();
    notice("This video format is not supported. Try MP4 or WebM.");
  }
};

// Peer IDs are generated here, never taken from a shared preset URL.
function makePeer(failed) {
  const sdk = new VDONinjaSDK({ salt: "vdo.ninja" });
  const peer = { sdk };
  sdk.addEventListener("alert", (e) => {
    if (/already in use/i.test(e.detail.message)) failed(peer, e.detail.message);
  });
  sdk.addEventListener("reconnectFailed", () => failed(peer, "Signaling disconnected. Please try again."));
  return peer;
}
async function subscribe(peer, id, options, current) {
  let connecting = false;
  const attempt = async () => {
    if (connecting || !current()) return;
    connecting = true;
    try {
      await peer.sdk.view(id, { downloads: false, ...options });
    } finally {
      connecting = false;
    }
  };
  await peer.sdk.connect();
  if (!current()) return closePeer(peer);
  // A phone or Python processor may start minutes after the link is created.
  peer.retry = setInterval(() => attempt().catch(() => {}), 20000);
  await attempt();
}
async function receive(id) {
  cancelInput();
  const peer = (pending = makePeer((p, message) => {
    if (p === pending || p === remote) {
      sample();
      notice(message);
    }
  }));
  const stream = new MediaStream();
  peer.sdk.addEventListener("track", ({ detail: { track } }) => {
    if (peer !== pending && peer !== remote) return;
    for (const prev of stream.getTracks().filter((t) => t.kind === track.kind)) {
      stream.removeTrack(prev);
      prev.stop();
    }
    stream.addTrack(track);
    if (track.kind === "video") {
      clearInterval(peer.retry);
      if (peer === pending) {
        pending = null;
        use("remote", "VDO.Ninja", stream, peer);
      }
      track.onended = () => {
        if (peer === remote && stream.getTracks().includes(track)) {
          sample();
          notice("Remote feed ended. Reconnect from Video source.");
        }
      };
    }
  });
  try {
    await subscribe(peer, id, { audio: true, video: true }, () => peer === pending);
  } catch (error) {
    if (peer === pending) {
      cancelInput();
      notice(error.message);
    }
  }
}
function phone() {
  open("phone");
  const id = randomID();
  $("join").value = "https://vdo.ninja/?push=" + id;
  const qr = qrcode(0, "M");
  qr.addData($("join").value);
  qr.make();
  $("qr").innerHTML = qr.createSvgTag({ scalable: true, margin: 8 });
  receive(id);
}
handle("cancelPhone", () => {
  cancelInput();
  panel.close();
});
$("feed").onsubmit = (e) => {
  e.preventDefault();
  const id = $("stream").value;
  if (id === output?.id || id === inference?.id) return notice("Choose a different input stream.");
  notice("Waiting for " + id + "… Close to cancel.");
  receive(id);
};

function tune() {
  $("db").textContent = $("gain").value + " dB";
  $("gain").style.setProperty("--value", ((+$("gain").value + 24) / 36) * 100 + "%");
  audio.tune($("voice").value, Number($("gain").value), $("monitor").checked);
  showRecipe();
}
function silence() {
  stopOutput();
  audio.stop();
  $("monitor").checked = false;
  sync();
}
async function sound(mic) {
  silence();
  try {
    await audio.start(mic);
    tune();
  } finally {
    sync();
  }
}
handle("mic", () => sound(true));
handle("embedded", () => sound(false));
handle("silence", silence);
$("voice").onchange = $("gain").oninput = $("monitor").onchange = tune;

async function broadcast(peer, current) {
  try {
    await peer.sdk.connect();
    if (peer !== current()) return closePeer(peer);
    await peer.sdk.publish(peer.media, { streamID: peer.id });
    peer.active = true;
    sync();
  } catch (error) {
    if (peer === current()) failBroadcast(peer, error.message);
  }
}
function failBroadcast(peer, message) {
  if (peer === output) stopOutput();
  else if (peer === inference || peer === resultPeer) stopModel();
  else return;
  notice(message);
}
function publisher(canvas, fps) {
  const media = canvas.captureStream(fps);
  return Object.assign(makePeer(failBroadcast), { media, id: randomID() });
}
function stopOutput() {
  const old = output;
  output = null;
  closePeer(old);
  $("viewer").value = "";
  $("watch").removeAttribute("href");
  $("metrics").removeAttribute("href");
  sync();
}
handle("publish", async () => {
  if (output) return;
  output = publisher($("preview"), 30);
  if (audio.track) output.media.addTrack(audio.track.clone());
  $("metrics").href = "monitor.html#" + output.id;
  $("viewer").value = $("watch").href = "https://vdo.ninja/?view=" + output.id;
  sync();
  await broadcast(output, () => output);
});
handle("endShare", stopOutput);
// A second visible window avoids throttling the processor behind a viewer tab.
for (const id of ["metrics", "watch"])
  $(id).onclick = (event) => {
    if (event.ctrlKey || event.shiftKey || event.metaKey || event.altKey) return;
    event.preventDefault();
    window.open($(id).href, "_blank", "popup,noopener,noreferrer,width=960,height=740");
  };
function stopModel() {
  const old = inference,
    reader = resultPeer;
  inference = resultPeer = null;
  closePeer(old);
  closePeer(reader);
  $("command").value = $("modelState").textContent = "";
  sync();
}
handle("endModel", stopModel);
handle("connectModel", async () => {
  if (inference) return;
  const model = $("model").value,
    port = $("port").value;
  if (
    !/^[a-zA-Z0-9_][a-zA-Z0-9_.:/-]{0,99}$/.test(model) ||
    !/^\d+$/.test(port) ||
    !$("port").checkValidity()
  )
    throw new Error("Check the model ID and local port.");
  const peer = (inference = publisher(processor.raw, 5));
  const reader = (resultPeer = makePeer(failBroadcast)),
    id = randomID();
  $("modelState").textContent = "Waiting for the Python peer…";
  $("command").value = [
    "ooblex-vision",
    "--view",
    peer.id,
    "--push",
    id,
    "--model",
    model,
    "--port",
    port,
    "--task",
    $("task").value,
  ].join(" ");
  sync();
  reader.sdk.addEventListener("dataReceived", ({ detail: { data } }) => {
    if (reader !== resultPeer || typeof data?.text !== "string") return;
    clearInterval(reader.retry);
    const text = data.text.slice(0, 600);
    $("modelState").textContent = text;
    if (data.type === "ooblex.observation") {
      window.dispatchEvent(new CustomEvent("ooblex:observation", { detail: { text } }));
    }
    sync();
  });
  await broadcast(peer, () => inference);
  if (inference !== peer) return;
  try {
    await subscribe(reader, id, { audio: false, video: false }, () => reader === resultPeer);
  } catch (error) {
    failBroadcast(reader, error.message);
  }
});

function showRecipe() {
  const url = new URL("./", location.href);
  url.search = new URLSearchParams({ effect, voice: $("voice").value, gain: $("gain").value });
  const recipes = {
    link: [
      "Preset URL",
      url.href,
      "This link only carries your effect and audio settings. It opens with the sample clip. Camera access, microphones and live connections stay off.",
      "presets",
    ],
    agent: [
      "Agent prompt",
      "Build a static live media app starting from " +
        url.href +
        ". Read " +
        new URL("llms.txt", url).href +
        " first. Use the local " +
        effect +
        " effect and " +
        $("voice").value +
        " audio preset. Add a user-controlled OBS output via the VDO.Ninja SDK. Keep all permissions and publishing opt-in. Test with the sample, a camera and a second viewer. Return the runnable files and launch instructions.",
      "Copy this into a coding assistant. The guide includes the source, data format and a test plan for a GitHub Pages deployment.",
      "agents",
    ],
    python: [
      "Python · processor.py",
      [
        "from ooblex import VideoProcessor",
        "",
        "def invert(frame):",
        "    return 255 - frame",
        "",
        "VideoProcessor('my_camera', 'my_output', invert).run()",
      ].join("\n"),
      "Replace both example IDs. Your function receives the newest frame as a NumPy array. Ooblex handles the WebRTC connections.",
      "python",
    ],
  };
  const [label, code, tip, target] = recipes[recipe];
  $("language").textContent = label;
  $("snippet").textContent = code;
  $("tip").textContent = tip;
  $("learn").href = "guide.html#" + target;
  for (const b of all("[data-recipe]")) b.setAttribute("aria-pressed", b.dataset.recipe === recipe);
}
for (const b of all("[data-recipe]"))
  b.onclick = () => {
    recipe = b.dataset.recipe;
    showRecipe();
  };
handle("copyRecipe", () => copy($("copyRecipe"), $("snippet").textContent));

function wave() {
  const canvas = $("wave"),
    ctx = canvas.getContext("2d");
  const w = canvas.clientWidth,
    h = canvas.clientHeight;
  canvas.width = w * 2;
  canvas.height = h * 2;
  ctx.scale(2, 2);
  const gradient = ctx.createLinearGradient(0, 0, w, 0);
  for (const [x, a] of [
    [0, 0.46],
    [0.21, 0.09],
    [0.48, 0.3],
    [0.7, 0.05],
    [1, 0.36],
  ])
    gradient.addColorStop(x, "rgba(255,91,40," + a + ")");
  ctx.strokeStyle = gradient;
  ctx.lineWidth = 0.65;
  for (let i = 0; i < 44; i++) {
    ctx.beginPath();
    for (let x = 0; x <= w; x += 3) {
      const r = x / w,
        t = i / 44;
      const y =
        h * (w < 920 ? 0.67 : 0.74) +
        Math.sin(r * 9 + t * 2.4 - 1) * 32 +
        Math.sin(r * 14 - t * 2.6) * 24 +
        t * 55 -
        150 * Math.exp(-(((r - 1) * 9) ** 2)) -
        75 * Math.exp(-((r * 10) ** 2));
      ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
}
window.addEventListener("resize", wave);
window.addEventListener("pagehide", () => {
  cancelInput();
  release();
});
window.addEventListener("pageshow", (e) => {
  if (e.persisted) sample();
});
if (["raw", "voice", "radio"].includes(params.get("voice"))) $("voice").value = params.get("voice");
if (params.has("gain")) $("gain").value = params.get("gain");
if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
  video.autoplay = false;
  video.pause();
} else {
  video.muted = true;
  video.play().catch(playButton);
}
sync();
tune();
wave();
select(effect);
playButton();
