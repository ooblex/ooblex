// Route only the processed track to WebRTC. Playback on this device is opt-in.
export function audioProcessor(video, level, ended) {
  let ctx, element, input, mic, output, monitor, analyser, name, meter, gain, mode;
  let generation = 0;
  function stop() {
    generation++;
    video.muted = true;
    cancelAnimationFrame(meter);
    if (mic) mic.getTracks().forEach((track) => track.stop());
    input?.disconnect();
    monitor?.disconnect();
    gain?.disconnect();
    output?.stream.getTracks().forEach((track) => track.stop());
    input = output = monitor = mic = name = gain = mode = null;
    level.value = 0;
    if (ctx) ctx.suspend().catch(() => {});
  }
  return {
    get name() {
      return name;
    },
    get track() {
      return output?.stream.getAudioTracks()[0];
    },
    stop,
    async start(useMic) {
      stop();
      const id = generation;
      ctx ??= new AudioContext({ latencyHint: "interactive" });
      await ctx.resume();
      if (id !== generation) return;
      if (useMic) {
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: { echoCancellation: true, noiseSuppression: true },
        });
        if (id !== generation) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        mic = stream;
        mic.getAudioTracks()[0].onended = ended;
        input = ctx.createMediaStreamSource(mic);
        name = "Microphone";
      } else if (video.srcObject) {
        const tracks = video.srcObject.getAudioTracks().filter((t) => t.readyState === "live");
        if (!tracks.length) throw new Error("No audio track on this source. Try a microphone.");
        input = ctx.createMediaStreamSource(new MediaStream(tracks));
        name = "Remote audio";
      } else {
        element ??= ctx.createMediaElementSource(video);
        input = element;
        video.muted = false;
        name = "File audio";
      }
      output = ctx.createMediaStreamDestination();
      monitor = ctx.createGain();
      monitor.gain.value = 0;
      monitor.connect(ctx.destination);
      analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;
      gain = ctx.createGain();
      gain.connect(analyser);
      gain.connect(output);
      gain.connect(monitor);
      const samples = new Float32Array(analyser.fftSize);
      const update = () => {
        analyser.getFloatTimeDomainData(samples);
        level.value = Math.min(
          1,
          Math.sqrt(samples.reduce((total, v) => total + v * v, 0) / samples.length) * 4,
        );
        meter = requestAnimationFrame(update);
      };
      update();
    },
    tune(nextMode, db, listen) {
      if (!input) return;
      gain.gain.setTargetAtTime(10 ** (db / 20), ctx.currentTime, 0.01);
      monitor.gain.setTargetAtTime(listen ? 1 : 0, ctx.currentTime, 0.01);
      if (mode === nextMode) return;
      mode = nextMode;
      input.disconnect();
      let tail = input;
      if (mode !== "raw") {
        const filter = ctx.createBiquadFilter();
        filter.type = mode === "voice" ? "highpass" : "bandpass";
        filter.frequency.value = mode === "voice" ? 95 : 1550;
        filter.Q.value = 0.7;
        const compressor = ctx.createDynamicsCompressor();
        compressor.threshold.value = -22;
        compressor.ratio.value = 3;
        tail = tail.connect(filter).connect(compressor);
      }
      tail.connect(gain);
    },
  };
}
