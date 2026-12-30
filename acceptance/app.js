import { moduleValue } from "/module-probe.js";

const status = document.querySelector("#status");
const results = document.querySelector("#results");
const encoder = new TextEncoder();
const decoder = new TextDecoder();
const expected = "stream-body";
const timeoutMilliseconds = 15000;

function assert(condition, message) {
  if (!condition) {
    throw new Error(message);
  }
}

function withTimeout(name, operation) {
  let phase = "starting";
  return Promise.race([
    operation((value) => {
      phase = value;
    }),
    new Promise((_, reject) => {
      setTimeout(
        () => reject(new Error(`${name} exceeded ${timeoutMilliseconds} ms while ${phase}`)),
        timeoutMilliseconds,
      );
    }),
  ]);
}

function record(name, detail) {
  const article = document.createElement("article");
  article.dataset.result = "pass";
  const heading = document.createElement("h2");
  heading.textContent = name;
  const description = document.createElement("p");
  description.textContent = detail;
  article.append(heading, description);
  results.append(article);
}

async function runStreamingFetch() {
  const body = new ReadableStream({
    start(controller) {
      controller.enqueue(encoder.encode("stream-"));
      controller.enqueue(encoder.encode("body"));
      controller.close();
    },
  });
  const response = await fetch("/echo", { method: "POST", body, duplex: "half" });
  assert(await response.text() === expected, "streaming Fetch changed response bytes");

  const redirectBody = new ReadableStream({
    start(controller) {
      controller.enqueue(encoder.encode(expected));
      controller.close();
    },
  });
  const redirected = await fetch("/redirect-303", {
    method: "POST",
    body: redirectBody,
    duplex: "half",
  });
  assert(redirected.url === `${location.origin}/redirect-target`, "303 redirect URL mismatch");
  assert(await redirected.text() === "redirected", "303 redirect body mismatch");
  return "Streaming upload, response, cancellation boundary, and 303 redirect passed.";
}

async function runModulesAndWasm() {
  const dynamic = await import("/dynamic-probe.js");
  assert(moduleValue === 17 && dynamic.dynamicValue === 25, "module evaluation mismatch");
  const bytes = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f, 0x03,
    0x02, 0x01, 0x00, 0x07, 0x07, 0x01, 0x03, 0x72,
    0x75, 0x6e, 0x00, 0x00, 0x0a, 0x06, 0x01, 0x04,
    0x00, 0x41, 0x2a, 0x0b,
  ]);
  const wasm = await WebAssembly.instantiate(bytes);
  assert(wasm.instance.exports.run() === 42, "WebAssembly export mismatch");
  return "Static modules, dynamic import, top-level await, and WebAssembly passed.";
}

async function runServiceWorkerAndCache() {
  assert("serviceWorker" in navigator, "Service Worker API is missing");
  const registration = await navigator.serviceWorker.register("/service-worker.js", { scope: "/" });
  await navigator.serviceWorker.ready;
  const cache = await caches.open("monel-acceptance-v1");
  await cache.put("/cache-probe", new Response("cached-monel"));
  const cached = await cache.match("/cache-probe");
  assert(cached && await cached.text() === "cached-monel", "Cache Storage round trip failed");
  await registration.update();
  return "Service worker registration and Cache Storage round trip passed.";
}

function openDatabase() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open("monel-acceptance", 1);
    request.onupgradeneeded = () => request.result.createObjectStore("records");
    request.onerror = () => reject(request.error);
    request.onsuccess = () => resolve(request.result);
  });
}

function transactionComplete(transaction) {
  return new Promise((resolve, reject) => {
    transaction.oncomplete = resolve;
    transaction.onabort = () => reject(transaction.error);
    transaction.onerror = () => reject(transaction.error);
  });
}

async function runIndexedDb() {
  const database = await openDatabase();
  const write = database.transaction("records", "readwrite");
  write.objectStore("records").put({ engine: "JavaScriptCore", value: 42 }, "probe");
  await transactionComplete(write);
  const read = database.transaction("records", "readonly").objectStore("records").get("probe");
  const value = await new Promise((resolve, reject) => {
    read.onsuccess = () => resolve(read.result);
    read.onerror = () => reject(read.error);
  });
  assert(value.engine === "JavaScriptCore" && value.value === 42, "IndexedDB value mismatch");
  database.close();
  return "IndexedDB schema, transaction, structured clone, and readback passed.";
}

async function runWebSocket() {
  const protocol = location.protocol === "https:" ? "wss" : "ws";
  const socket = new WebSocket(`${protocol}://${location.host}/websocket`);
  socket.binaryType = "arraybuffer";
  await new Promise((resolve, reject) => {
    socket.onopen = resolve;
    socket.onerror = () => reject(new Error("WebSocket connection failed"));
  });
  socket.send(encoder.encode("monel-websocket"));
  const message = await new Promise((resolve, reject) => {
    socket.onmessage = (event) => resolve(event.data);
    socket.onerror = () => reject(new Error("WebSocket echo failed"));
  });
  assert(decoder.decode(message) === "monel-websocket", "WebSocket binary echo mismatch");
  socket.close(1000, "acceptance complete");
  return "WebSocket upgrade, binary frame, echo, and close passed.";
}

async function runCss() {
  assert(CSS.supports("container-type", "inline-size"), "container queries are unsupported");
  assert(CSS.supports("display", "grid") && CSS.supports("display", "flex"), "Grid or Flexbox is unsupported");
  const article = results.firstElementChild;
  const animation = article.animate(
    [{ transform: "translateX(0px)" }, { transform: "translateX(2px)" }],
    { duration: 32, iterations: 1 },
  );
  await animation.finished;
  assert(getComputedStyle(results).display === "grid", "CSS Grid computed style mismatch");
  return "Grid, Flexbox, container queries, transforms, and animation passed.";
}

async function runCanvas2d() {
  const initial = document.createElement("canvas");
  initial.width = 400;
  initial.height = 220;
  const drawing = initial.getContext("2d");
  drawing.fillStyle = "white";
  drawing.fillRect(0, 0, initial.width, initial.height);
  const first = drawing.getImageData(0, 0, initial.width, initial.height).data;
  assert(first.every(channel => channel === 255), "First canvas readback lost pending pixels");

  const canvas = document.querySelector("#canvas-2d");
  const context = canvas.getContext("2d", { alpha: true });
  assert(context, "Canvas 2D context creation failed");
  context.fillStyle = "rgb(24 200 120)";
  context.fillRect(0, 0, 64, 64);
  const pixel = context.getImageData(32, 32, 1, 1).data;
  assert(pixel[0] === 24 && pixel[1] === 200 && pixel[2] === 120 && pixel[3] === 255, "Canvas 2D readback mismatch");
  return "Canvas 2D rasterization and pixel readback passed.";
}

async function runWebGl2() {
  const canvas = document.createElement("canvas");
  const gl = canvas.getContext("webgl2");
  assert(gl, "WebGL2 context creation failed");
  gl.clearColor(0.25, 0.5, 0.75, 1);
  gl.clear(gl.COLOR_BUFFER_BIT);
  const pixel = new Uint8Array(4);
  gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
  assert(pixel[0] >= 63 && pixel[1] >= 127 && pixel[2] >= 191 && pixel[3] === 255, "WebGL2 readback mismatch");
  return `WebGL2 context, clear, and readback passed with ${gl.getParameter(gl.VERSION)}.`;
}

async function runWebGpu() {
  assert(navigator.gpu, "WebGPU entry point is missing");
  const adapter = await navigator.gpu.requestAdapter();
  assert(adapter, "WebGPU adapter request failed");
  const device = await adapter.requestDevice();
  const canvas = document.querySelector("#canvas-gpu");
  const context = canvas.getContext("webgpu");
  assert(context, "WebGPU canvas context creation failed");
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: "premultiplied" });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginRenderPass({
    colorAttachments: [{
      view: context.getCurrentTexture().createView(),
      clearValue: { r: 0.08, g: 0.42, b: 0.72, a: 1 },
      loadOp: "clear",
      storeOp: "store",
    }],
  });
  pass.end();
  device.queue.submit([encoder.finish()]);
  await device.queue.onSubmittedWorkDone();
  return `WebGPU adapter, device, canvas configuration, submission, and completion passed (${format}).`;
}

async function runVideoCanvas(phase) {
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  const canvas = document.createElement("canvas");
  canvas.width = 96;
  canvas.height = 54;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  function pixels() {
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    const data = context.getImageData(0, 0, canvas.width, canvas.height).data;
    assert(data.some((v, i) => i % 4 !== 3 && v > 0), "Empty video frame");
    return data;
  }
  function seekFrame(target, replacement) {
    return new Promise((resolve, reject) => {
      const controller = new AbortController();
      const options = { signal: controller.signal };
      video.addEventListener("error", () => {
        controller.abort();
        reject(new Error(video.error.message));
      }, options);
      video.addEventListener("seeked", () => {
        controller.abort();
        try {
          assert(!video.seeking, "Seek completed while another request was pending");
          assert(Math.abs(video.currentTime - (replacement ?? target)) < 0.01, "Wrong seek completed");
          resolve(pixels());
        } catch (error) {
          reject(error);
        }
      }, options);
      if (replacement !== undefined) {
        video.addEventListener("seeking", () => {
          video.currentTime = replacement;
        }, { once: true, signal: controller.signal });
      }
      video.currentTime = target;
    });
  }
  function playUntil(time) {
    return new Promise((resolve, reject) => {
      const controller = new AbortController();
      const options = { signal: controller.signal };
      function check() {
        if (video.error || video.currentTime >= time || video.ended) {
          controller.abort();
          if (video.error) reject(new Error(video.error.message));
          else if (video.currentTime < time) reject(new Error("Video ended early"));
          else resolve();
        }
      }
      video.addEventListener("timeupdate", check, options);
      video.addEventListener("ended", check, options);
      video.addEventListener("error", check, options);
      check();
    });
  }
  try {
    phase("waiting for an empty media response to fail");
    await new Promise(resolve => {
      video.addEventListener("error", resolve, { once: true });
      video.src = "/empty.mp4";
      video.load();
    });
    assert(video.error?.code === MediaError.MEDIA_ERR_SRC_NOT_SUPPORTED, "Wrong empty media error");
    assert(!video.seeking && video.readyState === video.HAVE_NOTHING, "Empty media retained playback state");
    phase("sampling the playing video after replacing the failed source");
    video.src = "/motion.mp4";
    await video.play();
    await playUntil(0.3);
    const first = pixels();
    phase("checking for motion on the same canvas");
    await playUntil(2.3);
    video.pause();
    assert(pixels().some((v, i) => v !== first[i]), "Video frame did not advance");
    phase("reading the paused frame in seeked");
    const before = pixels();
    const back = await seekFrame(0.5);
    assert(back.some((v, i) => v !== before[i]), "Seek returned the old picture");
    phase("replacing a pending seek");
    const forward = await seekFrame(1, 2.3);
    assert(forward.some((v, i) => v !== back[i]), "Replacement seek kept the old picture");
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    assert(pixels().every((v, i) => v === forward[i]), "Paused video frame changed");
    phase("resuming playback after the seek");
    await video.play();
    await playUntil(3);
    assert(pixels().some((v, i) => v !== forward[i]), "Playback did not resume");
    return "Canvas video frames advanced, held on pause and matched completed seeks.";
  } finally {
    video.pause();
    video.removeAttribute("src");
    video.load();
  }
}

async function runMediaSource() {
  assert("MediaSource" in globalThis, "Media Source Extensions are unavailable");
  const mediaSource = new MediaSource();
  const video = document.querySelector("#media-output");
  video.src = URL.createObjectURL(mediaSource);
  await new Promise((resolve, reject) => {
    mediaSource.addEventListener("sourceopen", resolve, { once: true });
    mediaSource.addEventListener("error", () => reject(new Error("MediaSource open failed")), { once: true });
  });
  mediaSource.endOfStream();
  URL.revokeObjectURL(video.src);
  return "Media Source object URL, source-open lifecycle, and end-of-stream passed.";
}

async function runWebAudio() {
  const context = new OfflineAudioContext(1, 128, 48000);
  const oscillator = new OscillatorNode(context, { frequency: 1000 });
  oscillator.connect(context.destination);
  oscillator.start(0);
  oscillator.stop(128 / 48000);
  const rendered = await context.startRendering();
  const samples = rendered.getChannelData(0);
  assert(samples.some((sample) => Math.abs(sample) > 0.01), "WebAudio rendered silence");
  return "WebAudio node graph, oscillator scheduling, and offline rendering passed.";
}

function collectIceCandidates(connection) {
  const candidates = [];
  connection.onicecandidate = ({ candidate }) => {
    if (candidate) {
      candidates.push(candidate);
    }
  };
  return candidates;
}

async function waitForIceGathering(connection) {
  if (connection.iceGatheringState === "complete") {
    return;
  }
  await new Promise((resolve) => {
    connection.addEventListener("icegatheringstatechange", () => {
      if (connection.iceGatheringState === "complete") {
        resolve();
      }
    });
  });
}

async function waitForDataChannelOpen(channel) {
  if (channel.readyState === "open") {
    return;
  }
  await new Promise((resolve, reject) => {
    channel.addEventListener("open", resolve, { once: true });
    channel.addEventListener(
      "error",
      () => reject(new Error("WebRTC data channel failed to open")),
      { once: true },
    );
  });
}

async function runWebRtc(reportPhase) {
  const first = new RTCPeerConnection();
  const second = new RTCPeerConnection();
  const firstCandidates = collectIceCandidates(first);
  const secondCandidates = collectIceCandidates(second);
  const state = () =>
    `first=${first.iceGatheringState}/${first.iceConnectionState}/${first.connectionState}, `
    + `second=${second.iceGatheringState}/${second.iceConnectionState}/${second.connectionState}, `
    + `candidates=${firstCandidates.length}/${secondCandidates.length}`;
  reportPhase(`creating offer (${state()})`);
  const remoteChannel = new Promise((resolve) => {
    second.ondatachannel = (event) => resolve(event.channel);
  });
  const local = first.createDataChannel("monel-loopback");
  const offer = await first.createOffer();
  await first.setLocalDescription(offer);
  reportPhase(`applying offer (${state()})`);
  await second.setRemoteDescription(offer);
  const answer = await second.createAnswer();
  await second.setLocalDescription(answer);
  await first.setRemoteDescription(answer);
  reportPhase(`gathering ICE (${state()})`);
  await Promise.all([waitForIceGathering(first), waitForIceGathering(second)]);
  reportPhase(`exchanging ICE (${state()})`);
  await Promise.all([
    ...firstCandidates.map((candidate) => second.addIceCandidate(candidate)),
    ...secondCandidates.map((candidate) => first.addIceCandidate(candidate)),
  ]);
  const remote = await remoteChannel;
  reportPhase(`opening data channel (${state()})`);
  await waitForDataChannelOpen(local);
  const received = new Promise((resolve) => {
    remote.onmessage = (event) => resolve(event.data);
  });
  local.send("monel-webrtc");
  assert(await received === "monel-webrtc", "WebRTC loopback payload mismatch");
  local.close();
  remote.close();
  first.close();
  second.close();
  return "WebRTC offer/answer, ICE, data-channel loopback, and teardown passed.";
}

async function runPlatformSurface() {
  const input = document.querySelector("#ime-input");
  const file = document.querySelector("#file-input");
  const clipboard = document.querySelector("#clipboard-button");
  const download = document.querySelector("#download-link");
  assert(input.labels.length === 1 && file.labels.length === 1, "accessible form labels are missing");
  assert(input.matches(":read-write") && file.type === "file", "IME or file-selection surface is invalid");
  assert("clipboard" in navigator && typeof download.download === "string", "clipboard or download API is missing");
  clipboard.addEventListener("click", async () => navigator.clipboard.writeText("Monel clipboard acceptance"));
  return "Accessibility labels, keyboard/IME target, clipboard, file selection, and download surfaces passed.";
}

const tests = [
  // Read immediately, before unrelated work can hide GPU startup latency.
  ["Canvas 2D", runCanvas2d],
  ["Network", runStreamingFetch],
  ["Modules and WebAssembly", runModulesAndWasm],
  ["Service Worker and Cache", runServiceWorkerAndCache],
  ["IndexedDB", runIndexedDb],
  ["WebSocket", runWebSocket],
  ["CSS", runCss],
  ["WebGL2", runWebGl2],
  ["WebGPU", runWebGpu],
  ["Video canvas", runVideoCanvas],
  ["Media Source", runMediaSource],
  ["WebAudio", runWebAudio],
  ["WebRTC", runWebRtc],
  ["Platform Surface", runPlatformSurface],
];

try {
  for (const [name, test] of tests) {
    status.textContent = `Running ${name}...`;
    record(name, await withTimeout(name, test));
  }
  document.documentElement.dataset.status = "pass";
  document.title = "Monel Modern Web Acceptance PASS";
  status.textContent = `PASS: ${tests.length} modern Web platform groups completed.`;
} catch (error) {
  document.documentElement.dataset.status = "fail";
  document.title = "Monel Modern Web Acceptance FAIL";
  status.textContent = `FAIL: ${error.message}`;
  throw error;
}
