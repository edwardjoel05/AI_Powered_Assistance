const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const stage = document.getElementById("stage");
const startButton = document.getElementById("startButton");
const toggleButton = document.getElementById("toggleButton");
const confidenceSlider = document.getElementById("confidenceSlider");
const confidenceValue = document.getElementById("confidenceValue");
const healthText = document.getElementById("healthText");
const statusText = document.getElementById("statusText");
const objectsCount = document.getElementById("objectsCount");
const latencyText = document.getElementById("latencyText");
const captureSizeText = document.getElementById("captureSizeText");
const detectionRateText = document.getElementById("detectionRateText");
const depthLatencyText = document.getElementById("depthLatencyText");
const labelsText = document.getElementById("labelsText");
const distanceReadout = document.getElementById("distanceReadout");
const distanceMetaText = document.getElementById("distanceMetaText");
const appConfig = window.APP_CONFIG || {};

const overlayContext = overlay.getContext("2d");
const captureCanvas = document.createElement("canvas");
const captureContext = captureCanvas.getContext("2d");
const captureMaxWidth = Number(appConfig.captureMaxWidth || 640);
const captureJpegQuality = Number(appConfig.captureJpegQuality || 0.72);
const targetFps = Math.max(1, Number(appConfig.targetFps || 15));
const frameIntervalMs = 1000 / targetFps;

let mediaStream = null;
let detectionPaused = false;
let requestInFlight = false;
let lastDetection = null;
let lastDetectionAt = 0;
let lastDetectionRate = null;
let detectionTimerId = null;

function scheduleNextDetection(delayMs = 0) {
  if (detectionPaused || !mediaStream || detectionTimerId !== null) {
    return;
  }

  detectionTimerId = window.setTimeout(() => {
    detectionTimerId = null;
    window.requestAnimationFrame(detectionLoop);
  }, Math.max(0, delayMs));
}

function updateConfidenceText() {
  confidenceValue.textContent = Number(confidenceSlider.value).toFixed(2);
}

function resizeOverlay() {
  const bounds = stage.getBoundingClientRect();
  overlay.width = Math.max(1, Math.round(bounds.width));
  overlay.height = Math.max(1, Math.round(bounds.height));
  drawOverlay();
}

function colorForLabel(label) {
  let hash = 0;
  for (const char of label) {
    hash = (hash * 31 + char.charCodeAt(0)) >>> 0;
  }
  return `hsl(${hash % 360} 85% 58%)`;
}

function drawLabel(x, y, text, color) {
  overlayContext.font = "600 14px ui-sans-serif, system-ui, sans-serif";
  const paddingX = 8;
  const paddingY = 6;
  const textMetrics = overlayContext.measureText(text);
  const width = textMetrics.width + paddingX * 2;
  const height = 24;
  const drawX = Math.max(0, Math.min(x, overlay.width - width));
  const drawY = Math.max(height, y);

  overlayContext.fillStyle = color;
  overlayContext.fillRect(drawX, drawY - height, width, height);
  overlayContext.fillStyle = "#09111f";
  overlayContext.fillText(text, drawX + paddingX, drawY - paddingY);
}

function drawOverlay() {
  overlayContext.clearRect(0, 0, overlay.width, overlay.height);

  if (!lastDetection) {
    return;
  }

  const scaleX = overlay.width / lastDetection.image_width;
  const scaleY = overlay.height / lastDetection.image_height;

  for (const detection of lastDetection.detections) {
    const color = colorForLabel(detection.label);
    const x = detection.x1 * scaleX;
    const y = detection.y1 * scaleY;
    const width = (detection.x2 - detection.x1) * scaleX;
    const height = (detection.y2 - detection.y1) * scaleY;
    const label = `${detection.label} ${Math.round(detection.confidence * 100)}%`;

    overlayContext.lineWidth = 3;
    overlayContext.strokeStyle = color;
    overlayContext.strokeRect(x, y, width, height);
    drawLabel(x, y, label, color);
  }
}

function renderStats(payload) {
  objectsCount.textContent = String(payload.detections.length);
  latencyText.textContent = `${payload.inference_ms} ms`;
  captureSizeText.textContent = `${payload.image_width} x ${payload.image_height}`;
  detectionRateText.textContent = lastDetectionRate ? `${lastDetectionRate.toFixed(1)} fps` : "--";
  depthLatencyText.textContent = payload.depth_inference_ms ? `${payload.depth_inference_ms} ms` : "--";

  if (payload.detections.length === 0) {
    labelsText.textContent = "none";
    return;
  }

  const counts = new Map();
  for (const detection of payload.detections) {
    counts.set(detection.label, (counts.get(detection.label) || 0) + 1);
  }

  labelsText.textContent = [...counts.entries()]
    .sort((left, right) => right[1] - left[1])
    .slice(0, 4)
    .map(([label, count]) => `${label} (${count})`)
    .join(", ");
}

function renderDistanceEstimate(payload) {
  const estimate = payload.distance_estimate;

  if (!estimate || estimate.meters == null) {
    distanceReadout.textContent = "Distance unavailable";
    distanceMetaText.textContent = "The depth model could not produce a stable reading for this frame.";
    return;
  }

  const nearestLabel = estimate.label || "nearest surface";
  distanceReadout.textContent = `${nearestLabel}: about ${estimate.meters.toFixed(2)} m (${estimate.feet.toFixed(2)} ft)`;

  if (estimate.source === "detected-object") {
    distanceMetaText.textContent = `Estimated from the nearest detected object using ${payload.depth_model}.`;
    return;
  }

  distanceMetaText.textContent = `Estimated from the overall scene using ${payload.depth_model}.`;
}

async function checkHealth() {
  try {
    const response = await fetch("/health");
    if (!response.ok) {
      throw new Error(`Health check failed with ${response.status}`);
    }

    const payload = await response.json();
    healthText.textContent = `Ready with ${payload.model} on ${payload.device} and ${payload.depth_model} on ${payload.depth_device}`;
  } catch (error) {
    healthText.textContent = "Server not reachable. Start the Python app first.";
    console.error(error);
  }
}

async function startWebcam() {
  if (mediaStream) {
    return;
  }

  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        facingMode: "user",
      },
      audio: false,
    });

    video.srcObject = mediaStream;
    await video.play();
    stage.style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
    resizeOverlay();

    startButton.disabled = true;
    toggleButton.disabled = false;
    statusText.textContent = `Webcam running. Detections and distance estimates are capped at ${targetFps} FPS.`;
    scheduleNextDetection();
  } catch (error) {
    statusText.textContent = "Webcam access was blocked or no camera was found.";
    console.error(error);
  }
}

function toggleDetection() {
  detectionPaused = !detectionPaused;
  toggleButton.textContent = detectionPaused ? "Resume Detection" : "Pause Detection";
  statusText.textContent = detectionPaused
    ? "Detection paused. Webcam is still live."
    : "Detection resumed.";

  if (!detectionPaused) {
    scheduleNextDetection();
  } else if (detectionTimerId !== null) {
    window.clearTimeout(detectionTimerId);
    detectionTimerId = null;
  }
}

async function detectionLoop() {
  if (detectionPaused || requestInFlight || !mediaStream || video.readyState < 2) {
    if (!detectionPaused && mediaStream && !requestInFlight) {
      scheduleNextDetection(frameIntervalMs);
    }
    return;
  }

  requestInFlight = true;
  const requestStartedAt = performance.now();

  const captureWidth = Math.min(video.videoWidth || 640, captureMaxWidth);
  const captureHeight = Math.round((captureWidth / (video.videoWidth || 640)) * (video.videoHeight || 480));

  captureCanvas.width = captureWidth;
  captureCanvas.height = captureHeight;
  captureContext.drawImage(video, 0, 0, captureWidth, captureHeight);

  captureCanvas.toBlob(async (blob) => {
    if (!blob) {
      requestInFlight = false;
      scheduleNextDetection(frameIntervalMs);
      return;
    }

    const formData = new FormData();
    formData.append("frame", blob, "frame.jpg");
    formData.append("confidence", confidenceSlider.value);

    try {
      const response = await fetch("/api/detect", {
        method: "POST",
        body: formData,
      });

      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.error || `Detection failed with ${response.status}`);
      }

      const now = performance.now();
      if (lastDetectionAt > 0) {
        lastDetectionRate = 1000 / (now - lastDetectionAt);
      }
      lastDetectionAt = now;
      lastDetection = payload;

      renderStats(payload);
      renderDistanceEstimate(payload);
      drawOverlay();
      statusText.textContent = `Detecting live objects and distance at confidence ${Number(payload.confidence).toFixed(2)}.`;
    } catch (error) {
      statusText.textContent = "Detection failed. Check the Python terminal for details.";
      console.error(error);
    } finally {
      requestInFlight = false;
      if (!detectionPaused) {
        const elapsedMs = performance.now() - requestStartedAt;
        scheduleNextDetection(frameIntervalMs - elapsedMs);
      }
    }
  }, "image/jpeg", captureJpegQuality);
}

updateConfidenceText();
confidenceSlider.addEventListener("input", updateConfidenceText);
startButton.addEventListener("click", startWebcam);
toggleButton.addEventListener("click", toggleDetection);
window.addEventListener("resize", resizeOverlay);
window.addEventListener("load", () => {
  checkHealth();

  if ("ResizeObserver" in window) {
    const observer = new ResizeObserver(() => resizeOverlay());
    observer.observe(stage);
  }
});
