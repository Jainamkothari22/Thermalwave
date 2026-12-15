const fileInput = document.querySelector('#file-input');
const dropzone = document.querySelector('#dropzone');
const canvasWrap = document.querySelector('#canvas-wrap');
const emptyState = document.querySelector('#empty-state');
const sourceCanvas = document.querySelector('#source-canvas');
const segmentationCanvas = document.querySelector('#segmentation-canvas');
const reconstructionCanvas = document.querySelector('#reconstruction-canvas');
const runButton = document.querySelector('#run-button');
const sensitivity = document.querySelector('#sensitivity');
const sensitivityValue = document.querySelector('#sensitivity-value');
const fileReadout = document.querySelector('#file-readout');
const legend = document.querySelector('#legend');
const cameraButton = document.querySelector('#camera-button');
const cameraVideo = document.querySelector('#camera-video');
const cameraStatus = document.querySelector('#camera-status');
const liveLabelText = document.querySelector('#live-label-text');
const targetMode = document.querySelector('#target-mode');
const apiHostInput = document.querySelector('#api-host');
const apiProtocol = window.location.protocol === 'https:' ? 'https:' : 'http:';
const apiHostname = window.location.hostname || '127.0.0.1';
const DEFAULT_API_HOST = `${apiProtocol}//${apiHostname}:8000`;
let transmissionMode = 'semantic';

apiHostInput.value = DEFAULT_API_HOST;

const profiles = {
  urban: {
    labels: ['hot object', 'human', 'vehicle', 'structure', 'cool background'],
    colors: ['#f05a36', '#e58b99', '#e1b83e', '#5688d5', '#47bbb1'],
    thresholds: [0.88, 0.72, 0.57, 0.37]
  },
  human: {
    labels: ['human', 'warm object', 'cool background'],
    colors: ['#e58b99', '#f05a36', '#47bbb1'],
    thresholds: [0.7, 0.45]
  },
  agriculture: {
    labels: ['warm crop', 'soil / structure', 'cool foliage', 'background'],
    colors: ['#e1b83e', '#f05a36', '#47bbb1', '#5688d5'],
    thresholds: [0.8, 0.59, 0.35]
  }
};

let currentProfile = 'urban';
let sourceImage = null;
let selectedFile = null;
let cameraStream = null;
let cameraActive = false;
let videoActive = false;
let videoUrl = null;
let cameraFrameCount = 0;

function setProfile(profile) {
  currentProfile = profile;
  document.querySelectorAll('.profile').forEach(button => button.classList.toggle('active', button.dataset.profile === profile));
  renderLegend();
  if (sourceImage) segmentImage();
}

document.querySelectorAll('.profile').forEach(button => button.addEventListener('click', () => setProfile(button.dataset.profile)));
document.querySelectorAll('.mode').forEach(button => button.addEventListener('click', () => {
  transmissionMode = button.dataset.mode;
  document.querySelectorAll('.mode').forEach(mode => mode.classList.toggle('active', mode === button));
  updateTransport();
}));
sensitivity.addEventListener('input', () => {
  sensitivityValue.textContent = `${sensitivity.value}%`;
  if (sourceImage) segmentImage();
});

targetMode.addEventListener('change', () => {
  if (targetMode.value === 'local') {
    apiHostInput.value = DEFAULT_API_HOST;
  } else if (apiHostInput.value.trim() === DEFAULT_API_HOST) {
    apiHostInput.value = '';
  }
});

function getApiBaseUrl() {
  const rawValue = (apiHostInput.value || '').trim();
  if (targetMode.value === 'local') {
    return DEFAULT_API_HOST;
  }
  if (!rawValue) {
    throw new Error('Enter the target server URL, including its port if required.');
  }

  const protocol = window.location.protocol === 'https:' ? 'https:' : 'http:';
  const candidate = /^[a-z][a-z\d+.-]*:\/\//i.test(rawValue) ? rawValue : `${protocol}//${rawValue}`;
  let url;
  try {
    url = new URL(candidate);
  } catch {
    throw new Error('Enter a valid server URL, such as https://server.example.gov:8000.');
  }
  if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || url.search || url.hash) {
    throw new Error('Use an HTTP(S) server URL without credentials, query parameters, or a fragment.');
  }
  if (window.location.protocol === 'https:' && url.protocol !== 'https:') {
    throw new Error('This page uses HTTPS, so the target API must also use HTTPS.');
  }
  return url.href.replace(/\/+$/, '');
}

function loadFile(file) {
  if (!file || (!file.type.startsWith('image/') && !file.type.startsWith('video/'))) return;
  stopCamera();
  selectedFile = file;
  if (file.type.startsWith('video/')) {
    loadVideo(file);
    return;
  }
  const reader = new FileReader();
  reader.onload = event => {
    sourceImage = new Image();
    sourceImage.onload = () => {
      fileReadout.textContent = `${file.name} · ${sourceImage.width} × ${sourceImage.height}`;
      runButton.disabled = false;
      emptyState.hidden = true;
      canvasWrap.classList.remove('empty');
      drawSource();
      segmentImage();
    };
    sourceImage.src = event.target.result;
  };
  reader.readAsDataURL(file);
}

function loadVideo(file) {
  videoUrl && URL.revokeObjectURL(videoUrl);
  videoUrl = URL.createObjectURL(file);
  cameraVideo.srcObject = null;
  cameraVideo.src = videoUrl;
  cameraVideo.loop = false;
  cameraVideo.onloadedmetadata = async () => {
    sourceImage = cameraVideo;
    videoActive = true;
    cameraActive = false;
    runButton.disabled = true;
    emptyState.hidden = true;
    canvasWrap.classList.remove('empty');
    fileReadout.textContent = `${file.name} · VIDEO · ${cameraVideo.videoWidth} × ${cameraVideo.videoHeight}`;
    cameraButton.querySelector('span').textContent = 'STOP VIDEO';
    cameraStatus.textContent = `VIDEO PLAYBACK · ${cameraVideo.videoWidth} × ${cameraVideo.videoHeight}`;
    liveLabelText.textContent = 'VIDEO STREAM';
    await cameraVideo.play();
    cameraLoop();
  };
  cameraVideo.onended = stopCamera;
}

fileInput.addEventListener('change', event => loadFile(event.target.files[0]));
['dragenter', 'dragover'].forEach(name => dropzone.addEventListener(name, event => { event.preventDefault(); dropzone.classList.add('dragging'); }));
['dragleave', 'drop'].forEach(name => dropzone.addEventListener(name, event => { event.preventDefault(); dropzone.classList.remove('dragging'); }));
dropzone.addEventListener('drop', event => loadFile(event.dataTransfer.files[0]));
cameraButton.addEventListener('click', () => cameraActive ? stopCamera() : startCamera());
runButton.addEventListener('click', () => { if (sourceImage) segmentWithApi(); });

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    cameraStatus.textContent = 'CAMERA API UNAVAILABLE';
    return;
  }
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: 'environment' } }, audio: false });
    cameraVideo.srcObject = cameraStream;
    await cameraVideo.play();
    cameraActive = true;
    selectedFile = null;
    sourceImage = cameraVideo;
    runButton.disabled = true;
    emptyState.hidden = true;
    canvasWrap.classList.remove('empty');
    cameraButton.querySelector('span').textContent = 'STOP LIVE CAMERA';
    cameraStatus.textContent = `CAMERA ONLINE · ${cameraVideo.videoWidth} × ${cameraVideo.videoHeight}`;
    liveLabelText.textContent = 'CAMERA STREAM';
    cameraLoop();
  } catch (error) {
    cameraStatus.textContent = 'CAMERA PERMISSION REQUIRED';
  }
}

function stopCamera() {
  cameraActive = false;
  videoActive = false;
  cameraStream?.getTracks().forEach(track => track.stop());
  cameraStream = null;
  cameraVideo.pause();
  cameraVideo.srcObject = null;
  if (videoUrl) {
    URL.revokeObjectURL(videoUrl);
    videoUrl = null;
  }
  cameraButton.querySelector('span').textContent = 'START LIVE CAMERA';
  cameraStatus.textContent = 'CAMERA OFFLINE';
  liveLabelText.textContent = 'LIVE VIEW';
}

function cameraLoop() {
  if (!cameraActive && !videoActive) return;
  cameraFrameCount += 1;
  drawSource();
  segmentImage(true);
  setTimeout(cameraLoop, 300);
}

function prepareCanvas(canvas) {
  const sourceWidth = sourceImage.videoWidth || sourceImage.width;
  const sourceHeight = sourceImage.videoHeight || sourceImage.height;
  const scale = cameraActive || videoActive ? Math.min(1, 640 / sourceWidth, 480 / sourceHeight) : 1;
  canvas.width = Math.max(1, Math.round(sourceWidth * scale));
  canvas.height = Math.max(1, Math.round(sourceHeight * scale));
  return canvas.getContext('2d', { willReadFrequently: true });
}

function drawSource() {
  const context = prepareCanvas(sourceCanvas);
  context.drawImage(sourceImage, 0, 0, sourceCanvas.width, sourceCanvas.height);
}

function segmentImage(isLiveFrame = false) {
  const context = prepareCanvas(segmentationCanvas);
  const sourceContext = sourceCanvas.getContext('2d', { willReadFrequently: true });
  const imageData = sourceContext.getImageData(0, 0, sourceCanvas.width, sourceCanvas.height);
  const output = context.createImageData(imageData.width, imageData.height);
  const profile = profiles[currentProfile];
  const thresholdShift = (Number(sensitivity.value) - 62) / 400;
  const counts = profile.labels.map(() => 0);
  let min = 255;
  let max = 0;

  for (let index = 0; index < imageData.data.length; index += 4) {
    const red = imageData.data[index];
    const green = imageData.data[index + 1];
    const blue = imageData.data[index + 2];
    const intensity = (red * 0.299 + green * 0.587 + blue * 0.114) / 255;
    min = Math.min(min, intensity * 255);
    max = Math.max(max, intensity * 255);
    const adjusted = Math.min(1, Math.max(0, intensity + thresholdShift));
    let classIndex = profile.thresholds.findIndex(threshold => adjusted >= threshold);
    classIndex = classIndex === -1 ? profile.labels.length - 1 : classIndex;
    if (profile.labels.length === 3) classIndex = adjusted >= profile.thresholds[0] ? 0 : adjusted >= profile.thresholds[1] ? 1 : 2;
    counts[classIndex] += 1;
    const color = hexToRgb(profile.colors[classIndex]);
    output.data[index] = color.r;
    output.data[index + 1] = color.g;
    output.data[index + 2] = color.b;
    output.data[index + 3] = 185;
  }

  context.putImageData(output, 0, 0);
  if (!isLiveFrame || cameraFrameCount % 4 === 0) {
    const reconstructionContext = prepareCanvas(reconstructionCanvas);
    reconstructionContext.drawImage(sourceImage, 0, 0, reconstructionCanvas.width, reconstructionCanvas.height);
    updateMetrics(counts, min, max, imageData.width * imageData.height);
    updateTransport();
  }
}

async function segmentWithApi() {
  if (!selectedFile) return;
  const originalLabel = runButton.querySelector('span').textContent;
  runButton.disabled = true;
  runButton.querySelector('span').textContent = 'RUNNING INFERENCE';
  const formData = new FormData();
  formData.append('image', selectedFile);
  formData.append('profile', currentProfile);
  formData.append('sensitivity', sensitivity.value);

  try {
    const apiUrl = `${getApiBaseUrl()}/api/segment`;
    const response = await fetch(apiUrl, { method: 'POST', body: formData });
    if (!response.ok) {
      const errorBody = await response.json().catch(() => ({}));
      throw new Error(errorBody.detail || `Inference failed with ${response.status}`);
    }
    applyApiResult(await response.json());
  } catch (error) {
    fileReadout.textContent = `${selectedFile.name} · API REQUEST FAILED: ${error.message}`;
  } finally {
    runButton.disabled = false;
    runButton.querySelector('span').textContent = originalLabel;
  }
}

function applyApiResult(result) {
  const visiblePhoto = result.sensorContract === 'visible-rgb-pass-through';
  sourceCanvas.style.opacity = visiblePhoto ? '1' : '';
  segmentationCanvas.style.opacity = visiblePhoto ? '0' : '';
  document.querySelector('#canvas-tag').textContent = visiblePhoto ? 'VISIBLE PHOTO · NO THERMAL MASK' : 'MASK / OVERLAY';
  const maskImage = new Image();
  maskImage.onload = () => {
    const context = prepareCanvas(segmentationCanvas);
    context.clearRect(0, 0, segmentationCanvas.width, segmentationCanvas.height);
    context.drawImage(maskImage, 0, 0);
    const reconstructionContext = prepareCanvas(reconstructionCanvas);
    reconstructionContext.drawImage(maskImage, 0, 0);
  };
  maskImage.src = `data:image/png;base64,${result.mask}`;
  const reconstructedImage = new Image();
  reconstructedImage.onload = () => {
    const reconstructionContext = prepareCanvas(reconstructionCanvas);
    reconstructionContext.drawImage(reconstructedImage, 0, 0);
  };
  reconstructedImage.src = `data:image/jpeg;base64,${result.reconstruction}`;
  document.querySelector('#dominant-class').textContent = result.dominantClass;
  document.querySelector('#dominant-percent').textContent = `${result.dominantPercent}% of visible pixels`;
  document.querySelector('#pixels-processed').textContent = result.pixels.toLocaleString();
  document.querySelector('#thermal-range').textContent = visiblePhoto ? 'N/A · visible photo' : `${result.minimum}–${result.maximum} / 255`;
  document.querySelector('#confidence').textContent = visiblePhoto ? 'N/A' : `${result.confidence}%`;
  document.querySelector('#confidence-bar').style.width = visiblePhoto ? '0%' : `${result.confidence}%`;
  updateCommunication(result.description, result.labels, result.counts, result.pixels, visiblePhoto ? 'not applicable' : result.confidenceMethod);
  updateTransport(result.mask.length * 0.75 + result.description.length);
}

function updateMetrics(counts, min, max, total) {
  const profile = profiles[currentProfile];
  const dominantIndex = counts.indexOf(Math.max(...counts));
  const dominantPercentage = Math.round((counts[dominantIndex] / total) * 100);
  const confidenceValue = Math.min(98, Math.round(67 + Math.abs(max - min) * 0.1));
  document.querySelector('#dominant-class').textContent = profile.labels[dominantIndex];
  document.querySelector('#dominant-percent').textContent = `${dominantPercentage}% of visible pixels`;
  document.querySelector('#pixels-processed').textContent = total.toLocaleString();
  document.querySelector('#thermal-range').textContent = `${Math.round(min)}–${Math.round(max)} / 255`;
  document.querySelector('#confidence').textContent = `${confidenceValue}%`;
  document.querySelector('#confidence-bar').style.width = `${confidenceValue}%`;
  updateCommunication('', profile.labels, counts, total);
}

function updateCommunication(description, labels, counts, total, confidence = 'baseline estimate') {
  const dominantIndex = counts.indexOf(Math.max(...counts));
  const dominantLabel = labels[dominantIndex];
  const dominantPercent = Math.round((counts[dominantIndex] / total) * 100);
  const sceneDescription = description || `Scene is primarily ${dominantLabel}, covering ${dominantPercent}% of visible pixels. The semantic mask reconstructs ${labels.filter((_, index) => counts[index] > 0).join(', ')} regions for the receiver.`;
  document.querySelector('#scene-description').textContent = sceneDescription;
  document.querySelector('#payload-preview').textContent = JSON.stringify({
    classes: labels.filter((_, index) => counts[index] > 0),
    dominant: dominantLabel,
    pixels: total,
    confidence
  }, null, 2);
}

function updateTransport(semanticBytes) {
  if (!selectedFile || !sourceImage) return;
  const rawBytes = selectedFile.size;
  const estimatedSemanticBytes = semanticBytes || Math.max(128, segmentationCanvas.toDataURL('image/png').length * 0.75 + 180);
  const packetBytes = transmissionMode === 'full' ? rawBytes : transmissionMode === 'hybrid' ? Math.round(estimatedSemanticBytes + rawBytes * 0.2) : Math.round(estimatedSemanticBytes);
  const saved = rawBytes ? Math.max(0, Math.round((1 - packetBytes / rawBytes) * 100)) : 0;
  document.querySelector('#raw-size').textContent = formatBytes(rawBytes);
  document.querySelector('#packet-size').textContent = formatBytes(packetBytes);
  document.querySelector('#bandwidth-saved').textContent = `${saved}%`;
  document.querySelector('#packet-detail').textContent = transmissionMode === 'full' ? 'original frame' : transmissionMode === 'hybrid' ? 'mask + text + key crop' : 'semantic mask + text';
  document.querySelector('#transport-status').textContent = transmissionMode === 'full' ? 'no semantic compression' : 'estimated from current frame';
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function renderLegend() {
  legend.innerHTML = profiles[currentProfile].labels.map((label, index) => `<span class="legend-item"><i class="legend-color" style="background:${profiles[currentProfile].colors[index]}"></i>${label}</span>`).join('');
}

function hexToRgb(hex) {
  const value = hex.replace('#', '');
  return { r: parseInt(value.slice(0, 2), 16), g: parseInt(value.slice(2, 4), 16), b: parseInt(value.slice(4, 6), 16) };
}

renderLegend();
