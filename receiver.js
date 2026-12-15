const apiBaseUrl = `${window.location.protocol}//${window.location.hostname}:8000`;
const apiKeyInput = document.querySelector('#receiver-api-key');
const statusText = document.querySelector('#receiver-status');
const frameImage = document.querySelector('#received-frame');
const maskImage = document.querySelector('#received-mask');
const frameEmpty = document.querySelector('#frame-empty');
const maskEmpty = document.querySelector('#mask-empty');
const maskCaption = document.querySelector('#mask-caption');
const descriptionText = document.querySelector('#received-description');
const eventText = document.querySelector('#receiver-event');
const timeText = document.querySelector('#received-time');
let lastEventId = null;

async function receiveLatest() {
  const headers = {};
  if (apiKeyInput.value) headers['X-API-Key'] = apiKeyInput.value;

  try {
    const response = await fetch(`${apiBaseUrl}/api/latest`, { cache: 'no-store', headers });
    if (response.status === 404) {
      statusText.textContent = 'Connected · waiting for the sender';
      return;
    }
    if (!response.ok) throw new Error(`Receiver request failed (${response.status})`);

    const result = await response.json();
    if (result.eventId === lastEventId) return;

    const visiblePhoto = result.sensorContract === 'visible-rgb-pass-through';
    frameImage.src = `data:image/jpeg;base64,${result.reconstruction}`;
    maskImage.src = `data:image/png;base64,${result.mask}`;
    frameImage.hidden = false;
    maskImage.hidden = visiblePhoto;
    frameEmpty.hidden = true;
    maskEmpty.hidden = !visiblePhoto;
    maskEmpty.textContent = 'No thermal mask for this visible-light photo';
    maskCaption.textContent = visiblePhoto ? 'NO THERMAL MASK' : 'SEMANTIC MASK';
    descriptionText.textContent = result.description;
    eventText.textContent = result.eventId;
    timeText.textContent = new Date(result.processedAt).toLocaleString();
    statusText.textContent = 'New transmission received';
    lastEventId = result.eventId;
  } catch (error) {
    statusText.textContent = `${error.message}. Check the server and network connection.`;
  }
}

apiKeyInput.addEventListener('input', receiveLatest);
receiveLatest();
window.setInterval(receiveLatest, 2000);