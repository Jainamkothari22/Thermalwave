# Thermal Semantic Deployment Plan

This repository is currently a research prototype. It can be developed into a government traffic-camera or drone system, but it must be validated with real calibrated RGB-thermal hardware before operational use.

## Current sensor contract

The trained MFNet model expects an RGBA PNG:

- channels 0-2: aligned RGB image
- channel 3: aligned thermal intensity, normalized to 0-255

A grayscale thermal PNG, JPEG, or TIFF is also accepted. It uses the thermal-intensity heuristic because the current MFNet weights were trained for RGB plus thermal fusion. Ordinary RGB photos, including HEIC/HEIF phone photos, are accepted for transfer and shown at the receiver without a thermal mask or thermal confidence estimate. Visible-light images are not thermal night vision.

## Local run

From the project root:

```powershell
py -m pip install -r requirements.txt
$env:THERMAL_ALLOWED_ORIGINS = "http://127.0.0.1:5500,http://localhost:5500"
py -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

For a protected development API, set a temporary key:

```powershell
$env:THERMAL_API_KEY = "replace-this-in-development"
```

Clients must send that value in the `X-API-Key` header. Production deployments should use an identity provider, device certificates, and a gateway instead of a shared API key.

## Traffic-camera pilot

1. Install one synchronized RGB and LWIR camera pair.
2. Calibrate lens geometry and verify alignment at day and night.
3. Register a stable camera ID and synchronize time with NTP or GPS.
4. Add an edge service that consumes RTSP or vendor SDK frames.
5. Run segmentation, object detection, and multi-object tracking at the edge.
6. Send compact events to the control center; retain full frames only under an approved retention policy.
7. Test lane calibration, vehicle counting, stopped vehicles, wrong-way movement, and emergency-vehicle alerts.

The current `/api/segment` endpoint is an image-analysis endpoint, not a complete RTSP ingestion or tracking service.

## Connecting the web app to a remote API

In the web app, select **Other device / laptop** and enter the API server's reachable URL, for example `https://thermal-api.example.gov` or `https://thermal-api.example.gov:8000`. A URL without a scheme uses the same HTTP/HTTPS scheme as the page. When the web app is served over HTTPS, the API must also be served over HTTPS; browsers block insecure HTTP API requests from secure pages.

If the web app and API use different origins (different scheme, hostname, or port), configure the API's `THERMAL_ALLOWED_ORIGINS` environment variable with the exact origin serving `index.html` (no path), for example:

```powershell
$env:THERMAL_ALLOWED_ORIGINS = "https://operator.example.gov"
```

For multiple frontends, provide a comma-separated list. Restart the API after changing this setting. Also ensure the API is reachable on the configured port through the host firewall and any reverse proxy forwards `/api/segment` to the backend. Do not enter `localhost` or `127.0.0.1` for a remote API: those addresses refer to the browser user's own computer.

## Drone pilot

1. Use a calibrated RGB-thermal payload with hardware timestamps.
2. Run inference on an onboard Jetson-class computer or a nearby edge computer.
3. Attach GPS position, altitude, heading, camera attitude, and sensor temperature to every event.
4. Use store-and-forward when the radio link is unavailable.
5. Add geofencing, lost-link behavior, operator authentication, and an immutable flight audit log.
6. Validate detection behavior during takeoff, vibration, motion blur, rain, fog, smoke, and changing altitude.

The drone system must not depend on continuous cloud connectivity for safety-critical behavior.

## Required production services

- Device registry and certificate rotation
- Secure frame/event transport over TLS
- Operator identity and role-based access control
- PostgreSQL/PostGIS for event metadata and geospatial queries
- Encrypted object storage for approved evidence
- WebSocket, WebRTC, or a message bus for live status
- Health monitoring for camera, temperature, disk, GPS, and model process
- Model registry with version, training data, and approval status
- Audit log for access, alert review, export, and deletion
- Backup, disaster recovery, and offline operation procedures

The current API uses configurable CORS, an upload-size limit, optional API-key protection, and event metadata. These are development safeguards, not a complete security authorization system.

## Container pilot

Build and run the API with production readiness checks enabled:

```powershell
docker build -t thermal-semantic:pilot .
docker run --rm -p 8000:8000 `
	-e THERMAL_API_KEY="replace-with-a-secret" `
	-e THERMAL_ALLOWED_ORIGINS="https://operator.example.gov" `
	-e THERMAL_PRODUCTION=1 `
	thermal-semantic:pilot
```

Use `/health` for liveness and `/ready` for configuration readiness. A `ready` response only means the service configuration passes its checks; it does not certify model accuracy, privacy, security, or operational government use.

## Model acceptance tests

Do not use overall pixel accuracy as the only acceptance criterion. Report results separately for day/night, weather, location, camera model, and object size:

- mean IoU and per-class IoU
- precision, recall, and missed detections
- false alerts per hour
- tracking ID switches
- end-to-end latency and FPS
- uptime and dropped-frame rate
- calibration of confidence scores

Keep entire locations or video sequences out of training when creating the test set. Randomly splitting adjacent frames will overstate performance.

Run the held-out segmentation evaluation from the project root:

```powershell
py -m backend.evaluate_mfnet --data data/mfnet --weights weights/mfnet.pt --split test
```

The report includes pixel accuracy, foreground-only pixel accuracy, per-class IoU, mIoU with and without the unlabeled class, and the unlabeled-pixel fraction. Record the split and checkpoint used with any reported result.

To measure the HTTP response time for `/api/segment`, start the API and send a paired RGBA PNG from the test split:

```powershell
py -m backend.benchmark_api --image data/mfnet/images/00878N.png --requests 50 --warmup 5
```

The benchmark reports localhost client-side round-trip latency, including inference and response transfer, but excluding server startup. Report the hardware and environment alongside the result.

## Adding training data

Place paired, human-labeled RGBA frames in `data/custom/raw/images` and `data/custom/raw/labels`, then prepare them:

```powershell
py -m backend.prepare_custom_dataset
```

The prepared set can be mixed with MFNet while augmenting training frames:

```powershell
py -m backend.train_mfnet --data data/mfnet --extra-data data/custom/processed --augment --epochs 20 --batch-size 2
```

The current repository has no custom frames yet. New data should represent the intended traffic-camera or drone hardware and must include independent validation/test locations.

## Privacy and governance

Before public-sector deployment, obtain legal and privacy review for surveillance, biometric identification, aviation, evidence handling, retention, public-records access, and cross-border data movement. Mask faces and license plates by default unless a documented legal basis and access workflow authorizes identification. Keep a human review step for consequential alerts.

## Recommended implementation order

1. Connect and validate one real RGB-thermal sensor pair.
2. Add a frame synchronizer and calibration check.
3. Add object detection and tracking models.
4. Add event rules and operator confirmation.
5. Add device identity, audit logs, and encrypted storage.
6. Run a limited pilot with independently labeled test data.
7. Optimize the approved model for edge hardware.
8. Scale to multiple cameras or drones only after the pilot metrics are stable.
