from __future__ import annotations

import base64
import os
from io import BytesIO
from datetime import datetime, timezone

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from PIL import Image, UnidentifiedImageError

from .inference import segmenter

MAX_IMAGE_BYTES = int(os.getenv("THERMAL_MAX_IMAGE_BYTES", str(10 * 1024 * 1024)))
API_KEY = os.getenv("THERMAL_API_KEY")
ALLOWED_ORIGINS = [origin.strip() for origin in os.getenv("THERMAL_ALLOWED_ORIGINS", "http://127.0.0.1:5500,http://localhost:5500").split(",") if origin.strip()]

app = FastAPI(title="Thermal Semantic API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "engine": "mfnet" if segmenter.model is not None else "thermal-intensity",
        "thermal_required": True,
        "supported_sensor_contracts": ["rgba-rgb-plus-thermal", "thermal-only-grayscale"],
    }


@app.get("/ready")
def readiness() -> dict[str, object]:
    production_mode = os.getenv("THERMAL_PRODUCTION", "0") == "1"
    checks = {
        "model_loaded": segmenter.model is not None,
        "api_key_configured": API_KEY is not None,
        "restricted_origins": "*" not in ALLOWED_ORIGINS,
        "thermal_required": True,
    }
    ready = all(checks.values()) if production_mode else checks["thermal_required"]
    return {
        "status": "ready" if ready else "not_ready",
        "production_mode": production_mode,
        "checks": checks,
        "note": "Readiness is not a certification or field-accuracy approval.",
    }


@app.post("/api/segment")
async def segment(
    image: UploadFile = File(...),
    profile: str = Form("urban"),
    sensitivity: int = Form(62),
    camera_id: str = Form("unregistered-camera"),
    source_type: str = Form("upload"),
    x_api_key: str | None = Header(default=None),
) -> dict[str, object]:
    if API_KEY is not None and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="A valid X-API-Key header is required.")
    if image.content_type not in {"image/png", "image/jpeg", "image/webp", "image/tiff"}:
        raise HTTPException(status_code=415, detail="Upload a PNG, JPEG, WEBP, or TIFF thermal frame.")
    image_bytes = await image.read()
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail=f"Image exceeds the {MAX_IMAGE_BYTES} byte limit.")
    try:
        result = segmenter.classify(image_bytes, profile, max(25, min(90, sensitivity)))
        original_image = Image.open(BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, ValueError) as error:
        raise HTTPException(status_code=415, detail=str(error)) from error
    original_image.thumbnail((960, 960))
    reconstruction_buffer = BytesIO()
    original_image.save(reconstruction_buffer, format="JPEG", quality=82, optimize=True)
    buffer = BytesIO()
    result.mask.save(buffer, format="PNG")
    dominant_index = result.counts.index(max(result.counts))
    total = sum(result.counts)
    present_classes = [label for label, count in zip(result.labels, result.counts) if count > 0]
    description = (
        f"Scene is primarily {result.labels[dominant_index]}, covering "
        f"{round(result.counts[dominant_index] / total * 100)}% of visible pixels. "
        f"The semantic mask reconstructs {', '.join(present_classes)} regions for the receiver."
    )
    return {
        "eventId": f"{camera_id}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}",
        "processedAt": datetime.now(timezone.utc).isoformat(),
        "cameraId": camera_id,
        "sourceType": source_type,
        "modelVersion": "mfnet-v0.2.0" if segmenter.model is not None else "baseline-adapter-v0.2.0",
        "sensorContract": result.sensor_contract,
        "mask": base64.b64encode(buffer.getvalue()).decode("ascii"),
        "reconstruction": base64.b64encode(reconstruction_buffer.getvalue()).decode("ascii"),
        "labels": result.labels,
        "counts": result.counts,
        "dominantClass": result.labels[dominant_index],
        "dominantPercent": round(result.counts[dominant_index] / total * 100),
        "pixels": total,
        "minimum": result.minimum,
        "maximum": result.maximum,
        "confidence": result.confidence,
        "confidenceMethod": result.confidence_method,
        "description": description,
    }
