from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def make_multipart(image_bytes: bytes, boundary: str) -> bytes:
    parts = [
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="image"; filename="benchmark.png"\r\n'
            "Content-Type: image/png\r\n\r\n"
        ).encode("ascii"),
        image_bytes,
        b"\r\n",
    ]
    for name, value in (
        ("profile", "urban"),
        ("sensitivity", "62"),
        ("camera_id", "benchmark"),
        ("source_type", "benchmark"),
    ):
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n"
            ).encode("ascii")
        )
    parts.append(f"--{boundary}--\r\n".encode("ascii"))
    return b"".join(parts)


def request_once(url: str, image_bytes: bytes, api_key: str | None) -> tuple[float, int]:
    boundary = f"----thermal-benchmark-{uuid.uuid4().hex}"
    body = make_multipart(image_bytes, boundary)
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if api_key:
        headers["X-API-Key"] = api_key

    request = Request(url, data=body, headers=headers, method="POST")
    started = time.perf_counter()
    try:
        with urlopen(request, timeout=300) as response:
            response_body = response.read()
            status = response.status
    except (HTTPError, URLError) as error:
        raise RuntimeError(f"API request failed: {error}") from error
    elapsed_ms = (time.perf_counter() - started) * 1000
    if status != 200:
        raise RuntimeError(f"API returned HTTP {status}")
    try:
        result = json.loads(response_body)
    except json.JSONDecodeError as error:
        raise RuntimeError("API returned an invalid JSON response.") from error
    if "mask" not in result or "sensorContract" not in result:
        raise RuntimeError("API response is missing segmentation result fields.")
    return elapsed_ms, len(response_body)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure HTTP response latency for POST /api/segment."
    )
    parser.add_argument(
        "--url", default="http://127.0.0.1:8000/api/segment"
    )
    parser.add_argument("--image", type=Path, required=True, help="Aligned RGBA PNG frame.")
    parser.add_argument("--requests", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--api-key", default=None)
    args = parser.parse_args()
    if args.requests < 1 or args.warmup < 0:
        parser.error("--requests must be positive and --warmup cannot be negative")
    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")

    image_bytes = args.image.read_bytes()
    for _ in range(args.warmup):
        request_once(args.url, image_bytes, args.api_key)

    measurements = []
    response_sizes = []
    for _ in range(args.requests):
        elapsed_ms, response_size = request_once(args.url, image_bytes, args.api_key)
        measurements.append(elapsed_ms)
        response_sizes.append(response_size)

    sorted_measurements = sorted(measurements)
    p95_index = max(0, math.ceil(0.95 * len(sorted_measurements)) - 1)
    print(
        json.dumps(
            {
                "url": args.url,
                "warmup_requests": args.warmup,
                "measured_requests": args.requests,
                "median_ms": statistics.median(measurements),
                "p95_ms": sorted_measurements[p95_index],
                "min_ms": min(measurements),
                "max_ms": max(measurements),
                "mean_response_bytes": round(statistics.mean(response_sizes)),
                "measurement": (
                    "Client-side localhost HTTP round-trip, including inference, "
                    "serialization, and response transfer; server startup excluded."
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
