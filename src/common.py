from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests


CASCADE_PATH = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"


def fetch_frame(device_url: str, timeout: float = 3.0) -> np.ndarray:
    response = requests.get(f"{device_url.rstrip('/')}/capture", timeout=timeout)
    response.raise_for_status()
    encoded = np.frombuffer(response.content, dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError("ESP32-CAM JPEG frame could not be decoded")
    return frame


def largest_face(gray: np.ndarray, cascade: cv2.CascadeClassifier) -> tuple[int, int, int, int] | None:
    faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        return None
    return max((tuple(int(v) for v in face) for face in faces), key=lambda face: face[2] * face[3])


def normalized_face(frame: np.ndarray, cascade: cv2.CascadeClassifier) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    box = largest_face(gray, cascade)
    if box is None:
        return None
    x, y, w, h = box
    face = cv2.resize(gray[y : y + h, x : x + w], (200, 200), interpolation=cv2.INTER_AREA)
    return cv2.equalizeHist(face), box


def similarity_from_lbph_distance(distance: float) -> float:
    """Convert the lower-is-better LBPH distance into a bounded display score."""
    return float(np.clip(100.0 * (1.0 - distance / 200.0), 0.0, 100.0))


def brightness_state(mean_brightness: float) -> str:
    if mean_brightness < 70.0:
        return "dark"
    if mean_brightness > 180.0:
        return "bright"
    return "normal"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def request_unlock(device_url: str, token: str, score: float, timeout: float = 3.0) -> None:
    response = requests.post(
        f"{device_url.rstrip('/')}/unlock",
        headers={"Authorization": f"Bearer {token}"},
        json={"score": round(score, 2)},
        timeout=timeout,
    )
    response.raise_for_status()

