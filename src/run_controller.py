from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from .common import (
    CASCADE_PATH,
    brightness_state,
    fetch_frame,
    load_json,
    normalized_face,
    request_unlock,
    similarity_from_lbph_distance,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run face authentication and ESP32-CAM bottle lock control")
    parser.add_argument("--device-url", required=True)
    parser.add_argument("--token", required=True)
    parser.add_argument("--authorized-person", default="authorized")
    parser.add_argument("--model", type=Path, default=Path("models/lbph.yml"))
    parser.add_argument("--labels", type=Path, default=Path("models/labels.json"))
    parser.add_argument("--policy", type=Path, default=Path("models/threshold_policy.json"))
    parser.add_argument("--default-threshold", type=float, default=80.0)
    parser.add_argument("--consecutive", type=int, default=3)
    parser.add_argument("--cooldown", type=float, default=6.0)
    parser.add_argument("--headless", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not hasattr(cv2, "face"):
        raise RuntimeError("opencv-contrib-python is required for cv2.face")

    cascade = cv2.CascadeClassifier(str(CASCADE_PATH))
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(args.model))
    labels = load_json(args.labels)

    thresholds = {"dark": args.default_threshold, "normal": args.default_threshold, "bright": args.default_threshold}
    consecutive_required = args.consecutive
    if args.policy.exists():
        policy = load_json(args.policy)
        thresholds.update({key: float(value) for key, value in policy.get("threshold_by_brightness", {}).items()})
        consecutive_required = int(policy.get("consecutive_frames", consecutive_required))

    success_streak = 0
    last_unlock = -float("inf")

    while True:
        frame = fetch_frame(args.device_url)
        result = normalized_face(frame, cascade)
        message = "LOCKED - FACE NOT FOUND"
        color = (20, 20, 220)

        if result is None:
            success_streak = 0
        else:
            face, box = result
            label_id, distance = recognizer.predict(face)
            score = similarity_from_lbph_distance(distance)
            state = brightness_state(float(face.mean()))
            threshold = thresholds.get(state, args.default_threshold)
            is_authorized = labels.get(str(label_id)) == args.authorized_person
            accepted = is_authorized and score >= threshold
            success_streak = success_streak + 1 if accepted else 0

            x, y, w, h = box
            color = (20, 180, 20) if accepted else (20, 20, 220)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            message = f"{labels.get(str(label_id), 'unknown')} score={score:.1f} threshold={threshold:.1f} streak={success_streak}/{consecutive_required}"

            now = time.monotonic()
            if success_streak >= consecutive_required and now - last_unlock >= args.cooldown:
                request_unlock(args.device_url, args.token, score)
                last_unlock = now
                success_streak = 0
                message = "UNLOCKED - AUTHORIZED USER"
                color = (20, 180, 20)

        if not args.headless:
            cv2.putText(frame, message, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.66, color, 2)
            cv2.imshow("Face ID Smart Bottle", frame)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

