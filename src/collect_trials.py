from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2

from .common import CASCADE_PATH, fetch_frame, normalized_face, similarity_from_lbph_distance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect labeled face-auth scores for threshold learning")
    parser.add_argument("--device-url", required=True)
    parser.add_argument("--actual-label", required=True, type=int, choices=(0, 1))
    parser.add_argument("--samples", type=int, default=60)
    parser.add_argument("--model", type=Path, default=Path("models/lbph.yml"))
    parser.add_argument("--output", type=Path, default=Path("data/trials.csv"))
    parser.add_argument("--interval", type=float, default=0.15)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not hasattr(cv2, "face"):
        raise RuntimeError("opencv-contrib-python is required for cv2.face")

    cascade = cv2.CascadeClassifier(str(CASCADE_PATH))
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(args.model))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_header = not args.output.exists() or args.output.stat().st_size == 0

    collected = 0
    with args.output.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("score", "label", "brightness"))
        if write_header:
            writer.writeheader()

        while collected < args.samples:
            frame = fetch_frame(args.device_url)
            result = normalized_face(frame, cascade)
            if result is None:
                continue
            face, _ = result
            _, distance = recognizer.predict(face)
            writer.writerow(
                {
                    "score": f"{similarity_from_lbph_distance(distance):.3f}",
                    "label": args.actual_label,
                    "brightness": f"{float(face.mean()):.3f}",
                }
            )
            file.flush()
            collected += 1
            print(f"{collected}/{args.samples}", end="\r", flush=True)
            time.sleep(max(0.0, args.interval))

    print(f"\nAppended {collected} labeled trials to {args.output}")


if __name__ == "__main__":
    main()

