from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from .common import CASCADE_PATH, fetch_frame, normalized_face


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect registered-user face samples from ESP32-CAM")
    parser.add_argument("--device-url", required=True)
    parser.add_argument("--person", default="authorized")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--output-root", type=Path, default=Path("data/faces"))
    parser.add_argument("--interval", type=float, default=0.12)
    parser.add_argument("--headless", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.samples < 10:
        raise ValueError("At least 10 samples are required")

    output_dir = args.output_root / args.person
    output_dir.mkdir(parents=True, exist_ok=True)
    cascade = cv2.CascadeClassifier(str(CASCADE_PATH))
    if cascade.empty():
        raise RuntimeError(f"Could not load cascade: {CASCADE_PATH}")

    saved = 0
    while saved < args.samples:
        frame = fetch_frame(args.device_url)
        result = normalized_face(frame, cascade)
        if result is None:
            if not args.headless:
                cv2.imshow("Face enrollment", frame)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            continue

        face, box = result
        saved += 1
        cv2.imwrite(str(output_dir / f"{saved:04d}.jpg"), face)

        if not args.headless:
            x, y, w, h = box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (37, 99, 235), 2)
            cv2.putText(frame, f"{saved}/{args.samples}", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (37, 99, 235), 2)
            cv2.imshow("Face enrollment", frame)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
        time.sleep(max(0.0, args.interval))

    cv2.destroyAllWindows()
    print(f"Saved {saved} samples to {output_dir}")


if __name__ == "__main__":
    main()

