from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an LBPH face recognizer")
    parser.add_argument("--faces-root", type=Path, default=Path("data/faces"))
    parser.add_argument("--model", type=Path, default=Path("models/lbph.yml"))
    parser.add_argument("--labels", type=Path, default=Path("models/labels.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    images: list[np.ndarray] = []
    labels: list[int] = []
    label_map: dict[str, str] = {}

    people = sorted(path for path in args.faces_root.iterdir() if path.is_dir())
    for label_id, person_dir in enumerate(people):
        label_map[str(label_id)] = person_dir.name
        for image_path in sorted(person_dir.glob("*.jpg")):
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            images.append(cv2.resize(image, (200, 200), interpolation=cv2.INTER_AREA))
            labels.append(label_id)

    if not images:
        raise RuntimeError(f"No training images found under {args.faces_root}")
    if not hasattr(cv2, "face"):
        raise RuntimeError("opencv-contrib-python is required for cv2.face")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(images, np.asarray(labels, dtype=np.int32))
    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.labels.parent.mkdir(parents=True, exist_ok=True)
    recognizer.write(str(args.model))
    args.labels.write_text(json.dumps(label_map, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Trained {len(images)} images for {len(label_map)} person(s)")


if __name__ == "__main__":
    main()

