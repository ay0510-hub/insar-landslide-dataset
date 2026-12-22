"""Predict each InSAR image once at full extent by default.

For example, run a single image through whole-image inference.
    python insar_tiled_predict.py --weights runs/detect/InSAR26n_FullTile_416/weights/best.pt --source datasets/InSAR/images/test --limit 1

Add --fuse-tiles to also predict overlapping tiles and merge boxes in the original
image coordinates. Saved labels and JSON use the low --conf candidate floor
(default 0.001) for AP evaluation. --display-conf controls annotated images only.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import batched_nms

from insar_tiles import DEFAULT_IMAGE_SIZE, DEFAULT_TILE_OVERLAP, DEFAULT_TILE_SIZE, tile_windows
from ultralytics import YOLO
from ultralytics.data.utils import IMG_FORMATS
from ultralytics.engine.results import Results
from ultralytics.utils.files import increment_path
from ultralytics.utils.patches import imread

ROOT = Path(__file__).resolve().parent


def keep_complete_boxes(
    boxes: torch.Tensor,
    window: tuple[int, int, int, int],
    image_size: tuple[int, int],
    margin: float = 2.0,
) -> torch.Tensor:
    """Keep tile boxes away from internal cut edges; preserve actual image-edge objects.

    Args:
        boxes (torch.Tensor): Tile-local XYXY coordinates, shaped (N, 4).
        window (tuple[int, int, int, int]): Tile bounds in the original image.
        image_size (tuple[int, int]): Original image (width, height).
        margin (float): Distance from an internal tile edge, measured in source pixels.

    Returns:
        (torch.Tensor): Boolean keep mask with shape (N,).
    """
    x1, y1, x2, y2 = window
    width, height = image_size
    keep = torch.ones(len(boxes), dtype=torch.bool, device=boxes.device)
    if x1 > 0:
        keep &= boxes[:, 0] > margin
    if y1 > 0:
        keep &= boxes[:, 1] > margin
    if x2 < width:
        keep &= boxes[:, 2] < x2 - x1 - margin
    if y2 < height:
        keep &= boxes[:, 3] < y2 - y1 - margin
    return keep


def predict_image(model: YOLO, image: np.ndarray, args: argparse.Namespace) -> tuple[torch.Tensor, dict]:
    """Run whole-image prediction with optional tile views and return deduplicated boxes.

    Returned CPU float32 rows are (x1, y1, x2, y2, confidence, class), sorted by
    descending confidence. Local YOLO results are already scaled to each crop's
    native coordinates, so only the tile origin must be added.
    """
    height, width = image.shape[:2]
    whole = (0, 0, width, height)
    windows = [whole]
    if not args.whole_only:
        windows.extend(w for w in tile_windows(width, height, args.tile_size, args.overlap) if w != whole)
    candidates = []
    counts = {"views": len(windows), "whole_candidates": 0, "tile_candidates": 0, "cut_edge_removed": 0}
    for start in range(0, len(windows), args.batch):
        batch_windows = windows[start : start + args.batch]
        crops = [np.ascontiguousarray(image[y1:y2, x1:x2]) for x1, y1, x2, y2 in batch_windows]
        results = model.predict(
            source=crops,
            imgsz=args.imgsz,
            device=args.device,
            conf=args.conf,
            iou=args.iou,
            max_det=args.max_det,
            rect=False,
            nms=None,  # Same one-to-many + external-NMS route for whole images and tiles.
            save=False,
            verbose=False,
        )
        for offset, (window, result) in enumerate(zip(batch_windows, results)):
            boxes = result.boxes.data[:, :6].detach().cpu().float().clone()
            is_tile = start + offset > 0
            if is_tile:
                keep = keep_complete_boxes(boxes[:, :4], window, (width, height), args.edge_margin)
                counts["cut_edge_removed"] += int((~keep).sum())
                boxes = boxes[keep]
            counts["tile_candidates" if is_tile else "whole_candidates"] += len(boxes)
            boxes[:, [0, 2]] += window[0]
            boxes[:, [1, 3]] += window[1]
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, width)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, height)
            boxes = boxes[(boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])]
            candidates.append(boxes)
    boxes = torch.cat(candidates, dim=0)
    if len(boxes):
        keep = batched_nms(boxes[:, :4], boxes[:, 4], boxes[:, 5].long(), args.iou)[: args.max_det]
        boxes = boxes[keep]
    counts["merged_candidates"] = len(boxes)
    counts["displayed_detections"] = int((boxes[:, 4] >= args.display_conf).sum())
    return boxes, counts


def parse_args() -> argparse.Namespace:
    """Parse image inference options and choose a mode-specific output directory."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, required=True, help="Local detection .pt checkpoint")
    parser.add_argument("--source", type=Path, required=True, help="Image file or directory (searched recursively)")
    parser.add_argument("--output", type=Path, help="Output directory (defaults to the selected inference mode)")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--device", default="0", help="CUDA device, e.g. 0, or cpu")
    parser.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    parser.add_argument("--overlap", type=float, default=DEFAULT_TILE_OVERLAP)
    parser.add_argument("--batch", type=int, default=8, help="Maximum views per inference call")
    parser.add_argument("--conf", type=float, default=0.001, help="Candidate floor for saved predictions/AP evaluation")
    parser.add_argument("--display-conf", type=float, default=0.25, help="Working threshold for annotated images only")
    parser.add_argument(
        "--iou", type=float, default=0.7, help="Same class-aware NMS IoU for each view and global merge"
    )
    parser.add_argument("--edge-margin", type=float, default=2.0, help="Reject boxes touching INTERNAL tile edges")
    parser.add_argument("--max-det", type=int, default=300, help="Detection limit per view and per merged image")
    parser.add_argument("--limit", type=int, help="Only process the first N sorted images, e.g. --limit 1 for smoke")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--whole-only", action="store_true", help="Predict one whole-image view per image (default)")
    modes.add_argument(
        "--fuse-tiles", dest="whole_only", action="store_false", help="Add overlapping tile views for research comparison"
    )
    parser.set_defaults(whole_only=True)
    parser.add_argument(
        "--no-save-images", action="store_true", help="Save prediction labels/JSON without annotated images"
    )
    args = parser.parse_args()
    if args.imgsz <= 0 or args.tile_size <= 0 or args.batch <= 0 or args.max_det <= 0:
        parser.error("imgsz, tile-size, batch and max-det must be positive")
    if not 0 <= args.overlap < 1 or not 0 <= args.conf <= args.display_conf <= 1 or not 0 <= args.iou <= 1:
        parser.error("require 0 <= overlap < 1, 0 <= conf <= display-conf <= 1, and 0 <= iou <= 1")
    if args.edge_margin < 0 or args.edge_margin * 2 >= args.tile_size:
        parser.error("edge-margin must be nonnegative and less than half tile-size")
    if args.limit is not None and args.limit <= 0:
        parser.error("limit must be positive")
    if not args.weights.is_file():
        parser.error(f"weights file does not exist: {args.weights}")
    if args.output is None:
        output_name = "InSAR_whole_predict" if args.whole_only else "InSAR_full_tile_predict"
        args.output = ROOT / "runs" / "detect" / output_name
    return args


def main() -> None:
    """Write predictions in native YOLO text format and lossless JSONL records."""
    args = parse_args()
    source = args.source.resolve()
    image_root = source if source.is_dir() else source.parent
    images = sorted(source.rglob("*")) if source.is_dir() else [source]
    images = [p for p in images if p.is_file() and p.suffix[1:].lower() in IMG_FORMATS]
    if not images:
        raise FileNotFoundError(f"No supported images found: {source}")
    if args.limit:
        images = images[: args.limit]
    output = increment_path(args.output.resolve(), mkdir=True)
    model = YOLO(str(args.weights))
    if model.task != "detect":
        raise ValueError(f"This script requires a detection checkpoint, received task={model.task!r}")
    total_seconds = 0.0
    total_candidates = 0
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as prediction_file:
        for index, image_path in enumerate(images, 1):
            image = imread(str(image_path))
            if image is None:
                raise ValueError(f"Could not decode image: {image_path}")
            started = time.perf_counter()
            boxes, counts = predict_image(model, image, args)
            elapsed = time.perf_counter() - started
            total_seconds += elapsed
            total_candidates += len(boxes)
            relative = image_path.relative_to(image_root)
            result = Results(image, str(image_path), model.names, boxes=boxes)
            label_path = output / "labels" / relative.with_suffix(".txt")
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_text("", encoding="utf-8")
            result.save_txt(label_path, save_conf=True)
            if not args.no_save_images:
                image_output = output / "images" / relative
                image_output.parent.mkdir(parents=True, exist_ok=True)
                result[boxes[:, 4] >= args.display_conf].save(filename=str(image_output))
            record = {
                "image": str(image_path),
                "width": image.shape[1],
                "height": image.shape[0],
                "boxes_xyxy_conf_cls": boxes.tolist(),
                "seconds": elapsed,
                **counts,
            }
            prediction_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(
                f"[{index}/{len(images)}] {relative}: {counts['views']} views, "
                f"{len(boxes)} candidates, {counts['displayed_detections']} at "
                f"conf>={args.display_conf:g}, {elapsed:.3f}s"
            )
    summary = {
        "settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "images": len(images),
        "merged_candidates": total_candidates,
        "prediction_seconds_including_first_call_warmup": total_seconds,
        "mean_seconds_per_image": total_seconds / len(images),
        "box_order": ["x1", "y1", "x2", "y2", "confidence", "class"],
        "labels_format": "class x_center_normalized y_center_normalized width_normalized height_normalized confidence",
        "evaluation_note": (
            "Use the saved predictions at the low candidate floor to compute AP in a separate evaluation. "
            "Choose operating confidence on validation data for each pipeline and freeze it before testing. "
            "Compare default whole-image inference with --fuse-tiles using the same weights and settings."
        ),
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
