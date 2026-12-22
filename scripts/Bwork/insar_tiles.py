"""Build the mixed InSAR training split while keeping validation and test as full images."""

from pathlib import Path
from random import Random

from PIL import Image, ImageOps

from ultralytics.data.utils import IMG_FORMATS, check_det_dataset, img2label_paths
from ultralytics.utils import YAML

DEFAULT_IMAGE_SIZE = 416
DEFAULT_TILE_SIZE = 320
DEFAULT_TILE_OVERLAP = 0.25


def tile_windows(
    width: int,
    height: int,
    tile_size: int = DEFAULT_TILE_SIZE,
    overlap: float = DEFAULT_TILE_OVERLAP,
) -> list[tuple[int, int, int, int]]:
    """Return overlapping xyxy windows covering the image, including the far edges."""
    if min(width, height, tile_size) < 1 or not 0 <= overlap < 1:
        raise ValueError("Image and tile dimensions must be positive and overlap must be in [0, 1).")
    step = max(1, round(tile_size * (1 - overlap)))

    def starts(length):
        end = max(0, length - tile_size)
        positions = list(range(0, end + 1, step))
        if positions[-1] != end:
            positions.append(end)
        return positions

    return [
        (x, y, min(x + tile_size, width), min(y + tile_size, height))
        for y in starts(height)
        for x in starts(width)
    ]


def _load_boxes(label_path, width, height):
    """Read YOLO xywh labels and convert them to full-image pixel coordinates."""
    if not label_path.is_file():
        return []
    boxes = []
    for row in label_path.read_text(encoding="utf-8-sig").splitlines():
        if not row.strip():
            continue
        cls, x, y, w, h = map(float, row.split())
        x1, y1 = max(0, (x - w / 2) * width), max(0, (y - h / 2) * height)
        x2, y2 = min(width, (x + w / 2) * width), min(height, (y + h / 2) * height)
        if not (x1 < x2 and y1 < y2):
            raise ValueError(f"Invalid box in {label_path}: {row}")
        boxes.append((int(cls), x1, y1, x2, y2))
    return boxes


def _select_tile(windows, boxes, rng):
    """Pick one crop containing a complete target, prioritizing smaller targets."""
    rng.shuffle(windows)
    best = None
    best_rank = None
    for left, top, right, bottom in windows:
        clipped = []
        complete_areas = []
        for cls, x1, y1, x2, y2 in boxes:
            box = (max(x1, left), max(y1, top), min(x2, right), min(y2, bottom))
            if box[2] - box[0] <= 1e-4 or box[3] - box[1] <= 1e-4:
                continue
            clipped.append((cls, *box))
            if box == (x1, y1, x2, y2):
                complete_areas.append((x2 - x1) * (y2 - y1))
        if complete_areas:
            rank = (min(complete_areas), len(clipped) - len(complete_areas), -len(complete_areas))
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best = (left, top, right, bottom), clipped
    return best


def prepare_tiled_dataset(
    data_yaml: Path,
    *,
    tile_size: int = DEFAULT_TILE_SIZE,
    overlap: float = DEFAULT_TILE_OVERLAP,
) -> Path:
    """Add at most one labeled crop per original training image and return the mixed-data YAML."""
    if tile_size < 1 or not 0 <= overlap < 1:
        raise ValueError("tile_size must be positive and overlap must be in [0, 1).")
    data = check_det_dataset(data_yaml, autodownload=False)
    train_dir = Path(data["train"])
    images = sorted(p for p in train_dir.rglob("*") if p.is_file() and p.suffix[1:].lower() in IMG_FORMATS)
    if not images:
        raise FileNotFoundError(f"No training images found in {train_dir}")

    dataset_root = data["path"]
    suffix = f"tiled-{tile_size}"
    if overlap != DEFAULT_TILE_OVERLAP:
        suffix += f"-overlap-{overlap}"
    output_dir = dataset_root.with_name(f"{dataset_root.name}-{suffix}")
    crop_root = output_dir / "images" / "train"
    label_root = output_dir / "labels" / "train"
    crop_root.mkdir(parents=True, exist_ok=True)
    label_root.mkdir(parents=True, exist_ok=True)
    crops = []
    rng = Random(0)

    for image_path, label_file in zip(images, img2label_paths([str(path) for path in images])):
        with Image.open(image_path) as original:
            image = ImageOps.exif_transpose(original)
            width, height = image.size
            windows = tile_windows(width, height, tile_size, overlap)
            if len(windows) == 1:
                continue
            selected = _select_tile(windows, _load_boxes(Path(label_file), width, height), rng)
            if selected is None:
                continue
            (left, top, right, bottom), boxes = selected
            name = image_path.relative_to(train_dir).with_name(f"{image_path.name}.png")
            crop_path = crop_root / name
            crop_label = (label_root / name).with_suffix(".txt")
            crop_path.parent.mkdir(parents=True, exist_ok=True)
            crop_label.parent.mkdir(parents=True, exist_ok=True)
            image.crop((left, top, right, bottom)).convert("RGB").save(crop_path, compress_level=1)
            w, h = right - left, bottom - top
            rows = []
            for cls, x1, y1, x2, y2 in boxes:
                xywh = (
                    (x1 + x2 - 2 * left) / (2 * w),
                    (y1 + y2 - 2 * top) / (2 * h),
                    (x2 - x1) / w,
                    (y2 - y1) / h,
                )
                rows.append(f"{cls} " + " ".join(f"{value:.9f}" for value in xywh))
            crop_label.write_text("\n".join(rows) + "\n", encoding="utf-8")
            crops.append(crop_path)

    if not crops:
        raise RuntimeError("No training crop contains a complete target. Check tile size and labels.")
    manifest = output_dir / "train.txt"
    manifest.write_text("\n".join(path.as_posix() for path in [*images, *crops]) + "\n", encoding="utf-8")
    tiled_yaml = output_dir / "land2_tiled.yaml"
    YAML.save(
        tiled_yaml,
        {
            "path": output_dir.as_posix(),
            "train": manifest.name,
            "val": data["val"],
            "test": data.get("test"),
            "names": data["names"],
        },
    )
    print(
        f"InSAR mixed training: {len(images)} full images + {len(crops)} crops "
        f"(tile size {tile_size}, nominal overlap {overlap:.1%}). Full-image val/test paths are inherited.",
        flush=True,
    )
    return tiled_yaml
