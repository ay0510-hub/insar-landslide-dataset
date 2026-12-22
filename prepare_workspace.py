"""Prepare a new local run directory from the published manifests and user-supplied data."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
SPLITS = {"Awork": "old_split", "Bwork": "old_split", "G1work": "g1", "G2work": "g2"}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def index_files(folder, suffix):
    found = {}
    for path in folder.rglob("*" + suffix):
        if path.name == "classes.txt":
            continue
        if path.stem in found:
            raise ValueError(f"Duplicate filename stem {path.stem} under {folder}")
        found[path.stem] = path
    return found


def check_inputs(data, records):
    images = index_files(data / "images", ".jpg")
    labels = index_files(data / "labels", ".txt")
    pairs = []
    for row in records:
        tile = row["num"].zfill(6)
        names = [key for key in (tile, row["orig_name"]) if key in images and key in labels]
        if len(names) != 1:
            raise ValueError(f"Expected one image and annotation pair for {tile} ({row['orig_name']})")
        img, label = images[names[0]], labels[names[0]]
        annotation = label.read_bytes().replace(b"\r", b"").strip()
        if (len(annotation.splitlines()) != int(row["n_box"])
                or hashlib.sha1(annotation).hexdigest()[:12] != row["label_sha1"]):
            raise ValueError(f"Annotation differs from the audited YOLO export for {tile}. Check conversion and precision.")
        pairs.append((tile, img, label, row))
    return pairs


def configure(work, group, pairs, weights):
    dest = work / group
    shutil.copytree(ROOT / "scripts" / group, dest)
    for name in ("config", "logs", "runs", "evaluation", "pilot"):
        (dest / name).mkdir()
    for f in (ROOT / "config" / group).iterdir():
        if f.suffix == ".yaml":
            path = dest.as_posix().replace('"', '\\"')
            text = f.read_text(encoding="utf-8").replace("@WORK@", path)
            (dest / "config" / f.name).write_text(text, encoding="utf-8")
            if group == "Bwork":
                # The crop generator needs an image directory before train.txt exists.
                text = text.replace(f'train: "{path}/datasets/InSAR-tiled-320/train.txt"', "train: images/train")
                (dest / "config/data_full.yaml").write_text(text, encoding="utf-8")
        elif f.name == "grouped_split.json":
            shutil.copyfile(f, dest / f.name)
        elif f.suffix == ".csv":
            shutil.copyfile(f, dest / "config" / f.name)
    for filename in ("run_manifest.csv", "eval_runs.csv"):
        records = rows(ROOT / "run_lists" / group / filename)
        for row in records:
            for key, value in row.items():
                if value.startswith("@WORK@/"):
                    row[key] = str(dest / value[7:])
            if row.get("status") == "reuse":
                row["status"] = "pending"
        with (dest / filename).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    if weights is not None:
        shutil.copyfile(weights, dest / "yolo26n.pt")
    if pairs is not None:
        for tile, image, label, row in pairs:
            subset = row[SPLITS[group]]
            if subset not in {"train", "val", "test"} or not tile.isdigit():
                raise ValueError("Invalid split assignment")
            for source, kind in ((image, "images"), (label, "labels")):
                subdir = dest / "datasets/InSAR" / kind / subset
                subdir.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, subdir / (tile + source.suffix.lower()))
    print(f"{group}: configured at {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "work", help="New directory to create")
    parser.add_argument("--data", type=Path, help="Local root containing images/ and labels/ in YOLO format")
    parser.add_argument("--weights", type=Path, help="Local yolo26n.pt initialization file")
    parser.add_argument("--groups", choices=tuple(SPLITS), nargs="+", default=list(SPLITS))
    parser.add_argument("--check-only", action="store_true", help="Check the supplied inputs without writing files")
    args = parser.parse_args()
    dest = args.output.resolve()
    if args.weights and not args.weights.is_file():
        parser.error("Initialization weights were not found")
    if args.data and (dest == args.data.resolve() or args.data.resolve() in dest.parents):
        parser.error("Choose an output directory outside the input data")
    groups = list(dict.fromkeys(args.groups))
    if "Bwork" in groups and "Awork" not in groups:
        parser.error("Bwork needs Awork for paired evaluation. Select both groups.")
    if args.check_only and not args.data:
        parser.error("Supply --data with --check-only")
    if dest.exists() and not args.check_only:
        parser.error(f"Choose a new output directory. {dest} already exists.")
    records = rows(ROOT / "splits/insar_landslide_splits.csv")
    pairs = check_inputs(args.data, records) if args.data else None
    if pairs is not None:
        print(f"Matched {len(pairs)} local image and annotation pairs.")
    if args.check_only:
        return
    dest.mkdir(parents=True)
    for group in groups:
        configure(dest, group, pairs, args.weights)
    shutil.copyfile(ROOT / "splits/tiles_name_rendering_mismatch.csv", dest / "tiles_name_rendering_mismatch.csv")
    (dest / "excl_audit/config").mkdir(parents=True)
    shutil.copyfile(ROOT / "scripts/excl_audit/eval_exclude_aligned.py", dest / "excl_audit/eval_exclude_aligned.py")
    shutil.copyfile(ROOT / "scripts/run_grouped.py", dest / "run_grouped.py")
    (dest / "Awork/logs").mkdir(exist_ok=True, parents=True)
    if not args.data or not args.weights:
        print("Configuration prepared. Local data and initial weights must be present before training.")


if __name__ == "__main__":
    main()
