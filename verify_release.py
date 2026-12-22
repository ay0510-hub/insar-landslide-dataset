"""Check split membership, run coverage and the four added prefix-held-out evaluations."""
import csv
from collections import Counter
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def main():
    splits = read("splits/insar_landslide_splits.csv")
    by_id = {r["num"].zfill(6): r for r in splits}
    check(len(by_id) == len(splits) == len({r["orig_name"] for r in splits}) == 4984, "Duplicate or missing tile")
    check(len({r["base"] for r in splits}) == 462, "Source image count")
    for key, sizes in {"old_split": (2990, 996, 998), "g1": (2992, 1000, 992), "g2": (2988, 988, 1008)}.items():
        check(Counter(r[key] for r in splits) == dict(zip(("train", "val", "test"), sizes)), key)
        if key == "old_split":
            continue
        group = key.upper() + "work"
        seen, test = {}, {}
        assignments = read(f"config/{group}/split_assignment.csv")
        check(len(assignments) == len({r["num"] for r in assignments}) == 4984, group)
        for row in assignments:
            src = by_id[row["num"]]
            check((row["base"], row["orig_name"], row["subset"]) == (src["base"], src["orig_name"], src[key]), row["num"])
            check(seen.setdefault(row["base"], row["subset"]) == row["subset"], "Source overlap")
            if row["subset"] == "test":
                test[row["num"]] = row["base"]
        with (ROOT / f"config/{group}/test_groups.csv").open(encoding="utf-8-sig") as fh:
            check(dict(csv.reader(fh)) == test, "Bootstrap group IDs")
    check(all((s["area"] == "S157_1") == (s["g2"] == "test") for s in splits), "Held-out prefix")
    flags = read("splits/tiles_name_rendering_mismatch.csv")
    check(len(flags) == len({r["tile"] for r in flags}) == 86, "Mismatch list length")
    for r in flags:
        check(all(by_id[r["tile"]][k] == r[k] for k in ("orig_name", "g1", "g2")), r["tile"])
    print("4,984 tiles, 462 source images, 3 splits and 86 flagged tiles verified.")
    all_runs = set()
    for group, count in {"Awork": 10, "Bwork": 3, "Hwork": 3, "Iwork": 3, "G1work": 42, "G2work": 10}.items():
        manifest = read(f"run_lists/{group}/run_manifest.csv")
        runs = read(f"run_lists/{group}/eval_runs.csv")
        train = {r["name"]: r["seed"] for r in manifest}
        check(len(manifest) == len(train) == len(runs) == count, group)
        check(train == {r["name"]: r["seed"] for r in runs}, group)
        check(not set(train).intersection(all_runs), "Duplicate run")
        all_runs.update(train)
        folder = f"evaluation/{group}"
        metrics = read(folder + "/metrics_per_run.csv")
        lookup = {r["run"]: r for r in metrics}
        expected = set(train)
        if group in ("Bwork", "Hwork", "Iwork"):
            expected.update(r for r in all_runs if r[:3] in {"A01", "A02", "A03"})
        if group == "Iwork":
            expected.update(r for r in all_runs if r[:3] in {"B01", "B02", "B03"})
        check(set(lookup) == expected and len(metrics) == len(expected), group + " metrics")
        ops = read(folder + "/operating_points.csv")
        check(Counter(r["run"] for r in ops) == {r: 6 for r in expected}, group + " operating points")
        for row in runs:
            ref = lookup[row["name"]]
            check((row["group"], row["seed"]) == (ref["group"], ref["seed"]), row["name"])
        if group in ("G1work", "G2work"):
            aligned = read(folder + "/evaluation_excl_aligned/excl_per_run.csv")
            check(Counter((r["run"], r["tiles"]) for r in aligned) ==
                  {(r, s): 1 for r in train for s in ("all", "excl")}, "Exclusion coverage")
            for r in aligned:
                ref = lookup[r["run"]]
                if r["tiles"] == "all":
                    check(all(float(r[k]) == float(ref[k]) for k in ("AP50", "AP75", "mAP50_95")), "AP mismatch")
                else:
                    check(int(r["n_images"]) == (975 if group == "G1work" else 922), "Test size")
        print(f"{group} verified with {len(train)} runs and {len(ops)} operating points.")
    k = "evaluation/G2work/"
    check(len(all_runs) == 71, "Training run count")
    for path, size in (("metrics_per_run.csv", 4), ("operating_points.csv", 24), ("paired_diff.csv", 46),
                       ("evaluation_excl_aligned/excl_per_run.csv", 8), ("evaluation_excl_aligned/excl_only.csv", 4)):
        orig = [r for r in read(k + path) if r["run"][:3] in {"K07", "K08", "K09", "K10"}]
        check(len(orig) == size and orig == read(k + "K07-K10/" + Path(path).name), path)
    metrics = read(k + "metrics_per_run.csv")
    for row in read(k + "summary_by_group.csv"):
        values = [float(r[row["metric"]]) for r in metrics if r["group"] == row["group"]]
        check(len(values) == int(row["n_runs"]) == 5, "G2 seed count")
        check(abs(statistics.mean(values) - float(row["mean"])) < 0.000002, row["metric"])
    print("All 71 training runs, the K07-K10 extracts and the G2 five-seed means verified.")


if __name__ == "__main__":
    main()
