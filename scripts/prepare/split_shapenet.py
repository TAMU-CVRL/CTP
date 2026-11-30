"""Build the paper's seed-42 ULIP-ShapeNet split from prepared shard manifests."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil


def rank(object_id):
    return hashlib.sha256(f"42:{object_id}".encode()).hexdigest()


def split_objects(source):
    groups = defaultdict(list)
    object_ids = set()
    for split in ("train", "val", "test"):
        with (source / f"{split}.jsonl").open() as manifest:
            for line in manifest:
                row = json.loads(line)
                if row["object_id"] in object_ids:
                    raise ValueError(f"Duplicate object ID: {row['object_id']}")
                object_ids.add(row["object_id"])
                groups[row["synset_id"]].append(row)

    # Assign the remainder to the largest fractional quotas, using seeded ties.
    eval_size = round(0.2 * len(object_ids))
    quotas = {category: len(rows) // 5 for category, rows in groups.items()}
    remainders = sorted(groups, key=lambda c: (-(len(groups[c]) % 5), rank(c)))
    for category in remainders[:eval_size - sum(quotas.values())]:
        quotas[category] += 1

    train, evaluation = [], []
    for category, rows in groups.items():
        rows.sort(key=lambda row: rank(row["object_id"]))
        count = quotas[category]
        if not 0 < count < len(rows):
            raise ValueError(f"Category {category} must appear in both splits")
        evaluation.extend(rows[:count])
        train.extend(rows[count:])
    for rows in (train, evaluation):
        rows.sort(key=lambda row: rank(row["object_id"]))
    return train, evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    classes_path = args.source / "classes.json"
    classes = json.loads(classes_path.read_text())
    train, evaluation = split_objects(args.source)
    if (len(train), len(evaluation), len(classes)) != (41968, 10492, 55):
        raise ValueError("Expected the paper's prepared ULIP-ShapeNet dataset (52,460 objects, 55 classes)")
    args.output.mkdir(parents=True)
    for split, rows in (("train", train), ("eval", evaluation)):
        with (args.output / f"{split}.jsonl").open("w") as manifest:
            for row in rows:
                manifest.write(json.dumps(row) + "\n")
    shutil.copy2(classes_path, args.output / "classes.json")


if __name__ == "__main__":
    main()
