"""Inventory JPEGs and split whole source-image groups."""

import hashlib
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

UUID_PREFIX = re.compile(r"^([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})___", re.I)
CORN_RUST = re.compile(r"^(RS_Rust \d+)(?:_flipLR)?$", re.I)


def source_id(path):
    match = UUID_PREFIX.match(path.stem) or CORN_RUST.fullmatch(path.stem)
    return match[1].casefold() if match else None


def class_names(directory):
    if not directory.is_dir():
        raise ValueError(f"Dataset directory missing: {directory}")
    return sorted(p.name for p in directory.iterdir() if p.is_dir() and not p.name.startswith("."))


def inventory(root):
    """Deduplicate by content and link known variants, including transitive links."""
    classes = class_names(root / "train")
    if len(classes) < 2 or classes != class_names(root / "valid"):
        raise ValueError("train/ and valid/ must contain the same two or more classes.")

    rows, parents = [], []
    by_digest, by_source = {}, {}

    def representative(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for folder in ("train", "valid"):
        for label, name in enumerate(classes):
            directory = root / folder / name
            paths = sorted(
                p for p in directory.iterdir()
                if p.is_file() and not p.name.startswith(".")
                and p.suffix.lower() in {".jpg", ".jpeg"}
            )
            if not paths:
                raise ValueError(f"No JPEG images in {directory}")
            for path in paths:
                with path.open("rb") as image:
                    if image.read(2) != b"\xff\xd8":
                        raise ValueError(f"Invalid JPEG signature: {path}")
                    image.seek(0)
                    digest = hashlib.file_digest(image, "sha256").hexdigest()
                index = len(rows)
                rows.append((path, label, digest))
                parents.append(index)

                linked = [by_digest.setdefault(digest, index)]
                source = source_id(path)
                if source is not None:
                    linked.append(by_source.setdefault(source, index))
                for previous in linked:
                    if rows[previous][1] != label:
                        raise ValueError(f"Conflicting labels: {rows[previous][0]} and {path}")
                    parents[representative(index)] = representative(previous)

    groups = defaultdict(list)
    for index in by_digest.values():
        groups[representative(index)].append(rows[index])
    return classes, list(groups.values()), len(rows) - len(by_digest)


def split_dataset(root: Path, seed: int):
    """Split approximately 80/10/10 per class by group, then fingerprint each split."""
    classes, groups, duplicates = inventory(root)
    by_label = defaultdict(list)
    for group in groups:
        by_label[group[0][1]].append(group)

    rng = random.Random(seed)
    splits = {name: [] for name in ("train", "validation", "test")}
    group_counts = dict.fromkeys(splits, 0)
    fingerprints = {name: hashlib.sha256() for name in splits}
    for label, name in enumerate(classes):
        class_groups = by_label[label]
        if len(class_groups) < 3:
            raise ValueError(f"{name} needs at least three source groups.")
        rng.shuffle(class_groups)
        held_out = max(1, round(0.1 * len(class_groups)))
        partitions = (
            class_groups[2 * held_out:],
            class_groups[:held_out],
            class_groups[held_out:2 * held_out],
        )
        for (split, samples), partition in zip(splits.items(), partitions):
            group_counts[split] += len(partition)
            for group in partition:
                for path, target, digest in group:
                    samples.append((path, target))
                    relative_path = path.relative_to(root).as_posix()
                    fingerprints[split].update(f"{relative_path}\t{digest}\n".encode())

    audit = {
        "duplicates_removed": duplicates,
        "group_counts": group_counts,
        "image_counts": {name: len(samples) for name, samples in splits.items()},
        "class_counts": {
            name: dict(Counter(classes[label] for _, label in samples))
            for name, samples in splits.items()
        },
        "split_sha256": {name: value.hexdigest() for name, value in fingerprints.items()},
    }
    return classes, splits, audit
