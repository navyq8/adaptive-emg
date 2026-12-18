"""Evaluate the pinned Myo Dataset. Print only aggregate scores."""

import argparse
import csv
import hashlib
import io
import re
from collections import Counter
from pathlib import Path
from statistics import fmean

from emg import GESTURES, SAMPLES, classify, describe, fit

MANIFEST = "00a4a202012083b07885f93783c85b8cb6b5ae5b2ce3a37cffac1d7ab160c264"
FILENAME = re.compile(r"s(\d+)_[lr]_(\d+)-(rock|paper|scissors)-(\d+)-emg.csv")


def extract(data):
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig")))
    if next(reader, []) != ["index", "timestamp", *map(str, range(8))]:
        raise ValueError("Unexpected Myo header")
    rows = list(reader)
    start = (len(rows) - SAMPLES) // 2
    if start < 0:
        raise ValueError("Recording too short")
    return describe([list(map(int, row[2:])) for row in rows[start:start + SAMPLES]])


def load(folder):
    """Digest normalized files and preserve one feature vector per repetition."""
    trials = {}
    digest = hashlib.sha256()
    for path in sorted(folder.glob("*/*-emg.csv")):
        match = FILENAME.fullmatch(path.name)
        if not match or path.parent.name != path.name.split("-")[0]:
            raise ValueError(f"Unexpected filename {path.name}")
        subject, block, label, index = match.groups()
        key = (int(subject), int(block), label, int(index))
        if key in trials:
            raise ValueError("Duplicate trial")
        data = path.read_bytes().replace(b"\r\n", b"\n")
        digest.update(path.name.encode() + b"\0" + hashlib.sha256(data).digest())
        trials[key] = extract(data)

    if digest.hexdigest() != MANIFEST:
        raise ValueError("Myo data mismatch. Use the pinned revision and dataset/ directory.")
    return trials


def split(trials, subject, first):
    """Construct the same two evaluation blocks for every method in a fitting."""
    other, initial, recent, test = [], [], [], []
    for (person, block, label, rep), features in trials.items():
        item = (label, features)
        if person != subject:
            if block == 1 and rep < 3:
                other.append(item)
            continue
        if block == 1 and rep < 3:
            initial.append(item)
        if block == first and rep < 3:
            recent.append(item)
        if block in (first + 1, first + 2):
            test.append(item)
    return other, initial, recent, test


def score(centers, test):
    """Return accuracy and unweighted class F1 on one wearer's trials."""
    counts = Counter((label, classify(centers, v)) for label, v in test)
    correct = sum(counts[g, g] for g in GESTURES)
    f1 = []
    for g in GESTURES:
        actual = sum(counts[g, p] for p in GESTURES)
        predicted = sum(counts[t, g] for t in GESTURES)
        f1.append(2 * counts[g, g] / (actual + predicted) if actual + predicted else 0)
    return correct / len(test), fmean(f1)


def evaluate(trials):
    for first, setting in ((1, "First fit"), (4, "Refit")):
        people = sorted({p for p, block, _, _ in trials if block == first})
        methods = [(0, "Other wearers"), (1, "Original profile")]
        if first == 4:
            methods.append((2, "Fresh profile"))
        splits = [split(trials, person, first) for person in people]
        for i, method in methods:
            pairs = [score(fit(s[i]), s[3]) for s in splits]
            accuracy, macro_f1 = map(fmean, zip(*pairs))
            yield (setting, method, len(people), sum(len(s[3]) for s in splits),
                   f"{accuracy:.2%}", f"{macro_f1:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="The Myo Dataset's dataset/ folder")
    args = parser.parse_args()
    print("Fitting | Calibration | Wearers | Test trials | Accuracy | Macro F1")
    for row in evaluate(load(args.dataset)):
        print(" | ".join(map(str, row)))
