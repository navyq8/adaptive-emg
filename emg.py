"""An eight-channel, per-wearer gesture classifier with no third-party dependencies."""

from collections import defaultdict
from math import dist, isfinite, log, sqrt
from statistics import fmean

GESTURES = ("paper", "rock", "scissors")
SAMPLES = 240
CHANNELS = 8


def describe(samples):
    """Summarize one presegmented repetition by its relative log RMS per electrode."""
    if len(samples) != SAMPLES or any(len(row) != CHANNELS for row in samples):
        raise ValueError(f"Expected {SAMPLES} rows of {CHANNELS} samples")
    if any(not isfinite(v) or not -128 <= v <= 127 for row in samples for v in row):
        raise ValueError("Expected finite readings in [-128, 127]")

    amplitudes = []
    for channel in zip(*samples):
        center = fmean(channel)
        rms = sqrt(fmean((x - center) ** 2 for x in channel))
        if rms == 0:
            raise ValueError("A channel is flat")
        amplitudes.append(log(rms))
    mean = fmean(amplitudes)
    return tuple(x - mean for x in amplitudes)


def fit(examples):
    """Return a centroid per gesture from labeled feature vectors."""
    groups = defaultdict(list)
    for label, vector in examples:
        if label not in GESTURES or len(vector) != CHANNELS or not all(map(isfinite, vector)):
            raise ValueError("Invalid label or feature vector")
        groups[label].append(vector)
    if any(len(groups[label]) < 3 for label in GESTURES):
        raise ValueError("Provide at least three trials per gesture")
    return {label: tuple(map(fmean, zip(*groups[label]))) for label in GESTURES}


def classify(centers, features):
    """Select the nearest known gesture. This closed-set rule cannot detect rest."""
    return min(GESTURES, key=lambda label: dist(centers[label], features))


def example():
    """Use invented waveforms to show the API without exposing anyone's recordings."""
    import random

    rng = random.Random(8)

    def signal(active, gain):
        return [[round(gain * rng.uniform(-1, 1) * (24 if c == active else 4))
                 for c in range(CHANNELS)] for _ in range(SAMPLES)]

    profile = fit((gesture, describe(signal(i, 1.0)))
                  for i, gesture in enumerate(GESTURES) for _ in range(3))
    for i, gesture in enumerate(GESTURES):
        prediction = classify(profile, describe(signal(i, 1.5)))
        print(f"Synthetic {gesture:8} -> {prediction}")


if __name__ == "__main__":
    example()
