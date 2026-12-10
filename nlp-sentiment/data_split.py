"""Reproducible sample without exact normalized overlap with evaluation."""
import random


def normalize(text):
    return " ".join(text.casefold().split())


def prepare_training(rows, heldout, size, seed):
    heldout_texts = {normalize(text) for text, _ in heldout}
    seen = {}
    conflicts = set()
    for text, label in rows:
        key = normalize(text)
        if not key or key in heldout_texts:
            continue
        previous = seen.setdefault(key, (text.strip(), label))
        if previous[1] != label:
            conflicts.add(key)
    eligible = [row for key, row in seen.items() if key not in conflicts]
    if not 0 < size <= len(eligible):
        raise ValueError(f"Requested {size} training rows, available: {len(eligible)}")
    return random.Random(seed).sample(eligible, size)
