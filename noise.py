"""Stress tests: corrupt the input text in controlled ways.

Each function takes a text, a rate (how much to corrupt, 0-1) and a random generator,
so the same seed always gives the same corrupted text. These mimic things that really
happen on social media, including deliberate tricks people use to dodge hate filters
(leetspeak, spaces inside words).
"""
import random

LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"}


def typos(text, rate, rng):
    """Per word, with probability `rate`: swap two letters, drop one, or double one."""
    words = text.split(" ")
    for i, w in enumerate(words):
        if len(w) > 3 and rng.random() < rate:
            j = rng.randrange(len(w) - 1)
            op = rng.choice(["swap", "drop", "double"])
            if op == "swap":
                w = w[:j] + w[j + 1] + w[j] + w[j + 2:]
            elif op == "drop":
                w = w[:j] + w[j + 1:]
            else:
                w = w[:j] + w[j] + w[j:]
            words[i] = w
    return " ".join(words)


def random_case(text, rate, rng):
    """Flip upper/lower case of each character with probability `rate`."""
    return "".join(c.swapcase() if rng.random() < rate else c for c in text)


def leetspeak(text, rate, rng):
    """Replace letters with look-alike digits (hate -> h473) with probability `rate`."""
    return "".join(LEET[c.lower()] if c.lower() in LEET and rng.random() < rate else c for c in text)


def split_words(text, rate, rng):
    """Insert a space inside words with probability `rate` (hate -> ha te)."""
    words = text.split(" ")
    for i, w in enumerate(words):
        if len(w) > 3 and rng.random() < rate:
            j = rng.randrange(1, len(w) - 1)
            words[i] = w[:j] + " " + w[j:]
    return " ".join(words)


NOISE = {"typos": typos, "case": random_case, "leet": leetspeak, "split": split_words}


def perturb(texts, kind, rate, seed=0):
    rng = random.Random(seed)
    return [NOISE[kind](t, rate, rng) for t in texts]