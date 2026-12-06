"""Command-line arguments shared by the scripts."""
import argparse

from utils import load_split

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def base_parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--quant4", action="store_true", help="load the model in 4-bit")
    p.add_argument("--text-col", default="text")
    p.add_argument("--label-col", default="label")
    p.add_argument("--positive-label", default=None,
                   help="if labels are strings, the value that means hateful (e.g. 'hate')")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--out", default="results/results.jsonl")
    p.add_argument("--tag", default="", help="free-text name stored with the results")
    return p


def load(args, path, n=None, seed=0):
    return load_split(path, args.text_col, args.label_col, args.positive_label, n=n, seed=seed)