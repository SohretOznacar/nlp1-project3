"""Robustness tests: how much do predictions change when the input changes but the meaning doesn't?

Two kinds of test:

1. Noise (--noise): corrupt the test texts with typos / random case / leetspeak /
   spaces inside words at several rates, and compare to the clean predictions.

2. Paired file (--paired): a csv with an original column and a changed column
   (e.g. paraphrases made with make_paraphrases.py, or written by hand / by another LLM).

For each test we record: performance on clean vs changed text, the flip rate (how often
the predicted label changes), flip rate split by true label (are hateful posts more
fragile than non-hateful ones?), and the average shift in p(hateful).

Out-of-domain data needs no special script: run prompting_experiment.py with --test <ood file>.

Examples:
  uv run python robustness_experiment.py --noise typos case leet split --rates 0.1 0.3
  uv run python robustness_experiment.py --paired data/paraphrases.csv --changed-col paraphrase
  # same tests on a fine-tuned model:
  uv run python robustness_experiment.py --noise leet --adapter adapters/<name>
"""
from pathlib import Path

import numpy as np
import pandas as pd

from cli import base_parser, load
from utils import load_split
from evaluation import compute_metrics, save_result
from model import load_model, score_labels
from noise import perturb
from prompts import build_messages, render_prompt, select_examples


def compare(y, p_clean, p_changed):
    pred_c, pred_x = p_clean.argmax(1), p_changed.argmax(1)
    flips = pred_c != pred_x
    y = np.asarray(y)
    return {
        "clean": compute_metrics(y, pred_c),
        "changed": compute_metrics(y, pred_x),
        "flip_rate": float(flips.mean()),
        "flip_rate_hateful": float(flips[y == 1].mean()) if (y == 1).any() else None,
        "flip_rate_nonhateful": float(flips[y == 0].mean()) if (y == 0).any() else None,
        "mean_abs_shift_p_hateful": float(np.abs(p_clean[:, 1] - p_changed[:, 1]).mean()),
    }, flips


def main():
    p = base_parser(__doc__)
    p.add_argument("--test", default="test", help="TweetEval split or file for the noise tests")
    p.add_argument("--n-test", type=int, default=None)
    p.add_argument("--noise", nargs="+", default=[], choices=["typos", "case", "leet", "split"])
    p.add_argument("--rates", nargs="+", type=float, default=[0.1, 0.3])
    p.add_argument("--paired", help="csv with original + changed text + label")
    p.add_argument("--changed-col", default="paraphrase")
    p.add_argument("--adapter", default=None)
    p.add_argument("--template", default="classify")
    p.add_argument("--train", default="train", help="for few-shot prompts")
    p.add_argument("--shots", type=int, default=0, help="examples per class")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    model, tok = load_model(args.model, args.quant4, args.adapter)
    examples = select_examples(load(args, args.train), args.shots, args.seed) if args.shots else []

    def probs_for(texts):
        prompts = [render_prompt(tok, build_messages(t, args.template, examples)) for t in texts]
        return score_labels(model, tok, prompts, args.batch_size).numpy()

    base = {"exp": "robustness", "model": args.model, "adapter": args.adapter,
            "template": args.template, "shots_per_class": args.shots, "seed": args.seed}
    out_dir = Path(args.out).parent / "robustness"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.noise:
        test = load(args, args.test, n=args.n_test)
        p_clean = probs_for(list(test.text))
        for kind in args.noise:
            for rate in args.rates:
                noisy = perturb(list(test.text), kind, rate, args.seed)
                p_noisy = probs_for(noisy)
                stats, flips = compare(test.label, p_clean, p_noisy)
                name = f"{args.tag or 'robust'}_{kind}_{rate}"
                save_result(args.out, {**base, "name": name, "test": "noise", "noise": kind,
                                       "rate": rate, **stats})
                pd.DataFrame({"text": test.text, "changed": noisy, "label": test.label,
                              "p_clean": p_clean[:, 1], "p_changed": p_noisy[:, 1],
                              "flipped": flips}).to_csv(out_dir / f"{name}.csv", index=False)
                print(f"{name}: F1 {stats['clean']['macro_f1']:.3f} -> "
                      f"{stats['changed']['macro_f1']:.3f}, flips {stats['flip_rate']:.1%}")

    if args.paired:
        # load once and keep only rows where BOTH texts exist, so the pairs stay aligned
        both = load_split(args.paired, args.text_col, args.label_col, args.positive_label,
                          extra_cols=[args.changed_col])
        orig = both[["text", "label"]]
        changed = both[[args.changed_col, "label"]].rename(columns={args.changed_col: "text"})
        p_clean, p_changed = probs_for(list(orig.text)), probs_for(list(changed.text))
        stats, flips = compare(orig.label, p_clean, p_changed)
        name = f"{args.tag or 'robust'}_paired_{Path(args.paired).stem}"
        save_result(args.out, {**base, "name": name, "test": "paired", "file": args.paired, **stats})
        pd.DataFrame({"text": orig.text, "changed": changed.text, "label": orig.label,
                      "p_clean": p_clean[:, 1], "p_changed": p_changed[:, 1],
                      "flipped": flips}).to_csv(out_dir / f"{name}.csv", index=False)
        print(f"{name}: F1 {stats['clean']['macro_f1']:.3f} -> "
              f"{stats['changed']['macro_f1']:.3f}, flips {stats['flip_rate']:.1%}")


if __name__ == "__main__":
    main()