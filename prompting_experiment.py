"""Zero-shot and few-shot prompting experiments.

Loops over every combination of the settings you pass and writes one line per run
to results/results.jsonl. Per-example predictions go to results/preds/.

Examples:
  # zero-shot, all instruction templates, label scoring
  uv run python prompting_experiment.py --templates minimal classify identify detect

  # few-shot: 0/1/2/4 examples per class, 3 different example sets, two orders
  uv run python prompting_experiment.py \
      --shots 0 1 2 4 --seeds 0 1 2 --orders random hateful_first

  # sampling parameters (generation mode)
  uv run python prompting_experiment.py --mode generate \
      --temperatures 0 0.7 1.0 1.5 --top-ps 1.0 0.9
"""
import itertools
from pathlib import Path

import pandas as pd

from cli import base_parser, load
from evaluation import bootstrap_ci, compute_metrics, save_result, track_resources
from model import generate_labels, load_model, score_labels
from prompts import build_messages, render_prompt, select_examples


def main():
    p = base_parser(__doc__)
    p.add_argument("--train", default="train", help="where few-shot examples are drawn from")
    p.add_argument("--test", default="test", help="TweetEval split or a file path")
    p.add_argument("--n-test", type=int, default=None, help="subsample the test set")
    p.add_argument("--adapter", default=None, help="evaluate a fine-tuned LoRA adapter")
    p.add_argument("--mode", choices=["score", "generate"], default="score")
    p.add_argument("--templates", nargs="+", default=["classify"])
    p.add_argument("--role", nargs="+", type=int, default=[0], help="0, 1 or both")
    p.add_argument("--shots", nargs="+", type=int, default=[0], help="examples PER CLASS")
    p.add_argument("--orders", nargs="+", default=["random"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--temperatures", nargs="+", type=float, default=[0.0])
    p.add_argument("--top-ks", nargs="+", type=int, default=[50])
    p.add_argument("--top-ps", nargs="+", type=float, default=[1.0])
    args = p.parse_args()

    test = load(args, args.test, n=args.n_test)
    train = load(args, args.train) if max(args.shots) > 0 else None

    model, tok = load_model(args.model, args.quant4, args.adapter)
    sampling = list(itertools.product(args.temperatures, args.top_ks, args.top_ps)) \
        if args.mode == "generate" else [(None, None, None)]
    preds_dir = Path(args.out).parent / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    for template, role, shots, order, seed, (temp, top_k, top_p) in itertools.product(
            args.templates, args.role, args.shots, args.orders, args.seeds, sampling):
        if shots == 0 and (order != args.orders[0]):
            continue  # order is meaningless without examples
        deterministic = args.mode == "score" or temp == 0
        if shots == 0 and deterministic and seed != args.seeds[0]:
            continue  # same prompt, no sampling: another seed would give the identical result
        examples = select_examples(train, shots, seed, order) if shots else []
        prompts = [render_prompt(tok, build_messages(t, template, examples, bool(role)))
                   for t in test.text]

        with track_resources() as res:
            if args.mode == "score":
                probs = score_labels(model, tok, prompts, args.batch_size)
                preds = probs.argmax(-1).tolist()
                p_hate = probs[:, 1].tolist()
                answers = None
            else:
                answers, preds = generate_labels(model, tok, prompts, args.batch_size,
                                                 temp, top_k, top_p, seed=seed)
                p_hate = None

        metrics = compute_metrics(test.label, preds)
        lo, hi = bootstrap_ci(test.label, preds)
        name = f"{args.tag or 'prompt'}_{template}_r{role}_k{shots}_{order}_s{seed}"
        if args.mode == "generate":
            name += f"_T{temp}_k{top_k}_p{top_p}"
        record = {
            "exp": "prompting", "name": name, "model": args.model, "adapter": args.adapter,
            "quant4": args.quant4, "test_file": args.test, "mode": args.mode,
            "template": template, "role": role, "shots_per_class": shots, "order": order,
            "seed": seed, "temperature": temp, "top_k": top_k, "top_p": top_p,
            **metrics, "macro_f1_ci": [lo, hi], **res, "prompt_tokens_example": len(tok(prompts[0])["input_ids"]),
        }
        save_result(args.out, record)
        out = test.assign(pred=preds)
        if p_hate is not None:
            out["p_hateful"] = p_hate
        if answers is not None:
            out["raw_answer"] = answers
        out.to_csv(preds_dir / f"{name}.csv", index=False)
        print(f"{name}: macro-F1 {metrics['macro_f1']:.3f} [{lo:.3f}, {hi:.3f}] "
              f"invalid {metrics['invalid_rate']:.1%}  {res['seconds']:.0f}s")


if __name__ == "__main__":
    main()