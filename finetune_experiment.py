"""LoRA / QLoRA fine-tuning, with a sweep over rank and alpha.

For every (rank, alpha) pair: train an adapter, evaluate it, and record performance
together with trainable parameters, training time and peak GPU memory.

Examples:
  # LoRA, ranks 4/16/64, alpha = 2 x rank (add --seeds 0 1 2 to repeat each run)
  uv run python finetune_experiment.py --ranks 4 16 64

  # QLoRA (4-bit base model), same sweep
  uv run python finetune_experiment.py --ranks 4 16 64 --quant4

  # fixed rank, different alphas
  uv run python finetune_experiment.py --ranks 16 --alphas 8 16 32 64

Use the validation set to choose settings; run the chosen adapter on the test set
afterwards with prompting_experiment.py --adapter adapters/<name>.
"""
import gc
from pathlib import Path

import pandas as pd

import torch

from cli import base_parser, load
from evaluation import bootstrap_ci, compute_metrics, save_result, track_resources
from finetune import load_for_training, make_training_items, train
from model import load_tokenizer, score_labels
from prompts import build_messages, render_prompt


def main():
    p = base_parser(__doc__)
    p.add_argument("--train", default="train")
    p.add_argument("--eval", default="validation", help="validation (for the sweep) or test")
    p.add_argument("--n-train", type=int, default=None, help="subsample training data")
    p.add_argument("--n-eval", type=int, default=None)
    p.add_argument("--template", default="classify")
    p.add_argument("--ranks", nargs="+", type=int, default=[16])
    p.add_argument("--alphas", nargs="+", type=int, default=None,
                   help="default: alpha = 2 x rank")
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--max-steps", type=int, default=-1, help="cap steps (for quick tests)")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--seeds", nargs="+", type=int, default=[0],
                   help="repeat each setting with several seeds to see run-to-run variation")
    p.add_argument("--n-loss-eval", type=int, default=200,
                   help="held-out examples used to track the loss during training")
    p.add_argument("--eval-steps", type=int, default=50)
    p.add_argument("--adapter-dir", default="adapters")
    args = p.parse_args()

    train_df = load(args, args.train, n=args.n_train)
    eval_df = load(args, args.eval, n=args.n_eval)
    tok = load_tokenizer(args.model)
    items = make_training_items(tok, train_df, args.template)
    # a small held-out subset to watch the loss during training (overfitting check)
    loss_df = load(args, args.eval, n=args.n_loss_eval)
    loss_items = make_training_items(tok, loss_df, args.template)
    hist_dir = Path(args.out).parent / "finetune_history"
    hist_dir.mkdir(parents=True, exist_ok=True)
    eval_prompts = [render_prompt(tok, build_messages(t, args.template)) for t in eval_df.text]

    runs = [(r, a, s) for r in args.ranks for a in (args.alphas or [2 * r]) for s in args.seeds]
    for rank, alpha, seed in runs:
        name = f"{args.tag or 'ft'}_{'qlora' if args.quant4 else 'lora'}_r{rank}_a{alpha}_s{seed}"
        out_dir = Path(args.adapter_dir) / name
        model, param_info = load_for_training(args.model, rank, alpha, args.quant4)
        print(f"{name}: {param_info['trainable_params']:,} trainable params "
              f"({param_info['trainable_pct']:.3f}%)")

        with track_resources() as train_res:
            loss, history = train(model, tok, items, out_dir, args.epochs, args.lr,
                                  args.batch_size, args.grad_accum, seed, args.max_steps,
                                  eval_items=loss_items, eval_steps=args.eval_steps)
        pd.DataFrame(history).to_csv(hist_dir / f"{name}.csv", index=False)
        eval_losses = [h["eval_loss"] for h in history if "eval_loss" in h]
        model.eval()
        with track_resources() as eval_res:
            probs = score_labels(model, tok, eval_prompts, args.batch_size)
        preds = probs.argmax(-1).tolist()
        metrics = compute_metrics(eval_df.label, preds)
        lo, hi = bootstrap_ci(eval_df.label, preds)

        save_result(args.out, {
            "exp": "finetune", "name": name, "model": args.model, "method":
            "qlora" if args.quant4 else "lora", "rank": rank, "alpha": alpha,
            "eval_file": args.eval, "n_train": len(train_df), "epochs": args.epochs,
            "lr": args.lr, "seed": seed, "train_loss": loss,
            "final_heldout_loss": eval_losses[-1] if eval_losses else None,
            "min_heldout_loss": min(eval_losses) if eval_losses else None,
            **param_info, **metrics,
            "macro_f1_ci": [lo, hi],
            "train_seconds": train_res["seconds"], "train_peak_gpu_mem_gb": train_res.get("peak_gpu_mem_gb"),
            "seconds": eval_res["seconds"], "peak_gpu_mem_gb": eval_res.get("peak_gpu_mem_gb"),
            "adapter_path": str(out_dir),
        })
        print(f"{name}: macro-F1 {metrics['macro_f1']:.3f} [{lo:.3f}, {hi:.3f}]  "
              f"train {train_res['seconds']:.0f}s  peak mem {train_res.get('peak_gpu_mem_gb', 0):.1f} GB")

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()