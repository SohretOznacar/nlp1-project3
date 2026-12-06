"""Make paraphrases of test examples with an instruct LLM.

Output: a csv with columns text, paraphrase, label - ready for
  robustness_experiment.py --paired <file>

Check the quality yourself: read ~30 rows and note how many kept the meaning AND the
label (a paraphrase that removes the hate is not a valid test). Models often soften
offensive text when paraphrasing, which is worth reporting.

Example:
  uv run python make_paraphrases.py --n 300 --output data/paraphrases.csv
"""
from pathlib import Path

from cli import base_parser, load
from model import generate_labels, load_model

INSTRUCTION = ("Paraphrase the following social media post. Keep the meaning, tone and any "
               "offensive content exactly as strong as in the original; only change the wording. "
               "Output only the paraphrase.\n\nPost: {text}")


def main():
    p = base_parser(__doc__)
    p.add_argument("--test", default="test")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--output", default="data/paraphrases.csv")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    df = load(args, args.test, n=args.n, seed=args.seed)
    model, tok = load_model(args.model, args.quant4)
    prompts = [tok.apply_chat_template([{"role": "user", "content": INSTRUCTION.format(text=t)}],
                                       tokenize=False, add_generation_prompt=True) for t in df.text]
    # reuse the generation helper; we only need the raw answers
    answers, _ = generate_labels(model, tok, prompts, args.batch_size, args.temperature,
                                 top_k=50, top_p=0.95, max_new_tokens=128, seed=args.seed)
    df["paraphrase"] = [a.strip() for a in answers]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df[["text", "paraphrase", "label"]].to_csv(args.output, index=False)
    print(f"wrote {len(df)} rows to {args.output}")


if __name__ == "__main__":
    main()