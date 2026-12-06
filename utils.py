"""Loading the dataset.

By default this is TweetEval hate (the same dataset as Projects 1 and 2), loaded from
Hugging Face: train 9000, validation 1000, test 2970 tweets.
Pass "train", "validation" or "test" to load a split, "hatecheck" for the out-of-domain
test set, or a file path to load your own csv/tsv/jsonl (e.g. paraphrases).

Out-of-domain data: HateCheck (Röttger et al., 2021), loaded from Hugging Face as
"Paul/hatecheck". 3,728 short test sentences written by researchers, in 29 "functional
tests": 18 types of hate and 11 types of tricky non-hate (e.g. negation, counter-speech,
reclaimed slurs). Different style (clean constructed sentences vs real tweets) and more
target groups than TweetEval. Besides text and label we keep `functionality` (which test)
and `target_ident` (which group), so errors can be analysed per type.

Every split is turned into a DataFrame with two columns:
    text  : the input string
    label : 0 = non-hateful, 1 = hateful
"""
from pathlib import Path

import pandas as pd

DATASET = ("cardiffnlp/tweet_eval", "hate")
HATECHECK = "Paul/hatecheck"
HATECHECK_EXTRA = ["functionality", "target_ident"]
HF_SPLITS = {"train", "validation", "test"}

# The label words the model has to produce. Index = label id.
LABELS = ["non-hateful", "hateful"]

MAX_CHARS = 1000  # social media posts are short; this just guards against odd outliers


def _read_any(path):
    path = Path(path)
    if path.suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if path.suffix in (".jsonl", ".json"):
        return pd.read_json(path, lines=path.suffix == ".jsonl")
    return pd.read_csv(path)


def load_split(path, text_col="text", label_col="label", positive_label=None, n=None, seed=0,
               extra_cols=()):
    """Load a TweetEval split or a csv/tsv/jsonl file as a clean (text, label) DataFrame.

    path:           "train" / "validation" / "test" for TweetEval, "hatecheck", or a file path.

    positive_label: use this if your labels are strings (e.g. "hate" / "noHate").
                    Rows equal to this value become 1, everything else 0.
    n:              take a random subset of n rows (handy for quick smoke tests).
    extra_cols:     other text columns to keep (e.g. a paraphrase column); rows where any
                    of them is empty are dropped together with the main text.
    """
    if path == "hatecheck":
        from datasets import load_dataset
        df = load_dataset(HATECHECK, split="test").to_pandas()
        df["text"] = df["test_case"]
        df["label"] = (df["label_gold"] == "hateful").astype(int)
        text_col, label_col, positive_label = "text", "label", None
        df[HATECHECK_EXTRA] = df[HATECHECK_EXTRA].fillna("none")  # e.g. no target group
        extra_cols = [*extra_cols, *HATECHECK_EXTRA]
    elif path in HF_SPLITS:
        from datasets import load_dataset
        df = load_dataset(*DATASET, split=path).to_pandas()
    else:
        df = _read_any(path)
    cols = [text_col, label_col, *extra_cols]
    df = df[cols].rename(columns={text_col: "text", label_col: "label"}).dropna()
    for c in extra_cols:
        df[c] = df[c].astype(str).str.slice(0, MAX_CHARS)
    if positive_label is not None:
        df["label"] = (df["label"].astype(str) == str(positive_label)).astype(int)
    df["label"] = df["label"].astype(int)
    df["text"] = df["text"].astype(str).str.slice(0, MAX_CHARS)
    if n is not None and n < len(df):
        df = df.sample(n=n, random_state=seed)
    return df.reset_index(drop=True)