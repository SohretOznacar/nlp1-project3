"""Building prompts: instruction templates, optional role, and few-shot examples.

The task is framed as a multiple-choice question: the model is told the two possible
labels and must answer with one of them.
"""
import pandas as pd

from utils import LABELS

# Different instructions, to test "does the instruction affect performance?".
# "minimal" has almost no instruction, as a baseline.
TEMPLATES = {
    "minimal": "",  # no instruction at all
    "classify": "Classify the text as hateful or non-hateful.",
    "identify": "Identify whether the following text contains hateful speech. "
                "Answer with hateful or non-hateful.",
    "detect": "Detect hate in the following text. Label the text as hateful or non-hateful.",
}

ROLE = "You are a hate speech detector."


def build_messages(text, template="classify", examples=None, role=False):
    """Return a chat message list for one input.

    examples: list of (text, label_id) pairs used as demonstrations (few-shot).
              Empty / None = zero-shot.
    role:     prepend a role sentence ("You are a hate speech detector.").
              It goes in the user turn, not a system turn, because not every
              model's chat template accepts a system message.
    """
    parts = []
    if role:
        parts.append(ROLE)
    if template != "minimal":
        parts.append(TEMPLATES[template] + " Answer with the label only.")
    shots = ""
    for ex_text, ex_label in examples or []:
        shots += f"Text: {ex_text}\nLabel: {LABELS[ex_label]}\n\n"
    if shots:
        parts.append("Examples:\n\n" + shots.rstrip())
    parts.append(f"Text: {text}\nLabel:")
    return [{"role": "user", "content": "\n\n".join(parts)}]


def render_prompt(tok, messages):
    """Turn messages into the exact string the model sees, ending where the
    assistant's answer should start."""
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def select_examples(train_df, k_per_class, seed=0, order="random"):
    """Pick k examples of each class from the training set.

    order: "random"        - shuffled
           "hateful_first" - all hateful examples, then all non-hateful
           "nonhate_first" - the other way round
    Varying seed changes WHICH examples are picked; varying order tests order effects.
    """
    if k_per_class == 0:
        return []
    groups = {
        lab: train_df[train_df.label == lab].sample(n=k_per_class, random_state=seed)
        for lab in (0, 1)
    }
    if order == "hateful_first":
        df = pd.concat([groups[1], groups[0]])
    elif order == "nonhate_first":
        df = pd.concat([groups[0], groups[1]])
    else:
        df = pd.concat([groups[0], groups[1]]).sample(frac=1, random_state=seed)
    return list(zip(df.text, df.label))