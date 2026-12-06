"""Loading the LLM and getting predictions out of it.

Two ways to get a label:

1. score_labels  (recommended default)
   For each input, compute how likely the model is to answer "hateful" vs
   "non-hateful", and pick the more likely one. Always returns a valid label,
   needs no output cleaning, and gives a probability p(hateful) you can use for
   uncertainty/calibration and for measuring how much predictions shift under noise.

2. generate_labels
   Let the model actually write an answer (greedy or with sampling) and parse it.
   This is the mode where temperature / top_k / top_p matter, and where you can
   see the model ramble or invent its own labels (invalid outputs).
"""
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from utils import LABELS


def pick_dtype():
    if not torch.cuda.is_available():
        return torch.float32
    # A100/H100 support bfloat16; older GPUs (e.g. Colab T4) need float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def quant_config():
    """4-bit NF4 quantisation, as used by QLoRA."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=pick_dtype(),
    )


def load_tokenizer(name):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(name, quant4=False, adapter=None):
    """Load model + tokenizer. adapter = path to a saved LoRA adapter (optional)."""
    tok = load_tokenizer(name)
    kw = {"dtype": pick_dtype()}
    if torch.cuda.is_available():
        kw["device_map"] = "auto"
    if quant4:
        kw["quantization_config"] = quant_config()
    model = AutoModelForCausalLM.from_pretrained(name, **kw)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


def _device(model):
    return next(model.parameters()).device


@torch.no_grad()
def score_labels(model, tok, prompts, batch_size=8):
    """Return a tensor [n_prompts, 2] with P(label | prompt), normalised over the two labels.

    How: for every prompt we append each label's tokens and sum the log-probabilities
    the model gives to those tokens. Sequences are left-padded so all labels sit at the
    end, which lets us ask the model for only the last few positions' logits
    (logits_to_keep) instead of the full vocabulary at every position - a big memory saving.
    """
    dev = _device(model)
    label_ids = [tok(l, add_special_tokens=False)["input_ids"] for l in LABELS]
    keep = max(len(l) for l in label_ids) + 1
    pad = tok.pad_token_id
    out = []
    for i in tqdm(range(0, len(prompts), batch_size), desc="scoring", leave=False):
        batch = prompts[i:i + batch_size]
        seqs = []
        for p in batch:
            p_ids = tok(p, add_special_tokens=False)["input_ids"]
            for l_ids in label_ids:
                seqs.append((p_ids + l_ids, len(l_ids)))
        max_len = max(len(s) for s, _ in seqs)
        input_ids = torch.full((len(seqs), max_len), pad, dtype=torch.long)
        attn = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for j, (s, _) in enumerate(seqs):
            input_ids[j, max_len - len(s):] = torch.tensor(s)
            attn[j, max_len - len(s):] = 1
        pos = (attn.cumsum(-1) - 1).clamp(min=0)  # correct positions despite left padding
        logits = model(
            input_ids=input_ids.to(dev), attention_mask=attn.to(dev),
            position_ids=pos.to(dev), logits_to_keep=keep,
        ).logits.float()
        logp = logits.log_softmax(-1)  # [B, keep, vocab]
        scores = []
        for j, (_, L) in enumerate(seqs):
            # label tokens are the last L positions; each is predicted by the position before it
            targets = input_ids[j, max_len - L:].to(dev)
            preds = logp[j, keep - L - 1: keep - 1]
            scores.append(preds.gather(-1, targets[:, None]).sum())
        scores = torch.stack(scores).view(len(batch), len(LABELS))
        out.append(scores.softmax(-1).cpu())
    return torch.cat(out)


def parse_label(answer):
    """Map a generated answer to 0 / 1, or -1 if it is not one of our labels."""
    a = answer.strip().lower()
    if a.startswith("non") or "non-hate" in a or "not hate" in a:
        return 0
    if "hate" in a:
        return 1
    return -1


@torch.no_grad()
def generate_labels(model, tok, prompts, batch_size=16, temperature=0.0, top_k=50,
                    top_p=1.0, max_new_tokens=8, seed=0):
    """Generate answers. temperature=0 means greedy decoding (deterministic).

    Returns (raw_answers, parsed_labels).
    """
    dev = _device(model)
    torch.manual_seed(seed)
    tok.padding_side = "left"  # generation needs the prompt to end at the same position
    answers = []
    for i in tqdm(range(0, len(prompts), batch_size), desc="generating", leave=False):
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(dev)
        kw = {"max_new_tokens": max_new_tokens, "pad_token_id": tok.pad_token_id}
        if temperature > 0:
            kw.update(do_sample=True, temperature=temperature, top_k=top_k, top_p=top_p)
        else:
            kw.update(do_sample=False, temperature=None, top_k=None, top_p=None)
        gen = model.generate(**enc, **kw)
        answers += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return answers, [parse_label(a) for a in answers]