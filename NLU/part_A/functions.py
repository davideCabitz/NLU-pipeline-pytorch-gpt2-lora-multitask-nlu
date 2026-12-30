"""Training, evaluation, slot scoring and logging for Part 2.A; the loops are adapted from lab 05.

The slot F1 scorer is the course's conll.py, moved into this file (see its section below).
"""
import json
import math
import os
import platform
import random
import re
import statistics
import time
from datetime import datetime, timezone

import numpy as np
import sklearn
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from model import GPT2
from utils import PAD_TOKEN, Batch, Example, IntentsAndSlots, Lang, build_datasets, get_loaders, make_loader

INIT_RANGE = 0.01  # lab init of every nn.Linear: weights ~ U(-INIT_RANGE, INIT_RANGE)
INIT_BIAS = 0.01   # lab init of every nn.Linear: bias = INIT_BIAS
MODEL_KEYS = ("pos_emb_size", "d_model", "n_heads", "num_layers", "ff_dim", "out_dropout")  # config keys passed to GPT2
# Re-scoring the same weights may flip a near-tied prediction (GPU rounding, or scoring on another device):
# allow about one flipped dev prediction (1/498 = 0.002)
RELOAD_TOL = 0.0025

Criteria = tuple[nn.CrossEntropyLoss, nn.CrossEntropyLoss]  # (slot loss, intent loss), from make_criteria
Tagged = list[tuple[str, ...]]  # one utterance for conll: (word, label) per word; (word, gold, predicted) once aligned


# --------------------------------------------------------------------------- model creation

def set_seed(seed: int) -> None:
    """Seed Python, NumPy and torch (CPU and every GPU).

    Args:
        seed: The run's seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def init_weights(module: nn.Module) -> None:
    """Apply the lab initialisation to one sub-module; used as model.apply(init_weights).

    Every nn.Linear (the two output layers included) gets weights ~ U(-0.01, 0.01) and bias 0.01.
    nn.Embedding and nn.LayerNorm keep the PyTorch defaults: N(0, 1) for embeddings, weight 1 and
    bias 0 for LayerNorm.

    Args:
        module: One sub-module; model.apply calls this once on every sub-module.
    """
    if isinstance(module, nn.Linear):
        nn.init.uniform_(module.weight, -INIT_RANGE, INIT_RANGE)
        if module.bias is not None:
            nn.init.constant_(module.bias, INIT_BIAS)


def check_init(model: nn.Module) -> None:
    """Assert that the weights have the scale the initialisation is meant to give them.

    Args:
        model: A freshly initialised GPT2.

    Raises:
        AssertionError: If a Linear weight is outside +-INIT_RANGE, a Linear bias is not INIT_BIAS,
            or an embedding's std is not about 1.
    """
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            assert module.weight.abs().max().item() <= INIT_RANGE, f"{name}.weight is outside +-{INIT_RANGE}"
            assert module.bias is None or torch.all(module.bias == INIT_BIAS), f"{name}.bias is not {INIT_BIAS}"
    for name in ("token_embed", "pos_embed"):
        std = getattr(model, name).weight.std().item()
        assert 0.9 < std < 1.1, f"{name} has std {std:.3f}, expected about 1 (PyTorch default N(0, 1))"


def vocab_sizes(lang: Lang) -> tuple[int, int, int]:
    """Return the sizes the model is built with.

    Args:
        lang: The vocabularies.

    Returns:
        (words, slot classes, intents); pad and cls share one slot class, so id2slot counts them once.
    """
    return len(lang.word2id), len(lang.id2slot), len(lang.intent2id)


def build_model(cfg: dict, lang: Lang, device: str) -> GPT2:
    """Create a GPT2 from the config, initialise it as in the lab and check the initialisation.

    The Linear layers are initialised after the move to device, so they draw from that device's random
    generator: the same seed gives other starting weights on CPU than on a GPU.

    Args:
        cfg: Run config; its MODEL_KEYS entries go to the GPT2 constructor.
        lang: The vocabularies (they fix the sizes of the embedding and output layers).
        device: Device to put the model on, e.g. "cpu" or "cuda:0".

    Returns:
        The initialised model, on device.

    Raises:
        AssertionError: If the initialisation does not have the expected scale (check_init).
    """
    model = GPT2(*vocab_sizes(lang), **{key: cfg[key] for key in MODEL_KEYS}).to(device)
    model.apply(init_weights)
    check_init(model)
    return model


def count_params(model: nn.Module) -> int:
    """Count the model's parameters; all of them are trained.

    Args:
        model: The model.

    Returns:
        The number of parameters.
    """
    return sum(p.numel() for p in model.parameters())


def expected_param_count(cfg: dict, vocab_size: int, slots_size: int, n_intents: int) -> int:
    """Work out the parameter count of GPT2 by hand from its layers, to cross-check count_params.

    Args:
        cfg: Run config (d_model, ff_dim, pos_emb_size, num_layers).
        vocab_size: Number of words in the vocabulary.
        slots_size: Number of slot classes.
        n_intents: Number of intents.

    Returns:
        The expected number of parameters.
    """
    d, ff = cfg["d_model"], cfg["ff_dim"]
    embeddings = vocab_size * d + cfg["pos_emb_size"] * d     # token_embed + pos_embed
    attention = 4 * (d * d + d)                                # w_q, w_k, w_v, out_proj: weight + bias
    feed_forward = (d * ff + ff) + (ff * d + d)                # the two Linear layers
    layer_norms = 2 * (2 * d)                                  # ln1 and ln2: weight + bias
    output = 2 * d + (d * slots_size + slots_size) + (d * n_intents + n_intents)  # ln_f + slot_out + intent_out
    return embeddings + cfg["num_layers"] * (attention + feed_forward + layer_norms) + output


# --------------------------------------------------------------------------- slot F1 scorer (conll)
# The course's conll.py (a modified https://pypi.org/project/conlleval/), moved here; its scoring rules are
# unchanged. Renamed so that they read clearly here (its score would clash with score below): stats, evaluate,
# score, summarize -> conll_counts, conll_evaluate, precision_recall_f1, conll_summary. Dropped as unused: the
# token-level counts (computed, never returned) and the two functions that read labels from a file
# (read_corpus_conll, get_chunks).

def conll_counts() -> dict[str, int]:
    """Return a new chunk counter, all zeros.

    Returns:
        {"cor": correct chunks, "hyp": predicted chunks, "ref": gold chunks}.
    """
    return {"cor": 0, "hyp": 0, "ref": 0}


def conll_evaluate(ref: list[Tagged], hyp: list[Tagged], otag: str = "O") -> dict[str, dict[str, float]]:
    """Score predicted slot labels against the gold ones, chunk by chunk, as conlleval does.

    A chunk is one slot value, e.g. "new york" as toloc.city_name. A predicted chunk is correct only
    if a gold chunk has the same first word, the same last word and the same label.

    Args:
        ref: Gold labels: per utterance, a list of (word, gold label).
        hyp: Predicted labels: per utterance, a list of (word, predicted label), aligned with ref.
        otag: Label of the words outside every chunk.

    Returns:
        Precision "p", recall "r", F1 "f" and gold count "s" for each slot label, and for all chunks
        together (micro average) under "total".

    Raises:
        ValueError: If ref and hyp differ in number of utterances or of words.
    """
    return conlleval(align_hyp(ref, hyp), otag=otag)


def align_hyp(ref: list[Tagged], hyp: list[Tagged]) -> list[Tagged]:
    """Join the gold and the predicted label of every word.

    Args:
        ref: Gold labels: per utterance, a list of (word, gold label).
        hyp: Predicted labels: per utterance, a list of (word, predicted label).

    Returns:
        Per utterance, a list of (word, gold label, predicted label).

    Raises:
        ValueError: If ref and hyp differ in number of utterances or of words.
    """
    if len(ref) != len(hyp):
        raise ValueError(f"Size Mismatch: ref: {len(ref)} & hyp: {len(hyp)}")
    out = []
    for ref_utterance, hyp_utterance in zip(ref, hyp):
        if len(ref_utterance) != len(hyp_utterance):
            raise ValueError(f"Size Mismatch: ref: {len(ref_utterance)} & hyp: {len(hyp_utterance)}")
        out.append([(*r, h[-1]) for r, h in zip(ref_utterance, hyp_utterance)])  # predicted label appended last
    return out


def conlleval(data: list[Tagged], otag: str = "O") -> dict[str, dict[str, float]]:
    """Count the correct, predicted and gold chunks, over all labels and per label, and score them.

    Args:
        data: Per utterance, a list of (word, gold label, predicted label), from align_hyp.
        otag: Label of the words outside every chunk.

    Returns:
        The scores, as described in conll_evaluate.
    """
    seg = conll_counts()  # counts over all chunks
    per_label = {}        # counts of each label's chunks

    for utterance in data:
        prev_ref = otag      # previous gold label
        prev_hyp = otag      # previous predicted label
        prev_ref_iob = None  # previous gold IOB prefix
        prev_hyp_iob = None  # previous predicted IOB prefix
        in_correct = False   # the chunk being read is correct so far

        for token in utterance:
            hyp_iob, hyp = parse_iob(token[-1])
            ref_iob, ref = parse_iob(token[-2])

            ref_e = is_eoc(ref, ref_iob, prev_ref, prev_ref_iob, otag)
            hyp_e = is_eoc(hyp, hyp_iob, prev_hyp, prev_hyp_iob, otag)
            ref_b = is_boc(ref, ref_iob, prev_ref, prev_ref_iob, otag)
            hyp_b = is_boc(hyp, hyp_iob, prev_hyp, prev_hyp_iob, otag)

            if not per_label.get(ref) and ref:
                per_label[ref] = conll_counts()
            if not per_label.get(hyp) and hyp:
                per_label[hyp] = conll_counts()

            if in_correct:
                if ref_e and hyp_e and prev_hyp == prev_ref:  # both chunks ended at the previous word, same label
                    in_correct = False
                    seg["cor"] += 1
                    per_label[prev_ref]["cor"] += 1
                elif ref_e != hyp_e or hyp != ref:            # the boundaries or the labels differ
                    in_correct = False

            if ref_b and hyp_b and hyp == ref:                # both chunks begin here, same label
                in_correct = True

            if ref_b:
                seg["ref"] += 1
                per_label[ref]["ref"] += 1
            if hyp_b:
                seg["hyp"] += 1
                per_label[hyp]["hyp"] += 1

            prev_ref, prev_hyp, prev_ref_iob, prev_hyp_iob = ref, hyp, ref_iob, hyp_iob

        if in_correct:  # a chunk still open at the last word ends with the utterance
            seg["cor"] += 1
            per_label[prev_ref]["cor"] += 1

    return conll_summary(seg, per_label)


def parse_iob(t: str) -> tuple[str, str | None]:
    """Split a label into its IOB prefix and its slot name.

    Args:
        t: A label, e.g. "B-fromloc.city_name" or "O".

    Returns:
        (prefix, slot name), e.g. ("B", "fromloc.city_name"); a label without "-" gives (label, None).
    """
    m = re.match(r"^([^-]*)-(.*)$", t)
    return m.groups() if m else (t, None)


def is_boc(lbl: str | None, iob: str, prev_lbl: str | None, prev_iob: str | None, otag: str = "O") -> bool:
    """Tell whether a chunk begins at this word.

    The rules also cover the IOBE and BILOU tag schemes. ATIS uses IOB, where a chunk begins at a B
    tag, at an I tag after O, and wherever the slot name changes (except at O).

    Args:
        lbl: Slot name of this word (None for O).
        iob: IOB prefix of this word.
        prev_lbl: Slot name of the previous word (otag before the first word).
        prev_iob: IOB prefix of the previous word (None before the first word).
        otag: Label of the words outside every chunk.

    Returns:
        True if a chunk begins at this word.
    """
    boc = False
    boc = True if iob in ["B", "S", "U"] else boc
    boc = True if iob in ["E", "L"] and prev_iob in ["E", "L", "S", otag] else boc
    boc = True if iob == "I" and prev_iob in ["S", "L", "E", otag] else boc
    boc = True if lbl != prev_lbl and iob != otag and iob != "." else boc
    boc = True if iob in ["[", "]"] else boc  # these chunks are assumed to have length 1
    return boc


def is_eoc(lbl: str | None, iob: str, prev_lbl: str | None, prev_iob: str | None, otag: str = "O") -> bool:
    """Tell whether the chunk of the previous word, if any, ended there.

    The rules also cover the IOBE and BILOU tag schemes. ATIS uses IOB, where a chunk ends before a B
    tag, before an O tag, and wherever the slot name changes.

    Args:
        lbl: Slot name of this word (None for O).
        iob: IOB prefix of this word.
        prev_lbl: Slot name of the previous word (otag before the first word).
        prev_iob: IOB prefix of the previous word (None before the first word).
        otag: Label of the words outside every chunk.

    Returns:
        True if a chunk ended at the previous word.
    """
    eoc = False
    eoc = True if iob in ["E", "L", "S", "U"] else eoc
    eoc = True if iob == "B" and prev_iob in ["B", "I"] else eoc
    eoc = True if iob in ["S", "U"] and prev_iob in ["B", "I"] else eoc
    eoc = True if iob == otag and prev_iob in ["B", "I"] else eoc
    eoc = True if lbl != prev_lbl and iob != otag and prev_iob != "." else eoc
    eoc = True if iob in ["[", "]"] else eoc  # these chunks are assumed to have length 1
    return eoc


def precision_recall_f1(cor_cnt: int, hyp_cnt: int, ref_cnt: int) -> dict[str, float]:
    """Turn chunk counts into precision, recall and F1.

    Args:
        cor_cnt: Correct chunks.
        hyp_cnt: Predicted chunks.
        ref_cnt: Gold chunks.

    Returns:
        {"p": precision, "r": recall, "f": F1, "s": ref_cnt}. With no predicted chunk precision is 1
        (conlleval's convention); with no gold chunk recall is 0.
    """
    p = 1 if hyp_cnt == 0 else cor_cnt / hyp_cnt
    r = 0 if ref_cnt == 0 else cor_cnt / ref_cnt
    f = 0 if p + r == 0 else (2 * p * r) / (p + r)
    return {"p": p, "r": r, "f": f, "s": ref_cnt}


def conll_summary(seg: dict[str, int], per_label: dict[str, dict[str, int]]) -> dict[str, dict[str, float]]:
    """Score each slot label, and all chunks together.

    Args:
        seg: Counts over all chunks.
        per_label: Counts of each label's chunks.

    Returns:
        {label: scores, ..., "total": scores over all chunks (micro average)}, from precision_recall_f1.
    """
    scores = {label: precision_recall_f1(c["cor"], c["hyp"], c["ref"]) for label, c in per_label.items()}
    scores["total"] = precision_recall_f1(seg["cor"], seg["hyp"], seg["ref"])
    return scores


# --------------------------------------------------------------------------- loss, training, evaluation

def make_criteria() -> Criteria:
    """Build the two losses, both cross-entropy *summed* (not averaged) over what they score.

    The sums let one formula serve both uses: per batch, sum / count gives the lab's mean loss;
    over a whole set, total sum / total count gives the exact mean, never an average of batch means.

    Returns:
        (slot loss, which skips the pad label, i.e. padding and the cls position; intent loss).
    """
    return (nn.CrossEntropyLoss(ignore_index=PAD_TOKEN, reduction="sum"),
            nn.CrossEntropyLoss(reduction="sum"))


def to_device(batch: Batch, device: str) -> Batch:
    """Move every tensor of a batch to the device.

    Args:
        batch: A batch from collate_fn.
        device: Target device.

    Returns:
        The same batch, on device.
    """
    return {key: value.to(device) for key, value in batch.items()}


def batch_nll(model: nn.Module, batch: Batch,
              criteria: Criteria) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the model on one batch and compute the summed slot and intent losses.

    Args:
        model: The model.
        batch: A batch from collate_fn, already on the model's device.
        criteria: The two summed losses from make_criteria.

    Returns:
        (slot logits (B, L, slots), intent logits (B, intents), slot NLL sum, intent NLL sum); the
        sums are still part of the graph, so training can backpropagate.
    """
    slot_logits, intent_logits = model(batch["utterances"], batch["lengths"])
    slot_criterion, intent_criterion = criteria
    # one row per position: (B*L, slots) scores against (B*L,) labels; the lab's permute(0, 2, 1) is equivalent
    slot_nll = slot_criterion(slot_logits.reshape(-1, slot_logits.size(-1)), batch["slots"].reshape(-1))
    intent_nll = intent_criterion(intent_logits, batch["intents"])
    return slot_logits, intent_logits, slot_nll, intent_nll


def mean_losses(slot_nll: float, intent_nll: float, n_words: int, n_utterances: int) -> dict[str, float]:
    """Turn summed losses into mean losses.

    Args:
        slot_nll: Summed slot NLL.
        intent_nll: Summed intent NLL.
        n_words: Number of scored slot labels (one per real word).
        n_utterances: Number of utterances (one intent each).

    Returns:
        "slot_loss" (per word), "intent_loss" (per utterance), and "loss", their sum: the joint loss.
    """
    slot_loss, intent_loss = slot_nll / n_words, intent_nll / n_utterances
    return {"loss": slot_loss + intent_loss, "slot_loss": slot_loss, "intent_loss": intent_loss}


def train_loop(loader: DataLoader, optimizer: optim.Optimizer, criteria: Criteria, model: nn.Module,
               device: str) -> dict[str, float]:
    """Train the model for one epoch.

    Args:
        loader: Train DataLoader.
        optimizer: Optimizer of the model's parameters.
        criteria: The two summed losses from make_criteria.
        model: The model to train.
        device: Device the batches are moved to.

    Returns:
        The epoch's mean losses (mean_losses), counted over every word and utterance of the epoch.
    """
    model.train()
    slot_total, intent_total, n_words, n_utterances = 0.0, 0.0, 0, 0
    for batch in loader:
        batch = to_device(batch, device)
        optimizer.zero_grad()
        _, _, slot_nll, intent_nll = batch_nll(model, batch, criteria)
        batch_words = int((batch["slots"] != PAD_TOKEN).sum())
        batch_utterances = len(batch["intents"])
        # joint training: the sum of the two mean losses, with equal weights as in the lab
        loss = slot_nll / batch_words + intent_nll / batch_utterances
        loss.backward()
        optimizer.step()
        slot_total += slot_nll.item()
        intent_total += intent_nll.item()
        n_words += batch_words
        n_utterances += batch_utterances
    return mean_losses(slot_total, intent_total, n_words, n_utterances)


def decode(slot_logits: torch.Tensor, intent_logits: torch.Tensor, lengths: torch.Tensor,
           lang: Lang) -> tuple[list[str], list[list[str]]]:
    """Turn the scores into labels: the best intent, and the best slot label of every word.

    The pad class is excluded from the slot choice: it is never a valid label for a word. In the lab
    it can win (mostly early in training), conll then crashes on the label "pad", and the lab
    catches the crash and scores F1 = 0.

    Args:
        slot_logits: Slot scores, shape (B, L, slots).
        intent_logits: Intent scores, shape (B, intents).
        lengths: Tokens per utterance, cls included, shape (B,).
        lang: The vocabularies.

    Returns:
        (intents, slots): one intent per utterance, and one slot label per word (cls left out).
    """
    slot_logits = slot_logits.clone()                          # do not change the caller's tensor
    slot_logits[..., PAD_TOKEN] = -math.inf
    slot_ids = slot_logits.argmax(dim=-1).tolist()
    intents = [lang.id2intent[i] for i in intent_logits.argmax(dim=-1).tolist()]
    slots = [[lang.id2slot[s] for s in row[:n - 1]]            # n - 1: drop the cls position and the padding
             for row, n in zip(slot_ids, lengths.tolist())]
    return intents, slots


def score(dataset: IntentsAndSlots, intents: list[str], slots: list[list[str]]) -> dict[str, float]:
    """Score predictions against the gold labels of a dataset.

    Slot F1 comes from conll at word level: a slot counts as correct only if its whole span and its
    type are right (micro F1 over all slots). Intent accuracy is the fraction of correct intents.

    Args:
        dataset: The dataset, whose raw words and labels are the reference.
        intents: Predicted intent of every utterance, in dataset order.
        slots: Predicted slot labels of every utterance, in dataset order.

    Returns:
        "slot_f1", "slot_precision", "slot_recall" and "intent_acc", as fractions in [0, 1].

    Raises:
        AssertionError: If there is not one prediction per utterance and one slot label per word.
    """
    assert len(intents) == len(slots) == len(dataset), "not one prediction per utterance"
    ref, hyp = [], []
    for words, gold, pred in zip(dataset.words, dataset.slots, slots):
        assert len(pred) == len(words), "not one predicted slot label per word"
        ref.append(list(zip(words, gold)))
        hyp.append(list(zip(words, pred)))
    total = conll_evaluate(ref, hyp)["total"]
    accuracy = sum(p == g for p, g in zip(intents, dataset.intents)) / len(dataset)
    return {"slot_f1": total["f"], "slot_precision": total["p"], "slot_recall": total["r"], "intent_acc": accuracy}


@torch.no_grad()
def eval_loop(loader: DataLoader, criteria: Criteria, model: nn.Module, device: str, lang: Lang) -> dict:
    """Score a whole set: losses, slot F1, intent accuracy, and every prediction.

    Args:
        loader: DataLoader over an IntentsAndSlots dataset.
        criteria: The two summed losses from make_criteria.
        model: The model to score.
        device: Device the batches are moved to.
        lang: The vocabularies.

    Returns:
        The mean losses (mean_losses) and scores (score) over the whole set, plus "predictions":
        {"intent": [...], "slots": [[...], ...]} in dataset order.

    Raises:
        AssertionError: If an utterance got no prediction.
    """
    model.eval()                                               # dropout off
    dataset = loader.dataset
    pred_intents, pred_slots = [None] * len(dataset), [None] * len(dataset)
    slot_total, intent_total, n_words = 0.0, 0.0, 0
    for batch in loader:
        batch = to_device(batch, device)
        slot_logits, intent_logits, slot_nll, intent_nll = batch_nll(model, batch, criteria)
        slot_total += slot_nll.item()
        intent_total += intent_nll.item()
        n_words += int((batch["slots"] != PAD_TOKEN).sum())
        intents, slots = decode(slot_logits, intent_logits, batch["lengths"], lang)
        for i, idx in enumerate(batch["idx"].tolist()):        # back to dataset order, whatever the batching
            pred_intents[idx], pred_slots[idx] = intents[i], slots[i]
    assert None not in pred_intents, "an utterance got no prediction"
    return {**mean_losses(slot_total, intent_total, n_words, len(dataset)),
            **score(dataset, pred_intents, pred_slots),
            "predictions": {"intent": pred_intents, "slots": pred_slots}}


# --------------------------------------------------------------------------- logging and checkpoints

def run_group(cfg: dict) -> str:
    """Name a configuration; all its seeds share the name.

    Args:
        cfg: Run config.

    Returns:
        E.g. "final_lr0.01_d20_h1_l1_ff20_do0". Batch size, patience etc. are not in it.
    """
    return (f"{cfg['exp']}_lr{cfg['lr']:g}_d{cfg['d_model']}_h{cfg['n_heads']}"
            f"_l{cfg['num_layers']}_ff{cfg['ff_dim']}_do{cfg['out_dropout']:g}")


def timestamp() -> str:
    """Return the current time, for the logs.

    Returns:
        UTC time in ISO 8601, to the second, e.g. "2026-12-27T00:50:12+00:00".
    """
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def environment_info(device: str) -> dict:
    """Describe the library versions and hardware of a run, stored in its log.

    Training is reproducible only on the same GPU type and library versions, so a log must say which.

    Args:
        device: Device of the run.

    Returns:
        The Python, torch and scikit-learn versions (the dev split comes from scikit-learn), the
        device, and the GPU name (None on CPU).
    """
    device = torch.device(device)
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "sklearn": sklearn.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }


def write_json(path: str, obj: dict) -> None:
    """Write obj as JSON, to a temporary file first, so a crash never leaves a half-written log.

    Args:
        path: Destination file; missing folders are created.
        obj: The object to write (JSON-serialisable).
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp_path, path)


def lang_dicts(lang: Lang) -> dict[str, dict[str, int]]:
    """Return the three vocabularies, to store them with the weights and compare them on reload.

    Args:
        lang: The vocabularies.

    Returns:
        {"word2id": ..., "slot2id": ..., "intent2id": ...}.
    """
    return {"word2id": lang.word2id, "slot2id": lang.slot2id, "intent2id": lang.intent2id}


def save_checkpoint(path: str, cfg: dict, seed: int, lang: Lang, best: dict, state_dict: dict[str, torch.Tensor]) -> None:
    """Save the weights with everything needed to rebuild and check the model (as the lab suggests).

    Args:
        path: Destination .pt file; missing folders are created.
        cfg: Run config (rebuilds the architecture).
        seed: The run's seed.
        lang: The vocabularies the model was trained with.
        best: Best epoch and its dev scores; evaluate_checkpoint checks that they are reproduced.
        state_dict: The weights.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"config": cfg, "seed": seed, **lang_dicts(lang), **best, "state_dict": state_dict}, path)


def test_fields(result: dict) -> dict:
    """Pick the test numbers of an eval_loop result for a log.

    Args:
        result: eval_loop's result on the test set.

    Returns:
        test_slot_f1, test_slot_precision, test_slot_recall, test_intent_acc, test_loss, and
        test_predictions: every test prediction, kept so that two fixed models can be compared
        utterance by utterance (paired tests: bootstrap for slot F1, McNemar for intent accuracy).
    """
    return {"test_slot_f1": result["slot_f1"], "test_slot_precision": result["slot_precision"],
            "test_slot_recall": result["slot_recall"], "test_intent_acc": result["intent_acc"],
            "test_loss": result["loss"], "test_predictions": result["predictions"]}


def evaluate_checkpoint(path: str, splits: dict[str, list[Example]], lang: Lang, device: str, log_dir: str) -> dict:
    """Rebuild a saved model, score it on dev and test, and log the result to log_dir/eval_<checkpoint>.json.

    Use it only on configurations already chosen on dev.

    Args:
        path: The .pt file written by save_checkpoint.
        splits: Utterances per split, from load_atis.
        lang: The vocabularies, rebuilt from the data.
        device: Device to score on.
        log_dir: Folder of the eval log.

    Returns:
        The logged record: config, seed, best epoch, dev and test scores, test predictions,
        environment, and the log's path.

    Raises:
        AssertionError: If the checkpoint's vocabularies differ from the rebuilt ones, or the model
            does not reproduce its dev scores from training.
    """
    ckpt = torch.load(path, map_location=device, weights_only=True)
    assert all(ckpt[key] == value for key, value in lang_dicts(lang).items()), "checkpoint has other vocabularies"
    cfg = ckpt["config"]
    model = GPT2(*vocab_sizes(lang), **{key: cfg[key] for key in MODEL_KEYS}).to(device)
    model.load_state_dict(ckpt["state_dict"])
    criteria = make_criteria()
    datasets = build_datasets(splits, lang)

    dev = eval_loop(make_loader(datasets["dev"], cfg["eval_batch_size"], shuffle=False), criteria, model, device, lang)
    for key in ("slot_f1", "intent_acc"):                     # same weights and dev set: the same dev scores
        assert math.isclose(dev[key], ckpt[f"best_dev_{key}"], abs_tol=RELOAD_TOL), f"checkpoint does not reproduce dev {key}"
    test = eval_loop(make_loader(datasets["test"], cfg["eval_batch_size"], shuffle=False), criteria, model, device, lang)

    name = os.path.splitext(os.path.basename(path))[0]
    result = {
        "run_name": name, "checkpoint": path, "config": cfg, "seed": ckpt["seed"], "best_epoch": ckpt["best_epoch"],
        "dev_slot_f1": dev["slot_f1"], "dev_intent_acc": dev["intent_acc"], "dev_loss": dev["loss"],
        **test_fields(test),
        "environment": environment_info(device), "evaluated_at": timestamp(),
        "log": os.path.join(log_dir, f"eval_{name}.json"),
    }
    write_json(result["log"], result)
    return result


# --------------------------------------------------------------------------- one experiment

def run_experiment(cfg: dict, seed: int, splits: dict[str, list[Example]], lang: Lang, device: str, log_dir: str,
                   bin_dir: str, eval_test: bool) -> dict:
    """Train one model with early stopping on dev slot F1, go back to its best epoch, and log everything.

    - The best epoch is the one with the highest dev slot F1 (the lab's criterion); a tie keeps the
      earlier epoch.
    - The JSON log is rewritten after every epoch, so a run that is cut short keeps its history.

    Args:
        cfg: Run config: model size, out_dropout, lr, batch sizes, epochs, patience, weight decay, name prefix.
        seed: Seed of the initialisation and of the train shuffling order.
        splits: Utterances per split, from load_atis.
        lang: The vocabularies.
        device: Device to train on.
        log_dir: Folder of the JSON log, log_dir/<run name>.json.
        bin_dir: Folder of the best weights, bin_dir/<run name>.pt.
        eval_test: Also score the test set; only for configurations already chosen on dev.

    Returns:
        The run record, i.e. the content of the JSON log.

    Raises:
        AssertionError: If the initialisation or the parameter count is not as expected, or the
            restored best weights do not reproduce the best dev scores.
    """
    set_seed(seed)
    datasets = build_datasets(splits, lang)
    loaders = get_loaders(datasets, cfg["train_batch_size"], cfg["eval_batch_size"], seed)
    model = build_model(cfg, lang, device)
    optimizer = optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    criteria = make_criteria()
    n_params = count_params(model)
    assert n_params == expected_param_count(cfg, *vocab_sizes(lang)), "the model is not the architecture we think it is"

    name = f"{run_group(cfg)}_seed{seed}"
    log_path = os.path.join(log_dir, name + ".json")
    vocab_size, slots_size, n_intents = vocab_sizes(lang)
    record = {
        "run_name": name, "run_group": run_group(cfg), "status": "running",
        "config": cfg, "seed": seed, "vocab_size": vocab_size, "slots_size": slots_size, "n_intents": n_intents,
        "n_params": n_params,
        "n_utterances": {split: len(dataset) for split, dataset in datasets.items()},
        "environment": environment_info(device), "started_at": timestamp(),
        "history": [], "best_epoch": None, "best_dev_slot_f1": None, "best_dev_intent_acc": None,
        "best_dev_loss": None, "stop_epoch": None,
        "test_slot_f1": None, "test_slot_precision": None, "test_slot_recall": None, "test_intent_acc": None,
        "test_loss": None, "test_predictions": None, "checkpoint": None,
    }
    print(f"\n=== {name} | {n_params:,} parameters | device {device}")

    best_f1, best_state, patience, diverged = -1.0, None, cfg["patience"], False  # -1: epoch 1 is always an improvement
    start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        epoch_start = time.time()
        train = train_loop(loaders["train"], optimizer, criteria, model, device)
        dev = eval_loop(loaders["dev"], criteria, model, device, lang)
        diverged = not (math.isfinite(train["loss"]) and math.isfinite(dev["loss"]))

        if not diverged and dev["slot_f1"] > best_f1:
            best_f1 = dev["slot_f1"]
            record.update(best_epoch=epoch, best_dev_slot_f1=dev["slot_f1"], best_dev_intent_acc=dev["intent_acc"],
                          best_dev_loss=dev["loss"])
            # state_dict() holds live tensors that training would overwrite: clone them, on the CPU as in the lab
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            patience = cfg["patience"]
        else:
            patience -= 1

        record["history"].append({
            "epoch": epoch, "train_loss": train["loss"], "train_slot_loss": train["slot_loss"],
            "train_intent_loss": train["intent_loss"], "dev_loss": dev["loss"], "dev_slot_loss": dev["slot_loss"],
            "dev_intent_loss": dev["intent_loss"], "dev_slot_f1": dev["slot_f1"], "dev_intent_acc": dev["intent_acc"],
            "seconds": round(time.time() - epoch_start, 1)})
        record["stop_epoch"] = epoch
        write_json(log_path, record)
        print(f"epoch {epoch:3d} | train loss {train['loss']:.4f} | dev loss {dev['loss']:.4f}"
              f" | dev slot F1 {100 * dev['slot_f1']:6.2f} | dev intent acc {100 * dev['intent_acc']:6.2f}"
              f" | best F1 {100 * best_f1:6.2f} (epoch {record['best_epoch']}) | patience {patience}"
              f" | {time.time() - epoch_start:.1f}s")

        if diverged or patience <= 0:
            break

    record["status"] = "diverged" if diverged else "done"
    if best_state is not None:
        model.load_state_dict(best_state)
        # The restore is checked on the weights themselves, then on the dev scores they give. The
        # scores get RELOAD_TOL because GPU rounding can flip a near-tied prediction between two passes.
        assert all(torch.equal(value.cpu(), best_state[key]) for key, value in model.state_dict().items()), (
            "best weights were not restored")
        restored = eval_loop(loaders["dev"], criteria, model, device, lang)
        for key in ("slot_f1", "intent_acc"):
            assert math.isclose(restored[key], record[f"best_dev_{key}"], abs_tol=RELOAD_TOL), (
                f"restored weights do not reproduce the best dev {key}")
        if eval_test:
            record.update(test_fields(eval_loop(loaders["test"], criteria, model, device, lang)))
        record["checkpoint"] = os.path.join(bin_dir, name + ".pt")
        best = {"best_epoch": record["best_epoch"], "best_dev_slot_f1": record["best_dev_slot_f1"],
                "best_dev_intent_acc": record["best_dev_intent_acc"]}
        save_checkpoint(record["checkpoint"], cfg, seed, lang, best, best_state)
    record.update(wall_clock_s=round(time.time() - start, 1), finished_at=timestamp())
    write_json(log_path, record)

    best_text = (f"best dev slot F1 {100 * record['best_dev_slot_f1']:.2f}, intent acc "
                 f"{100 * record['best_dev_intent_acc']:.2f} at epoch {record['best_epoch']}"
                 if record["best_epoch"] is not None else "no finite epoch")
    test_text = (f" | test slot F1 {100 * record['test_slot_f1']:.2f}, intent acc {100 * record['test_intent_acc']:.2f}"
                 if record["test_slot_f1"] is not None else "")
    print(f"--- {name}: {record['status']} | {best_text} | stopped at epoch {record['stop_epoch']}{test_text}"
          f" | log {log_path}")
    return record


def summarise(records: list[dict]) -> list[dict]:
    """Print one line per configuration, best first, and return the lines (as dicts) in that order.

    - The order is by mean best dev slot F1 over the seeds (the early-stopping criterion); dev
      intent accuracy, at the same epochs, is shown next to it. Mean +- sample std, in %.
    - A configuration where any seed diverged is DISQUALIFIED and listed last. Otherwise an
      unstable learning rate could rank well on the seeds that happened to survive.

    Args:
        records: Run records from run_experiment, any number of seeds per configuration.

    Returns:
        One dict per configuration, in the printed order.
    """
    groups = {}
    for record in records:
        groups.setdefault(record["run_group"], []).append(record)

    def mean_std(values: list[float]) -> str:
        """Format the scores of one configuration's seeds for the table, in %.

        Args:
            values: One score per seed, as a fraction (may be empty).

        Returns:
            "-" if empty, the value alone if there is one, otherwise "mean +- sample std".
        """
        values = [100 * v for v in values]
        if not values:
            return "-"
        if len(values) == 1:
            return f"{values[0]:.2f}"
        return f"{statistics.mean(values):.2f} +- {statistics.stdev(values):.2f}"   # stdev: sample std (n-1)

    rows = []
    for group, runs in groups.items():
        finished = [r for r in runs if r["best_dev_slot_f1"] is not None]
        dev_f1 = [r["best_dev_slot_f1"] for r in finished]
        n_diverged = sum(r["status"] == "diverged" for r in runs)
        rows.append({"configuration": group, "n_seeds": len(runs),
                     "n_diverged": n_diverged, "disqualified": n_diverged > 0,
                     "mean_dev_slot_f1": statistics.mean(dev_f1) if dev_f1 else -math.inf, "dev_slot_f1": dev_f1,
                     "dev_intent_acc": [r["best_dev_intent_acc"] for r in finished],
                     "test_slot_f1": [r["test_slot_f1"] for r in runs if r["test_slot_f1"] is not None],
                     "test_intent_acc": [r["test_intent_acc"] for r in runs if r["test_intent_acc"] is not None]})
    # disqualified configurations last (False sorts before True), then higher mean dev slot F1 first
    rows.sort(key=lambda row: (row["disqualified"], -row["mean_dev_slot_f1"]))

    print("\n=== Summary, in % (dev decides; test only for runs that scored it)")
    print(f"{'configuration':<46} {'seeds':>5} {'dev slot F1':>15} {'dev intent acc':>15} "
          f"{'test slot F1':>15} {'test intent acc':>15}   note")
    for row in rows:
        note = f"DISQUALIFIED: {row['n_diverged']}/{row['n_seeds']} seeds diverged" if row["disqualified"] else ""
        print(f"{row['configuration']:<46} {row['n_seeds']:>5} {mean_std(row['dev_slot_f1']):>15} "
              f"{mean_std(row['dev_intent_acc']):>15} {mean_std(row['test_slot_f1']):>15} "
              f"{mean_std(row['test_intent_acc']):>15}   {note}")
    return rows
