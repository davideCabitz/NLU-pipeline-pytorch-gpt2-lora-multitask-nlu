"""Training, evaluation, logging and correctness checks for Part 1.A (GPT-2 from scratch on PTB).

Main pieces:
- set_seed, init_weights, check_init, build_model: every run creates its model the same way;
- train_loop, eval_loop: one pass over a DataLoader; PPL = exp(total NLL / total scored tokens);
- run_experiment: one training run with early stopping on dev PPL, logged to JSON, best model saved;
- score_test, evaluate_checkpoint: test PPL with per-sentence NLLs; score and log a saved model;
- summarise: one line per configuration, mean +- std over its seeds, diverged configurations last;
- run_sanity_checks, run_smoke: CPU checks that the pipeline is correct (`main.py --smoke`).
The training and evaluation loops are adapted from lab 04 (04_LM_with_transformers.ipynb).
"""
import json
import math
import os
import platform
import random
import statistics
import tempfile
import time
from collections.abc import Iterable
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import transformers
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerBase

from model import GPT2
from utils import TokenBatch, collate_fn, get_loaders, make_loader

INIT_RANGE = 0.01  # lab init of every nn.Linear: weights ~ U(-INIT_RANGE, INIT_RANGE)
INIT_BIAS = 0.01   # lab init of every nn.Linear: bias = INIT_BIAS
MODEL_KEYS = ("pos_emb_size", "d_model", "n_heads", "num_layers", "ff_dim")  # config keys passed to GPT2


# --------------------------------------------------------------------------- model creation

def set_seed(seed: int) -> None:
    """Seed every random number generator a run uses: Python, NumPy, torch on the CPU and on every GPU.

    Args:
        seed: The run's seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def init_weights(module: nn.Module) -> None:
    """Apply the lab initialisation to one sub-module; used as model.apply(init_weights).

    Every nn.Linear (attention projections, feed-forward layers, lm_head) gets weights ~ U(-0.01, 0.01)
    and bias 0.01. nn.Embedding and nn.LayerNorm keep the PyTorch defaults: N(0, 1) for embeddings,
    weight 1 and bias 0 for LayerNorm.

    Args:
        module: One sub-module; model.apply calls this once on every sub-module.
    """
    if isinstance(module, nn.Linear):
        nn.init.uniform_(module.weight, -INIT_RANGE, INIT_RANGE)
        if module.bias is not None:
            nn.init.constant_(module.bias, INIT_BIAS)


def check_init(model: nn.Module) -> None:
    """Assert that the weights have the scale the initialisation is meant to give them.

    This catches one initialisation silently overwriting another. Example: once token_embed and
    lm_head share one tensor (weight tying), the Linear initialisation would also overwrite the
    embedding table with U(-0.01, 0.01) values.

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


def build_model(cfg: dict, vocab_size: int, device: str) -> GPT2:
    """Create a GPT2 from the config, initialise it as in the lab and check the initialisation.

    Args:
        cfg: Run config; its MODEL_KEYS entries go to the GPT2 constructor.
        vocab_size: Number of tokens in the vocabulary.
        device: Device to put the model on, e.g. "cpu" or "cuda:0".

    Returns:
        The initialised model, on device.

    Raises:
        AssertionError: If the initialisation does not have the expected scale (check_init).
    """
    model = GPT2(vocab_size, **{key: cfg[key] for key in MODEL_KEYS}).to(device)
    model.apply(init_weights)
    check_init(model)
    return model


def count_params(model: nn.Module) -> tuple[int, int]:
    """Count the model's parameters. A tensor shared by two layers is counted once.

    Args:
        model: The model.

    Returns:
        (total, trainable) parameter counts.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def expected_param_count(cfg: dict, vocab_size: int) -> int:
    """Work out the parameter count of GPT2 by hand from its layers, to cross-check count_params.

    Args:
        cfg: Run config (d_model, ff_dim, pos_emb_size, num_layers).
        vocab_size: Number of tokens in the vocabulary.

    Returns:
        The expected number of parameters.
    """
    d, ff = cfg["d_model"], cfg["ff_dim"]
    embeddings = vocab_size * d + cfg["pos_emb_size"] * d     # token_embed + pos_embed
    attention = 4 * (d * d + d)                                # w_q, w_k, w_v, out_proj: weight + bias
    feed_forward = (d * ff + ff) + (ff * d + d)                # the two Linear layers
    layer_norms = 2 * (2 * d)                                  # ln1 and ln2: weight + bias
    output = 2 * d + (d * vocab_size + vocab_size)             # ln_f + lm_head
    return embeddings + cfg["num_layers"] * (attention + feed_forward + layer_norms) + output


# --------------------------------------------------------------------------- loss, training, evaluation

def make_criterion(pad_id: int) -> nn.CrossEntropyLoss:
    """Build the loss: cross-entropy *summed* over the scored tokens; labels equal to pad_id are ignored.

    Returning the sum (not the mean) lets one formula serve both uses:
    - training: batch sum / batch n_tokens = mean NLL per scored token (the lab's mean loss);
    - evaluation: sum over the whole set / scored tokens of the whole set = exact token-weighted mean.

    Args:
        pad_id: Label id the loss skips (padding).

    Returns:
        The loss function.
    """
    return nn.CrossEntropyLoss(ignore_index=pad_id, reduction="sum")


def batch_nll(model: nn.Module, input_ids: torch.Tensor, labels: torch.Tensor,
              criterion: nn.CrossEntropyLoss) -> torch.Tensor:
    """Compute the total negative log-likelihood (NLL) of the scored tokens of one batch.

    Args:
        model: The language model.
        input_ids: Input token ids, shape (B, L).
        labels: Target token ids, shape (B, L); padding is skipped by criterion.
        criterion: Summed loss from make_criterion.

    Returns:
        The summed NLL as a 0-dim tensor (still part of the graph, so training can backpropagate).

    Raises:
        AssertionError: If logits and labels do not cover the same positions.
    """
    logits = model(input_ids)                                  # (B, L, vocab)
    assert logits.shape[:2] == labels.shape
    # one row per position: (B*L, vocab) scores against (B*L,) target ids
    return criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))


def nll_to_ppl(mean_nll: float) -> float:
    """Convert a mean NLL per scored token into perplexity: PPL = exp(mean NLL).

    Args:
        mean_nll: Mean NLL per scored token, in nats.

    Returns:
        The perplexity, or inf if the model has diverged (mean_nll huge or NaN).
    """
    return math.exp(mean_nll) if mean_nll < 700 else math.inf  # math.exp overflows above about 709


def train_loop(loader: Iterable[TokenBatch], optimizer: optim.Optimizer, criterion: nn.CrossEntropyLoss,
               model: nn.Module, device: str) -> float:
    """Train the model for one epoch.

    Args:
        loader: Batches from collate_fn (a DataLoader, or a plain list in the overfit check).
        optimizer: Optimizer of the model's parameters.
        criterion: Summed loss from make_criterion.
        model: The model to train.
        device: Device the batches are moved to.

    Returns:
        The mean NLL per scored token over the epoch.
    """
    model.train()
    total_nll, total_tokens = 0.0, 0
    for input_ids, labels, n_tokens in loader:
        input_ids, labels = input_ids.to(device), labels.to(device)
        optimizer.zero_grad()                                  # PyTorch accumulates gradients: clear the previous step's
        nll = batch_nll(model, input_ids, labels, criterion)
        loss = nll / n_tokens                                  # mean NLL per scored token of this batch
        loss.backward()                                        # compute the gradients
        optimizer.step()                                       # update the weights
        total_nll += nll.item()
        total_tokens += n_tokens
    return total_nll / total_tokens


@torch.no_grad()  # evaluation only: no computational graph is built
def eval_loop(loader: Iterable[TokenBatch], criterion: nn.CrossEntropyLoss, model: nn.Module,
              device: str) -> tuple[float, float, int]:
    """Score a whole set.

    PPL = exp(total NLL / total scored tokens) over the whole set; per-batch PPLs are never averaged.

    Args:
        loader: Batches from collate_fn (a DataLoader, or a plain list in the overfit check).
        criterion: Summed loss from make_criterion.
        model: The model to score.
        device: Device the batches are moved to.

    Returns:
        (PPL, mean NLL per scored token, number of scored tokens).
    """
    model.eval()                                               # evaluation mode (matters once dropout exists)
    total_nll, total_tokens = 0.0, 0
    for input_ids, labels, n_tokens in loader:
        total_nll += batch_nll(model, input_ids.to(device), labels.to(device), criterion).item()
        total_tokens += n_tokens
    mean_nll = total_nll / total_tokens
    return nll_to_ppl(mean_nll), mean_nll, total_tokens


@torch.no_grad()
def sentence_nlls(loader: DataLoader, model: nn.Module, device: str, pad_id: int) -> tuple[list[float], list[int]]:
    """Compute the NLL and the number of scored tokens of every sentence.

    Args:
        loader: DataLoader that must not shuffle, so the results follow the dataset's order.
        model: The model to score.
        device: Device the batches are moved to.
        pad_id: Label id to skip (padding).

    Returns:
        (nlls, counts): total NLL and number of scored tokens of each sentence, in the loader's order.
    """
    model.eval()
    nlls, counts = [], []
    for input_ids, labels, _ in loader:
        labels = labels.to(device)
        logits = model(input_ids.to(device))                   # (B, L, vocab)
        # NLL of every position, 0 at the padding positions; reshaped back to (B, L)
        token_nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                                    ignore_index=pad_id, reduction="none").view(labels.shape)
        nlls.extend(token_nll.sum(dim=1).tolist())             # one total per sentence
        counts.extend((labels != pad_id).sum(dim=1).tolist())  # scored tokens per sentence
    return nlls, counts


def score_test(loader: DataLoader, criterion: nn.CrossEntropyLoss, model: nn.Module, device: str,
               pad_id: int) -> dict:
    """Compute the test PPL, plus the NLL of every test sentence.

    The per-sentence numbers are kept so that two fixed models can later be compared sentence by
    sentence on the same test set (paired bootstrap, PROTOCOL.md §6), e.g. the best 1.A vs 1.B.

    Args:
        loader: Test DataLoader that must not shuffle.
        criterion: Summed loss from make_criterion.
        model: The model to score.
        device: Device the batches are moved to.
        pad_id: Label id to skip (padding).

    Returns:
        test_ppl, test_loss (mean NLL), n_test_tokens, and test_per_sentence ({"nll": [...], "n_tokens": [...]}).

    Raises:
        AssertionError: If the per-sentence numbers do not add up to the totals of the whole set.
    """
    ppl, mean_nll, n_tokens = eval_loop(loader, criterion, model, device)
    nlls, counts = sentence_nlls(loader, model, device, pad_id)
    # the per-sentence numbers must add up to the totals of the whole set
    assert len(nlls) == len(loader.dataset) and sum(counts) == n_tokens
    assert math.isclose(sum(nlls) / n_tokens, mean_nll, rel_tol=1e-4), "per-sentence NLLs do not add up"
    return {"test_ppl": ppl, "test_loss": mean_nll, "n_test_tokens": n_tokens,
            "test_per_sentence": {"nll": nlls, "n_tokens": counts}}


# --------------------------------------------------------------------------- logging and checkpoints

def run_group(cfg: dict) -> str:
    """Name a configuration; all its seeds share the name.

    Args:
        cfg: Run config.

    Returns:
        E.g. "s1_dmodel_lr0.003_d128_h1_l1_ff20". Batch size, patience etc. are not in it.
    """
    return (f"{cfg['exp']}_lr{cfg['lr']:g}_d{cfg['d_model']}_h{cfg['n_heads']}"
            f"_l{cfg['num_layers']}_ff{cfg['ff_dim']}")


def timestamp() -> str:
    """Return the current time, for the logs.

    Returns:
        UTC time in ISO 8601, to the second, e.g. "2026-12-27T00:50:12+00:00".
    """
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def environment_info(device: str) -> dict:
    """Describe the library versions and hardware of a run, stored in its log.

    Args:
        device: Device of the run.

    Returns:
        The Python, torch and transformers versions, the device, and the GPU name (None on CPU).
    """
    device = torch.device(device)
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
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


def save_checkpoint(path: str, cfg: dict, seed: int, vocab_size: int, best_epoch: int, best_dev_ppl: float,
                    state_dict: dict[str, torch.Tensor]) -> None:
    """Save the weights together with everything needed to rebuild the model.

    Args:
        path: Destination .pt file; missing folders are created.
        cfg: Run config (rebuilds the architecture).
        seed: The run's seed.
        vocab_size: Vocabulary size the model was built with.
        best_epoch: Epoch the weights come from.
        best_dev_ppl: Dev PPL of those weights; evaluate_checkpoint checks that it is reproduced.
        state_dict: The weights.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"config": cfg, "seed": seed, "vocab_size": vocab_size, "best_epoch": best_epoch,
                "best_dev_ppl": best_dev_ppl, "state_dict": state_dict}, path)


def evaluate_checkpoint(path: str, splits: dict[str, list[str]], tokenizer: PreTrainedTokenizerBase, device: str,
                        log_dir: str) -> dict:
    """Rebuild a saved model, score it on dev and test, and log the result to log_dir/eval_<checkpoint>.json.

    Use it only on configurations already chosen on dev. The result is written to a log so that no
    number ever has to be copied by hand (PROTOCOL.md §8).

    Args:
        path: The .pt file written by save_checkpoint.
        splits: Sentences per split, from load_ptb.
        tokenizer: Tokenizer from load_tokenizer.
        device: Device to score on.
        log_dir: Folder of the eval log.

    Returns:
        The logged record: config, seed, best epoch, dev and test PPL and loss, scored-token counts,
        per-sentence test NLLs, environment, and the log's path.

    Raises:
        AssertionError: If the checkpoint's vocabulary differs from the tokenizer's, or the model
            does not reproduce its dev PPL from training.
    """
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    assert ckpt["vocab_size"] == len(tokenizer), "checkpoint and tokenizer have different vocabularies"
    model = GPT2(ckpt["vocab_size"], **{key: cfg[key] for key in MODEL_KEYS}).to(device)
    model.load_state_dict(ckpt["state_dict"])
    pad_id = tokenizer.pad_token_id
    criterion = make_criterion(pad_id)

    dev_loader = make_loader(splits["dev"], tokenizer, cfg["eval_batch_size"], shuffle=False)
    dev_ppl, dev_loss, n_dev = eval_loop(dev_loader, criterion, model, device)
    # same weights and dev set as in training, so the same dev PPL (1e-4 allows CPU/GPU rounding)
    assert math.isclose(dev_ppl, ckpt["best_dev_ppl"], rel_tol=1e-4), "checkpoint does not reproduce its dev PPL"
    test = score_test(make_loader(splits["test"], tokenizer, cfg["eval_batch_size"], shuffle=False),
                      criterion, model, device, pad_id)

    name = os.path.splitext(os.path.basename(path))[0]
    result = {
        "run_name": name, "checkpoint": path, "config": cfg, "seed": ckpt["seed"], "best_epoch": ckpt["best_epoch"],
        "dev_ppl": dev_ppl, "dev_loss": dev_loss, "test_ppl": test["test_ppl"], "test_loss": test["test_loss"],
        "n_scored_tokens": {"dev": n_dev, "test": test["n_test_tokens"]},
        "test_per_sentence": test["test_per_sentence"],
        "environment": environment_info(device), "evaluated_at": timestamp(),
        "log": os.path.join(log_dir, f"eval_{name}.json"),
    }
    write_json(result["log"], result)
    return result


# --------------------------------------------------------------------------- one experiment

def run_experiment(cfg: dict, seed: int, splits: dict[str, list[str]], tokenizer: PreTrainedTokenizerBase,
                   device: str, log_dir: str, bin_dir: str | None = None, eval_test: bool = False) -> dict:
    """Train one model with early stopping on dev PPL, go back to its best epoch, and log everything.

    - Every choice uses dev only: the best epoch is the one with the lowest dev PPL.
    - The JSON log is rewritten after every epoch, so a run that is cut short keeps its history.

    Args:
        cfg: Run config: model size, lr, batch sizes, epochs, patience, weight decay, experiment name.
        seed: Seed of the initialisation and of the train shuffling order.
        splits: Sentences per split, from load_ptb.
        tokenizer: Tokenizer from load_tokenizer.
        device: Device to train on.
        log_dir: Folder of the JSON log, log_dir/<run name>.json.
        bin_dir: Folder of the best weights, bin_dir/<run name>.pt; None saves nothing.
        eval_test: Also score the test set; only for configurations already chosen on dev.

    Returns:
        The run record, i.e. the content of the JSON log.

    Raises:
        AssertionError: If the initialisation or the parameter count is not as expected, or the
            restored best weights do not reproduce the best dev PPL.
    """
    set_seed(seed)
    vocab_size = len(tokenizer)
    loaders = get_loaders(splits, tokenizer, cfg["train_batch_size"], cfg["eval_batch_size"], seed)
    model = build_model(cfg, vocab_size, device)
    optimizer = optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    criterion = make_criterion(tokenizer.pad_token_id)
    n_total, n_trainable = count_params(model)
    assert n_total == expected_param_count(cfg, vocab_size), "the model is not the architecture we think it is"

    name = f"{run_group(cfg)}_seed{seed}"
    log_path = os.path.join(log_dir, name + ".json")
    record = {
        "run_name": name, "run_group": run_group(cfg), "status": "running",
        "config": cfg, "seed": seed, "vocab_size": vocab_size,
        "n_params_total": n_total, "n_params_trainable": n_trainable,
        "n_sentences": {split: len(sentences) for split, sentences in splits.items()},
        "n_scored_tokens": {}, "environment": environment_info(device), "started_at": timestamp(),
        "history": [], "best_epoch": None, "best_dev_ppl": None, "best_dev_loss": None,
        "stop_epoch": None, "test_ppl": None, "test_loss": None, "test_per_sentence": None, "checkpoint": None,
    }
    print(f"\n=== {name} | {n_total:,} parameters ({n_trainable:,} trainable) | device {device}")

    best_dev_ppl, best_state, patience, diverged = math.inf, None, cfg["patience"], False
    start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        epoch_start = time.time()
        train_loss = train_loop(loaders["train"], optimizer, criterion, model, device)
        dev_ppl, dev_loss, n_dev = eval_loop(loaders["dev"], criterion, model, device)
        record["n_scored_tokens"]["dev"] = n_dev

        if dev_ppl < best_dev_ppl:                             # the lower, the better
            best_dev_ppl = dev_ppl
            record.update(best_epoch=epoch, best_dev_ppl=dev_ppl, best_dev_loss=dev_loss)
            # a copy (clone) of the best weights so far, else training would overwrite them; on the CPU
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            patience = cfg["patience"]                         # reset on every improvement
        else:
            patience -= 1

        record["history"].append({"epoch": epoch, "train_loss": train_loss, "dev_loss": dev_loss,
                                  "dev_ppl": dev_ppl, "seconds": round(time.time() - epoch_start, 1)})
        record["stop_epoch"] = epoch
        write_json(log_path, record)
        print(f"epoch {epoch:3d} | train loss {train_loss:.4f} | dev loss {dev_loss:.4f} | dev PPL {dev_ppl:10.2f}"
              f" | best {best_dev_ppl:10.2f} (epoch {record['best_epoch']}) | patience {patience}"
              f" | {time.time() - epoch_start:.0f}s")

        diverged = not (math.isfinite(train_loss) and math.isfinite(dev_ppl))
        if diverged or patience <= 0:                          # early stopping
            break

    record["status"] = "diverged" if diverged else "done"
    if best_state is not None:
        model.load_state_dict(best_state)                      # go back to the best epoch
        # Scoring the restored weights again must reproduce the best dev PPL (checks the restore).
        restored_ppl, _, _ = eval_loop(loaders["dev"], criterion, model, device)
        assert math.isclose(restored_ppl, best_dev_ppl, rel_tol=1e-4), "best weights were not restored"
        if eval_test:
            test = score_test(loaders["test"], criterion, model, device, tokenizer.pad_token_id)
            record.update(test_ppl=test["test_ppl"], test_loss=test["test_loss"],
                          test_per_sentence=test["test_per_sentence"])
            record["n_scored_tokens"]["test"] = test["n_test_tokens"]
        if bin_dir is not None:
            record["checkpoint"] = os.path.join(bin_dir, name + ".pt")
            save_checkpoint(record["checkpoint"], cfg, seed, vocab_size, record["best_epoch"], best_dev_ppl,
                            best_state)
    record.update(wall_clock_s=round(time.time() - start, 1), finished_at=timestamp())
    write_json(log_path, record)

    test_text = f" | test PPL {record['test_ppl']:.2f}" if record["test_ppl"] is not None else ""
    print(f"--- {name}: {record['status']} | best dev PPL {best_dev_ppl:.2f} at epoch {record['best_epoch']}"
          f" | stopped at epoch {record['stop_epoch']}{test_text} | log {log_path}")
    return record


def summarise(records: list[dict]) -> list[dict]:
    """Print one line per configuration, best first, and return the lines (as dicts) in that order.

    - The order is by mean best dev PPL over the seeds (mean +- sample std is shown).
    - A configuration where any seed diverged is DISQUALIFIED and listed last. Otherwise an
      unstable learning rate could rank well on the seeds that happened to survive.
    - A configuration with a single seed is labelled "screening, n=1": not enough for a claim.

    Args:
        records: Run records from run_experiment, any number of seeds per configuration.

    Returns:
        One dict per configuration, in the printed order.
    """
    groups = {}
    for record in records:
        groups.setdefault(record["run_group"], []).append(record)

    def mean_std(values: list[float]) -> str:
        """Format the PPLs of one configuration's seeds for the table.

        Args:
            values: One PPL per seed (may be empty).

        Returns:
            "-" if empty, the value alone if there is one, otherwise "mean +- sample std".
        """
        if not values:
            return "-"
        if len(values) == 1:
            return f"{values[0]:.2f}"
        return f"{statistics.mean(values):.2f} +- {statistics.stdev(values):.2f}"   # stdev: sample std (n-1)

    rows = []
    for group, runs in groups.items():
        dev = [r["best_dev_ppl"] for r in runs if r["best_dev_ppl"] is not None]
        test = [r["test_ppl"] for r in runs if r["test_ppl"] is not None]
        n_diverged = sum(r["status"] == "diverged" for r in runs)
        rows.append({"configuration": group, "lr": runs[0]["config"]["lr"], "n_seeds": len(runs),
                     "n_diverged": n_diverged, "disqualified": n_diverged > 0,
                     "mean_dev_ppl": statistics.mean(dev) if dev else math.inf, "dev_ppl": dev, "test_ppl": test})
    # disqualified configurations last (False sorts before True), then lower mean dev PPL first
    rows.sort(key=lambda row: (row["disqualified"], row["mean_dev_ppl"]))

    print("\n=== Summary (dev PPL decides; test PPL only for runs launched with --test)")
    print(f"{'configuration':<48} {'seeds':>5} {'best dev PPL':>20} {'test PPL':>20}   note")
    for row in rows:
        if row["disqualified"]:
            note = f"DISQUALIFIED: {row['n_diverged']}/{row['n_seeds']} seeds diverged"
        elif row["n_seeds"] == 1:
            note = "screening, n=1"
        else:
            note = ""
        print(f"{row['configuration']:<48} {row['n_seeds']:>5} {mean_std(row['dev_ppl']):>20} "
              f"{mean_std(row['test_ppl']):>20}   {note}")
    return rows


# --------------------------------------------------------------------------- correctness checks (CPU)

def run_sanity_checks(cfg: dict, splits: dict[str, list[str]], tokenizer: PreTrainedTokenizerBase) -> None:
    """Check on the CPU that the pipeline is *correct*, not just that it runs.

    Args:
        cfg: Run config to check; a larger multi-head, multi-layer config is checked too.
        splits: Sentences per split, from load_ptb (only a few are used).
        tokenizer: Tokenizer from load_tokenizer.

    Raises:
        AssertionError: If any check fails.
    """
    device = "cpu"
    vocab_size, pad_id = len(tokenizer), tokenizer.pad_token_id
    criterion = make_criterion(pad_id)
    # Also a larger config: the baseline has 1 head and 1 layer, so without it the head-splitting
    # code and the stacking of blocks would go untested.
    multi_cfg = dict(cfg, d_model=64, n_heads=4, num_layers=2, ff_dim=128)
    sentences = splits["dev"][:8]

    for check_cfg in (cfg, multi_cfg):
        label = (f"d_model={check_cfg['d_model']} n_heads={check_cfg['n_heads']} "
                 f"num_layers={check_cfg['num_layers']} ff_dim={check_cfg['ff_dim']}")
        set_seed(0)
        model = build_model(check_cfg, vocab_size, device)     # also asserts the initialisation scale
        model.eval()

        # 1. the parameter count matches the count worked out by hand
        assert count_params(model)[0] == expected_param_count(check_cfg, vocab_size)

        # 2. label alignment and padding, compared with every sentence tokenized on its own
        input_ids, labels, n_tokens = collate_fn(sentences, tokenizer)
        expected_tokens = 0
        for i, sentence in enumerate(sentences):
            ids = tokenizer(sentence).input_ids
            n = len(ids) - 1                                   # len(ids) sub-tokens give len(ids)-1 targets
            assert input_ids[i, :n].tolist() == ids[:-1], "inputs are not the sentence without its last token"
            assert labels[i, :n].tolist() == ids[1:], "labels are not the inputs shifted left by one"
            assert torch.all(labels[i, n:] == pad_id), "positions after the sentence are not padding"
            expected_tokens += n
        assert n_tokens == expected_tokens, "n_tokens is not the number of scored labels"

        # 3. causal mask: changing the last token must not change the outputs at earlier positions
        longest = int((labels != pad_id).sum(dim=1).argmax())  # no padding, so its last token is real
        x = input_ids[longest:longest + 1]
        x_changed = x.clone()
        x_changed[0, -1] = (x_changed[0, -1] + 1) % vocab_size  # any other valid token id
        with torch.no_grad():
            out, out_changed = model(x), model(x_changed)
        assert torch.allclose(out[:, :-1], out_changed[:, :-1], atol=1e-6), "a position sees a later token"
        assert not torch.allclose(out[:, -1], out_changed[:, -1]), "the changed position did not change"

        # 4. batched PPL (padding, masking, counting, PPL formula) equals the PPL computed sentence by
        #    sentence without any padding; batch size 3 does not divide 8, so the last batch is smaller
        ppl, _, n_scored = eval_loop(make_loader(sentences, tokenizer, 3, shuffle=False), criterion, model, device)
        reference_nll = 0.0
        with torch.no_grad():
            for sentence in sentences:
                ids = torch.tensor([tokenizer(sentence).input_ids])
                reference_nll += F.cross_entropy(model(ids[:, :-1])[0], ids[0, 1:], reduction="sum").item()
        assert n_scored == expected_tokens
        assert math.isclose(ppl, math.exp(reference_nll / expected_tokens), rel_tol=1e-4), "batched PPL is wrong"

        # 5. an untrained model predicts almost uniformly, so its PPL is close to vocab_size
        assert 0.9 * vocab_size < ppl < 1.1 * vocab_size, f"untrained PPL {ppl:.0f} is far from {vocab_size}"

        # 6. evaluation is deterministic: two passes give exactly the same PPL
        assert eval_loop(make_loader(sentences, tokenizer, 3, shuffle=False), criterion, model, device)[0] == ppl

        print(f"[check] {label}: parameter count, initialisation scale, label alignment, padding, causal mask, "
              f"PPL formula, untrained PPL {ppl:.0f} ~ vocab {vocab_size}, deterministic eval: OK")

    # 7. tiny overfit: the real training code must drive the loss close to 0 on 2 fixed batches
    set_seed(0)
    model = build_model(multi_cfg, vocab_size, device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-2, weight_decay=cfg["weight_decay"])
    batches = [collate_fn(splits["train"][i:i + 4], tokenizer) for i in (0, 4)]   # a list works as a loader
    first_loss = train_loop(batches, optimizer, criterion, model, device)
    for n_passes in range(2, 301):                             # pass 1 gave first_loss; at most 300 passes
        if train_loop(batches, optimizer, criterion, model, device) < 0.05:
            break
    final_loss = eval_loop(batches, criterion, model, device)[1]
    assert final_loss < 0.5, f"could not overfit 2 batches: loss {first_loss:.2f} -> {final_loss:.3f}"
    print(f"[check] tiny overfit on 2 batches: loss {first_loss:.2f} -> {final_loss:.3f} "
          f"after {n_passes} passes: OK")


def run_smoke(cfg: dict, splits: dict[str, list[str]], tokenizer: PreTrainedTokenizerBase) -> None:
    """Run `main.py --smoke`: the correctness checks, then the whole pipeline for 1 epoch on a tiny subset, on CPU.

    Logs and checkpoints go to a temporary folder that is deleted at the end.

    Args:
        cfg: Run config, lr included.
        splits: Sentences per split, from load_ptb (only a tiny subset is used).
        tokenizer: Tokenizer from load_tokenizer.

    Raises:
        AssertionError: If any check fails.
    """
    print("Correctness checks (CPU)")
    run_sanity_checks(cfg, splits, tokenizer)

    small = {"train": splits["train"][:64], "dev": splits["dev"][:32], "test": splits["test"][:32]}
    with tempfile.TemporaryDirectory() as tmp:
        record = run_experiment(dict(cfg, epochs=1), 0, small, tokenizer, "cpu", log_dir=tmp, bin_dir=tmp,
                                eval_test=True)
        with open(os.path.join(tmp, record["run_name"] + ".json"), encoding="utf-8") as f:
            log = json.load(f)
        assert log["status"] == "done" and len(log["history"]) == 1 and log["test_ppl"] is not None
        assert len(log["test_per_sentence"]["nll"]) == len(small["test"]), "per-sentence test NLLs missing"

        # --load path: the checkpoint reloads with the same PPLs, and the result is written to a log
        reloaded = evaluate_checkpoint(record["checkpoint"], small, tokenizer, "cpu", log_dir=tmp)
        assert math.isclose(reloaded["dev_ppl"], record["best_dev_ppl"], rel_tol=1e-6), "reloaded dev PPL differs"
        assert math.isclose(reloaded["test_ppl"], record["test_ppl"], rel_tol=1e-6), "reloaded test PPL differs"
        with open(reloaded["log"], encoding="utf-8") as f:
            assert json.load(f)["test_per_sentence"]["nll"] == reloaded["test_per_sentence"]["nll"]
    print("[check] 1-epoch run on a tiny subset: JSON log complete with per-sentence test NLLs; checkpoint "
          "reloads with the same dev and test PPL and its evaluation is logged: OK")

    # summary ranking: a configuration with a diverged seed goes last even if its surviving seed looks better
    fake = [{"run_group": "stable", "config": {"lr": 1e-3}, "status": "done", "best_dev_ppl": 300.0, "test_ppl": None},
            {"run_group": "unstable", "config": {"lr": 1e-2}, "status": "done", "best_dev_ppl": 200.0, "test_ppl": None},
            {"run_group": "unstable", "config": {"lr": 1e-2}, "status": "diverged", "best_dev_ppl": None,
             "test_ppl": None}]
    rows = summarise(fake)
    assert [row["configuration"] for row in rows] == ["stable", "unstable"] and rows[1]["disqualified"]
    print("[check] summary ranking (made-up records): the configuration with a diverged seed is "
          "disqualified and listed last: OK")
    print("\nSMOKE TEST PASSED")
