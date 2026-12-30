"""Part 2.A: GPT-2 trained from scratch on ATIS, joint intent classification and slot filling.

Scores the submitted weights (bin/best_model_atis.pt, the seed with the best dev slot F1), then retrains the
final configuration with 5 seeds and reports dev and test slot F1 and intent accuracy as mean +- std.

Scoring gives the same results on any device, up to a rare flipped near-tie. Training is reproducible only on
the same GPU type: the Linear layers are initialised from the device's random generator, so on another device
the seeds give other runs, with the same mean within seed-to-seed variation.
"""
import os
import sys

import torch

sys.dont_write_bytecode = True  # set before the local imports: no __pycache__ in part_A
from functions import evaluate_checkpoint, run_experiment, summarise, vocab_sizes
from utils import PART_DIR, build_lang, load_atis

FINAL_CONFIG = {
    "exp": "final",                                     # run-name prefix
    "lr": 1e-2,                                         # step 0
    "d_model": 20, "n_heads": 1, "num_layers": 1, "ff_dim": 20,  # step 1 kept the lab baseline size
    "out_dropout": 0.0,                                 # step 2: dropout before the output layers did not help
    "patience": 10, "stop_metric": "dev_slot_f1",       # not the lab's 3, which stopped slow learning rates too early
    "pos_emb_size": 1024,                               # lab values from here on
    "train_batch_size": 128, "eval_batch_size": 64,
    "epochs": 200,
    "optimizer": "AdamW", "weight_decay": 0.01,
}
SEEDS = [0, 1, 2, 3, 4]
LOG_DIR, BIN_DIR = "logs", "bin"  # relative to the working directory (writable on Kaggle, unlike the code folder)
SUBMITTED_MODEL = os.path.join(PART_DIR, "bin", "best_model_atis.pt")


def main() -> None:
    """Score the submitted weights, then retrain the final configuration with every seed and summarise."""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    splits = load_atis()
    lang = build_lang(splits)
    n_words, n_slots, n_intents = vocab_sizes(lang)
    print(f"ATIS: {', '.join(f'{split} {len(x)}' for split, x in splits.items())} utterances | "
          f"{n_words} words (pad, unk, cls included) | {n_slots} slot classes (pad included) | {n_intents} intents")
    print("Final configuration: " + ", ".join(f"{k} {v}" for k, v in FINAL_CONFIG.items() if k != "exp"))

    result = evaluate_checkpoint(SUBMITTED_MODEL, splits, lang, device, log_dir=LOG_DIR)
    print(f"\nSubmitted model {SUBMITTED_MODEL} (seed {result['seed']}, best epoch {result['best_epoch']})"
          f" | dev slot F1 {100 * result['dev_slot_f1']:.2f}, intent acc {100 * result['dev_intent_acc']:.2f}"
          f" | test slot F1 {100 * result['test_slot_f1']:.2f}, intent acc {100 * result['test_intent_acc']:.2f}"
          f" | log {result['log']}")

    # test is scored only after training, on the best-dev weights: it never influences early stopping
    records = [run_experiment(FINAL_CONFIG, seed, splits, lang, device, log_dir=LOG_DIR, bin_dir=BIN_DIR,
                              eval_test=True) for seed in SEEDS]
    summarise(records)


if __name__ == "__main__":
    main()
