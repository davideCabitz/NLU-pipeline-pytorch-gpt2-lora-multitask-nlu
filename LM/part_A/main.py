"""Part 1.A: GPT-2 trained from scratch on Penn Treebank.

Scores the submitted weights (bin/best_model_ptb.pt, the seed with the best dev PPL), then retrains the final
configuration with 5 seeds and reports dev and test PPL as mean +- std (about 3-4 hours on one T4 GPU).

Scoring gives the same PPL on any device, up to floating-point rounding. Training is reproducible only on the
same GPU type and library versions: the Linear layers (lm_head, hence the tied matrix) and the dropout masks
are drawn from the device's random generator.
"""
import os
import sys

import torch

sys.dont_write_bytecode = True  # set before the local imports: no __pycache__ in part_A
from functions import evaluate_checkpoint, run_experiment, summarise
from utils import PART_DIR, load_ptb, load_tokenizer

FINAL_CONFIG = {
    "exp": "final",                                     # run-name prefix: retraining never overwrites the submitted file
    "lr": 3e-3,                                         # step 0, re-checked after steps 1 and 2
    "d_model": 128, "n_heads": 2, "num_layers": 4, "ff_dim": 256,  # step 1
    "dropout": 0.1,                                     # step 2: same rate in all 4 dropout places
    "weight_tying": "linear",                           # step 3: the shared matrix starts as lm_head, U(-0.01, 0.01)
    "pos_emb_size": 1024,                               # lab values from here on
    "train_batch_size": 8, "eval_batch_size": 16,
    "epochs": 100, "patience": 3,                       # early stopping on dev PPL
    "optimizer": "AdamW", "weight_decay": 0.01,
}
SEEDS = [0, 1, 2, 3, 4]
LOG_DIR, BIN_DIR = "logs", "bin"  # relative to the working directory (writable on Kaggle, unlike the code folder)
SUBMITTED_MODEL = os.path.join(PART_DIR, "bin", "best_model_ptb.pt")


def main() -> None:
    """Score the submitted weights, then retrain the final configuration with every seed and summarise."""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tokenizer = load_tokenizer()
    splits = load_ptb()
    print("Final configuration: " + ", ".join(f"{k} {v}" for k, v in FINAL_CONFIG.items() if k != "exp"))

    result = evaluate_checkpoint(SUBMITTED_MODEL, splits, tokenizer, device, log_dir=LOG_DIR)
    print(f"\nSubmitted model {SUBMITTED_MODEL} (seed {result['seed']}, best epoch {result['best_epoch']}): "
          f"dev PPL {result['dev_ppl']:.2f} | test PPL {result['test_ppl']:.2f} | log {result['log']}")

    # test is scored only after training, on the best-dev weights: it never influences early stopping
    records = [run_experiment(FINAL_CONFIG, seed, splits, tokenizer, device, log_dir=LOG_DIR, bin_dir=BIN_DIR,
                              eval_test=True) for seed in SEEDS]
    summarise(records)


if __name__ == "__main__":
    main()
