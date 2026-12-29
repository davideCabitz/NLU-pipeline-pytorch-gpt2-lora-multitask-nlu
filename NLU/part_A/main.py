"""Part 2.A: GPT-2 trained from scratch on ATIS, joint intent classification and slot filling.

Usage (from this folder):
  python main.py
      trains the final model (d_model 20, 1 head, 1 layer, ff_dim 20, no dropout, lr 1e-2, patience 10)
      with seeds 0 1 2 3 4, scores dev and test, and prints mean +- std over the seeds
  python main.py --load
      scores the submitted weights, bin/best_model_atis.pt (seed 1: the best dev slot F1 of the 5 seeds),
      on dev and test, without training
  python main.py --smoke
      CPU correctness checks, then the whole pipeline for 1 epoch on a tiny subset
  python main.py --d_model 128 --lr 3e-3 --seeds 0 1 2 --exp s1_dmodel --dev_only
      any other run of the report (example values); the tuning runs scored dev only

Every run writes logs/<run name>.json and saves its best weights to bin/<run name>.pt, both relative
to the folder Python is started from. Run names do not include every setting (e.g. patience), and a
run with the same name overwrites the earlier log: use a new --exp for each experiment.

The same seed gives the same run again on the same kind of GPU (checked on NVIDIA T4 GPUs). On another
device it gives a different run, since the linear layers are initialised on the device with its own random
generator: compare the means over the seeds (on CPU they matched within seed-to-seed variation).
"""
import argparse
import os
import sys

import torch

sys.dont_write_bytecode = True  # set before the local imports: no __pycache__ in part_A
from functions import evaluate_checkpoint, run_experiment, run_smoke, summarise, vocab_sizes
from utils import PART_DIR, build_lang, load_atis

# Fixed in every 2.A run: the lab values
POS_EMB_SIZE = 1024  # longest input the model can read: one learned position vector each
TRAIN_BATCH_SIZE = 128
EVAL_BATCH_SIZE = 64
MAX_EPOCHS = 200
WEIGHT_DECAY = 0.01  # PyTorch's AdamW default, as in the lab

LOG_DIR, BIN_DIR = "logs", "bin"  # outputs, relative to the folder Python is started from
BEST_MODEL = os.path.join(PART_DIR, "bin", "best_model_atis.pt")  # the submitted weights, found from any folder


def parse_args() -> argparse.Namespace:
    """Read the command-line options.

    Returns:
        The parsed options; the defaults train the final 2.A model.
    """
    parser = argparse.ArgumentParser(description="Part 2.A: GPT-2 from scratch on ATIS (intent + slots).")
    # Defaults = the final model. Each tuning step changed one of these, starting from the lab baseline
    # (d_model 20, n_heads 1, num_layers 1, ff_dim 20, no dropout).
    parser.add_argument("--lr", type=float, nargs="+", default=[1e-2], help="learning rate(s), one run per value and seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="seed(s), one run per value")
    parser.add_argument("--d_model", type=int, default=20)
    parser.add_argument("--n_heads", type=int, default=1)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--ff_dim", type=int, default=20)
    parser.add_argument("--out_dropout", type=float, default=0.0,
                        help="dropout before the output layers (spec step 2); 0 = no dropout layer")
    parser.add_argument("--patience", type=int, default=10,
                        help="early stopping: epochs without a dev slot F1 improvement (the lab's 3 stopped "
                             "the slower learning rates before they had learned)")
    # What to do
    parser.add_argument("--exp", default="final", help="experiment name, the prefix of every run name")
    parser.add_argument("--dev_only", action="store_true",
                        help="do not score the test set, as in every tuning run (all choices use dev only)")
    parser.add_argument("--load", nargs="?", const=BEST_MODEL, metavar="CHECKPOINT",
                        help="score saved weights on dev and test instead of training "
                             "(no path: the submitted bin/best_model_atis.pt)")
    parser.add_argument("--smoke", action="store_true",
                        help="CPU correctness checks + 1 epoch on a tiny subset; keeps no files")
    parser.add_argument("--device", default=None, help="default: cuda:0 if available, otherwise cpu")
    return parser.parse_args()


def main() -> None:
    """Do what the options ask: --smoke checks, --load scoring, or one training run per seed and LR."""
    args = parse_args()
    if args.smoke:
        device = "cpu"
    else:
        device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    splits = load_atis()
    lang = build_lang(splits)
    n_words, n_slots, n_intents = vocab_sizes(lang)
    print(f"ATIS: {', '.join(f'{split} {len(x)}' for split, x in splits.items())} utterances | "
          f"{n_words} words (pad, unk, cls included) | {n_slots} slot classes (pad included) | {n_intents} intents")

    if args.load:
        result = evaluate_checkpoint(args.load, splits, lang, device, log_dir=LOG_DIR)
        print(f"{args.load}: lr {result['config']['lr']:g} | seed {result['seed']} | best epoch {result['best_epoch']}"
              f" | dev slot F1 {100 * result['dev_slot_f1']:.2f}, intent acc {100 * result['dev_intent_acc']:.2f}"
              f" | test slot F1 {100 * result['test_slot_f1']:.2f}, intent acc {100 * result['test_intent_acc']:.2f}"
              f" | log {result['log']}")
        return

    base_cfg = {
        "exp": args.exp,
        "d_model": args.d_model, "n_heads": args.n_heads, "num_layers": args.num_layers, "ff_dim": args.ff_dim,
        "pos_emb_size": POS_EMB_SIZE, "out_dropout": args.out_dropout,
        "train_batch_size": TRAIN_BATCH_SIZE, "eval_batch_size": EVAL_BATCH_SIZE,
        "epochs": MAX_EPOCHS, "patience": args.patience, "stop_metric": "dev_slot_f1",
        "optimizer": "AdamW", "weight_decay": WEIGHT_DECAY,
    }

    if args.smoke:
        run_smoke(dict(base_cfg, lr=args.lr[0]), splits, lang)
        return

    # Seeds are the outer loop: if a session is cut short, every LR has the same finished seeds
    # give or take one, instead of the last LRs having none.
    records = []
    for seed in args.seeds:
        for lr in args.lr:
            records.append(run_experiment(dict(base_cfg, lr=lr), seed, splits, lang, device, log_dir=LOG_DIR,
                                          bin_dir=BIN_DIR, eval_test=not args.dev_only))
    summarise(records)


if __name__ == "__main__":
    main()
