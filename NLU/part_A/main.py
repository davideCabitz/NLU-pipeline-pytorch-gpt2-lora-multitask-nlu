"""Part 2.A: GPT-2 trained from scratch on ATIS, joint intent classification and slot filling.

Usage (from this folder, or with the path to this file):
  python main.py --smoke
      CPU correctness checks + 1 epoch on a tiny subset
  python main.py --seeds 100 --exp s0_screen
      step 0 screening: the full learning-rate grid (LR_GRID), 1 seed each (dev scores only)
  python main.py --lr 1e-3 3e-3 --seeds 0 1 2 --exp s0_confirm
      comparison of a shortlist (example values) with 3 seeds NOT used in the screening (dev scores only)
  python main.py --lr 3e-3 --d_model 64 --seeds 0 1 2 --exp s1_dmodel
      a later step (example values): one setting changed from the current best configuration
  python main.py --load bin/<run name>.pt
      dev and test scores of a saved model chosen on dev, written to logs/eval_<run name>.json

Every run writes logs/<run name>.json and saves its best weights to bin/<run name>.pt, both
relative to the folder Python is started from (e.g. /kaggle/working on Kaggle). Run names do not
include every setting (e.g. batch size, patience), so use a different --exp for each phase:
a run with the same name overwrites the earlier log.
"""
import argparse

import torch

from functions import evaluate_checkpoint, run_experiment, run_smoke, summarise, vocab_sizes
from utils import DEFAULT_DATA_DIR, build_lang, load_atis

LR_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]  # spec step 0; log-spaced (x~3) around AdamW's usual 1e-3


def parse_args() -> argparse.Namespace:
    """Read the command-line options.

    Returns:
        The parsed options (see the help text of each one).
    """
    parser = argparse.ArgumentParser(description="Part 2.A: GPT-2 from scratch on ATIS (intent + slots).")
    # Without --lr the whole step-0 grid runs; later steps must pass the chosen LR, e.g. --lr 3e-3.
    parser.add_argument("--lr", type=float, nargs="+", default=LR_GRID,
                        help="learning rate(s), one run per value and seed (default: the step-0 grid "
                             f"{' '.join(f'{lr:g}' for lr in LR_GRID)})")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="seed(s), one run per value")
    # Model size: the lab baseline values (spec step 1 changes them one at a time)
    parser.add_argument("--d_model", type=int, default=20)
    parser.add_argument("--n_heads", type=int, default=1)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--ff_dim", type=int, default=20)
    parser.add_argument("--pos_emb_size", type=int, default=1024)
    # Spec step 2: dropout before the output layers; 0 = no dropout layer (the baseline)
    parser.add_argument("--out_dropout", type=float, default=0.0)
    # Training setup: the lab values
    parser.add_argument("--train_batch_size", type=int, default=128)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=200, help="maximum number of epochs")
    parser.add_argument("--patience", type=int, default=3,
                        help="early stopping: number of epochs without a dev slot F1 improvement")
    # What to do
    parser.add_argument("--exp", default="baseline", help="experiment name, the prefix of every run name")
    parser.add_argument("--test", action="store_true",
                        help="also score the test set (only for configurations already chosen on dev)")
    parser.add_argument("--load", help="score this saved checkpoint on dev and test instead of training")
    parser.add_argument("--smoke", action="store_true",
                        help="CPU correctness checks + 1 epoch on a tiny subset; keeps no files")
    # Where things are
    parser.add_argument("--data_dir", default=DEFAULT_DATA_DIR, help="folder with ATIS train.json and test.json")
    parser.add_argument("--log_dir", default="logs", help="where the JSON run logs are written")
    parser.add_argument("--bin_dir", default="bin", help="where the best weights of every run are saved")
    parser.add_argument("--no_save", action="store_true", help="do not save the weights")
    parser.add_argument("--device", default=None, help="default: cuda:0 if available, otherwise cpu")
    return parser.parse_args()


def main() -> None:
    """Do what the options ask: --smoke checks, --load scoring, or one training run per seed and LR."""
    args = parse_args()
    if args.smoke:
        device = "cpu"
    else:
        device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    splits = load_atis(args.data_dir)
    lang = build_lang(splits)
    n_words, n_slots, n_intents = vocab_sizes(lang)
    print(f"ATIS: {', '.join(f'{split} {len(x)}' for split, x in splits.items())} utterances | "
          f"{n_words} words (pad, unk, cls included) | {n_slots} slot classes (pad included) | {n_intents} intents")

    if args.load:
        result = evaluate_checkpoint(args.load, splits, lang, device, log_dir=args.log_dir)
        print(f"{args.load}: lr {result['config']['lr']:g} | seed {result['seed']} | best epoch {result['best_epoch']}"
              f" | dev slot F1 {100 * result['dev_slot_f1']:.2f}, intent acc {100 * result['dev_intent_acc']:.2f}"
              f" | test slot F1 {100 * result['test_slot_f1']:.2f}, intent acc {100 * result['test_intent_acc']:.2f}"
              f" | log {result['log']}")
        return

    base_cfg = {
        "exp": args.exp,
        "d_model": args.d_model, "n_heads": args.n_heads, "num_layers": args.num_layers, "ff_dim": args.ff_dim,
        "pos_emb_size": args.pos_emb_size, "out_dropout": args.out_dropout,
        "train_batch_size": args.train_batch_size, "eval_batch_size": args.eval_batch_size,
        "epochs": args.epochs, "patience": args.patience, "stop_metric": "dev_slot_f1",
        "optimizer": "AdamW", "weight_decay": 0.01,   # PyTorch's AdamW default, as in the lab
    }

    if args.smoke:
        run_smoke(dict(base_cfg, lr=args.lr[0]), splits, lang)
        return

    # Seeds are the outer loop: if a session is cut short, every LR has the same finished seeds
    # give or take one, instead of the last LRs having none.
    records = []
    for seed in args.seeds:
        for lr in args.lr:
            records.append(run_experiment(dict(base_cfg, lr=lr), seed, splits, lang, device,
                                          log_dir=args.log_dir, bin_dir=None if args.no_save else args.bin_dir,
                                          eval_test=args.test))
    summarise(records)


if __name__ == "__main__":
    main()
