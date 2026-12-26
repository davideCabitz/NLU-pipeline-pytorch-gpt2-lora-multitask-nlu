"""Data loading and preprocessing for Part 1.A (language modelling on Penn Treebank).

Adapted from lab 04 (04_LM_with_transformers.ipynb). This file only *defines* functions and
classes: nothing is read, downloaded or built when it is imported. main.py decides what to load
and with which batch sizes.
"""
import os
from functools import partial

import torch
import torch.utils.data as data
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

# The dataset ships inside this part folder (deliverable layout: part_A/dataset/). The path is
# built from the location of this file, so it does not depend on the folder Python is started from.
PART_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.join(PART_DIR, "dataset", "PennTreeBank")

# Official PTB split files and their number of lines (one sentence per line). The line counts
# are checked when loading, so a wrong or truncated file is caught immediately.
PTB_FILES = {"train": "ptb.train.txt", "dev": "ptb.valid.txt", "test": "ptb.test.txt"}
PTB_LINES = {"train": 42068, "dev": 3370, "test": 3761}

TOKENIZER_NAME = "openai-community/gpt2"


def read_file(path, eos_token="<eos>"):
    """Return the lines of a PTB file, each stripped and ending with the literal text ' <eos>'."""
    output = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f.readlines():
            output.append(line.strip() + " " + eos_token)
    return output


class PennTreeBank(data.Dataset):
    """A list of sentences (plain strings) seen as a PyTorch Dataset. Tokenization happens in collate_fn."""

    # Mandatory methods are __init__, __len__ and __getitem__
    def __init__(self, corpus):
        self.sents = [sent for sent in corpus]

    def __len__(self):
        return len(self.sents)

    def __getitem__(self, idx):
        return self.sents[idx]


def load_ptb(data_dir=DEFAULT_DATA_DIR):
    """Read the three PTB splits. Returns {"train": [...], "dev": [...], "test": [...]} of sentences."""
    splits = {}
    for split, file_name in PTB_FILES.items():
        splits[split] = read_file(os.path.join(data_dir, file_name))
        assert len(splits[split]) == PTB_LINES[split], (
            f"{file_name}: {len(splits[split])} lines, expected {PTB_LINES[split]}")
    return splits


def load_tokenizer(name=TOKENIZER_NAME):
    """GPT-2 BPE tokenizer (vocabulary of 50,257 sub-tokens), set up for padding."""
    tokenizer = AutoTokenizer.from_pretrained(name)
    # GPT-2 has no padding token, so the end-of-text token (id 50256) is reused for padding. This is
    # safe only because that token never occurs in the text: PTB sentences end with the literal
    # string "<eos>", which the tokenizer splits into ordinary sub-tokens. collate_fn asserts it.
    tokenizer.pad_token = tokenizer.eos_token
    # Pad on the right: padding then comes *after* the real tokens, and the causal mask already
    # prevents a token from looking at later positions, so the real tokens never see the padding.
    tokenizer.padding_side = "right"
    return tokenizer


def collate_fn(batch, tokenizer):
    """Turn a list of sentences into (input_ids, labels, n_tokens) for next-token prediction.

    For a sentence of sub-tokens t0 t1 ... tn:
        input_ids = t0 ... t(n-1)
        labels    = t1 ... tn        (labels[i] is the token that follows input_ids[i])
    Shorter sentences are padded on the right with pad_id; the loss ignores labels equal to pad_id.
    n_tokens is the number of labels that are actually scored by the loss.
    The tensors stay on the CPU: the training and evaluation loops move them to the device.
    """
    tokenized = tokenizer(batch, padding=True, return_tensors="pt")
    ids = tokenized.input_ids                                      # (B, L)
    pad_id = tokenizer.pad_token_id
    # pad_id must appear exactly at the padding positions and nowhere inside a sentence; otherwise
    # the loss would silently skip real tokens.
    assert torch.equal(ids == pad_id, tokenized.attention_mask == 0), "pad id found inside a sentence"
    input_ids = ids[:, :-1].contiguous()                           # (B, L-1)
    labels = ids[:, 1:].contiguous()                               # (B, L-1), input shifted left by one
    # Count the scored tokens on the labels, i.e. on the tensor the loss masks. (Counting them on
    # input_ids, as the lab does, gives one token too many for every sentence shorter than the
    # longest one in its batch, which skews the PPL.)
    n_tokens = int((labels != pad_id).sum())
    return input_ids, labels, n_tokens


def make_loader(sentences, tokenizer, batch_size, shuffle, seed=0):
    """DataLoader over a list of sentences. With shuffle=True the order is fixed by `seed`."""
    # A seeded generator makes the shuffling order repeatable: same seed, same batches.
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(PennTreeBank(sentences), batch_size=batch_size, shuffle=shuffle,
                      collate_fn=partial(collate_fn, tokenizer=tokenizer), generator=generator)


def get_loaders(splits, tokenizer, train_batch_size, eval_batch_size, seed):
    """Train (shuffled with `seed`), dev and test DataLoaders, as in the lab."""
    return {
        "train": make_loader(splits["train"], tokenizer, train_batch_size, shuffle=True, seed=seed),
        "dev": make_loader(splits["dev"], tokenizer, eval_batch_size, shuffle=False),
        "test": make_loader(splits["test"], tokenizer, eval_batch_size, shuffle=False),
    }
