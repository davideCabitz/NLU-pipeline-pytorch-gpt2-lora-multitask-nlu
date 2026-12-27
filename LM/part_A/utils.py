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
from transformers import AutoTokenizer, PreTrainedTokenizerBase

PART_DIR = os.path.dirname(os.path.abspath(__file__))  # from this file's location: works from any folder
DEFAULT_DATA_DIR = os.path.join(PART_DIR, "dataset", "PennTreeBank")

PTB_FILES = {"train": "ptb.train.txt", "dev": "ptb.valid.txt", "test": "ptb.test.txt"}
PTB_LINES = {"train": 42068, "dev": 3370, "test": 3761}  # checked on load: catches wrong or truncated files

TOKENIZER_NAME = "openai-community/gpt2"

TokenBatch = tuple[torch.Tensor, torch.Tensor, int]  # (input_ids, labels, n_tokens), made by collate_fn


def read_file(path: str, eos_token: str = "<eos>") -> list[str]:
    """Read a PTB file, one sentence per line.

    Args:
        path: Path of the PTB file.
        eos_token: Text appended to every sentence.

    Returns:
        The stripped lines, each ending with " <eos>" as plain text (not a special token).
    """
    output = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f.readlines():
            output.append(line.strip() + " " + eos_token)
    return output


class PennTreeBank(data.Dataset):
    """A list of sentences (plain strings) seen as a PyTorch Dataset.

    Implements __len__ and __getitem__, the two methods DataLoader needs. Tokenization happens later,
    in collate_fn, because padding depends on the longest sentence of each batch.
    """

    def __init__(self, corpus: list[str]) -> None:
        """Store the sentences.

        Args:
            corpus: The sentences of one split.
        """
        self.sents = [sent for sent in corpus]

    def __len__(self) -> int:
        """Return the number of sentences.

        Returns:
            The number of sentences in the split.
        """
        return len(self.sents)

    def __getitem__(self, idx: int) -> str:
        """Return one sentence.

        Args:
            idx: Position of the sentence in the split.

        Returns:
            The sentence as a plain string.
        """
        return self.sents[idx]


def load_ptb(data_dir: str = DEFAULT_DATA_DIR) -> dict[str, list[str]]:
    """Read the three PTB splits.

    Args:
        data_dir: Folder with the three PTB files.

    Returns:
        {"train": [...], "dev": [...], "test": [...]}, each a list of sentences.

    Raises:
        AssertionError: If a file does not have its expected number of lines.
    """
    splits = {}
    for split, file_name in PTB_FILES.items():
        splits[split] = read_file(os.path.join(data_dir, file_name))
        assert len(splits[split]) == PTB_LINES[split], (
            f"{file_name}: {len(splits[split])} lines, expected {PTB_LINES[split]}")
    return splits


def load_tokenizer(name: str = TOKENIZER_NAME) -> PreTrainedTokenizerBase:
    """Load the GPT-2 BPE tokenizer (vocabulary of 50,257 sub-tokens) and set it up for padding.

    Args:
        name: Hugging Face name of the tokenizer.

    Returns:
        The tokenizer, padding on the right with the end-of-text token.
    """
    tokenizer = AutoTokenizer.from_pretrained(name)
    # GPT-2 has no pad token. Reusing end-of-text (id 50256) is safe only because it never occurs
    # in PTB: "<eos>" is plain text, split into ordinary sub-tokens. collate_fn asserts this.
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # causal mask already hides later positions: padding stays unseen
    return tokenizer


def collate_fn(batch: list[str], tokenizer: PreTrainedTokenizerBase) -> TokenBatch:
    """Turn a list of sentences into one batch for next-token prediction.

    For a sentence of sub-tokens t0 t1 ... tn:
        input_ids = t0 ... t(n-1)
        labels    = t1 ... tn        (labels[i] is the token that follows input_ids[i])
    Shorter sentences are right-padded with pad_id, which the loss ignores. The tensors stay on the
    CPU: the training and evaluation loops move them to the device.

    Args:
        batch: The sentences of one batch.
        tokenizer: Tokenizer from load_tokenizer.

    Returns:
        (input_ids, labels, n_tokens): two (B, L-1) tensors, and the number of labels the loss scores.

    Raises:
        AssertionError: If pad_id occurs inside a sentence.
    """
    tokenized = tokenizer(batch, padding=True, return_tensors="pt")
    ids = tokenized.input_ids                                      # (B, L)
    pad_id = tokenizer.pad_token_id
    # pad_id must occur only at padding positions, otherwise the loss would silently skip real tokens.
    assert torch.equal(ids == pad_id, tokenized.attention_mask == 0), "pad id found inside a sentence"
    input_ids = ids[:, :-1].contiguous()                           # (B, L-1)
    labels = ids[:, 1:].contiguous()                               # (B, L-1), input shifted left by one
    # Counted on labels, the tensor the loss masks. The lab counts on input_ids: one token too many
    # for every sentence shorter than the longest in its batch, which skews the PPL.
    n_tokens = int((labels != pad_id).sum())
    return input_ids, labels, n_tokens


def make_loader(sentences: list[str], tokenizer: PreTrainedTokenizerBase, batch_size: int, shuffle: bool,
                seed: int = 0) -> DataLoader:
    """Build a DataLoader over a list of sentences.

    Args:
        sentences: The sentences to batch.
        tokenizer: Tokenizer from load_tokenizer, passed to collate_fn.
        batch_size: Sentences per batch.
        shuffle: Whether to shuffle the sentences (a new order every epoch).
        seed: Seed of the shuffling order; used only if shuffle is True.

    Returns:
        A DataLoader that yields (input_ids, labels, n_tokens) batches.
    """
    generator = torch.Generator().manual_seed(seed) if shuffle else None  # repeatable: same seed, same batches
    return DataLoader(PennTreeBank(sentences), batch_size=batch_size, shuffle=shuffle,
                      collate_fn=partial(collate_fn, tokenizer=tokenizer), generator=generator)


def get_loaders(splits: dict[str, list[str]], tokenizer: PreTrainedTokenizerBase, train_batch_size: int,
                eval_batch_size: int, seed: int) -> dict[str, DataLoader]:
    """Build the train, dev and test DataLoaders, as in the lab.

    Args:
        splits: Sentences per split, from load_ptb.
        tokenizer: Tokenizer from load_tokenizer.
        train_batch_size: Batch size of the train loader.
        eval_batch_size: Batch size of the dev and test loaders.
        seed: Seed of the train shuffling order.

    Returns:
        {"train": ..., "dev": ..., "test": ...}; only train is shuffled.
    """
    return {
        "train": make_loader(splits["train"], tokenizer, train_batch_size, shuffle=True, seed=seed),
        "dev": make_loader(splits["dev"], tokenizer, eval_batch_size, shuffle=False),
        "test": make_loader(splits["test"], tokenizer, eval_batch_size, shuffle=False),
    }
