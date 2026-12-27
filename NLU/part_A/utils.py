"""Data loading and preprocessing for Part 2.A (joint intent classification and slot filling on ATIS).

Adapted from lab 05 (05_intent_and_slot_filling.ipynb). This file only *defines* functions and
classes: nothing is read or built when it is imported. main.py decides what to load and with
which batch sizes.
"""
import json
import os
from collections import Counter

import torch
import torch.utils.data as data
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

PART_DIR = os.path.dirname(os.path.abspath(__file__))  # from this file's location: works from any folder
DEFAULT_DATA_DIR = os.path.join(PART_DIR, "dataset", "ATIS")

ATIS_FILES = {"train": "train.json", "test": "test.json"}  # ATIS has no official dev set
SPLIT_SIZES = {"train": 4480, "dev": 498, "test": 893}     # checked on load: catches wrong files or a changed split
DEV_PORTION = 0.10  # lab split: 10% of the official train set becomes dev
SPLIT_SEED = 42     # lab split seed, fixed for every experiment (PROTOCOL.md §1)

PAD_TOKEN = 0                       # id of padding, in the word and in the slot vocabulary
PAD, UNK, CLS = "pad", "unk", "cls"

Example = dict[str, str]         # one ATIS utterance: {"utterance": ..., "slots": ..., "intent": ...}
Batch = dict[str, torch.Tensor]  # made by collate_fn


def load_data(path: str) -> list[Example]:
    """Read one ATIS json file.

    Args:
        path: Path of the file.

    Returns:
        The utterances, each a dict with the words ("utterance"), one slot label per word ("slots",
        space-separated) and the intent.
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def split_dev(examples: list[Example], portion: float = DEV_PORTION,
              seed: int = SPLIT_SEED) -> tuple[list[Example], list[Example]]:
    """Split the official train set into train and dev, exactly as in the lab.

    The split is stratified on intent, so dev has the same intent distribution as train.
    An intent that occurs only once cannot be split, so its utterance stays in train.

    Args:
        examples: The official train set.
        portion: Fraction that goes to dev.
        seed: Seed of the split.

    Returns:
        (train, dev).
    """
    intents = [x["intent"] for x in examples]
    count_y = Counter(intents)
    inputs, labels, mini_train = [], [], []
    for example, intent in zip(examples, intents):
        if count_y[intent] > 1:
            inputs.append(example)
            labels.append(intent)
        else:
            mini_train.append(example)
    train, dev, _, _ = train_test_split(inputs, labels, test_size=portion, random_state=seed,
                                        shuffle=True, stratify=labels)
    train.extend(mini_train)  # appended last, as in the lab, so the split is identical
    return train, dev


def load_atis(data_dir: str = DEFAULT_DATA_DIR) -> dict[str, list[Example]]:
    """Read ATIS and build the lab's train/dev/test split.

    Args:
        data_dir: Folder with train.json and test.json.

    Returns:
        {"train": [...], "dev": [...], "test": [...]}, each a list of utterances.

    Raises:
        AssertionError: If a split does not have its expected size, or an utterance does not have
            exactly one slot label per word.
    """
    train, dev = split_dev(load_data(os.path.join(data_dir, ATIS_FILES["train"])))
    splits = {"train": train, "dev": dev, "test": load_data(os.path.join(data_dir, ATIS_FILES["test"]))}
    for split, examples in splits.items():
        assert len(examples) == SPLIT_SIZES[split], f"{split}: {len(examples)} utterances, expected {SPLIT_SIZES[split]}"
        for x in examples:
            assert len(x["utterance"].split()) == len(x["slots"].split()), f"not one slot per word: {x}"
    return splits


class Lang:
    """The three vocabularies: words, slot labels and intents to ids, and back."""

    def __init__(self, words: list[str], intents: set[str], slots: set[str], cutoff: int = 0) -> None:
        """Build the vocabularies.

        Word ids: pad 0, unk 1, cls 2, then the train words. Slot ids: pad 0, then the labels;
        cls also gets id 0, so the loss ignores the slot of the cls token (it exists only for the intent).
        Intent ids: the intents, no padding (every utterance has exactly one).
        Labels are sorted, so every process gives them the same ids. The lab uses Python sets, whose
        order changes from one process to the next: the same seed would then train a different model.

        Args:
            words: Every word occurrence of the train split; dev and test words not in it become unk.
            intents: Every intent of train, dev and test.
            slots: Every slot label of train, dev and test.
            cutoff: A word gets its own id only if it occurs more than cutoff times.
        """
        self.word2id = self.w2id(words, cutoff)
        self.slot2id = self.lab2id(slots, pad=True)
        self.slot2id[CLS] = PAD_TOKEN
        self.intent2id = self.lab2id(intents, pad=False)
        self.id2word = {v: k for k, v in self.word2id.items()}
        self.id2slot = {v: k for k, v in self.slot2id.items() if k != CLS}  # id 0 maps back to "pad", never "cls"
        self.id2intent = {v: k for k, v in self.intent2id.items()}

    @staticmethod
    def w2id(words: list[str], cutoff: int) -> dict[str, int]:
        """Map the words to ids, after the reserved tokens.

        Args:
            words: Every word occurrence of the train split.
            cutoff: A word gets its own id only if it occurs more than cutoff times.

        Returns:
            {"pad": 0, "unk": 1, "cls": 2, word: id, ...}, words in order of first occurrence.

        Raises:
            AssertionError: If a word is spelled like a reserved token; it would overwrite that token's id.
        """
        vocab = {PAD: PAD_TOKEN, UNK: 1, CLS: 2}
        assert not vocab.keys() & set(words), "a word is spelled like a reserved token"
        for word, count in Counter(words).items():
            if count > cutoff:
                vocab[word] = len(vocab)
        return vocab

    @staticmethod
    def lab2id(labels: set[str], pad: bool) -> dict[str, int]:
        """Map the labels to ids, in sorted order.

        Args:
            labels: The labels.
            pad: Whether to reserve id 0 for padding.

        Returns:
            {label: id, ...}, with {"pad": 0} first if pad is True.
        """
        vocab = {PAD: PAD_TOKEN} if pad else {}
        for label in sorted(labels):
            vocab[label] = len(vocab)
        return vocab


def build_lang(splits: dict[str, list[Example]]) -> Lang:
    """Build the vocabularies as in the lab.

    Words come from train only, so the model never sees dev or test words. Labels come from all
    three splits, so that no gold label is unknown: this only fixes the size of the output layers
    and uses no test input.

    Args:
        splits: Utterances per split, from load_atis.

    Returns:
        The vocabularies.
    """
    words = [word for x in splits["train"] for word in x["utterance"].split()]
    corpus = splits["train"] + splits["dev"] + splits["test"]
    slots = {label for x in corpus for label in x["slots"].split()}
    intents = {x["intent"] for x in corpus}
    return Lang(words, intents, slots, cutoff=0)


class IntentsAndSlots(data.Dataset):
    """ATIS utterances as id sequences, each ending with the cls token.

    The cls token goes at the *end* because GPT-2 reads left to right (causal mask): only the last
    position has seen the whole utterance, so the intent is read there.
    The raw words and labels are kept too: scoring uses them, not the ids, so an id mapping slip
    cannot leak into the scores.
    """

    def __init__(self, examples: list[Example], lang: Lang) -> None:
        """Map the words, slot labels and intents to ids.

        Args:
            examples: The utterances of one split.
            lang: The vocabularies.
        """
        self.words = [x["utterance"].split() for x in examples]
        self.slots = [x["slots"].split() for x in examples]
        self.intents = [x["intent"] for x in examples]
        unk, cls = lang.word2id[UNK], lang.word2id[CLS]
        self.utt_ids = [[lang.word2id.get(w, unk) for w in words] + [cls] for words in self.words]
        self.slot_ids = [[lang.slot2id[s] for s in slots] + [lang.slot2id[CLS]] for slots in self.slots]
        self.intent_ids = [lang.intent2id[intent] for intent in self.intents]

    def __len__(self) -> int:
        """Return the number of utterances.

        Returns:
            The number of utterances in the split.
        """
        return len(self.utt_ids)

    def __getitem__(self, idx: int) -> dict:
        """Return one utterance as ids.

        Args:
            idx: Position of the utterance in the split.

        Returns:
            {"utterance": word ids + cls, "slots": slot ids + pad (for cls), "intent": intent id,
            "idx": idx}; idx lets the evaluation put every prediction back in dataset order.
        """
        return {"utterance": torch.tensor(self.utt_ids[idx]), "slots": torch.tensor(self.slot_ids[idx]),
                "intent": self.intent_ids[idx], "idx": idx}


def collate_fn(batch: list[dict]) -> Batch:
    """Turn a list of utterances into one right-padded batch.

    Right padding is safe: with the causal mask a real token never sees the padding after it, and
    the cls token is the last real token. The tensors stay on the CPU: the loops move them.

    Args:
        batch: Items from IntentsAndSlots.

    Returns:
        "utterances" and "slots" (B, L); "intents", "lengths" (tokens per utterance, cls included)
        and "idx" (B,).

    Raises:
        AssertionError: If padding is found inside an utterance.
    """
    lengths = torch.tensor([len(x["utterance"]) for x in batch])
    utterances = torch.full((len(batch), int(lengths.max())), PAD_TOKEN, dtype=torch.long)
    slots = torch.full_like(utterances, PAD_TOKEN)
    for i, x in enumerate(batch):
        utterances[i, :lengths[i]] = x["utterance"]
        slots[i, :lengths[i]] = x["slots"]
    # pad id only at padding positions; real words always have a real slot label (only cls's is pad)
    assert torch.equal((utterances != PAD_TOKEN).sum(dim=1), lengths), "pad id found inside an utterance"
    assert torch.equal((slots != PAD_TOKEN).sum(dim=1), lengths - 1), "pad slot label on a real word"
    return {"utterances": utterances, "slots": slots, "intents": torch.tensor([x["intent"] for x in batch]),
            "lengths": lengths, "idx": torch.tensor([x["idx"] for x in batch])}


def build_datasets(splits: dict[str, list[Example]], lang: Lang) -> dict[str, IntentsAndSlots]:
    """Build one dataset per split.

    Args:
        splits: Utterances per split, from load_atis.
        lang: The vocabularies.

    Returns:
        {"train": ..., "dev": ..., "test": ...}.
    """
    return {split: IntentsAndSlots(examples, lang) for split, examples in splits.items()}


def make_loader(dataset: IntentsAndSlots, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    """Build a DataLoader over one dataset.

    Args:
        dataset: The dataset to batch.
        batch_size: Utterances per batch.
        shuffle: Whether to shuffle the utterances (a new order every epoch).
        seed: Seed of the shuffling order; used only if shuffle is True.

    Returns:
        A DataLoader that yields batches from collate_fn.
    """
    generator = torch.Generator().manual_seed(seed) if shuffle else None  # repeatable: same seed, same batches
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn, generator=generator)


def get_loaders(datasets: dict[str, IntentsAndSlots], train_batch_size: int, eval_batch_size: int,
                seed: int) -> dict[str, DataLoader]:
    """Build the train, dev and test DataLoaders, as in the lab.

    Args:
        datasets: Dataset per split, from build_datasets.
        train_batch_size: Batch size of the train loader.
        eval_batch_size: Batch size of the dev and test loaders.
        seed: Seed of the train shuffling order.

    Returns:
        {"train": ..., "dev": ..., "test": ...}; only train is shuffled.
    """
    return {
        "train": make_loader(datasets["train"], train_batch_size, shuffle=True, seed=seed),
        "dev": make_loader(datasets["dev"], eval_batch_size, shuffle=False),
        "test": make_loader(datasets["test"], eval_batch_size, shuffle=False),
    }
