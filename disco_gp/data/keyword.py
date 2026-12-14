import os
import re
import logging
from typing import Callable, List, Tuple, Optional
from pathlib import Path
import random

from datasets import Dataset
from .utils import make_all_dataloaders, make_all_dataloaders_no_wrap, sample_dataset_stratified

label_lst = ["bed", "bird", "cat", "dog", "down", "eight", "five", "four", "go", "happy", "house", "left", "marvin", "nine", "no", "off", "on", "one", "right", "seven", "sheila", "six", "stop", "three", "tree", "two", "up", "wow", "yes", "zero"]
label_dict = {"bed": 0, "bird": 0, "cat": 0, "dog": 0, "down": 1, "eight": 0, "five": 0, "four": 0, "go": 2, "happy": 0, "house": 0, "left": 3, "marvin": 0, "nine": 0, "no": 4, "off": 5, "on": 6, "one": 0, "right": 7, "seven": 0, "sheila": 0, "six": 0, "stop": 8, "three": 0, "tree": 0, "two": 0, "up": 9, "wow": 0, "yes": 10, "zero": 0}
DATA_DIR = "/w/435/cse/noise_wer_correlations/disco_data/keyword_spotting"


def setup_keyword(disco_gp = None, wrapped_model = None, feature_extractor = None):
    """
    Prepare ASVspoof2019-LA dataloaders for DiscoGP.

    Expects disco_gp.cfg to contain:
      - data_dir (str): path to ASVspoof2019 LA root
      - batch_size (int)
      - ds_split_ratios (tuple of 3 floats) optional, default (0.8,0.1,0.1)
      - feature_extractor (optional): a transformers AutoFeatureExtractor instance
      - target_sr (int) optional, default 16000
      - num_workers (int) optional, default 2

    Returns:
      Namespace(train=DataLoader, eval=DataLoader, test=DataLoader)
    """
    # read config with reasonable defaults
    cfg = getattr(disco_gp, "cfg", None)
    # cfg = disco_gp
    if cfg is None:
        print("no config passed")
        assert wrapped_model is None
        assert feature_extractor is not None

    batch_size = getattr(cfg, "batch_size", 32)
    target_sr = getattr(cfg, "target_sr", 16000)
    num_workers = getattr(cfg, "num_workers", 2)

    # if cfg is None:
    #     num_data = 1000

    # 1) build HF-style dataset listing audio paths / labels
    print("Using keyword spotting.")
    train_ds, val_ds, test_ds = load_data()

    print(f"Number of data used: {len(train_ds)}")
    if wrapped_model is None:
        return make_all_dataloaders_no_wrap(
            train_ds, 
            val_ds, 
            test_ds,
            feature_extractor,
            batch_size=batch_size,
            target_sr=target_sr,
            num_workers=num_workers,
        )
    return make_all_dataloaders(
        train_ds, 
        val_ds, 
        test_ds,
        wrapped=wrapped_model,
        batch_size=batch_size,
        target_sr=target_sr,
        num_workers=num_workers,
    )


def _read_list_file(list_path: Path) -> List[str]:
    # returns normalized relative paths like "bed/0c40e715_nohash_0.wav"
    lines = list_path.read_text().splitlines()
    # strip and ignore empty lines
    return [l.strip() for l in lines if l.strip()]

def _make_examples_from_relpaths(relpaths: List[str], data_dir: Path) -> Tuple[List[str], List[int]]:
    audio_paths: List[str] = []
    labels: List[int] = []
    for rel in relpaths:
        rel_posix = rel.replace("\\", "/")  # normalize windows-style if present
        full = data_dir / Path(rel_posix)
        # will raise if file not found (per your "crash" preference)
        full_abs = str(full.resolve())
        # speaker word is the first path component
        word = Path(rel_posix).parts[0]
        label = label_dict[word]
        audio_paths.append(full_abs)
        labels.append(label)
    return audio_paths, labels

def load_data(
    data_dir: str = DATA_DIR,
    seed: int = 42,
) -> Tuple[Dataset, Dataset, Dataset]:
    """
    Returns (train_ds, val_ds, test_ds).

    Split:
      - all wav files are randomly shuffled
      - 80% train
      - 20% split equally into val/test (10%/10% overall)

    Fields:
      - audio_path: absolute path to wav file
      - label: int label
    """
    data_dir = Path(data_dir)

    all_wavs = sorted(data_dir.rglob("*.wav"))

    # all relative paths
    relpaths = [
        p.relative_to(data_dir).as_posix()
        for p in all_wavs
    ]

    # random split
    rng = random.Random(seed)
    rng.shuffle(relpaths)

    n = len(relpaths)

    train_end = int(0.8 * n)
    val_end = int(0.9 * n)

    train_relpaths = relpaths[:train_end]
    val_relpaths = relpaths[train_end:val_end]
    test_relpaths = relpaths[val_end:]

    # build examples
    train_audio_paths, train_labels = _make_examples_from_relpaths(
        train_relpaths, data_dir
    )
    val_audio_paths, val_labels = _make_examples_from_relpaths(
        val_relpaths, data_dir
    )
    test_audio_paths, test_labels = _make_examples_from_relpaths(
        test_relpaths, data_dir
    )

    train_ds = Dataset.from_dict({
        "audio_path": train_audio_paths,
        "label": train_labels,
    })

    val_ds = Dataset.from_dict({
        "audio_path": val_audio_paths,
        "label": val_labels,
    })

    test_ds = Dataset.from_dict({
        "audio_path": test_audio_paths,
        "label": test_labels,
    })

    return train_ds, val_ds, test_ds

# def load_data(data_dir: str = DATA_DIR) -> Tuple[Dataset, Dataset, Dataset]:
#     """
#     Returns (train_ds, val_ds, test_ds) where each is a Hugging Face Dataset
#     with fields:
#       - "audio_path": absolute path to wav file (str)
#       - "label": int label according to label_dict
#     """
#     data_dir = Path(data_dir)
#     # list files under data_dir
#     all_wavs = sorted([p for p in data_dir.rglob("*.wav")])

#     # read validation and test lists (relative paths from dataset root)
#     val_list_path = data_dir.parent / "validation_list.txt" if not (data_dir / "validation_list.txt").exists() else data_dir / "validation_list.txt"
#     test_list_path = data_dir.parent / "testing_list.txt" if not (data_dir / "testing_list.txt").exists() else data_dir / "testing_list.txt"

#     # prefer files inside data_dir first; if not present, allow them in parent directory
#     # (this covers cases where lists are in the parent folder)
#     if not (data_dir / "validation_list.txt").exists() and (data_dir.parent / "validation_list.txt").exists():
#         val_list_path = data_dir.parent / "validation_list.txt"
#     if not (data_dir / "testing_list.txt").exists() and (data_dir.parent / "testing_list.txt").exists():
#         test_list_path = data_dir.parent / "testing_list.txt"

#     # read lists
#     val_rels = _read_list_file(val_list_path)
#     test_rels = _read_list_file(test_list_path)

#     # build sets of relative posix paths for quick membership testing
#     val_set = set(p.replace("\\", "/") for p in val_rels)
#     test_set = set(p.replace("\\", "/") for p in test_rels)

#     # Build train list: all .wav files whose relative path (from data_dir) not in val/test lists
#     train_relpaths = []
#     for p in all_wavs:
#         rel = p.relative_to(data_dir).as_posix()
#         if rel in val_set or rel in test_set:
#             continue
#         train_relpaths.append(rel)

#     # Convert relative lists into absolute audio_path and labels
#     train_audio_paths, train_labels = _make_examples_from_relpaths(train_relpaths, data_dir)
#     val_audio_paths, val_labels = _make_examples_from_relpaths(val_rels, data_dir)
#     test_audio_paths, test_labels = _make_examples_from_relpaths(test_rels, data_dir)

#     # create Hugging Face datasets
#     train_ds = Dataset.from_dict({"audio_path": train_audio_paths, "label": train_labels})
#     val_ds   = Dataset.from_dict({"audio_path": val_audio_paths,   "label": val_labels})
#     test_ds  = Dataset.from_dict({"audio_path": test_audio_paths,  "label": test_labels})

#     return train_ds, val_ds, test_ds

# # --- main loader ---
# def load_data(
#     num_data,
#     data_dir: str = DATA_DIR,
#     require_any: bool = True,   # note: kept for API compatibility but we won't handle errors
#     extensions: List[str] = None,
# ) -> Dataset:
#     """
#     Return a HuggingFace Dataset with columns: audio_path (str), label (int).

#     Behavior:
#       - Expects subfolders in `data_dir` matching `label_lst`. If a subfolder is missing
#         or empty, this will raise (crash) as you requested.
#       - Distributes `num_data` roughly equally across the 11 classes (labels 0..10).
#       - For class 0, splits its share equally across the 20 words that map to label 0.
#       - If a word/class doesn't contain enough files, sampling is done WITH replacement
#         to reach the requested counts.
#     """
#     import random

#     if extensions is None:
#         extensions = [".wav"]


#     # gather files for each word folder (will raise if folder missing, as requested)
#     word_paths = {}
#     for word in label_lst:
#         folder = os.path.join(data_dir, word)
#         files = [
#             os.path.join(folder, f)
#             for f in os.listdir(folder)
#             if os.path.splitext(f)[1].lower() in extensions
#         ]
#         word_paths[word] = files

#     # build mapping class -> words
#     class_to_words = {}
#     for word, lab in label_dict.items():
#         class_to_words.setdefault(lab, []).append(word)

#     # expect exactly 11 classes (0..10)
#     assert len(class_to_words) == 11, f"Expected 11 classes in label_dict, got {len(class_to_words)}"

#     classes = sorted(class_to_words.keys())  # deterministic order
#     per_class_base = num_data // len(classes)
#     remainder = num_data % len(classes)

#     sampled_paths = []
#     sampled_labels = []

#     for i, cls in enumerate(classes):
#         target_for_class = per_class_base + (1 if i < remainder else 0)

#         if cls == 0:
#             unknown_words = sorted(class_to_words[0])  # 20 words
#             per_word_base = target_for_class // len(unknown_words)
#             rem_word = target_for_class % len(unknown_words)

#             for j, w in enumerate(unknown_words):
#                 need = per_word_base + (1 if j < rem_word else 0)
#                 avail = word_paths[w]
#                 if len(avail) >= need:
#                     chosen = random.sample(avail, need)
#                 else:
#                     # sample all available, then sample remainder with replacement
#                     chosen = list(avail)
#                     needed_more = need - len(chosen)
#                     # if avail is empty, random.choice will raise as desired (crash)
#                     chosen += [random.choice(avail) for _ in range(needed_more)]
#                 sampled_paths.extend(chosen)
#                 sampled_labels.extend([0] * len(chosen))
#         else:
#             # combine all words for this class
#             words = class_to_words[cls]
#             avail = []
#             for w in words:
#                 avail.extend(word_paths[w])
#             if len(avail) >= target_for_class:
#                 chosen = random.sample(avail, target_for_class)
#             else:
#                 chosen = list(avail)
#                 needed_more = target_for_class - len(chosen)
#                 chosen += [random.choice(avail) for _ in range(needed_more)]
#             sampled_paths.extend(chosen)
#             sampled_labels.extend([cls] * len(chosen))

#     # shuffle
#     combined = list(zip(sampled_paths, sampled_labels))
#     random.shuffle(combined)
#     audio_paths, labels = zip(*combined)
#     audio_paths = list(audio_paths)
#     labels = list(labels)

#     ds = Dataset.from_dict({
#         "audio_path": audio_paths,
#         "label": labels,
#     })
#     return ds
