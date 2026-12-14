from pathlib import Path
from typing import List, Tuple, Optional, Union
import warnings
import random

import torch
import numpy as np
from torch.utils.data import DataLoader, WeightedRandomSampler
from argparse import Namespace
from datasets import Dataset, DatasetDict, concatenate_datasets
from torch.utils.data import Dataset as DS
from torch.nn.utils.rnn import pad_sequence
from soundfile import LibsndfileError

# third-party libraries
import soundfile as sf

my_dtype = torch.bfloat16
def sample_dataset_stratified(ds: Dataset, k: int, by: str = "label", seed: int = 42):
    total = len(ds)
    if k >= total:
        return ds
    rng = random.Random(seed)

    # if requested column doesn't exist, just sample randomly
    if by not in ds.column_names:
        return ds.select(rng.sample(range(total), k))

    # group indices by value
    idxs_by_group = {}
    vals = ds[by]
    for i, v in enumerate(vals):
        idxs_by_group.setdefault(v, []).append(i)

    # allocate per group proportionally (rounding may cause off-by-small)
    selected = []
    for g, idxs in idxs_by_group.items():
        n = int(round(len(idxs) / total * k))
        n = min(n, len(idxs))
        if n > 0:
            selected.extend(rng.sample(idxs, n))

    # if not enough selected due to rounding, fill randomly
    if len(selected) < k:
        remaining = list(set(range(total)) - set(selected))
        selected.extend(rng.sample(remaining, k - len(selected)))
    # trim if overshot
    if len(selected) > k:
        selected = selected[:k]
    rng.shuffle(selected)
    return ds.select(selected)


def split_ratios(ratios):
    """Validate and convert (train, dev, test) ratios into split args.

    Parameters
    ---
    ratios: tuple[float, float, float]
        Expected to sum to 1.0, ordered as (train, dev, test).

    Returns
    ---
    dev_test: float
        Proportion used to carve out *all* evaluation data (dev+test) from the full set.
    test_over_dev: float
        Within the eval split, the fraction allocated to test (the remainder is dev).

    Notes
    ---
    We first split into [train] vs [dev+test], then split [dev+test] into [dev] vs [test].
    This mirrors `Dataset.train_test_split` usage.
    """
    assert sum(ratios) == 1.0, "Ratios must sum to 1.0"
    assert len(ratios) == 3, "Ratios must be a tuple of three values (train, dev, test)"
    _, dev, test = ratios

    return dev + test, test / (dev + test)

def make_dataloaders_no_wrap(
    ds,
    feature_extractor,
    *,
    batch_size: int = 8,
    ds_split_ratios: Tuple[float,float,float] = (0.8, 0.1, 0.1),
    target_sr: int = 16000,
    num_workers: int = 2,
):
    """
    ds: HF datasets.Dataset with 'audio_path' and 'label' columns.
    Returns Namespace(train=DataLoader, eval=DataLoader, test=DataLoader).
    """
    if "audio_path" not in ds.column_names or "label" not in ds.column_names:
        raise ValueError("Dataset must have 'audio_path' and 'label' columns")

    dev_test, test_over_dev = split_ratios(ds_split_ratios)
    if dev_test <= 0:
        raise ValueError("ds_split_ratios must reserve some eval data (dev+test) > 0")

    # train vs (dev+test)
    ds_train_hold = ds.train_test_split(test_size=dev_test, seed=42)
    train_ds = ds_train_hold["train"]
    eval_test_ds = ds_train_hold["test"]

    # split eval_test into eval vs test
    eval_test_split = eval_test_ds.train_test_split(test_size=test_over_dev, seed=43)
    eval_ds = eval_test_split["train"]
    test_ds = eval_test_split["test"]
    def collate_fn(batch):
        waveforms = []
        labels = []
        for row in batch:
            p = row["audio_path"]
            try:
                wav, sr = sf.read(p, dtype="float32")
            except (LibsndfileError, OSError) as e:
                # specifically catch libsndfile / system errors
                # print(f"Skipping file due to read error: {p} due to {e}")
                continue
            if wav.ndim > 1:
                wav = wav.mean(axis=1)  # to mono
            # resample if needed and torchaudio available
            if sr != target_sr:
                try:
                    import torchaudio
                    resampler = torchaudio.transforms.Resample(sr, target_sr)
                    wav_t = torch.from_numpy(wav).unsqueeze(0)  # (1, len)
                    wav = resampler(wav_t).squeeze(0).numpy()
                    sr = target_sr
                except Exception:
                    warnings.warn(f"File {p} has sample rate {sr} != {target_sr} but torchaudio not available; returning raw samples.")
            waveforms.append(wav)
            labels.append(int(row["label"]))

        enc = feature_extractor(waveforms, sampling_rate=target_sr, padding=True, return_tensors="pt", return_attention_mask=True)
        input_values = enc["input_values"]           # (B, L)
        attention_mask = enc.get("attention_mask")   # (B, L) or None
        labels_t = torch.tensor(labels, dtype=torch.float32)
        return {
            "tokens": input_values,                # (B, L, D)
            "attention_mask": attention_mask,      # (B,) long
            "labels": labels_t,               # (B,) long, mapped {bonafide=0, spoof=1}
        }

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=num_workers)
    eval_dl  = DataLoader(eval_ds,  batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=num_workers)
    test_dl  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=num_workers)
    return Namespace(train=train_dl, eval=eval_dl, test=test_dl)


def make_all_dataloaders_no_wrap(
    train_ds,
    eval_ds,
    test_ds,
    feature_extractor,
    *,
    batch_size: int = 8,
    target_sr: int = 16000,
    num_workers: int = 2,
):
    """
    ds: HF datasets.Dataset with 'audio_path' and 'label' columns.
    Returns Namespace(train=DataLoader, eval=DataLoader, test=DataLoader).
    """
    def collate_fn(batch):
        waveforms = []
        labels = []
        for row in batch:
            p = row["audio_path"]
            try:
                wav, sr = sf.read(p, dtype="float32")
            except (LibsndfileError, OSError) as e:
                # specifically catch libsndfile / system errors
                # print(f"Skipping file due to read error: {p} due to {e}")
                continue
            if wav.ndim > 1:
                wav = wav.mean(axis=1)  # to mono
            # resample if needed and torchaudio available
            if sr != target_sr:
                try:
                    import torchaudio
                    resampler = torchaudio.transforms.Resample(sr, target_sr)
                    wav_t = torch.from_numpy(wav).unsqueeze(0)  # (1, len)
                    wav = resampler(wav_t).squeeze(0).numpy()
                    sr = target_sr
                except Exception:
                    warnings.warn(f"File {p} has sample rate {sr} != {target_sr} but torchaudio not available; returning raw samples.")
            waveforms.append(wav)
            labels.append(int(row["label"]))

        enc = feature_extractor(waveforms, sampling_rate=target_sr, padding=True, return_tensors="pt", return_attention_mask=True)
        input_values = enc["input_values"]           # (B, L)
        attention_mask = enc.get("attention_mask")   # (B, L) or None
        labels_t = torch.tensor(labels, dtype=torch.float32)
        return {
            "tokens": input_values,                # (B, L, D)
            "attention_mask": attention_mask,      # (B,) long
            "labels": labels_t,               # (B,) long, mapped {bonafide=0, spoof=1}
        }

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=num_workers)
    eval_dl  = DataLoader(eval_ds,  batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=num_workers)
    test_dl  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=num_workers)
    return Namespace(train=train_dl, eval=eval_dl, test=test_dl)


def preprocess_in_memory(ds, wrapped, target_sr=16000, batch_size=8):
    frames_all = []
    masks_all = []
    labels_all = []
    len_all = []
    N = len(ds)
    i = 0
    while i < N:
        j = min(i + batch_size, N)
        waves = []
        rows = []
        for k in range(i, j):
            row = ds[k]
            try:
                wav, sr = sf.read(row["audio_path"], dtype="float32")
            except (LibsndfileError, OSError) as e:
                # specifically catch libsndfile / system errors
                # print(f"Skipping file due to read error: {row["audio_path"]} due to {e}")
                continue
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            import torchaudio
            resampler = torchaudio.transforms.Resample(sr, target_sr)
            wav_t = torch.from_numpy(wav).unsqueeze(0)  # (1, len)
            wav = resampler(wav_t).squeeze(0).numpy()
            waves.append(wav)
            rows.append(row)
        if len(waves) == 0:
            i = j
            continue
        frames, one_zero_attention_mask = wrapped.to_frames(waves, sampling_rate=target_sr, move_to_device=True)
        if isinstance(frames, tuple):
            frames = frames[0]
        position_embeddings = wrapped.hubert_model.encoder.pos_conv_embed(frames)
        resid = frames + position_embeddings
        frames = wrapped.hubert_model.encoder.layer_norm(resid)
        
        curr_len = one_zero_attention_mask.sum(-1)
        len_all.extend(curr_len.detach().cpu())
        
        frames_all.extend(frames.detach().cpu())   # list of tensors on CPU
        labels_all.extend([int(r["label"]) for r in rows])
        i = j

    # Option A: store as list of tensors and make a custom dataset
    class InMemDataset:
        def __init__(self, frames, labels, seq_len):
            # frames, masks, labels are python lists (or arrays) of length N
            self.frames = frames
            # self.masks = masks
            self.labels = labels
            self.seq_len = seq_len

        def __len__(self):
            return len(self.frames)

        def _get_one(self, i):
            # return a single sample dict for index i (int)
            return {"frames": self.frames[i], "label": self.labels[i], "seq_len": self.seq_len[i]}

        def __getitem__(self, idx):
            # handle: single int, slice, list/tuple/ndarray, or torch tensor of indices

            # tensorflow/numpy style slice -> just map over range
            if isinstance(idx, slice):
                indices = list(range(*idx.indices(len(self))))
                return [self._get_one(i) for i in indices]

            # torch tensor of indices -> convert to list
            if isinstance(idx, torch.Tensor):
                idx = idx.tolist()

            # numpy array -> list
            if isinstance(idx, np.ndarray):
                idx = idx.tolist()

            # list/tuple -> return list of sample dicts
            if isinstance(idx, (list, tuple)):
                return [self._get_one(i) for i in idx]

            # otherwise expect an int index
            return self._get_one(int(idx))
    return InMemDataset(frames_all, labels_all, len_all)


def frames_collate(batch):
    """
    batch: list of dicts with keys:
    - "frames": (T_i, D) tensor or numpy array
    - optional "mask": (T_i,) array or torch tensor (1=real,0=pad)
    - "label": scalar
    Returns dict with keys: tokens (B,T,D), frame_mask (B,T), labels (B,), seq_lengths (B,)
    """
    frames_list = []
    masks_list = []
    for ex in batch:
        f = ex["frames"]
        if not torch.is_tensor(f):
            f = torch.from_numpy(f)
        frames_list.append(f.to(dtype=my_dtype))

    labels = torch.tensor([int(ex["label"]) for ex in batch], dtype=my_dtype)
    lengths = [int(ex["seq_len"]) for ex in batch]
    seq_lengths = torch.tensor(lengths, dtype=my_dtype)
    # Fast path: all same T => stack
    # if len(set(lengths)) == 1:
    #     tokens = torch.stack(frames_list, dim=0)  # (B, T, D)
    #     mask = torch.ones((len(batch), lengths[0]), dtype=my_dtype)
    #     return {"tokens": tokens, "frame_mask": mask, "labels": labels, "seq_lengths": seq_lengths}

    # Fallback: pad to max length
    padded = pad_sequence(frames_list, batch_first=True, padding_value=0.0)  # (B, T_max, D)
    max_len = padded.shape[1]
    idxs = torch.arange(max_len).unsqueeze(0)  # (1, T_max)
    one_zero_attention_mask = (idxs < seq_lengths.unsqueeze(1))  # (B, T_max)
    return {"tokens": padded, "pad_mask": one_zero_attention_mask, "labels": labels, "seq_lengths": seq_lengths}


def compute_binary_sample_weights(
    labels,
    target_class: int,
    target_pos_frac: float = 0.15,
) -> torch.DoubleTensor:
    """
    labels: train_inmem.labels (post-preprocess_in_memory, not the raw HF dataset).
    target_class: cfg.class_num.
    target_pos_frac: desired fraction of positive-class draws per batch, in
        expectation. 0.5 = fully balanced (50/50). 0.15 means ~15% of each
        sampled batch will be positive on average, 85% negative.
    """
    if not (0.0 < target_pos_frac < 1.0):
        raise ValueError(f"target_pos_frac must be in (0,1), got {target_pos_frac}")

    labels_t = torch.as_tensor(labels)
    is_pos = (labels_t == target_class)

    n_pos = int(is_pos.sum().item())
    n_neg = int((~is_pos).sum().item())
    if n_pos == 0:
        raise ValueError(f"class_num={target_class} has zero positive examples in this split")

    w_pos = target_pos_frac / n_pos
    w_neg = (1.0 - target_pos_frac) / max(n_neg, 1)

    weights = torch.full((len(labels_t),), w_neg, dtype=torch.double)
    weights[is_pos] = w_pos
    return weights


def make_dataloaders(
    ds,
    wrapped,
    *,
    batch_size: int = 8,
    ds_split_ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    target_sr: int = 16000,
    num_workers: int = 2,
    class_num: Optional[int] = None,       
    oversample_train: bool = True,
    target_pos_frac: float = 0.15         
):
    dev_test, test_over_dev = split_ratios(ds_split_ratios)
    if dev_test <= 0:
        raise ValueError("ds_split_ratios must reserve some eval data (dev+test) > 0")

    ds_train_hold = ds.train_test_split(test_size=dev_test, seed=42)
    train_ds = ds_train_hold["train"]
    eval_test_ds = ds_train_hold["test"]

    eval_test_split = eval_test_ds.train_test_split(test_size=test_over_dev, seed=43)
    eval_ds = eval_test_split["train"]
    test_ds = eval_test_split["test"]

    train_inmem = preprocess_in_memory(train_ds, wrapped, target_sr=target_sr, batch_size=batch_size)
    eval_inmem = preprocess_in_memory(eval_ds, wrapped, target_sr=target_sr, batch_size=batch_size)
    test_inmem = preprocess_in_memory(test_ds, wrapped, target_sr=target_sr, batch_size=batch_size)

    if oversample_train and class_num is not None:
        train_weights = compute_binary_sample_weights(train_inmem.labels, class_num, target_pos_frac=target_pos_frac)
        train_sampler = WeightedRandomSampler(
            weights=train_weights,
            num_samples=len(train_weights),   
            replacement=True,                  
        )
        train_dl = DataLoader(
            train_inmem,
            batch_size=batch_size,
            sampler=train_sampler,
            collate_fn=frames_collate,
            num_workers=num_workers,
        )
    else:
        train_dl = DataLoader(
            train_inmem, batch_size=batch_size, shuffle=True,
            collate_fn=frames_collate, num_workers=num_workers,
        )

    # eval/test: deliberately untouched — natural distribution, as before
    eval_dl = DataLoader(eval_inmem, batch_size=batch_size, shuffle=True,
                          collate_fn=frames_collate, num_workers=num_workers)
    test_dl = DataLoader(test_inmem, batch_size=batch_size, shuffle=True,
                          collate_fn=frames_collate, num_workers=num_workers)
    return Namespace(train=train_dl, eval=eval_dl, test=test_dl)


def make_all_dataloaders(
    train_ds,
    eval_ds,
    test_ds,
    wrapped,
    *,
    batch_size: int = 8,
    target_sr: int = 16000,
    num_workers: int = 2,
):
    """
    ds: HF datasets.Dataset with 'audio_path' and 'label' columns.
    Returns Namespace(train=DataLoader, eval=DataLoader, test=DataLoader).
    """
    train_inmem = preprocess_in_memory(train_ds, wrapped, target_sr=target_sr, batch_size=batch_size)
    eval_inmem = preprocess_in_memory(eval_ds, wrapped, target_sr=target_sr, batch_size=batch_size)
    test_inmem = preprocess_in_memory(test_ds, wrapped, target_sr=target_sr, batch_size=batch_size)

    train_dl = DataLoader(train_inmem, batch_size=batch_size, shuffle=True, collate_fn=frames_collate, num_workers=num_workers)
    eval_dl  = DataLoader(eval_inmem,  batch_size=batch_size, shuffle=True, collate_fn=frames_collate, num_workers=num_workers)
    test_dl  = DataLoader(test_inmem,  batch_size=batch_size, shuffle=True, collate_fn=frames_collate, num_workers=num_workers)
    return Namespace(train=train_dl, eval=eval_dl, test=test_dl)


def _stack_or_tensor(values, dtype=torch.long, device: Optional[torch.device] = None):
    """Safe conversion: list/np array/torch.Tensor -> stacked torch.Tensor."""
    first = values[0]
    if isinstance(first, torch.Tensor):
        out = torch.stack(values, dim=0)
    else:
        out = torch.tensor(values, dtype=dtype)
    if device is not None:
        out = out.to(device)
    return out


def make_text_dataloaders(
    ds: Dataset,
    *,
    batch_size: int = 8,
    ds_split_ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    num_workers: int = 2,
    input_name: str = "input_ids",
    attn_name: str = "pad_mask",
    label_name: str = "label",
    seq_lens_name: str = "seq_lens",
    token_type_name: Optional[str] = "token_type_ids",
    shuffle_train: bool = True,
    pin_memory: bool = True,
    device: Optional[torch.device] = None,
    label_dtype=torch.long,
):
    """
    Build DataLoaders from a HuggingFace Dataset that already contains tokenized
    fields. If the dataset returns torch.Tensors for the input column, the default
    collate is used. Otherwise, an internal collate_fn converts lists/ndarrays to tensors.

    Returns Namespace(train=DataLoader, eval=DataLoader, test=DataLoader).
    """
    dev_test, test_over_dev = split_ratios(ds_split_ratios)
    if dev_test <= 0:
        raise ValueError("ds_split_ratios must reserve some eval data (dev+test) > 0")

    # 1) Split into train vs (dev+test)
    ds_train_hold = ds.train_test_split(test_size=dev_test, seed=42)
    train_ds = ds_train_hold["train"]
    eval_test_ds = ds_train_hold["test"]

    # 2) split eval_test into eval vs test
    eval_test_split = eval_test_ds.train_test_split(test_size=test_over_dev, seed=43)
    eval_ds = eval_test_split["train"]
    test_ds = eval_test_split["test"]

    # 3) Decide whether custom collate_fn is required.
    #    We sample one element. If the primary input field is a torch.Tensor, default collate is fine.
    sample = ds[0]
    input_is_tensor = isinstance(sample.get(input_name, None), torch.Tensor)

    # define a robust collate_fn (used only if dataset items are lists/arrays)
    def collate_fn(batch):
        inputs = [ex[input_name] for ex in batch]
        atts = [ex[attn_name] for ex in batch]
        labels = [ex[label_name] for ex in batch]
        seqs = [ex[seq_lens_name] for ex in batch]

        batch_input_ids = _stack_or_tensor(inputs, dtype=torch.long, device=device)
        batch_attn = _stack_or_tensor(atts, dtype=torch.long, device=device)
        batch_labels = _stack_or_tensor(labels, dtype=label_dtype, device=device)
        batch_seqlens = _stack_or_tensor(seqs, dtype=torch.long, device=device)

        out = {
            "input_ids": batch_input_ids,
            "pad_mask": batch_attn,
            "labels": batch_labels,
            "seq_lens": batch_seqlens,
        }

        # optional token_type_ids
        # if token_type_name is not None and token_type_name in batch[0]:
        #     ttypes = [ex[token_type_name] for ex in batch]
        #     out["token_type_ids"] = _stack_or_tensor(ttypes, dtype=torch.long, device=device)

        # Pass through any other keys the model/trainer might expect (optional)
        # e.g., pair_id, text, sentence_type (kept on CPU)
        # for k in ("pair_id", "text", "sentence_type"):
        #     if k in batch[0]:
        #         out[k] = [ex[k] for ex in batch]

        return out

    # 4) Choose collate function: None means use default collate
    chosen_collate = None if input_is_tensor else collate_fn

    train_dl = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle_train,
        collate_fn=chosen_collate,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    eval_dl = DataLoader(
        eval_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=chosen_collate,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_dl = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=chosen_collate,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return Namespace(train=train_dl, eval=eval_dl, test=test_dl)


def _merge_dataset_list(dsets: List[Dataset]) -> Dataset:
    """Concatenate a list of Dataset objects, aligning columns by filling missing cols with None."""
    if not dsets:
        raise ValueError("No datasets to merge")

    # union of column names
    all_cols = set()
    for d in dsets:
        all_cols.update(d.column_names)

    aligned = []
    for d in dsets:
        missing = list(all_cols - set(d.column_names))
        if missing:
            # add missing cols with None values
            for col in missing:
                d = d.add_column(col, [None] * len(d))
        aligned.append(d)

    # concatenate (datasets will match by column name)
    merged = concatenate_datasets(aligned)
    return merged


def merge_hf_datasets(ds_list: List[Union[Dataset, DatasetDict]]) -> Union[Dataset, DatasetDict]:
    """
    Merge a list of HF Dataset or DatasetDict items.
    - If the input list contains only Dataset objects -> returns a single Dataset.
    - If the input contains DatasetDicts (or a mix), it returns a DatasetDict where each split
      is formed by concatenating all datasets that had that split.
      Single-split Datasets in the input are placed under the special split name 'merged' if other
      named splits are present.
    """
    if not ds_list:
        raise ValueError("ds_list is empty")

    # all Datasets?
    if all(isinstance(x, Dataset) for x in ds_list):
        return _merge_dataset_list(ds_list)

    # Otherwise collect per-split lists
    split_map = {}  # split_name -> list[Dataset]
    single_ds_acc = []  # Datasets that were passed directly (not in DatasetDict)
    for item in ds_list:
        if isinstance(item, Dataset):
            single_ds_acc.append(item)
        elif isinstance(item, DatasetDict):
            for split, ds in item.items():
                split_map.setdefault(split, []).append(ds)
        else:
            raise TypeError(f"Unsupported type in ds_list: {type(item)}")

    # If there were only single Datasets and no DatasetDicts, merge them normally
    if not split_map:
        return _merge_dataset_list(single_ds_acc)

    # If there are both datasetdict splits and also raw Datasets, place raw Datasets under 'merged' split
    if single_ds_acc:
        split_map.setdefault("merged", []).extend(single_ds_acc)

    # build result DatasetDict
    result = {}
    for split, dsets in split_map.items():
        result[split] = _merge_dataset_list(dsets)

    return DatasetDict(result)
