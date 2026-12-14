import os
import re
import logging
from typing import Callable, List, Tuple, Optional

from datasets import Dataset
from .utils import make_dataloaders, make_dataloaders_no_wrap, sample_dataset_stratified
import csv
from pathlib import Path

from .articulatory_index import setup_articulatory_index_dataset
from .sblimp import setup_zero_dataset
from datasets import concatenate_datasets

def setup_joint(disco_gp = None, wrapped_model = None, feature_extractor = None):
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
    ds_zero = setup_zero_dataset(disco_gp, wrapped_model, feature_extractor)
    ds_ai = setup_articulatory_index_dataset(disco_gp, wrapped_model, feature_extractor)
    merged = concatenate_datasets([ds_zero, ds_ai])

    # optional: shuffle after merge
    merged = merged.shuffle(seed=42)
    cfg = getattr(disco_gp, "cfg", None)
    # cfg = disco_gp
    if cfg is None:
        print("no config passed")
        assert wrapped_model is None
        assert feature_extractor is not None

    batch_size = getattr(cfg, "batch_size", 32)
    ds_split_ratios = getattr(cfg, "ds_split_ratios", (0.8, 0.1, 0.1))
    target_sr = getattr(cfg, "target_sr", 16000)
    num_workers = getattr(cfg, "num_workers", 2)
    num_data = getattr(cfg, "num_data", 10000)


    # print(f"Number of data used: {num_data}")
    print(f"final Number of data used: {len(merged)}")
    if wrapped_model is None:
        return make_dataloaders_no_wrap(
            merged,
            feature_extractor,
            batch_size=batch_size,
            ds_split_ratios=ds_split_ratios,
            target_sr=target_sr,
            num_workers=num_workers,
        )
    return make_dataloaders(
        merged,
        wrapped=wrapped_model,
        batch_size=batch_size,
        ds_split_ratios=ds_split_ratios,
        target_sr=target_sr,
        num_workers=num_workers,
    )