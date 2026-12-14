# spoof_data.py
"""
Utilities to load ASVspoof2019 LA (local copy) and create DataLoaders.

Functions:
  - load_spoof_data(data_dir) -> datasets.Dataset with columns:
        'audio_path' (str), 'label' (int), 'file_id' (str), 'orig_split' (str)
  - make_spoof_dataloaders(ds, batch_size, feature_extractor=None, ds_split_ratios=(0.8,0.1,0.1), target_sr=16000)
        -> argparse.Namespace(train=DataLoader, eval=DataLoader, test=DataLoader)

CLI:
  python spoof_data.py /path/to/LA --batch-size 8 --preview

Notes:
  - Expects folder structure like:
      /.../disco_data/LA/ASVspoof2019_LA_cm_protocols
      /.../disco_data/LA/ASVspoof2019_LA_train
      /.../disco_data/LA/ASVspoof2019_LA_dev
      /.../disco_data/LA/ASVspoof2019_LA_eval
  - Uses soundfile to read audio (pip install soundfile)
  - Uses transformers.AutoFeatureExtractor if not provided.
"""

import os
import glob
from pathlib import Path
from typing import List, Tuple, Optional
import warnings
import re
import logging
import random

import torch
from torch.utils.data import DataLoader
from argparse import Namespace
from collections import Counter
from datasets import Dataset

# third-party libraries
from datasets import Dataset
import soundfile as sf
from .spoof import setup_spoof
from .articulatory_index import setup_articulatory_index
from .sblimp import setup_sblimp
from .joint_load import setup_joint
from .text_encoder_data import setup_encoder_data
from .keyword import setup_keyword
from transformers import AutoFeatureExtractor


def setup_audio_task(disco_gp = None, wrapped_model = None, model_name: str = None):
    """Dispatch to a specific task setup based on `disco_gp.cfg.task_type`.

    Expected values: {'ioi', 'blimp', 'pararel'}.
    Returns a Namespace with three DataLoaders: train, eval, test.
    """
    if disco_gp is None:
      assert model_name is not None
      feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
      # print(type(feature_extractor))
      # return setup_joint(disco_gp, wrapped_model, feature_extractor)
      # return setup_sblimp(disco_gp, wrapped_model, feature_extractor)
      # return setup_spoof(disco_gp, wrapped_model, feature_extractor)
      return setup_articulatory_index(disco_gp, wrapped_model, feature_extractor)
      # return setup_keyword(disco_gp, wrapped_model, feature_extractor)
    if disco_gp.cfg.task_type == 'spoof':
        return setup_spoof(disco_gp, wrapped_model)
    elif disco_gp.cfg.task_type in ['voicing', 'gender', "speaker", "consonant_classification", "vowel_classification", "syllable_classification", "syllable_order_classification"]:
      return setup_articulatory_index(disco_gp, wrapped_model)
    elif disco_gp.cfg.task_type in ["sblimp_voicing", "sblimp_constant_classification", "anaphor_gender_agreement", "anaphor_number_agreement", "animate_subject_passive", "animate_subject_trans", "inchoative", "anaphor_agreement", "sblimp_speaker",  "syntactic_speaker", "sblimp_correctness", "sblimp_gender", "syntactic_gender"]:
      return setup_sblimp(disco_gp, wrapped_model)
    elif disco_gp.cfg.task_type in ["joint_voicing", "joint_constant_classification", "joint_speaker", "joint_gender"]:
      print("using joint")
      return setup_joint(disco_gp, wrapped_model)
    elif disco_gp.cfg.task_type in ["keyword"]:
      print("using keyword spotting")
      return setup_keyword(disco_gp, wrapped_model)
    # if disco_gp.task_type == 'spoof':
    #   return setup_spoof(disco_gp, wrapped_model)
    # elif disco_gp.task_type in ['voicing', 'gender', "speaker"]:
    #   return setup_articulatory_index(disco_gp, wrapped_model)
    else:
        raise ValueError(f"Unknown task type: {disco_gp.cfg.task_type}")
  

def setup_encoder_task(disco_gp):
  """Dispatch to a specific task setup based on `disco_gp.cfg.task_type`.

  Expected values: {'ioi', 'blimp', 'pararel'}.
  Returns a Namespace with three DataLoaders: train, eval, test.
  """
  if disco_gp.cfg.task_type in ['ioi', 'blimp_binary', 'blimp_many']:
    return setup_encoder_data(disco_gp)
  # elif disco_gp.cfg.task_type == 'pararel':
  #     return setup_pararel(disco_gp)
  else:
      raise ValueError(f"Unknown task type: {disco_gp.cfg.task_type}")
  
  

    
