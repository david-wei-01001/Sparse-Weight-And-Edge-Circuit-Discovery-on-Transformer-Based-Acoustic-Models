import os
import re
import logging
from typing import Callable, List, Tuple, Optional

from datasets import Dataset
from .utils import make_dataloaders, make_dataloaders_no_wrap, sample_dataset_stratified
import csv
from pathlib import Path

DATA_DIR = "/w/435/cse/noise_wer_correlations/disco_data/"
speaker_dict = {'A': 0, 'C': 1, 'D': 2, 'F': 3}
gender_dict = {'A': 0, 'C': 1, 'D': 0, 'F': 1}
constant_set = {'DH', 'W', 'P', 'CH', 'R', 'V', 'HH', 'ZH', 'JH', 'D', 'K', 'T', 'S', 'Y', 'SH', 'B', 'TH', 'G', 'L', 'N', 'F', 'Z', 'M'}
constant_mapping = {'DH': 0, 'W': 1, 'P': 2, 'CH': 3, 'R': 4, 'V': 5, 'HH': 6, 'ZH': 7, 'JH': 8, 'D': 9, 'K': 10, 'T': 11, 'S': 12, 'Y': 13, 'SH': 14, 'B': 15, 'TH': 16, 'G': 17, 'L': 18, 'N': 19, 'F': 20, 'Z': 21, 'M': 22}
voicing_list = {
    "voiced":  {'DH', 'W', 'R', 'V', 'ZH', 'JH', 'D', 'Y', 'B', 'G', 'L', 'N', 'Z', 'M'},
    "unvoiced": {'P', 'CH', 'HH', 'K', 'T', 'S', 'SH', 'TH', 'F', }
}
voicing_mapping = {"voiced": 0, "unvoiced": 1}
_voiced_codes = sorted(voicing_list["voiced"], key=len, reverse=True)
_unvoiced_codes = sorted(voicing_list["unvoiced"], key=len, reverse=True)
vowel_set = {'UW0', 'UW1', 'EY1', 'AH0', 'EH1', 'EY0', 'OY1', 'AE0', 'OW0', 'AW1', 'EH0', 'IH1', 'AE1', 'IY0', 'AA1', 'ER1', 'AY0', 'AH1', 'IY1', 'IH0', 'UH1', 'OW1', 'AY1', 'AW0', 'ER0', 'AO0', 'AO1', 'AA0'}


def load_first_phone_csv(csv_path, task):
    """
    Read CSV at csv_path and return (filenames, corrects) for rows where either the 'type' or 'subtype'
    equals the given task string.

    Args:
        csv_path (str or Path): path to CSV file.
        task (str): task string to filter by (e.g., "anaphor_gender_agreement").

    Returns:
        tuple: (filenames: list[str], corrects: list[int])

    Raises:
        FileNotFoundError: if csv_path does not exist.
        ValueError: if required columns ('filename' and 'correct') are missing.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    filenames = []
    first_phone = []
    with csv_path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        if 'filename' not in headers or 'phones' not in headers:
            raise ValueError("CSV must contain 'filename' and 'correct' columns.")
        for row in reader:
            try:
                phones_field = row['phones'].strip().split()[0]
            except Exception as e:
                raise ValueError(f"Invalid 'correct' value on row {row}: {row.get('correct')}") from e
            if task in ["voicing"]:
                if phones_field not in constant_set:
                    continue
            filenames.append(row['filename'])
            first_phone.append(phones_field)
    return filenames, first_phone

def load_task_csv(csv_path, task):
    """
    Read CSV at csv_path and return (filenames, corrects) for rows where either the 'type' or 'subtype'
    equals the given task string.

    Args:
        csv_path (str or Path): path to CSV file.
        task (str): task string to filter by (e.g., "anaphor_gender_agreement").

    Returns:
        tuple: (filenames: list[str], corrects: list[int])

    Raises:
        FileNotFoundError: if csv_path does not exist.
        ValueError: if required columns ('filename' and 'correct') are missing.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    filenames = []
    corrects = []
    with csv_path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        if 'filename' not in headers or 'correct' not in headers:
            raise ValueError("CSV must contain 'filename' and 'correct' columns.")
        for row in reader:
            row_type = (row.get('type') or '').strip()
            row_subtype = (row.get('subtype') or '').strip()
            if task == row_type or task == row_subtype:
                filenames.append(row['filename'])
                try:
                    correct_val = int(row['correct'])
                except Exception as e:
                    raise ValueError(f"Invalid 'correct' value on row {row}: {row.get('correct')}") from e
                corrects.append(correct_val)
    return filenames, corrects


def load_lexical_correctness_csv(csv_path, task):
    """
    Read CSV at csv_path and return (filenames, corrects) for rows where either the 'type' or 'subtype'
    equals the given task string.

    Args:
        csv_path (str or Path): path to CSV file.
        task (str): task string to filter by (e.g., "anaphor_gender_agreement").

    Returns:
        tuple: (filenames: list[str], corrects: list[int])

    Raises:
        FileNotFoundError: if csv_path does not exist.
        ValueError: if required columns ('filename' and 'correct') are missing.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    filenames = []
    corrects = []
    with csv_path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        if 'filename' not in headers or 'correct' not in headers:
            raise ValueError("CSV must contain 'filename' and 'correct' columns.")
        for row in reader:
            try:
                correct_val = int(row['correct'])
            except Exception as e:
                raise ValueError(f"Invalid 'correct' value on row {row}: {row.get('correct')}") from e
            filenames.append(row['filename'])
            corrects.append(correct_val)
    return filenames, corrects


def load_speaker_csv(csv_path, task):
    """
    Read CSV at csv_path and return (filenames, corrects) for rows where either the 'type' or 'subtype'
    equals the given task string.

    Args:
        csv_path (str or Path): path to CSV file.
        task (str): task string to filter by (e.g., "anaphor_gender_agreement").

    Returns:
        tuple: (filenames: list[str], corrects: list[int])

    Raises:
        FileNotFoundError: if csv_path does not exist.
        ValueError: if required columns ('filename' and 'correct') are missing.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    filenames = []
    speakers = []
    with csv_path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        if 'filename' not in headers or 'voice' not in headers:
            raise ValueError("CSV must contain 'filename' and 'voice' columns.")
        for row in reader:
            speaker = (row.get('voice') or '').strip()
            if speaker in ["A", "C", "D", "F"]:
                filenames.append(row['filename'])
                speakers.append(speaker)
    return filenames, speakers

# --- robust parser for the protocol lines ---

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)



def setup_sblimp(disco_gp = None, wrapped_model = None, feature_extractor = None):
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
    ds_split_ratios = getattr(cfg, "ds_split_ratios", (0.8, 0.1, 0.1))
    target_sr = getattr(cfg, "target_sr", 16000)
    num_workers = getattr(cfg, "num_workers", 2)
    num_data = getattr(cfg, "num_data", 10000)

    # if cfg is None:
    #     num_data = 1000

    # 1) build HF-style dataset listing audio paths / labels

    ds_num = load_sblimp_by_task(cfg)
    if num_data is not None:
        ds_num = sample_dataset_stratified(ds_num, num_data)

    # print(f"Number of data used: {num_data}")
    print(f"Number of data used: {len(ds_num)}")
    if wrapped_model is None:
        return make_dataloaders_no_wrap(
            ds_num,
            feature_extractor,
            batch_size=batch_size,
            ds_split_ratios=ds_split_ratios,
            target_sr=target_sr,
            num_workers=num_workers,
        )
    return make_dataloaders(
        ds_num,
        wrapped=wrapped_model,
        batch_size=batch_size,
        ds_split_ratios=ds_split_ratios,
        target_sr=target_sr,
        num_workers=num_workers,
    )

def setup_zero_dataset(disco_gp = None, wrapped_model = None, feature_extractor = None):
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
    ds_split_ratios = getattr(cfg, "ds_split_ratios", (0.8, 0.1, 0.1))
    target_sr = getattr(cfg, "target_sr", 16000)
    num_workers = getattr(cfg, "num_workers", 2)
    num_data = getattr(cfg, "num_data", 10000)

    # if cfg is None:
    #     num_data = 1000

    # 1) build HF-style dataset listing audio paths / labels

    ds_num = load_sblimp_by_task(cfg)
    if num_data is not None:
        ds_num = sample_dataset_stratified(ds_num, num_data)

    return ds_num

def load_sblimp_by_task(cfg, data_dir: str = DATA_DIR) -> Dataset:
    task = None
    if cfg is None:
        # task = "animate_subject_passive"
        # task = "sblimp_correctness"
        # task = "anaphor_agreement"
        # task = "argument_structure"

        # task = "sblimp_gender"
        # task = "sblimp_speaker"
        # task = "syntactic_speaker"
        # task = "syntactic_gender"
        # task = "sblimp_voicing"
        # task = "sblimp_constant_classification"
        task = "joint_constant_classification"
        print(f"Default to {task}")
    else:
        task = cfg.task_type

    if task in ["anaphor_gender_agreement", "anaphor_number_agreement", "animate_subject_passive", "animate_subject_trans", "inchoative", "anaphor_agreement", "argument_structure"]:
        gold_dev = "/w/435/cse/noise_wer_correlations/disco_data/syntactic/dev/gold.csv"
        gold_test = "/w/435/cse/noise_wer_correlations/disco_data/syntactic/test/gold.csv"
        dev_fname, labels = load_task_csv(gold_dev, task)
        test_fname, test_label = load_task_csv(gold_dev, task)
        fnames = ["syntactic/dev/" + fname for fname in dev_fname] + ["syntactic/test/" + fname for fname in test_fname]
        labels.extend(test_label)
        return load_data(fnames, labels, task)
    elif task in ["syntactic_speaker", "syntactic_gender"]:
        gold_dev = "/w/435/cse/noise_wer_correlations/disco_data/syntactic/dev/gold.csv"
        # gold_test = "/w/435/cse/noise_wer_correlations/disco_data/lexical/test/gold.csv"
        dev_fname, speakers = load_speaker_csv(gold_dev, task)
        # test_fname, test_speakers = load_speaker_csv(gold_dev, task)
        # fnames = ["lexical/dev/" + fname for fname in dev_fname] + ["lexical/test/" + fname for fname in test_fname]
        # speakers.extend(test_speakers)
        fnames = ["syntactic/dev/" + fname for fname in dev_fname][:10000]
        speakers = speakers[:10000]
        return load_data(fnames, speakers, task)
    elif task in ["sblimp_voicing", "sblimp_constant_classification", "joint_voicing", "joint_constant_classification"]:
        gold_dev = "/w/435/cse/noise_wer_correlations/disco_data/lexical/dev/gold.csv"
        gold_test = "/w/435/cse/noise_wer_correlations/disco_data/lexical/test/gold.csv"
        dev_fname, phones_field = load_first_phone_csv(gold_dev, task)
        # test_fname, test_label = load_lexical_correctness_csv(gold_dev, task)
        # fnames = ["lexical/dev/" + fname for fname in dev_fname] + ["lexical/test/" + fname for fname in test_fname]
        # labels.extend(test_label)
        fnames = ["lexical/dev/" + fname for fname in dev_fname][:50000]
        phones_field = phones_field[:50000]
        return load_data(fnames, phones_field, task)
    elif task in ["sblimp_correctness"]:
        gold_dev = "/w/435/cse/noise_wer_correlations/disco_data/lexical/dev/gold.csv"
        gold_test = "/w/435/cse/noise_wer_correlations/disco_data/lexical/test/gold.csv"
        dev_fname, labels = load_lexical_correctness_csv(gold_dev, task)
        # test_fname, test_label = load_lexical_correctness_csv(gold_dev, task)
        # fnames = ["lexical/dev/" + fname for fname in dev_fname] + ["lexical/test/" + fname for fname in test_fname]
        # labels.extend(test_label)
        fnames = ["lexical/dev/" + fname for fname in dev_fname][:50000]
        labels = labels[:50000]
        return load_data(fnames, labels, task)
    elif task in ["sblimp_speaker", "sblimp_gender", "joint_speaker", "joint_gender"]:
        gold_dev = "/w/435/cse/noise_wer_correlations/disco_data/lexical/dev/gold.csv"
        gold_test = "/w/435/cse/noise_wer_correlations/disco_data/lexical/test/gold.csv"
        dev_fname, speakers = load_speaker_csv(gold_dev, task)
        # test_fname, test_speakers = load_speaker_csv(gold_dev, task)
        # fnames = ["lexical/dev/" + fname for fname in dev_fname] + ["lexical/test/" + fname for fname in test_fname]
        # speakers.extend(test_speakers)
        fnames = ["lexical/dev/" + fname for fname in dev_fname][:50000]
        speakers = speakers[:50000]
        return load_data(fnames, speakers, task)
    else:
         raise ValueError(f"Unknown task type: {cfg.task_type}")


# --- main loader ---
def load_data(
    data_dir: list[str],
    labels: list,
    task: str,
    require_any: bool = True,
    extensions: List[str] = None,
) -> Dataset:
    """
    Return a HuggingFace Dataset with columns: audio_path (str), label (int).
    - data_dir: path to folder containing .wav files (non-recursive).
    - label_extractor: callable(recording_type, speaker_id, vowel_code, consonant_code) -> int label
    - require_any: if True raise ValueError when nothing found, else return empty Dataset.
    - extensions: list of allowed extensions (default ['.wav'])
    """
    print("start loading sBlimp data")
    if extensions is None:
        extensions = [".wav"]

    audio_paths = []
    final_labels = []
    for i in range(len(data_dir)):
        curr_name = DATA_DIR + data_dir[i] + extensions[0]     
        if isinstance(labels[0], str):
            if "speaker" in task:
                if "joint" in task:
                    final_labels.append(20 + speaker_dict[labels[i]])
                else:
                    final_labels.append(speaker_dict[labels[i]])
                audio_paths.append(curr_name)
            elif "gender" in task:
                final_labels.append(gender_dict[labels[i]])
                audio_paths.append(curr_name)
            elif "voicing" in task:
                phone = labels[i]
                if any(code in phone for code in _voiced_codes):
                    final_labels.append(int(voicing_mapping["voiced"]))
                    audio_paths.append(curr_name)
                elif any(code in phone for code in _unvoiced_codes):
                    final_labels.append(int(voicing_mapping["unvoiced"]))
                    audio_paths.append(curr_name)
            elif "constant_classification" in task:
                phone = labels[i]
                if phone in constant_mapping:
                    final_labels.append(constant_mapping[phone])
                    audio_paths.append(curr_name)
        else:
            final_labels.append(labels[i])
            audio_paths.append(curr_name)
    if not audio_paths and require_any:
        raise ValueError(f"No audio files found/parsed in {data_dir}")

    ds = Dataset.from_dict({
        "audio_path": audio_paths,
        "label": final_labels,
    })
    # print(f"Number of samples in dataset: {len(ds)}")
    return ds

def voicing_label_extractor(
    recording_type: str,
    speaker_id: str,
    vowel: Optional[str],
    consonant: Optional[str],
    unknown_label: Optional[int] = None
) -> int:
    """
    Label extractor compatible with load_voicing_data(..., label_extractor=...).
    - Returns 0 for 'voiced' codes and 1 for 'unvoiced' codes (per label_mapping).
    - If consonant is None/empty or not found, raises ValueError unless unknown_label is provided.
    """
    if consonant is None:
        if unknown_label is not None:
            return int(unknown_label)
        raise ValueError(f"No consonant provided for speaker={speaker_id}, file type={recording_type}.")

    c = consonant.lower()

    # check voiced set first (greedy)
    for code in _voiced_codes:
        if code in c:
            return int(label_mapping["voiced"])

    # check unvoiced set
    for code in _unvoiced_codes:
        if code in c:
            return int(label_mapping["unvoiced"])

