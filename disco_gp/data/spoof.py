import os
import glob
from pathlib import Path
from typing import List, Tuple, Optional
import re
import logging

# from collections import Counter
from datasets import Dataset

from .utils import make_dataloaders, make_dataloaders_no_wrap, sample_dataset_stratified

LABEL_MAP = {"bonafide": 0, "spoof": 1}
DATA_DIR = "/w/435/cse/noise_wer_correlations/disco_data/LA"

# Map splits to audio folders
AUDIO_SPLITS = {
    "train": "ASVspoof2019_LA_train",
    "dev": "ASVspoof2019_LA_dev",
    "eval": "ASVspoof2019_LA_eval",
}

# --- robust parser for the protocol lines ---
LA_ID_REGEX = re.compile(r"LA_[A-Z]_[0-9]+", flags=re.I)  # matches LA_T_123 etc

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)



def setup_spoof(disco_gp = None, wrapped_model = None, feature_extractor = None):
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
    if cfg is None:
        print("no config passed")
        assert wrapped_model is None
        assert feature_extractor is not None

    data_dir = DATA_DIR
    batch_size = getattr(cfg, "batch_size", 16)
    ds_split_ratios = getattr(cfg, "ds_split_ratios", (0.8, 0.1, 0.1))
    target_sr = getattr(cfg, "target_sr", 16000)
    num_workers = getattr(cfg, "num_workers", 2)
    num_data = getattr(cfg, "num_data", 1000)

    if cfg is None:
        num_data = 1000

    # 1) build HF-style dataset listing audio paths / labels
    print("Using spoof data")
    ds_num = load_spoof_data(data_dir)
    if num_data is not None:
        ds_num = sample_dataset_stratified(ds_num, num_data)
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

# --- helper: list protocol files and guess split by name ---
def _find_cm_protocol_files(cm_proto_dir: str) -> List[Tuple[str, str]]:
    """Return list of (proto_path, split_hint)"""
    files = glob.glob(os.path.join(cm_proto_dir, "*.txt"))
    pairs = []
    for f in sorted(files):
        name = os.path.basename(f).lower()
        if "train" in name or ".trn" in name:
            pairs.append((f, "train"))
        elif "dev" in name or ".dev" in name:
            pairs.append((f, "dev"))
        elif "eval" in name or ".eval" in name:
            pairs.append((f, "eval"))
        else:
            # fallback: keep but mark unknown
            pairs.append((f, "unknown"))
    return pairs

def _parse_cm_protocol(path: str, split_hint: str) -> List[Tuple[str, int, str]]:
    """
    Return list of tuples (file_id, label_int, split_hint).
    Robustly finds the token that looks like the file/utterance id (e.g. LA_T_1000137)
    and the token that is the label (bonafide/spoof).
    """
    rows = []
    with open(path, "r", errors="ignore") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            parts = ln.split()
            # find label token
            label_idx = None
            for i, p in enumerate(parts):
                if p.lower() in LABEL_MAP:
                    label_idx = i
                    break
            if label_idx is None:
                # no known label in this line -> skip
                continue
            label_token = parts[label_idx].lower()
            label_int = LABEL_MAP[label_token]

            # find the best candidate token for file_id:
            file_token = None
            # 1) any token matching LA_*_\d+ regex
            for p in parts:
                if LA_ID_REGEX.search(p):
                    file_token = p
                    break
            # 2) fallback: token immediately before label (common layout)
            if file_token is None and label_idx >= 1:
                file_token = parts[label_idx - 1]
            # 3) fallback: second token (many protocols have index speaker file)
            if file_token is None and len(parts) >= 3:
                file_token = parts[2]
            # 4) last resort: first token
            if file_token is None and parts:
                file_token = parts[0]

            # normalize: basename + strip extension
            file_id = os.path.splitext(os.path.basename(file_token))[0]
            rows.append((file_id, label_int, split_hint))
    return rows

# --- flexible audio file lookup ---
def _find_audio_for_id(audio_root: str, file_id: str) -> Optional[str]:
    """
    Try to locate an audio file for `file_id` inside audio_root.
    Will look in flac/ and root and fall back to recursive glob.
    """
    base = os.path.splitext(os.path.basename(file_id))[0]

    # search priority locations / extensions
    exts = ("flac", "wav", "mp3", "m4a")
    subpaths = [os.path.join(audio_root, "flac"), audio_root]

    for sub in subpaths:
        for ext in exts:
            cand = os.path.join(sub, f"{base}.{ext}")
            if os.path.exists(cand):
                return cand

    # last resort - recursive glob for anything starting with base
    pattern = os.path.join(audio_root, "**", f"{base}.*")
    matches = glob.glob(pattern, recursive=True)
    if matches:
        return matches[0]
    return None

# --- main loader ---
def load_spoof_data(data_dir: str = DATA_DIR, require_any: bool = True) -> Dataset:
    """
    Load ASVspoof2019 LA protocol files and return a HuggingFace Dataset
    with columns: audio_path (str), label (int), file_id (str), orig_split (str).
    - require_any: if True raise error when nothing found, else return empty Dataset.
    """
    cm_proto_dir = os.path.join(data_dir, "ASVspoof2019_LA_cm_protocols")
    if not os.path.exists(cm_proto_dir):
        raise FileNotFoundError(f"protocol dir not found: {cm_proto_dir!s}")

    proto_files = _find_cm_protocol_files(cm_proto_dir)
    # logger.info("Protocol files found: %d", len(proto_files))
    # for p, s in proto_files:
    #     logger.info("  %s -> %s", p, s)

    audio_paths, labels, file_ids, splits = [], [], [], []
    missing = 0
    for proto_path, split_hint in proto_files:
        parsed = _parse_cm_protocol(proto_path, split_hint)
        # logger.info("Parsed %d entries from %s", len(parsed), os.path.basename(proto_path))
        for file_id, lbl, split in parsed:
            # map split token to actual folder; if mapping fails, use split as-is
            audio_root = os.path.join(data_dir, AUDIO_SPLITS.get(split, split))
            audio_path = _find_audio_for_id(audio_root, file_id)
            if audio_path is None:
                missing += 1
                # optional: uncomment next line to debug which ids are missing
                # logger.debug("Missing audio for %s under %s", file_id, audio_root)
                continue
            audio_paths.append(audio_path)
            labels.append(lbl)
            file_ids.append(file_id)
            splits.append(split)

    # logger.info("Total found audio: %d (missing %d entries)", len(audio_paths), missing)
    if len(audio_paths) == 0 and require_any:
        raise ValueError(
            "No audio files matched protocol entries. "
            f"Checked {len(proto_files)} protocol files in {cm_proto_dir}."
        )

    ds = Dataset.from_dict({
        "audio_path": audio_paths,
        "label": labels,
        "file_id": file_ids,
        "orig_split": splits
    })

    # quick sanity prints
    # counts = Counter(ds["orig_split"])
    # logger.info("Examples per split: %s", dict(counts))
    # show a few examples
    # for i in range(min(5, len(ds))):
    #     logger.info("Example %d: %s -> %s (label=%d)", i, ds[i]["file_id"], ds[i]["audio_path"], ds[i]["label"])

    return ds