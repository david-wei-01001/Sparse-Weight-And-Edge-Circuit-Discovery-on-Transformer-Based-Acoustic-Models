import os
import re
import logging
from typing import Callable, List, Tuple, Optional

from datasets import Dataset
from .utils import make_dataloaders, make_dataloaders_no_wrap, sample_dataset_stratified


gender_map = {"f": 1, "m": 0}
# --- phoneme code lists from mapping ---
# (sorted longest-first to ensure greedy matching of multi-char codes like 'xq', 'xz', etc.)
VOWEL_SET ={
    "xq", "xa", "xw", "xy", "xr", "xe", "xi", "xo", "xu",
    "a", "c", "e", "i", "o", "u",
}

CONSONANT_SET = {
    "xc", "xd", "xg", "xj", "xs", "xt", "xz",
    "b", "d", "f", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t", "v", "w", "y", "z"
}
# CONSONANT_DICT = {
#     "xc": 0, "xd": 1, "xg": 2, "xj": 3, "xs": 4, "xt": 5, "xz": 6,
#     "b": 7, "d": 8, "f": 9, "g": 10, "h": 11, "k": 12, "l": 13, "m": 14, "n": 15, "p": 16, 
#     "r": 17, "s": 18, "t": 19, "v": 20, "w": 21, "y": 22, "z": 23
# }
CONSONANT_DICT = {
    "xc": 3, "xd": 0, "xg": 23, "xj": 8, "xs": 14, "xt": 16, "xz": 7,
    "b": 15, "d": 9, "f": 20, "g": 17, "h": 6, "k": 10, "l": 18, "m": 22, "n": 19, "p": 2, 
    "r": 4, "s": 12, "t": 11, "v": 5, "w": 1, "y": 13, "z": 21
}

VOWEL_DICT ={
    "xq": 0, "xa": 1, "xw": 2, "xy": 3, "xr": 4, "xe": 5, "xi": 6, "xo": 7, "xu": 8,
    "a": 9, "c": 10, "e": 11, "i": 12, "o": 13, "u": 14,
}

SINGLE_VOWELS = {v for v in VOWEL_SET if len(v) == 1}
SINGLE_CONSONANTS = {c for c in CONSONANT_SET if len(c) == 1}

SPEAKER_RE = re.compile(r"^[mf]\d{3}$", re.IGNORECASE)
TYPE_SET = {"s", "p"}

DATA_DIR = "/w/435/cse/noise_wer_correlations/disco_data/articulatory_index/AI_LSCP/isolated_sounds/wav"
voicing_list = {
    "voiced":  {"xc", "f", "h", "k", "p", "s", "xs", "t", "xt"},
    "unvoiced": {"b", "d", "xd", "g", "xj", "l", "m", "n", "xg", "r", "v", "w", "y", "z", "xz"}
}

speaker_dict = {'f101': 0, 'f103': 1, 'f105': 2, 'f106': 3, 'f108': 4, 'f109': 5, 'f113': 6, 'f119': 7, 'm102': 8, 'm104': 9, 'm107': 10, 'm110': 11, 'm111': 12, 'm112': 13, 'm114': 14, 'm115': 15, 'm116': 16, 'm117': 17, 'm118': 18, 'm120': 19}

label_mapping = {"voiced": 0, "unvoiced": 1}

syllable_order_map = {"CV": 1, "VC": 0}

# prepare sorted lists for greedy matching (longest-first)
_voiced_codes = sorted(voicing_list["voiced"], key=len, reverse=True)
_unvoiced_codes = sorted(voicing_list["unvoiced"], key=len, reverse=True)


# --- robust parser for the protocol lines ---

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)



def setup_articulatory_index(disco_gp = None, wrapped_model = None, feature_extractor = None):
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
    num_data = getattr(cfg, "num_data", None)
    class_num = getattr(cfg, "class_num", None)                   
    oversample_train = getattr(cfg, "oversample_train", False)  
    target_pos_frac = getattr(cfg, "target_pos_frac", 0.35)    
    if cfg.task_type == 'consonant_classification':
        oversample_train = True

    # if cfg is None:
    #     num_data = 1000

    # 1) build HF-style dataset listing audio paths / labels

    ds_num = load_data_given_task(cfg)
    if num_data is not None:
        ds_num = sample_dataset_stratified(ds_num, num_data)

    print(f"Number of data used: {num_data}")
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
        class_num=class_num,               
        oversample_train=oversample_train,
        target_pos_frac=target_pos_frac,  
    )

def setup_articulatory_index_dataset(disco_gp = None, wrapped_model = None, feature_extractor = None):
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
    num_data = getattr(cfg, "num_data", None)

    # if cfg is None:
    #     num_data = 1000

    # 1) build HF-style dataset listing audio paths / labels

    ds_num = load_data_given_task(cfg)
    if num_data is not None:
        ds_num = sample_dataset_stratified(ds_num, num_data)
    return ds_num

def load_data_given_task(cfg, data_dir: str = DATA_DIR) -> Dataset:
    task = None
    if cfg is None:
        # task = "vowel_classification"
        # task = "consonant_classification"
        task = "voicing"
        print(f"Default to {task}")
    else:
        task = cfg.task_type

    if task == 'voicing' or task == "joint_voicing":
        print("task voicing")
        return load_data(label_extractor=voicing_label_extractor, data_dir=DATA_DIR, require_any=True)
    elif task == 'gender' or task == "joint_gender":
        print("task gender")
        return load_data(label_extractor=gender_label_extractor, data_dir=DATA_DIR, require_any=True)
    elif task == 'speaker' or task == "joint_speaker":
        print("task speaker")
        return load_data(label_extractor=speaker_label_extractor, data_dir=DATA_DIR, require_any=True)
    elif task == 'consonant_classification' or task == "joint_constant_classification":
        print("task consonant_classification")
        return load_data(label_extractor=consonant_label_extractor, data_dir=DATA_DIR, require_any=True)
    elif task == "vowel_classification":
        print("task vowel_classification")
        return load_data(label_extractor=vowel_label_extractor, data_dir=DATA_DIR, require_any=True)
    elif task == "syllable_order_classification":
        print("task syllable_order_classification")
        return load_data(label_extractor=syllable_order_extractor, data_dir=DATA_DIR, require_any=True)
    else:
         raise ValueError(f"Unknown task type: {cfg.task_type}")



# --- helper parser functions ---
def _split_filename_parts(filename: str) -> Tuple[str, str, str]:
    """
    From a filename (without extension) return (recording_type, speaker_id, syllable_str).
    Supports either order:
      - s_f103_dxu
      - m112_s_xuxz
    Raises ValueError if required pieces cannot be found.
    """
    base = os.path.splitext(os.path.basename(filename))[0]
    parts = base.split("_")
    # filter empty parts (defensive)
    parts = [p for p in parts if p]

    rec_type = None
    speaker = None
    syllable = None

    # identify by pattern
    for p in parts:
        if p in TYPE_SET and rec_type is None:
            rec_type = p
        elif SPEAKER_RE.match(p) and speaker is None:
            speaker = p
        else:
            # treat everything else as potential syllable (there should be one)
            # if multiple 'others' appear, join them (defensive)
            if syllable is None:
                syllable = p
            else:
                syllable = syllable + "_" + p

    if rec_type is None or speaker is None or syllable is None:
        # try alternate heuristic: maybe file has only 2 parts and order is type_syllable with speaker encoded differently
        raise ValueError(f"Could not parse filename into (type, speaker, syllable): '{filename}' (parts={parts})")
    return rec_type, speaker, syllable

def _split_syllable_into_vowel_consonant(syllable: str) -> Tuple[str, str]:
    """
    Return (vowel_code, consonant_code) according to the rules you described.

    Raises ValueError on malformed syllables or if a clear vowel/consonant can't be determined.
    """
    s = syllable.lower()

    if "x" not in s:
        # must be exactly two single-letter codes, one vowel and one consonant (in either order)
        if len(s) != 2:
            raise ValueError(f"Expected 2-letter syllable when no 'x' present, got '{s}'")
        a, b = s[0], s[1]
        a_is_v, b_is_v = a in SINGLE_VOWELS, b in SINGLE_VOWELS
        a_is_c, b_is_c = a in SINGLE_CONSONANTS, b in SINGLE_CONSONANTS

        if a_is_v and b_is_c:
            return (a, b, "VC")
        if b_is_v and a_is_c:
            return (b, a, "CV")
        raise ValueError(f"Cannot determine vowel/consonant in '{s}' (no 'x').")

    # at least one 'x' present
    x_count = s.count("x")

    if x_count == 1:
        # must be length 3, group 'x' with its next char
        if len(s) != 3:
            raise ValueError(f"Expected 3-letter syllable when single 'x' present, got '{s}'")
        i = s.index("x")
        if i == len(s) - 1:
            raise ValueError(f"Found 'x' at end in '{s}' — cannot group with next char.")
        x_code = s[i:i+2]                 # 'x*' code
        other = (s[:i] + s[i+2:])        # leftover single char
        other_idx = 0 if i != 0 else 2

        # decide which is vowel/consonant
        if x_code in VOWEL_SET and other in CONSONANT_SET:
            order = "VC" if i < other_idx else "CV"
            return (x_code, other, order)
        if x_code in CONSONANT_SET and other in VOWEL_SET:
            order = "CV" if i < other_idx else "VC"
            return (other, x_code, order)
        raise ValueError(f"Unable to classify pieces from '{s}': x_code='{x_code}', other='{other}'")

    if x_count == 2:
        # must be length 4, two x-codes each 2-chars long (x_ x_)
        if len(s) != 4:
            raise ValueError(f"Expected 4-letter syllable when two 'x' present, got '{s}'")
        # find first 'x' and second 'x'
        i1 = s.index("x")
        # second x should be at i1+2 (i.e., codes are adjacent) for well-formed strings like 'xuxz'
        i2 = s.index("x", i1+1)
        code1 = s[i1:i1+2]
        code2 = s[i2:i2+2]
        # determine which is vowel
        code1_is_v, code2_is_v = code1 in VOWEL_SET, code2 in VOWEL_SET
        code1_is_c, code2_is_c = code1 in CONSONANT_SET, code2 in CONSONANT_SET

        if code1_is_v and code2_is_c:
            return (code1, code2, "VC")
        if code2_is_v and code1_is_c:
            return (code2, code1, "CV")
        raise ValueError(f"Two 'x' codes in '{s}' do not resolve to vowel+consonant: '{code1}', '{code2}'")

    # more than 2 x's is unexpected
    raise ValueError(f"Unexpected syllable format (more than 2 'x') for '{s}'")

# --- main loader ---
def load_data(
    label_extractor: Callable[[str, str, str, str], int],
    data_dir: str = DATA_DIR,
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
    if extensions is None:
        extensions = [".wav"]

    audio_paths = []
    labels = []

    for fname in sorted(os.listdir(data_dir)):
        if not any(fname.lower().endswith(ext) for ext in extensions):
            continue
        full = os.path.join(data_dir, fname)
        rec_type, speaker_id, syllable = _split_filename_parts(fname)

        vowel_code, consonant_code, order = _split_syllable_into_vowel_consonant(syllable)

        try:
            label = label_extractor(rec_type, speaker_id, vowel_code, consonant_code, order=order)
        except:
            print(f"Error with file: {fname}, {rec_type}, {speaker_id}, {vowel_code}, {consonant_code}")
            raise ValueError

        audio_paths.append(full)
        labels.append(int(label))

    if not audio_paths and require_any:
        raise ValueError(f"No audio files found/parsed in {data_dir}")

    ds = Dataset.from_dict({
        "audio_path": audio_paths,
        "label": labels,
    })
    # print(f"Number of samples in dataset: {len(ds)}")
    return ds


def voicing_label_extractor(
    recording_type: str,
    speaker_id: str,
    vowel: Optional[str],
    consonant: Optional[str],
    order: Optional[str] = None,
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

    # fallback
    if unknown_label is not None:
        return int(unknown_label)
    raise ValueError(f"Consonant '{consonant}' for speaker={speaker_id} not found in voicing map.")


def consonant_label_extractor(
    recording_type: str,
    speaker_id: str,
    vowel: Optional[str],
    consonant: Optional[str],
    order: Optional[str] = None,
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
    return int(CONSONANT_DICT[c])


def vowel_label_extractor(
    recording_type: str,
    speaker_id: str,
    vowel: Optional[str],
    consonant: Optional[str],
    order: Optional[str] = None,
    unknown_label: Optional[int] = None
) -> int:
    """
    Label extractor compatible with load_voicing_data(..., label_extractor=...).
    - Returns 0 for 'voiced' codes and 1 for 'unvoiced' codes (per label_mapping).
    - If consonant is None/empty or not found, raises ValueError unless unknown_label is provided.
    """
    if vowel is None:
        if unknown_label is not None:
            return int(unknown_label)
        raise ValueError(f"No vowel provided for speaker={speaker_id}, file type={recording_type}.")

    v = vowel.lower()

    # check voiced set first (greedy)
    return int(VOWEL_DICT[v])


def gender_label_extractor(
    recording_type: str,
    speaker_id: str,
    vowel: Optional[str],
    consonant: Optional[str],
    order: Optional[str] = None,
    unknown_label: Optional[int] = None
) -> int:
    """
    Label extractor compatible with load_voicing_data(..., label_extractor=...).
    """
    if "f" in speaker_id:
        assert "m" not in speaker_id
        return int(gender_map["f"])
    elif "m" in speaker_id:
        assert "f" not in speaker_id
        return int(gender_map["m"])
    raise ValueError(f"Non-existing gender {speaker_id}")


def speaker_label_extractor(
    recording_type: str,
    speaker_id: str,
    vowel: Optional[str],
    consonant: Optional[str],
    order: Optional[str] = None,
    unknown_label: Optional[int] = None
) -> int:
    """
    Label extractor compatible with load_voicing_data(..., label_extractor=...).
    """
    return speaker_dict[speaker_id]
    
def syllable_order_extractor(
    recording_type: str,
    speaker_id: str,
    vowel: Optional[str],
    consonant: Optional[str],
    order: Optional[str] = None,
    unknown_label: Optional[int] = None
) -> int:
    """
    Binary label: 0 = CV (consonant-vowel), 1 = VC (vowel-consonant).
    """
    if order not in syllable_order_map:
        if unknown_label is not None:
            return int(unknown_label)
        raise ValueError(
            f"Could not determine CV/VC order for speaker={speaker_id}, "
            f"vowel={vowel}, consonant={consonant}, order={order}."
        )
    return syllable_order_map[order]