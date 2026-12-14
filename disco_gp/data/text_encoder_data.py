# blimp_loader.py
from typing import Optional, Union, Dict, Any
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, PreTrainedTokenizer
import os
import random

from .utils import make_text_dataloaders, merge_hf_datasets, sample_dataset_stratified
from .ioi_dataset import IOIGeneratorDataset


anaphor_labels = {"good": 1, "bad": 0}
IOI_map = {"IO": 1, "S": 0}


def setup_encoder_data(disco_gp):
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
    cfg = disco_gp.cfg

    batch_size = getattr(cfg, "batch_size", 32)
    ds_split_ratios = getattr(cfg, "ds_split_ratios", (0.8, 0.1, 0.1))
    num_workers = getattr(cfg, "num_workers", 2)
    num_data = getattr(cfg, "num_data", 1000)

    if disco_gp.cfg.task_type == 'ioi':
        ds_num = setup_ioi_dataset(disco_gp)
    elif disco_gp.cfg.task_type == 'blimp_binary':
        ds_num = load_blimp_binary(disco_gp)
    elif disco_gp.cfg.task_type == 'blimp_many':
        ds_lst = []
        for paradigm in disco_gp.cfg.paradigms:
            ds_lst.append(load_blimp_binary(disco_gp, paradigm))
        ds_num = merge_hf_datasets(ds_lst)
    # elif disco_gp.cfg.task_type == 'pararel':
    #     return setup_pararel(disco_gp)
    else:
        raise ValueError(f"Unknown task type: {cfg.task_type}")

    if num_data is not None:
        ds_num = sample_dataset_stratified(ds_num, num_data)

    print(f"Number of data used: {num_data}")

    return make_text_dataloaders(
        ds_num,
        batch_size=batch_size,
        ds_split_ratios=ds_split_ratios,
        num_workers=num_workers,
    )


def load_blimp_binary(
    disco_gp = None,
    paradigm: str = None,
    tokenizer: Optional[Union[PreTrainedTokenizer, str]] = "bert-base-uncased",
    trim_final_period: bool = True,
    require_any: bool = True,
) -> Dataset:
    """
    Download a BLiMP paradigm and return a HuggingFace Dataset framed as a
    binary classification corpus.

    Each BLiMP minimal pair (sentence_good, sentence_bad) becomes TWO examples:
      - example A: text = sentence_good    label = 1   sentence_type = "good"
      - example B: text = sentence_bad     label = 0   sentence_type = "bad"

    Tokenization is performed here and stored as fields:
      - input_ids, attention_mask, (token_type_ids if provided by tokenizer)

    Args:
      paradigm: name of BLiMP paradigm to load (e.g., "anaphor_gender_agreement").
      tokenizer: either a HuggingFace tokenizer instance, or a model name string
                 to load with AutoTokenizer. Default "bert-base-uncased".
      trim_final_period: if True, strip a trailing '.' from each sentence (mirrors earlier GPT2 code).
      require_any: if True, raise ValueError when no examples are found; else return empty Dataset.
      tokenizer_kwargs: dict passed to tokenizer(...) (e.g., {"padding": True, "truncation": True}).
                       Note: this function will set sensible defaults if not provided.

    Returns:
      A HuggingFace Dataset with columns:
        - text (str), label (int: 0=bad, 1=good), pair_id (str/int if available),
          sentence_type ("good" or "bad"),
          input_ids (List[int]), attention_mask (List[int]), token_type_ids (optional).
    """
    # --- load HF BLiMP dataset ---
    if paradigm is None:
        paradigm = disco_gp.cfg.paradigm
    blimp = load_dataset("blimp", paradigm)
    # BLiMP convention: examples usually live in 'train' split
    split = "train" if "train" in blimp else list(blimp.keys())[0]
    rows = blimp[split]

    # --- tokenizer setup ---
    if disco_gp:
        tokenizer = disco_gp.tokenizer
    elif isinstance(tokenizer, str):
        tokenizer = AutoTokenizer.from_pretrained(tokenizer)
    elif tokenizer is None:
        raise ValueError("tokenizer must be provided either as instance or tokenizer_name string")

    texts, labels, pair_ids, sentence_types = [], [], [], []

    def _maybe_strip(s: str) -> str:
        s = s.rstrip()
        if trim_final_period and s.endswith('.'):
            return s[:-1]
        return s

    for idx, row in enumerate(rows):
        # read sentences
        sg = row.get("sentence_good", None)
        sb = row.get("sentence_bad", None)
        if sg is None or sb is None:
            # skip malformed rows
            continue

        sg_proc = _maybe_strip(sg)
        sb_proc = _maybe_strip(sb)

        pid = row.get("pair_id", row.get("pair_id", None))
        # use idx as fallback identifier so pair linkage is preserved
        if pid is None:
            pid = idx

        # append good (label 1)
        texts.append(sg_proc)
        labels.append(anaphor_labels["good"])
        pair_ids.append(pid)
        sentence_types.append("good")

        # append bad (label 0)
        texts.append(sb_proc)
        labels.append(anaphor_labels["bad"])
        pair_ids.append(pid)
        sentence_types.append("bad")

    if len(texts) == 0:
        if require_any:
            raise ValueError(f"No examples parsed for BLiMP paradigm '{paradigm}'.")
        else:
            return Dataset.from_dict({"text": [], "label": [], "pair_id": [], "sentence_type": []})

    # --- tokenize all texts at once ---
    tokenized = tokenizer(texts, return_attention_mask=True, add_special_tokens=True, padding=True, return_tensors='pt')
    
    data_dict = {
        "text": texts,
        "label": labels,
        "pair_id": pair_ids,
        "sentence_type": sentence_types,
        "input_ids": tokenized["input_ids"],
        "pad_mask": tokenized["attention_mask"],
        'seq_lens': tokenized["attention_mask"].sum(-1),

    }
    # include token_type_ids if tokenizer provides them (some tokenizers may not)
    if "token_type_ids" in tokenized:
        data_dict["token_type_ids"] = tokenized["token_type_ids"]

    hf_ds = Dataset.from_dict(data_dict)
    return hf_ds
    

def setup_ioi_dataset(disco_gp, tokenizer: Optional[Union[PreTrainedTokenizer, str]] = "bert-base-uncased", seed=42):
    """
    Convert IOI prompts to a dataset of single (prompt, candidate, label) examples
    where `candidate` is randomly chosen to be either the IO (label=1) or the S (label=0).

    Returns an HF Dataset with fields:
      - 'prompt'   : str, truncated prompt text
      - 'candidate': str, the chosen candidate (prefixed with a space)
      - 'label'    : int, 1 if candidate == IO else 0

    For backward compatibility this also preserves:
      - 'targets'  : tuple (IO, S)
      - 'input_ids' and 'seq_lens' tokenized with disco_gp.tokenizer (useful for GPT experiments)

    Also attaches ds.label_map = {"IO": 1, "S": 0}.
    """
    rnd = random.Random(seed if seed is not None else getattr(disco_gp.cfg, "seed", None))

    if disco_gp:
        tokenizer = disco_gp.tokenizer
    elif isinstance(tokenizer, str):
        tokenizer = AutoTokenizer.from_pretrained(tokenizer)
    elif tokenizer is None:
        raise ValueError("tokenizer must be provided either as instance or tokenizer_name string")
    
    ioi_prompts = IOIGeneratorDataset(
        prompt_type="ABBA",
        N=disco_gp.cfg.n_ioi_data,
        tokenizer=disco_gp.tokenizer,
    ).ioi_prompts

    prompts = []
    targets = []
    candidates = []
    labels = []

    for item in ioi_prompts:
        prompt_full = item['text']
        # Keep everything up to the last space before the IO token (so model predicts IO)
        prompt = prompt_full[:prompt_full.rfind(' ' + item['IO'])]
        prompts.append(prompt)
        targets.append((item['IO'], item['S']))

        # Randomly choose one candidate per prompt to avoid doubling examples
        choose_io = rnd.choice([True, False])
        if choose_io:
            candidate = ' ' + item['IO']
            label = IOI_map['IO']
        else:
            candidate = ' ' + item['S']
            label = IOI_map['S']

        candidates.append(candidate)
        labels.append(label)

    data_dict = {
        'prompt': prompts,
        'targets': targets,       # keep original pair for reference if useful
        'candidate': candidates,  # textual candidate (for BERT sentence-pair)
        'label': labels,          # binary label: 1 for IO, 0 for S
    }

    # Keep GPT-style pre-tokenization for backward compatibility (optional for BERT path)
    tokenized = tokenizer(prompts, return_attention_mask=True, add_special_tokens=True, padding=True, return_tensors='pt')
    data_dict['input_ids'] = tokenized['input_ids']
    data_dict['seq_lens'] = tokenized['attention_mask'].sum(-1)
    data_dict["pad_mask"] = tokenized["attention_mask"],
    ds = Dataset.from_dict(data_dict)

    return ds
