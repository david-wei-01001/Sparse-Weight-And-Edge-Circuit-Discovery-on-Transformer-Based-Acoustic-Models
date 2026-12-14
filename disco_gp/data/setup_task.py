"""
Utilities to set up different evaluation/training tasks for DiscoGP.

Supported tasks
---
- IOI (Indirect Object Identification)
- BLiMP (Minimal pair grammaticality)
- PARArel (relational probing)

This module converts raw datasets into HuggingFace `Dataset`s and then into
PyTorch `DataLoader`s for train/eval/test splits according to configuration.
It also provides helper routines for tokenization and for filtering PARArel
examples to those the base model can already answer (so intervention analyses
aren't dominated by unanswerable cases).
"""

import json
from argparse import Namespace
import re

from .ioi_dataset import IOIGeneratorDataset

import torch
from datasets import Dataset, load_dataset
from torch.utils.data import DataLoader

PARAREL_RELS = [
    'P103', 'P127', 'P136', 'P138', 'P140', 'P159', 'P176', 'P19', 'P20', 'P264',
    'P279', 'P30', 'P364', 'P37', 'P407', 'P413', 'P449', 'P495', 'P740', 'P1376', 'P36'
]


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


def setup_task(disco_gp):
    """Dispatch to a specific task setup based on `disco_gp.cfg.task_type`.

    Expected values: {'ioi', 'blimp', 'pararel'}.
    Returns a Namespace with three DataLoaders: train, eval, test.
    """
    if disco_gp.cfg.task_type == 'ioi':
        return setup_ioi(disco_gp)
    elif disco_gp.cfg.task_type == 'blimp':
        return setup_blimp(disco_gp)
    elif disco_gp.cfg.task_type == 'pararel':
        return setup_pararel(disco_gp)
    else:
        raise ValueError(f"Unknown task type: {disco_gp.cfg.task_type}")


def setup_blimp(disco_gp):
    """Prepare BLiMP minimal-pair data as next-token prediction prompts.

    For each BLiMP example we find the longest common prefix between the
    `sentence_good` and `sentence_bad`, then use that as the prompt and treat the
    immediately following tokens as the contrasting targets.
    """
    task = disco_gp.cfg.paradigm
    prompts, targets, targets_good, targets_bad = [], [], [], []

    # Load a specific BLiMP paradigm (e.g., 'anaphor_gender_agreement')
    blimp_ds = load_dataset('blimp', task)
    for row in blimp_ds['train']:
        # Drop trailing period to avoid creating a separate token for '.'
        sg, sb = row['sentence_good'][:-1].split(), row['sentence_bad'][:-1].split()

        combined = []  # longest common prefix accumulator
        target_good, target_bad = None, None
        has_got_full_prefix = False
        for i, (tg, tb) in enumerate(zip(sg, sb)):
            if tg == tb:
                combined.append(tg)
            else:
                # Divergence point: tokens to be predicted
                has_got_full_prefix = True
                target_good, target_bad = tg, tb

            # Until divergence, we keep extending the prefix
            if not has_got_full_prefix:
                continue

        # Construct prompt from common prefix; targets are the next tokens.
        sent = ' '.join(combined)
        prompts.append(sent)
        targets_good.append(' ' + target_good)
        targets_bad.append(' ' + target_bad)
        targets.append((target_good, target_bad))

    # Build a dictionary suitable for a HF Dataset
    data_dict = {}
    data_dict['prompt'] = prompts
    data_dict['targets'] = targets  # for convenience/debugging

    # Tokenize prompts; keep input_ids and per-sequence lengths
    tokenized = disco_gp.tokenizer(prompts, return_tensors='pt', padding=True)
    data_dict['input_ids'] = tokenized['input_ids']
    data_dict['seq_lens'] = tokenized['attention_mask'].sum(-1)

    # For next-token evaluation we only need the ID of the *first* token in the target strings
    # (which begin with a leading space to trigger correct tokenization boundaries).
    first_token_idx = 0

    data_dict['target good'] = [
        token_ids[first_token_idx] for token_ids in
        disco_gp.tokenizer(targets_good, add_special_tokens=False)['input_ids']
    ]
    data_dict['target bad'] = [
        token_ids[first_token_idx] for token_ids in
        disco_gp.tokenizer(targets_bad, add_special_tokens=False)['input_ids']
    ]

    # Split into train / (dev+test) first, then split latter into dev / test
    dev_test, test_over_dev = split_ratios(disco_gp.cfg.ds_split_ratios)

    ds = Dataset.from_dict(data_dict).train_test_split(dev_test).with_format('torch')
    eval_test_ds = ds['test'].train_test_split(test_over_dev)

    # Build DataLoaders; evaluation loaders are not shuffled.
    train_dl = DataLoader(
        ds['train'],
        batch_size=disco_gp.cfg.batch_size,
    )
    eval_dl = DataLoader(
        eval_test_ds['train'],
        batch_size=disco_gp.cfg.batch_size,
        shuffle=False,
    )
    test_dl = DataLoader(
        eval_test_ds['test'],
        batch_size=disco_gp.cfg.batch_size,
        shuffle=False,
    )

    return Namespace(train=train_dl, eval=eval_dl, test=test_dl)


def setup_ioi(disco_gp):
    """Prepare IOI (ABBA) prompts and corresponding target entities.

    We truncate each full prompt before the last occurrence of the IO token so
    that the model must predict the final name. Targets are (IO, S) pairs.
    """
    ioi_prompts = IOIGeneratorDataset(
        prompt_type="ABBA",
        N=disco_gp.cfg.n_ioi_data,
        tokenizer=disco_gp.tokenizer,
    ).ioi_prompts

    # Create HF dataset and then split into train/dev/test
    dev_test, test_over_dev = split_ratios(disco_gp.cfg.ds_split_ratios)
    ds = setup_ioi_dataset(ioi_prompts, disco_gp).train_test_split(dev_test).with_format('torch')
    eval_test_ds = ds['test'].train_test_split(test_over_dev)

    train_dl = DataLoader(
        ds['train'],
        batch_size=disco_gp.cfg.batch_size,
    )
    eval_dl = DataLoader(
        eval_test_ds['train'],
        batch_size=disco_gp.cfg.batch_size,
        shuffle=False,
    )
    test_dl = DataLoader(
        eval_test_ds['test'],
        batch_size=disco_gp.cfg.batch_size,
        shuffle=False,
    )

    return Namespace(train=train_dl, eval=eval_dl, test=test_dl)


def first_content_token(tokenizer, text: str) -> int:
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) != 1:
        raise ValueError(f"Expected 1 token, got {ids} for {text!r}")
    return ids[0]


def setup_ioi_dataset(ioi_prompts, disco_gp):
    prompts, targets, io_list, s_list = [], [], [], []
    for item in ioi_prompts:
        prompt_full = item["text"]
        prompt = prompt_full[:prompt_full.rfind(" " + item["IO"])]
        prompts.append(prompt)
        targets.append((item["IO"], item["S"]))

        io_list.append(item["IO"])
        s_list.append(item["S"])

    data_dict = {}
    data_dict["prompt"] = prompts
    data_dict["targets"] = targets

    tokenized = disco_gp.tokenizer(prompts, return_tensors="pt", padding=True)
    data_dict["input_ids"] = tokenized["input_ids"]
    data_dict["seq_lens"] = tokenized["attention_mask"].sum(-1)

    data_dict["target good"] = [
        first_content_token(disco_gp.tokenizer, " " + name) for name in io_list
    ]
    data_dict["target bad"] = [
        first_content_token(disco_gp.tokenizer, " " + name) for name in s_list
    ]

    # print(data_dict["target good"][:10])
    # print(data_dict["target bad"][:10])
    # assert False

    ds = Dataset.from_dict(data_dict)
    return ds


def process_pararel_data(disco_gp, ds_dict):
    """Add class indices/vocab for PARArel answers and return a HF Dataset.

    - Tokenizes each answer (without special tokens) and takes the first token id
      as the class label. This assumes single-token answers after a leading space.
    - Stores `answer_idx_vocab` both on `disco_gp` and the returned dataset for later use.
    """
    answer_token_ids = [
        disco_gp.tokenizer(answer, add_special_tokens=False)['input_ids'][0] for answer in ds_dict['answer']
    ]
    # Deduplicate while preserving order via set+sort of numeric ids
    answer_idx_vocab = list(set(answer_token_ids))
    answer_idx_vocab.sort()
    disco_gp.answer_idx_vocab = answer_idx_vocab

    class_idx_list = [answer_idx_vocab.index(x) for x in answer_token_ids]
    ds_dict['answer_idx'] = class_idx_list

    ds = Dataset.from_dict(ds_dict)
    ds.answer_idx_vocab = answer_idx_vocab
    return ds


@torch.no_grad()
def filter_out_unanswerable(disco_gp, ds):
    """Keep only PARArel examples the *base* model answers correctly.

    Rationale
    ---
    For causal analysis/interventions, we often want to avoid examples the base
    model already fails on. This routine runs the current model in eval mode
    (with all masks off) and filters to correct items.

    Side effects
    ---
    - Temporarily turns off weight and edge masks via `disco_gp.turn_off_*` hooks.
    - Attaches `answer_idx_vocab` to the returned dataset for downstream indexing.
    """
    dl = DataLoader(
        ds,
        batch_size=disco_gp.cfg.batch_size,
    )
    # Ensure evaluations reflect the unmodified model
    disco_gp.turn_off_weight_masks()
    disco_gp.turn_off_edge_masks()

    filtered_ds_dict = {
        'prompt': [],
        'answer': [],
        'answer_idx': [],
    }

    for batch in dl:
        bs = torch.arange(len(batch['prompt']))
        batch_input = disco_gp.tokenizer(
            batch['prompt'], return_tensors='pt', padding=True
        ).to(disco_gp.cfg.device)
        lengths = batch_input.attention_mask.sum(dim=1)

        # Forward pass; assume disco_gp(...) returns (logits, *extras)
        logits = disco_gp(batch_input.input_ids)[0]
        # Select the logits at the last context position for each sequence
        # then restrict to the label vocabulary for classification.
        pred_labels = logits[bs, lengths - 1][:, ds.answer_idx_vocab].argmax(-1)
        correctness = (pred_labels.cpu() == batch['answer_idx'])

        for i, correct in enumerate(correctness):
            if correct:
                filtered_ds_dict['prompt'].append(batch['prompt'][i])
                filtered_ds_dict['answer'].append(batch['answer'][i])
                filtered_ds_dict['answer_idx'].append(batch['answer_idx'][i])

    # Cache tokenization for faster later use
    tokenized = disco_gp.tokenizer(filtered_ds_dict['prompt'], return_tensors='pt', padding=True)
    filtered_ds_dict['input_ids'] = tokenized['input_ids']
    filtered_ds_dict['seq_lens'] = tokenized['attention_mask'].sum(-1)

    new_ds = Dataset.from_dict(filtered_ds_dict)
    new_ds.answer_idx_vocab = ds.answer_idx_vocab
    return new_ds


def setup_pararel(disco_gp):
    """Prepare PARArel dataset and DataLoaders.

    Steps
    ---
    1) Load preprocessed PARArel JSON from `disco_gp.cfg.pararel_data_path`.
    2) Select relation IDs from space-separated string `pararel_rel_ids`.
    3) Build (prompt, answer) pairs; answers are prefixed with a leading space.
    4) Convert to HF Dataset with class indices via `process_pararel_data`.
    5) Filter out examples the base model cannot answer via `filter_out_unanswerable`.
    6) Split into train/dev/test and wrap in DataLoaders.
    """

    # 1) Load raw relation data (a dict: rel_id -> list of entries)
    with open(disco_gp.cfg.pararel_data_path) as open_file:
        pararel_rel_data = json.load(open_file)

    # 2) Which relations to include (space-separated in config)
    rel_ids = disco_gp.cfg.pararel_rel_ids.split(' ')

    # Collect all entries across the chosen relations
    data = []
    
    for group in pararel_rel_data:
        for ex in group:
            prompt = ex[0]
            answer = ex[1]
            my_rel_id = ex[2]
            # keep only examples where [MASK] is at the end
            if not re.search(r"\[MASK\]\s*\.?$", prompt):
                continue
            for rel_id in rel_ids:
                if rel_id not in my_rel_id:
                    continue

                data.append([prompt, answer, rel_id])


    # 3) Build prompt/answer fields from the PARArel template entries
    ds_dict = {
        'prompt': [],
        'answer': [],
    }
    for entry in data:
        # entry[0] is usually a (template, answer) pair. Strip the trailing "[MASK] ." variations.
        # prompt = entry[0][0].replace(' [MASK] .', '')
        prompt = entry[0].replace(' [MASK] .', '')
        prompt = prompt.replace(' [MASK].', '')
        assert '[MASK]' not in prompt
        # target = entry[0][1]
        target = entry[1]
        ds_dict['prompt'].append(prompt)
        ds_dict['answer'].append(' ' + target)  # leading space for tokenizer boundary

    # 4) Add class indices and vocab
    ds = process_pararel_data(disco_gp, ds_dict)

    # 5) Only keep examples that the base model can answer correctly
    ds = filter_out_unanswerable(disco_gp, ds)

    # 6) Split and wrap in loaders
    dev_test, test_over_dev = split_ratios(disco_gp.cfg.ds_split_ratios)

    ds = ds.train_test_split(dev_test).with_format('torch')
    eval_test_ds = ds['test'].train_test_split(test_over_dev)

    train_dl = DataLoader(
        ds['train'],
        batch_size=disco_gp.cfg.batch_size,
    )
    eval_dl = DataLoader(
        eval_test_ds['train'],
        batch_size=disco_gp.cfg.batch_size,
        shuffle=False,
    )
    test_dl = DataLoader(
        eval_test_ds['test'],
        batch_size=disco_gp.cfg.batch_size,
        shuffle=False,
    )

    return Namespace(train=train_dl, eval=eval_dl, test=test_dl)


def setup_mmlu(disco_gp):
    """
    Prepare MMLU data as next-token multiple-choice prompts.

    Produces a Namespace-like object with .train, .eval, .test DataLoaders. Each batch will
    contain at least:
      - input_ids: (B, seq_len) padded token ids for the prompt (no answer token)
      - seq_lens: (B,) integer positions (== attention_mask.sum(-1)) where the model will emit
                  the next-token answer (i.e., index of the token to inspect is seq_lens - 1)
      - answer_idx: (B,) integer in [0..C-1] denoting the correct choice index among A,B,C,...
      - (optional) choices_text for debugging

    Side-effect:
      - sets disco_gp.answer_idx_vocab to the list of global vocab ids corresponding to
        the verbalizers " A", " B", " C", ... up to the maximum number of choices found.
    """
    tokenizer = disco_gp.tokenizer  # expects tokenizer already available on disco_gp
    batch_size = disco_gp.cfg.batch_size

    # ensure pad token exists
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Load the MMLU dataset (some wrappers use 'validation' or 'dev')
    full = load_dataset("cais/mmlu", "all")
    # determine split keys
    train_split = "train" if "train" in full else list(full.keys())[0]
    val_split = "validation" if "validation" in full else ("dev" if "dev" in full else None)
    test_split = "test" if "test" in full else None

    # collect splits robustly
    ds_train = full[train_split]
    ds_val = full[val_split] if val_split else None
    ds_test = full[test_split] if test_split else None

    # helper: format single example prompt (zero-shot)
    def format_question(row):
        q = row["question"].strip()
        choices = row["choices"]
        lines = []
        for i, c in enumerate(choices):
            letter = chr(ord("A") + i)
            lines.append(f"{letter}) {c.strip()}")
        return f"Question: {q}\n" + "\n".join(lines) + "\nAnswer:"

    # Build prompts + labels for a given HF split
    def build_split(split_ds):
        prompts = []
        answer_idx = []
        choices_text = []
        max_choices_local = 0
        for row in split_ds:
            prompts.append(format_question(row))
            answer_idx.append(int(row["answer"]))  # MMLU uses 0-based index for gold
            choices_text.append(row["choices"])
            if len(row["choices"]) > max_choices_local:
                max_choices_local = len(row["choices"])
        return prompts, answer_idx, choices_text, max_choices_local

    # build for each available split; also track overall max choices
    train_prompts, train_labels, train_choices, m1 = build_split(ds_train)
    max_choices = m1
    if ds_val:
        val_prompts, val_labels, val_choices, m2 = build_split(ds_val)
        max_choices = max(max_choices, m2)
    else:
        val_prompts, val_labels, val_choices = [], [], []
    if ds_test:
        test_prompts, test_labels, test_choices, m3 = build_split(ds_test)
        max_choices = max(max_choices, m3)
    else:
        test_prompts, test_labels, test_choices = [], [], []

    # Create verbalizer tokens " A", " B", ... up to max_choices
    letter_token_ids = []
    for i in range(max_choices):
        letter = chr(ord("A") + i)
        tok_ids = tokenizer(f" {letter}", add_special_tokens=False)["input_ids"]
        if len(tok_ids[0]) != 1:
            # fallback: use first token and warn (still works but is approximate)
            print(f"[setup_mmlu] warning: verbalizer ' {letter}' tokenized into >1 token; "
                  "using first token id as proxy.")
        letter_token_ids.append(int(tok_ids[0][0]))

    # store global answer index -> vocab id mapping on disco_gp for use in pruning code
    disco_gp.answer_idx_vocab = letter_token_ids  # list of ints (global vocab ids)

    # tokenize each split (pad to max length within the split)
    def tokenize_and_build(prompts, labels, choices_text):
        if len(prompts) == 0:
            return None
        tokenized = tokenizer(prompts, return_tensors="pt", padding=True)
        input_ids = tokenized["input_ids"]
        attention_mask = tokenized["attention_mask"]
        seq_lens = attention_mask.sum(-1)  # position where next-token will appear == seq_len
        data_dict = {
            "prompt": prompts,               # for debugging / optional
            "input_ids": input_ids,          # torch.Tensor (N, L)
            "seq_lens": seq_lens,            # torch.Tensor (N,)
            "answer_idx": torch.tensor(labels, dtype=torch.long),  # (N,)
            "choices_text": choices_text,
        }
        # convert to HF Dataset then to torch format for DataLoader
        ds = Dataset.from_dict(data_dict).with_format("torch")
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True if ds is not None else False)
        return dl

    train_dl = tokenize_and_build(train_prompts, train_labels, train_choices)
    eval_dl = tokenize_and_build(val_prompts, val_labels, val_choices)
    test_dl = tokenize_and_build(test_prompts, test_labels, test_choices)

    return Namespace(train=train_dl, eval=eval_dl, test=test_dl)

def setup_gsm(
    disco_gp,
    cot_weight: float = 1.0,
    answer_weight: float = 3.0,
    seed: int = 42,
):
    """
    Prepare GSM8K for teacher-forced circuit discovery.

    Each example is formatted as:
        [8-shot few-shot prefix] + Q: <question> + A: <gold answer>

    The returned batch fields include:
        - question
        - answer
        - prompt
        - input_ids
        - attention_mask
        - seq_lens
        - loss_weights

    loss_weights is aligned with next-token prediction:
        loss on position t predicts token t+1
        - prompt/question tokens: 0
        - CoT tokens: cot_weight
        - final answer tokens after '####': answer_weight
    """
    task_ds = load_dataset("openai/gsm8k", "main")
    raw_train = task_ds["train"]

    tokenizer = disco_gp.tokenizer
    fewshot = FEWSHOT.strip()

    def build_prompt(question: str) -> str:
        question = question.strip()
        return f"{fewshot}\n\nQ: {question}\nA: "

    def tok_len(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    questions = []
    answers = []
    prompts = []
    prompt_lens = []
    reasoning_end_lens = []

    # Build text first, then tokenize in one batch.
    for row in raw_train:
        q = row["question"].strip()
        a = row["answer"].strip()

        prompt_text = build_prompt(q)

        # Split answer into reasoning vs final answer if possible.
        # GSM8K answers usually contain a final "#### <number>" segment.
        if "####" in a:
            reasoning_text, _final_text = a.split("####", 1)
            reasoning_text = reasoning_text.rstrip()
            reasoning_end_text = prompt_text + reasoning_text
            reasoning_end_len = tok_len(reasoning_end_text)
        else:
            # Fallback: if no delimiter is present, treat all answer tokens as answer tokens.
            reasoning_end_len = tok_len(prompt_text)

        questions.append(q)
        answers.append(a)
        prompts.append(prompt_text)
        prompt_lens.append(tok_len(prompt_text))
        reasoning_end_lens.append(reasoning_end_len)

    full_texts = [p + a for p, a in zip(prompts, answers)]
    tokenized = tokenizer(
        full_texts,
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
    )

    input_ids = tokenized["input_ids"]          # [B, T]
    attention_mask = tokenized["attention_mask"]  # [B, T]
    seq_lens = attention_mask.sum(dim=-1)       # [B]

    batch_size, max_len = input_ids.shape
    loss_weights = torch.zeros((batch_size, max_len), dtype=torch.float32)

    # Next-token alignment:
    # token at position t predicts token at position t+1.
    # If prompt length is p, then position p-1 predicts the first answer token.
    for i in range(batch_size):
        p = int(prompt_lens[i])
        r = int(reasoning_end_lens[i])
        L = int(seq_lens[i].item())

        # Only positions [0, L-2] contribute to next-token prediction.
        # Prompt positions are masked to 0.
        cot_start = max(p - 1, 0)
        cot_end = max(r - 1, cot_start)

        # CoT region: predict reasoning tokens
        if cot_start < cot_end:
            loss_weights[i, cot_start:cot_end] = cot_weight

        # Final-answer region: predict tokens beginning at "####"
        if cot_end < L - 1:
            loss_weights[i, cot_end:L - 1] = answer_weight

    data_dict = {
        "question": questions,
        "answer": answers,
        "prompt": prompts,
        "input_ids": input_ids.tolist(),
        "attention_mask": attention_mask.tolist(),
        "seq_lens": seq_lens.tolist(),
        "loss_weights": loss_weights.tolist(),
        "prompt_lens": prompt_lens,
        "reasoning_end_lens": reasoning_end_lens,
    }

    # Keep the same split style as your BLiMP setup.
    dev_test, test_over_dev = split_ratios(disco_gp.cfg.ds_split_ratios)

    ds = Dataset.from_dict(data_dict).train_test_split(dev_test, seed=seed).with_format("torch")
    eval_test_ds = ds["test"].train_test_split(test_over_dev, seed=seed)

    train_dl = DataLoader(
        ds["train"],
        batch_size=disco_gp.cfg.batch_size,
        shuffle=True,
    )
    eval_dl = DataLoader(
        eval_test_ds["train"],
        batch_size=disco_gp.cfg.batch_size,
        shuffle=False,
    )
    test_dl = DataLoader(
        eval_test_ds["test"],
        batch_size=disco_gp.cfg.batch_size,
        shuffle=False,
    )

    return Namespace(train=train_dl, eval=eval_dl, test=test_dl)