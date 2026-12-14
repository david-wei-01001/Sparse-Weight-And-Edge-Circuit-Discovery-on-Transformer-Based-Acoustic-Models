import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import json
import tempfile
from typing import Any, Dict, List, Optional
import math

def set_seed(seed: int):
    """Set seed for reproducibility across random, NumPy, and PyTorch (CPU & GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def schedule_epoch_lambda(epoch, lambda_0, max_times=1., min_times=1., 
                          n_epoch_warmup=0, n_epoch_cooldown=0):

    if epoch < n_epoch_warmup:
        return lambda_0  + lambda_0 * (max_times - 1) * epoch / n_epoch_warmup
        
    elif epoch < n_epoch_warmup + n_epoch_cooldown:
        return lambda_0 * max_times - lambda_0 * (max_times - min_times) * (epoch - n_epoch_warmup) / n_epoch_cooldown
        
    else:
        return lambda_0 * min_times



def ensure_dir_for_file(path: str):
    d = os.path.dirname(os.path.abspath(path))
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

def append_jsonl(store_path: str, obj: Dict[str, Any]) -> None:
    """
    Append a JSON object as one line to store_path (JSON Lines).
    Uses flush + fsync to reduce risk of lost writes on crash.
    """
    ensure_dir_for_file(store_path)
    line = json.dumps(obj, ensure_ascii=False)
    # Open in append mode, write line + newline, flush & fsync for durability
    with open(store_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            # Some environments (e.g., certain network filesystems) may not support fsync.
            pass

def read_jsonl(store_path: str) -> List[Dict[str, Any]]:
    """
    Read a JSON Lines file and return list of dicts.
    If the last line is partial/corrupt, it will be skipped rather than causing an exception.
    """
    results = []
    if not os.path.exists(store_path):
        return results
    with open(store_path, "r", encoding="utf-8") as f:
        for i, raw in enumerate(f):
            raw = raw.strip()
            if not raw:
                continue
            try:
                results.append(json.loads(raw))
            except json.JSONDecodeError:
                # Skip malformed line (likely partial write from crash).
                # You could log a warning here if you have logging available.
                # Optionally attempt to salvage by trimming trailing characters, but safer to skip.
                continue
    return results

def atomic_append_json_array(store_path: str, obj: Dict[str, Any]) -> None:
    """
    Alternative: keep the file as a single JSON array.
    This reads the whole file, appends, then writes atomically (temp file + os.replace).
    Safer for correctness (single valid JSON) but less efficient and less append-friendly.
    """
    ensure_dir_for_file(store_path)
    data: List[Any] = []
    if os.path.exists(store_path):
        try:
            with open(store_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if not isinstance(data, list):
                    # unexpected format -- back up and start a fresh list
                    data = []
        except Exception:
            # if corrupted, back up current file and start fresh array
            try:
                backup = store_path + ".broken"
                os.replace(store_path, backup)
            except Exception:
                pass
            data = []

    data.append(obj)

    dirpath = os.path.dirname(os.path.abspath(store_path)) or "."
    fd, tmpname = tempfile.mkstemp(prefix=".tmp_json_", dir=dirpath)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tf:
            json.dump(data, tf, ensure_ascii=False, indent=2)
            tf.flush()
            try:
                os.fsync(tf.fileno())
            except OSError:
                pass
        # Atomic replace
        os.replace(tmpname, store_path)
    finally:
        # If something went wrong and tmp still exists, remove it
        if os.path.exists(tmpname):
            try:
                os.remove(tmpname)
            except OSError:
                pass


def _make_random_like(name, ref_tensor):
    shape = tuple(ref_tensor.shape)
    dtype = ref_tensor.dtype
    device = ref_tensor.device
    lname = name.lower()

    # --- BOOL tensors: generate random mask ---
    if dtype == torch.bool:
        # 50/50 Bernoulli mask
        t = (torch.rand(shape, device=device) < 0.5)
        return t.detach()

    # --- INTEGER tensors: random integers in valid range ---
    if not torch.is_floating_point(ref_tensor):
        if dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
            # Random integer values with small magnitude
            t = torch.randint(low=-2, high=3, size=shape, device=device, dtype=dtype)
        else:
            # Fallback: zeros for exotic dtypes
            t = torch.zeros(shape, device=device, dtype=dtype)
        return t.detach()

    # --- FLOATING tensors: normal initialization logic ---
    t = torch.empty(shape, dtype=dtype, device=device)

    # Heuristic initializers:
    if 'bias' in lname:
        nn.init.zeros_(t)

    elif any(x in lname for x in ('layernorm', 'ln', 'norm', '.ln', 'ln_weight')) or \
         (t.ndim == 1 and ('weight' in lname and ('norm' in lname or 'ln' in lname))):
        nn.init.ones_(t)

    elif 'embedding' in lname or 'embed' in lname or 'token' in lname:
        nn.init.normal_(t, mean=0.0, std=0.02)

    elif 'weight' in lname:
        if t.ndim >= 2:
            nn.init.kaiming_uniform_(t, a=math.sqrt(5))
        else:
            nn.init.normal_(t, mean=0.0, std=0.02)

    else:
        nn.init.normal_(t, mean=0.0, std=0.02)

    return t.detach()


# ---------------------------------------------------------------------------
# 3. Checkpoint I/O
# ---------------------------------------------------------------------------
def convert_hf_hubert_state_dict(hf_state_dict: dict, cfg) -> dict:
    """Convert a HuggingFace HubertModel encoder state_dict into the
    TransformerLens-style block naming used by this model.

    HF HubertEncoderLayer (non-stable / post-LN) forward is:
        resid = x
        attn_out = attention(x)
        x = layer_norm(resid + attn_out)          # -> mapped to ln1
        x = final_layer_norm(x + feed_forward(x))  # -> mapped to ln2

    IMPORTANT: this assumes your custom block implements POST-LN
    (norm applied AFTER the residual add), matching HuBERT's actual
    architecture -- NOT the more common pre-LN (GPT-2 style) block
    where ln1/ln2 are applied BEFORE attn/mlp. If your `block.forward`
    is pre-LN, this weight mapping will run without error but will be
    architecturally wrong and you'll get large diffs again. Check your
    block's forward() to confirm before trusting this.
    """
    n_heads = cfg.n_heads          # 12 for hubert-base
    d_model = cfg.d_model          # 768
    d_head = cfg.d_head            # 64
    n_layers = cfg.n_layers

    new_sd = {}

    for l in range(n_layers):
        hf_prefix = f"encoder.layers.{l}."
        tl_prefix = f"blocks.{l}."

        # --- Attention: Q, K, V ---
        for hf_name, tl_name in [("q_proj", "W_Q"), ("k_proj", "W_K"), ("v_proj", "W_V")]:
            w = hf_state_dict[hf_prefix + f"attention.{hf_name}.weight"]  # (n_heads*d_head, d_model)
            b = hf_state_dict[hf_prefix + f"attention.{hf_name}.bias"]    # (n_heads*d_head,)

            w = w.reshape(n_heads, d_head, d_model).transpose(1, 2).contiguous()  # (n_heads, d_model, d_head)
            b = b.reshape(n_heads, d_head).contiguous()                          # (n_heads, d_head)

            new_sd[tl_prefix + f"attn.{tl_name}"] = w
            new_sd[tl_prefix + f"attn.b_{tl_name[-1]}"] = b

        # --- Attention: output projection ---
        w_o = hf_state_dict[hf_prefix + "attention.out_proj.weight"]  # (d_model, n_heads*d_head)
        b_o = hf_state_dict[hf_prefix + "attention.out_proj.bias"]    # (d_model,)

        w_o = w_o.reshape(d_model, n_heads, d_head).permute(1, 2, 0).contiguous()  # (n_heads, d_head, d_model)

        new_sd[tl_prefix + "attn.W_O"] = w_o
        new_sd[tl_prefix + "attn.b_O"] = b_o.contiguous()

        # --- LayerNorms ---
        # ln1 <- layer_norm (post-attention), ln2 <- final_layer_norm (post-FF)
        new_sd[tl_prefix + "ln1.w"] = hf_state_dict[hf_prefix + "layer_norm.weight"]
        new_sd[tl_prefix + "ln1.b"] = hf_state_dict[hf_prefix + "layer_norm.bias"]
        new_sd[tl_prefix + "ln2.w"] = hf_state_dict[hf_prefix + "final_layer_norm.weight"]
        new_sd[tl_prefix + "ln2.b"] = hf_state_dict[hf_prefix + "final_layer_norm.bias"]

        # --- MLP ---
        w_in = hf_state_dict[hf_prefix + "feed_forward.intermediate_dense.weight"]  # (d_mlp, d_model)
        b_in = hf_state_dict[hf_prefix + "feed_forward.intermediate_dense.bias"]    # (d_mlp,)
        w_out = hf_state_dict[hf_prefix + "feed_forward.output_dense.weight"]       # (d_model, d_mlp)
        b_out = hf_state_dict[hf_prefix + "feed_forward.output_dense.bias"]         # (d_model,)

        new_sd[tl_prefix + "mlp.W_in"] = w_in.T.contiguous()   # (d_model, d_mlp)
        new_sd[tl_prefix + "mlp.b_in"] = b_in.contiguous()
        new_sd[tl_prefix + "mlp.W_out"] = w_out.T.contiguous()  # (d_mlp, d_model)
        new_sd[tl_prefix + "mlp.b_out"] = b_out.contiguous()

    return new_sd

def _unpack_batch(batch):
    """Adapt this to your actual collate/dataset output."""
    if isinstance(batch, dict):
        return batch["tokens"], batch.get("pad_mask"), batch["labels"]
    tokens, padding_mask, labels = batch
    return tokens, padding_mask, labels

def _mean_pool(encoder_out: torch.Tensor) -> torch.Tensor:
        """encoder_out: (B, T, D) -> (B, D) via adaptive avg pool over time."""
        return F.adaptive_avg_pool1d(encoder_out.transpose(1, 2), 1).squeeze(-1)

def _split_half_pool(
    encoder_out: torch.Tensor,
    padding_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    encoder_out: (B, T, D)
    padding_mask: (B, T) with 1 = valid, 0 = pad (adjust polarity if yours is inverted!)
    Returns (B, 2*D): concat[mean(first half of valid frames), mean(second half of valid frames)]
    """
    B, T, D = encoder_out.shape
    device = encoder_out.device

    if padding_mask is None:
        valid_len = torch.full((B,), T, device=device, dtype=torch.long)
        mask = torch.ones(B, T, device=device, dtype=torch.bool)
    else:
        mask = padding_mask.bool()          # (B, T), True = valid
        valid_len = mask.sum(dim=1).clamp(min=1)  # (B,)

    half_len = (valid_len // 2).clamp(min=1)  # (B,)

    # position index per batch row: 0..T-1
    pos = torch.arange(T, device=device).unsqueeze(0).expand(B, T)  # (B, T)

    first_mask = mask & (pos < half_len.unsqueeze(1))
    second_mask = mask & (pos >= half_len.unsqueeze(1))

    def masked_mean(x, m):
        m = m.unsqueeze(-1).type_as(x)           # (B, T, 1)
        summed = (x * m).sum(dim=1)              # (B, D)
        count = m.sum(dim=1).clamp(min=1e-6)     # (B, 1)
        return summed / count

    first_half = masked_mean(encoder_out, first_mask)
    second_half = masked_mean(encoder_out, second_mask)

    return torch.cat([first_half, second_half], dim=-1)  # (B, 2D)