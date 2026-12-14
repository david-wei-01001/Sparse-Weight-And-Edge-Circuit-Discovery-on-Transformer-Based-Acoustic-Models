"""
DiscoGPTransformer: maskable transformer for sheaf discovery / pruning.

This module wraps a (HookedTransformer-compatible) architecture with two kinds of
learnable masks:
- **Weight masks**: continuous logits per-parameter that are sampled via a
  straight-through Gumbel-sigmoid to 0/1 during forward passes.
- **Edge masks**: continuous logits per edge/node whose samples gate residual
  contributions across the computational graph (heads/MLP/output).

It provides:
- Utilities to turn masks on/off (optionally deterministically or reversed),
- Sparsity/overlap losses for regularization,
- Evaluation helpers that compare masked vs. original logits,
- A simple pruning loop that optimizes mask logits w.r.t. faithfulness and
  completeness objectives.
"""

from typing import Dict, List, NamedTuple, Optional, Tuple, Union, cast, overload
from typing_extensions import Literal

import os
import gc
from pathlib import Path

from tqdm.auto import tqdm
from pprint import pprint
import wandb

import numpy as np
import math
import logging
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

import einops
from fancy_einsum import einsum

from transformers import AutoModelForCausalLM, AutoTokenizer
from transformer_lens.components import (
    PosEmbed,
    RMSNorm,
    RMSNormPre,
    LayerNorm,
    LayerNormPre,
    Unembed,
    GatedMLP,
    MLP,
    MoE,
    Embed,
)
from transformer_lens import HookedAudioEncoder

# from .modules.transformer_block import DiscoGPTransformerBlock
from .modules.linear_transformer_block import LinearTransformerBlock

from .data import setup_audio_task
from .utils import schedule_epoch_lambda, append_jsonl, _make_random_like
from .configs import Config
from .classification_head import (
    TrainableHead,
    # NullSpaceProjectionHead,
    load_head
)

binary_tasks = ['sblimp_voicing', 'spoof', "voicing", "gender", "anaphor_gender_agreement", "anaphor_number_agreement", "animate_subject_passive", "animate_subject_trans", "inchoative", "anaphor_agreement", "sblimp_correctness", "sblimp_gender", "syntactic_gender", "sblimp_voicing", "joint_voicing", "joint_gender"]
nonbinary_classification = ["speaker", "sblimp_speaker", "syntactic_speaker", "sblimp_constant_classification", "consonant_classification", "joint_constant_classification", "joint_speaker", "vowel_classification", "keyword"]


def gumbel_sigmoid(logits, gs_temp: float = 1.0, eps: float = 1e-10):
    """Sample a Bernoulli-like gate using a straight-through Gumbel-sigmoid.

    - Adds Gumbel noise to `logits`, divides by temperature `gs_temp`, and applies
      `sigmoid`.
    - Uses a straight-through estimator (round at 0.5 but keep gradients).
    """
    # Draw two uniforms to create a (differenced) Gumbel noise sample
    uniform = logits.new_empty([2] + list(logits.shape)).uniform_(0, 1)
    noise = -((uniform[1] + eps).log() / (uniform[0] + eps).log() + eps).log()

    # Relaxed sample
    res = torch.sigmoid((logits + noise) / gs_temp)

    # Straight-through: hard threshold in forward, identity in backward
    res = ((res > 0.5).type_as(res) - res).detach() + res
    return res


def map_key_name(src_key):
    # cleaner, extensible mapping with pattern groups and fallbacks
    m = re.match(r"^encoder\.layers\.(\d+)\.(.*)$", src_key)
    if m:
        i = int(m.group(1))
        tail = m.group(2)

        # unify name variants for layernorms and attention
        # common tails examples seen across libraries:
        #   layer_norm.weight, layer_norm.bias
        #   layer_norm1.weight, layer_norm1.bias
        #   layer_norm_1.weight, ...
        #   final_layer_norm.weight (sometimes top-level)
        # Attention proj names also differ: q_proj, k_proj, v_proj, out_proj, proj_weight, etc.

        # Attention projections
        if tail in ("attention.k_proj.weight", "attention.k_proj.weight"):
            return f"blocks.{i}.attn.W_K"
        if tail in ("attention.k_proj.bias",):
            return f"blocks.{i}.attn.b_K"
        if tail in ("attention.q_proj.weight",):
            return f"blocks.{i}.attn.W_Q"
        if tail in ("attention.q_proj.bias",):
            return f"blocks.{i}.attn.b_Q"
        if tail in ("attention.v_proj.weight",):
            return f"blocks.{i}.attn.W_V"
        if tail in ("attention.v_proj.bias",):
            return f"blocks.{i}.attn.b_V"
        if tail in ("attention.out_proj.weight", "attention.out.weight", "attention.output_dense.weight"):
            return f"blocks.{i}.attn.W_O"
        if tail in ("attention.out_proj.bias", "attention.out.bias", "attention.output_dense.bias"):
            return f"blocks.{i}.attn.b_O"

        # MLP / feed-forward
        if tail in ("feed_forward.intermediate_dense.weight", "feed_forward.wi.weight", "mlp.intermediate.weight"):
            return f"blocks.{i}.mlp.W_in"
        if tail in ("feed_forward.intermediate_dense.bias", "feed_forward.wi.bias", "mlp.intermediate.bias"):
            return f"blocks.{i}.mlp.b_in"
        if tail in ("feed_forward.output_dense.weight", "feed_forward.wo.weight", "mlp.output.weight"):
            return f"blocks.{i}.mlp.W_out"
        if tail in ("feed_forward.output_dense.bias", "feed_forward.wo.bias", "mlp.output.bias"):
            return f"blocks.{i}.mlp.b_out"

        # LayerNorm variants (many libs name them slightly differently)
        if re.match(r"^(layer_norm|layer_norm1|layer_norm_1)\.(weight|bias)$", tail):
            return f"blocks.{i}.ln1.{ 'w' if tail.endswith('weight') else 'b' }"
        if re.match(r"^(layer_norm2|layer_norm_2|final_layer_norm|layer_norm2?)\.(weight|bias)$", tail):
            return f"blocks.{i}.ln2.{ 'w' if tail.endswith('weight') else 'b' }"

        # edge-mask / gating logits (if present in source under some name)
        if tail in ("edge_mask_attention_q_logits", "edge_mask_attn_q_logits"):
            return f"blocks.{i}.edge_mask_attention_q_logits"
        if tail in ("edge_mask_attention_k_logits",):
            return f"blocks.{i}.edge_mask_attention_k_logits"
        if tail in ("edge_mask_attention_v_logits",):
            return f"blocks.{i}.edge_mask_attention_v_logits"
        if tail in ("edge_mask_mlp_logits",):
            return f"blocks.{i}.edge_mask_mlp_logits"

        # fallback: straightforward encoder.<rest> -> blocks.<rest>
        return f"blocks.{i}." + tail

    # some keys are top-level like encoder.final_layer_norm or encoder.edge_mask_output_logits
    if src_key.startswith("encoder.final_layer_norm"):
        # If final_layer_norm is global in src, map it to last block's ln2? Try mapping to "edge" name as well.
        return src_key.replace("encoder.final_layer_norm", "final_layer_norm")
    if src_key.startswith("encoder."):
        return src_key.replace("encoder.", "")

    return src_key

# --- loader logic: map, diagnose, fill missing ---
def load_and_map_state(random_state_ckpt, target_state_dict):
    src_sd = random_state_ckpt
    tgt_sd = target_state_dict

    mapped = {}
    not_mapped_src = []
    shape_mismatches = []

    for sk, sv in src_sd.items():
        tk = map_key_name(sk)
        if tk not in tgt_sd:
            not_mapped_src.append(sk)
            continue

        tgt_shape = tgt_sd[tk].shape

        # --- your existing reshape logic ---
        if sv.dim() == 2 and len(tgt_shape) == 3:
            hidden = sv.shape[0]
            num_heads, t1, t2 = tgt_shape
            if sv.numel() == num_heads * t1 * t2:
                if t1 == hidden and hidden == num_heads * t2:
                    mapped[tk] = (
                        sv.view(hidden, num_heads, t2)
                          .permute(1, 0, 2)
                          .contiguous()
                          .clone()
                    )
                    continue
                if t2 == hidden and hidden == num_heads * t1:
                    mapped[tk] = (
                        sv.view(hidden, num_heads, t1)
                          .permute(1, 2, 0)
                          .contiguous()
                          .clone()
                    )
                    continue

        if sv.dim() == 2 and len(tgt_shape) == 2:
            if sv.shape[::-1] == tgt_shape:
                mapped[tk] = sv.t().contiguous().clone()
                continue

        if sv.dim() == 1 and len(tgt_shape) == 2:
            if sv.numel() == tgt_shape[0] * tgt_shape[1]:
                mapped[tk] = sv.view(tgt_shape).contiguous().clone()
                continue

        if tuple(sv.shape) == tuple(tgt_shape):
            mapped[tk] = sv.clone()
            continue

        shape_mismatches.append((sk, tk, sv.shape, tgt_shape))

    print(f"Mapped {len(mapped)} keys")
    print(f"Unmapped src keys: {len(not_mapped_src)}")
    print(f"Shape mismatches: {len(shape_mismatches)}")

    return mapped, not_mapped_src, shape_mismatches



class DiscoGPAudioEncoder(nn.Module):
    """Transformer with learnable weight and edge masks for sheaf (circuit) discovery."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        # Stack of custom blocks that apply/propagate masks internally
        # self.blocks = nn.ModuleList(
        #     [DiscoGPTransformerBlock(self.cfg, block_index) for block_index in range(self.cfg.n_layers)]
        # )

        self.blocks = nn.ModuleList(
            [LinearTransformerBlock(self.cfg, block_index, self.cfg.k) for block_index in range(self.cfg.n_layers)]
        )

        # Output edge mask logits cover all nodes (heads + mlp per layer + final output)
        total_nodes = (cfg.n_heads + 1) * cfg.n_layers + 1
        self.edge_mask_output_logits = torch.nn.Parameter(
            torch.nn.init.normal_(torch.ones((total_nodes,)), mean=self.cfg.logits_e_init, std=0.01),
            requires_grad=True,
        )

        # Final normalization choice
        # if self.cfg.normalization_type == "RMS":
        #     self.ln_final = RMSNorm(self.cfg)
        # elif self.cfg.normalization_type == "RMSPre":
        #     self.ln_final = RMSNormPre(self.cfg)
        # elif self.cfg.normalization_type == "LN":
        #     if self.cfg.final_rms:
        #         self.ln_final = RMSNorm(self.cfg)
        #     else:
        #         self.ln_final = LayerNorm(self.cfg)
        # elif self.cfg.normalization_type == "LNPre":
        #     # We've folded in LayerNorm weights, so just need the center + scale parts
        #     if self.cfg.final_rms:
        #         self.ln_final = RMSNormPre(self.cfg)
        #     else:
        #         self.ln_final = LayerNormPre(self.cfg)
        # elif self.cfg.normalization_type is None:
        #     # If it's None, don't create either layer
        #     pass
        # else:
        #     logging.warning("Invalid normalization_type passed in %s", self.cfg.normalization_type)

        if self.cfg.init_weights:
            self.init_weights()

    def setup_mask(self):
        """Initialize mask-related state and (optionally) mask logits parameters.

        Weight masks are registered only if `cfg.use_weight_masks` to save memory.
        Edge masks are taken from existing parameters with 'edge' in their name.
        """
        # Temperatures for Gumbel-sigmoid sampling
        self.gs_temp_weight = self.cfg.gs_temp_weight
        self.gs_temp_edge = self.cfg.gs_temp_edge

        # Containers for mask bookkeeping
        self.unmasked_params = {}
        self.mask_logits_dict_weight = {}
        self.mask_logits_dict_edge = {}
        self.use_weight_masks = self.cfg.use_weight_masks
        self.use_edge_masks = self.cfg.use_edge_masks
        self.reference_weight_mask = {}
        self.overlap_weight_or_circuit = {}

        # ---- Weight mask logits initialization ----
        # Register mask logits per-parameter (excluding emb/ln/edge) and freeze real weights.
        if self.use_weight_masks:
            self.N_weight = 0
            for name, p in self.named_parameters():
                # Skip embeddings/unembeddings, LayerNorms, and any edge-mask parameters
                if 'emb' not in name and 'edge' not in name and 'ln' not in name:
                    p.grad = None
                    p.requires_grad = False
                    self.unmasked_params[name] = p.clone()

                    masks_logits = nn.Parameter(
                        torch.nn.init.normal_(torch.ones_like(p).to(self.cfg.device), mean=self.cfg.logits_w_init, std=0.01),
                        requires_grad=True,
                    )
                    # Note: using a plain dict avoids `nn.ParameterDict` name mangling here.
                    self.mask_logits_dict_weight[name] = masks_logits
                    with torch.no_grad():
                        self.N_weight += torch.ones_like(p.view(-1)).sum().cpu()

        # ---- Edge mask logits initialization ----
        # Collect parameters that are already defined as edge-mask logits.
        if self.use_edge_masks:
            self.N_edge = 0
            for name, p in self.named_parameters():
                if 'edge' in name:
                    self.mask_logits_dict_edge[name] = p
                    with torch.no_grad():
                        self.N_edge += torch.ones_like(p.view(-1)).sum().cpu()

    def forward(self, tokens, padding_mask, return_states: bool = False):
        """Forward pass with optional state return (pre-unembed).

        Input
        ---
        tokens: LongTensor [batch, position]
        return_states: if True, return the residual stream per-node before final ln+unembed.
        """

        # Add explicit prev_head_idx dimension for gated aggregation across nodes
        residual = einops.rearrange(tokens, "batch position d_model -> batch position 1 d_model")
        # print(residual.shape)
        # Pass through transformer blocks; each block may expand the prev_head_idx dim
        for i, block in enumerate(self.blocks):
            residual = block(residual, padding_mask)
            # print(f"with {1}, {residual.shape}")

        if return_states:
            return residual

        # Sample or threshold the *output* edge mask that combines node streams
        if self.cfg.use_edge_masks:
            if self.cfg.use_deterministic_masks:
                sampled_output_mask = torch.where(self.edge_mask_output_logits > 0., 1., 0.).to(self.cfg.device, dtype=self.cfg.dtype)
            else:
                sampled_output_mask = gumbel_sigmoid(self.edge_mask_output_logits, gs_temp=self.cfg.gs_temp_edge)
            if self.cfg.use_reverse_masks:
                sampled_output_mask = 1. - sampled_output_mask
        else:
            sampled_output_mask = torch.ones(self.edge_mask_output_logits.shape).to(self.cfg.device, dtype=self.cfg.dtype)

        # print(f"edge mask, {sampled_output_mask.shape}")
        # print(f"to be edge masked, {residual.shape}")
        # Collapse the prev_head_idx dimension via a weighted sum by the sampled mask
        residual = einsum(
            "batch position prev_head_idx d_model, prev_head_idx -> batch position d_model",
            residual,
            sampled_output_mask,
        )

        # normalized_resid_final = self.ln_final(residual)
        # logits = self.unembed(normalized_resid_final)
        logits = residual
        # print(f"Final, {logits.shape}")
        return [logits]

    # --- Runtime mask toggles -------------------------------------------------

    def turn_on_edge_masks(self, deterministic: bool = False, reverse: bool = False):
        """Enable edge masks for this model and all blocks.

        - `deterministic=True` means use (logits>0) thresholding instead of sampling.
        - `reverse=True` flips 0/1 decisions to evaluate completeness.
        """
        self.cfg.use_edge_masks = True
        self.cfg.use_deterministic_masks = deterministic
        self.cfg.use_reverse_masks = reverse
        for block in self.blocks:
            block.cfg.use_edge_masks = True
            block.cfg.use_deterministic_masks = deterministic
            block.cfg.use_reverse_masks = reverse

    def turn_off_edge_masks(self):
        """Disable edge masks for this model and all blocks."""
        self.cfg.use_edge_masks = False
        for block in self.blocks:
            block.cfg.use_edge_masks = False

    def turn_on_weight_masks(self, deterministic: bool = False, reverse: bool = False):
        """Materialize masked weights in-place from logits using sampling/thresholding.

        When enabled, parameters in `self.unmasked_params` are overwritten by
        sampled masks multiplied elementwise with the stored unmasked weights.
        """
        if self.use_weight_masks:
            for name, param in self.named_parameters():
                if name in self.unmasked_params:
                    unmasked_m = self.unmasked_params[name].to(param.device)
                    mask_logits = self.mask_logits_dict_weight[name]
                    if not deterministic:
                        sampled_masks = gumbel_sigmoid(mask_logits, gs_temp=self.gs_temp_weight)
                    else:
                        with torch.no_grad():
                            sampled_masks = torch.where(mask_logits > 0., 1., 0.).to(self.cfg.device, dtype=self.cfg.dtype)
                    if reverse:
                        sampled_masks = 1. - sampled_masks
                    param.copy_(sampled_masks * unmasked_m)

    def turn_off_weight_masks(self):
        """Restore original (unmasked) weights in-place and detach."""
        if self.use_weight_masks:
            for name, param in self.named_parameters():
                if name in self.unmasked_params:
                    unmasked_m = self.unmasked_params[name]
                    param.copy_(unmasked_m)
                    param.detach_()

    # --- Mask-related losses --------------------------------------------------

    def weight_experiment_loss(self):
        """Optional loss to penalize disagreements with a reference weight mask.

        Adds positive mass where current mask_logits are >0 but reference is 1.
        Returns 0 if no reference is set.
        """
        if not bool(self.reference_weight_mask):
            return 0
        experiment_loss = 0
        for key, mask_logits in self.mask_logits_dict_weight.items():
            reference_value = self.reference_weight_mask[key]
            condition = (reference_value == 1) & (mask_logits > 0)
            experiment_loss += 2 * mask_logits[condition].sum()
        return experiment_loss / self.N_weight

    def weight_sparseness_loss(self):
        """L1-like sparsity on weight mask probabilities (via sigmoid)."""
        sparse_loss = 0
        for _, mask_logits in self.mask_logits_dict_weight.items():
            sparse_loss += F.sigmoid(mask_logits).sum()
        return sparse_loss / self.N_weight

    def edge_sparseness_loss(self):
        """L1-like sparsity on edge mask probabilities (via sigmoid)."""
        sparse_loss = 0
        for n, mask_logits in self.mask_logits_dict_edge.items():
            sparse_loss += F.sigmoid(mask_logits).sum()
        return sparse_loss / self.N_edge

    # --- Introspection helpers ------------------------------------------------

    def get_edge_masks(self):
        """Return thresholded (0/1) edge masks for attention Q/K/V, MLP, and output."""
        edge_mask_dict = {
            'attn_q': [],
            'attn_k': [],
            'attn_v': [],
            'mlp': [],
            'output': [],
        }
        with torch.no_grad():
            edge_mask_dict['output'] = torch.where(self.edge_mask_output_logits > 0., 1., 0.).cpu()
            for i in range(self.cfg.n_layers):
                block_i = self.blocks[i]
                edge_mask_attn_q_i = torch.where(block_i.edge_mask_attention_q_logits > 0., 1., 0.).cpu()
                edge_mask_attn_k_i = torch.where(block_i.edge_mask_attention_k_logits > 0., 1., 0.).cpu()
                edge_mask_attn_v_i = torch.where(block_i.edge_mask_attention_v_logits > 0., 1., 0.).cpu()
                edge_mask_mlps_i = torch.where(block_i.edge_mask_mlp_logits > 0., 1., 0.).cpu()
                edge_mask_dict['attn_q'].append(edge_mask_attn_q_i)
                edge_mask_dict['attn_k'].append(edge_mask_attn_k_i)
                edge_mask_dict['attn_v'].append(edge_mask_attn_v_i)
                edge_mask_dict['mlp'].append(edge_mask_mlps_i)

        return edge_mask_dict

    def get_weight_density(self):
        """Return (#weights, #preserved, density) for thresholded (>0) weight masks."""
        try:
            N_weight_preserved = 0
            with torch.no_grad():
                for _, mask in self.mask_logits_dict_weight.items():
                    N_weight_preserved += torch.where(mask > 0., 1, 0).sum()

            weight_den = N_weight_preserved / self.N_weight
            return self.N_weight.item(), N_weight_preserved.item(), weight_den.item()
        except Exception as e:
            # If masks are uninitialized
            return -1, -1, 1.0

    def get_edge_density(self):
        """Return (#edges, #preserved, density) for thresholded (>0) edge masks."""
        N_edge_preserved = 0
        with torch.no_grad():
            for _, mask in self.mask_logits_dict_edge.items():
                N_edge_preserved += torch.where(mask > 0., 1, 0).sum()

        edge_den = N_edge_preserved / self.N_edge
        return self.N_edge.item(), N_edge_preserved.item(), edge_den.item()

    # --- Loading/stubs --------------------------------------------------------

    def load_pretrained_weight_mask(self, mask_logits_dict_weight):
        """Load externally trained weight mask logits into this model."""
        # ensure self.mask_logits_dict_weight is an nn.ParameterDict if you want registration:

        for n, v in mask_logits_dict_weight.items():
            # ensure tensor, detach from any graph, make contiguous, and move/dtype-cast
            if not torch.is_tensor(v):
                v = torch.as_tensor(v)
            t = v.clone().detach().contiguous().to(device=self.cfg.device, dtype=self.cfg.dtype)

            masks_logits = nn.Parameter(t, requires_grad=True)

            # store into ParameterDict so params are registered and visible to optimizer
            self.mask_logits_dict_weight[n] = masks_logits

    def load_pretrained_edge_mask(self, mask_logits_dict_edge):
        """Load externally trained edge mask logits via state_dict (non-strict)."""
        casted = {}
        for k, v in mask_logits_dict_edge.items():
            if not torch.is_tensor(v):
                v = torch.as_tensor(v)
            casted[k] = v.clone().detach().contiguous().to(device=self.cfg.device, dtype=self.cfg.dtype)

        # load the casted dict (not the original)
        self.load_state_dict(casted, strict=False)

    @classmethod
    def from_pretrained(cls, cfg, head_path: str = None, use_random: bool = False, random_state_path: str = None):
        """Instantiate, load base weights from HookedTransformer, and set up masks.

        - Copies the state_dict from a pretrained `HookedTransformer`.
        - Calls `hook_state_dict` first to adapt K/V for GQA before loading.
        - Prepares tokenizer and data loaders via `setup_task`.
        """
        model = cls(cfg)
        print("cfg name:", cfg.full_model_name)
        output_dir = Path(cfg.output_dir_path) / cfg.exp_name
        output_dir.mkdir(parents=True, exist_ok=True)

        wrapped_model = HookedAudioEncoder.from_pretrained(cfg.full_model_name)
        state_dict = wrapped_model.state_dict()
        if use_random:
            # random_state_path = Path(output_dir) / "rand_state.pt"
            if random_state_path:
                print(f"loading prev gen random model from {str(random_state_path)}")
                ckpt = torch.load(str(random_state_path), map_location="cpu")  # saved on CPU
                # move to desired device
                # random_state = {k: v.cpu() for k, v in ckpt.items()}
                # random_state = {k: v.cpu() for k, v in ckpt["my_model_state_dict"].items()}
                # Example usage:
                src = ckpt["my_model_state_dict"]
                # print(f"all my source keys: {src.keys()}")
                tgt = model.state_dict()
                final_sd, not_mapped, mismatches = load_and_map_state(src, tgt)

                random_state = final_sd

                # print(f"[map] src keys={len(src_sd)}  mapped={len(mapped)}  not_mapped={len(not_mapped)}  shape_mismatches={len(shape_mismatches)}")
                # if len(shape_mismatches) > 0:
                #     print("  examples shape_mismatches:", shape_mismatches[:5])
                # if len(not_mapped) > 0:
                #     print("  examples not_mapped:", not_mapped[:5])

                # assert False
            
            else:
                print(f"Generate new random model, saving to {str(random_state_path)}")
                random_state = {k: _make_random_like(k, v).cpu() for k, v in state_dict.items()}
                torch.save(random_state, str(random_state_path))
            del state_dict
            state_dict = random_state

        model.hook_state_dict(state_dict)
        model.load_state_dict(state_dict, strict=False)
        model.setup_mask()

        # Keep an untouched copy of original weights for in-place masking
        for n, p in state_dict.items():
            if n in model.unmasked_params:
                model.unmasked_params[n] = p.clone()
        del state_dict
        torch.cuda.empty_cache()
        device = next(model.parameters()).device  # place head on same device as model
        if head_path:
            print(f"loading model head from {head_path}")
            # model.head = TrainableHead.load_head(head_path, device=device, set_eval=True, in_dim=cfg.in_dim, out_dim=cfg.out_dim)
            model.head = load_head(head_path, device=device, set_eval=True, in_dim=cfg.in_dim, out_dim=cfg.out_dim)
            # model.head parameters are already frozen by load_head
        else:
            head_path = Path(output_dir) / "rand_head.pt"
            if head_path.exists():
                print(f"loading RANDOM head from {str(head_path)}")
                model.head = load_head(head_path, device=device, set_eval=True, in_dim=cfg.in_dim, out_dim=cfg.out_dim)
            else:
                print(f"Generate new RANDOM head to {str(head_path)}")
                model.head = TrainableHead(hidden_dim=cfg.in_dim, out_dim=cfg.out_dim, dropout=0.0).to(device)
                torch.save({
                            "head_state_dict": model.head.state_dict(),
                        }, head_path)
            for p in model.head.parameters():
                p.requires_grad = False

            if True:
                model.head.eval()
        model = model.to(model.cfg.device, dtype=model.cfg.dtype)
        model.dls = setup_audio_task(model, wrapped_model)
        del wrapped_model
        return model
    
    def setup_experiment(self):
        """Prepare cached original outputs for all splits and optionally start a Weights & Biases run.

        Caching original (unmasked) logits is required so later evaluations can compare
        masked outputs against the unmodified model outputs (KL/faithfulness metrics).
        """
        # Precompute and store original logits for train/eval/test dataloaders.
        self.prepare_origin_output(self.dls.train)
        self.prepare_origin_output(self.dls.eval)
        self.prepare_origin_output(self.dls.test)

        # Initialize wandb if requested in the config to track experiment metrics.
        if self.cfg.get('use_wandb', False):
            run = wandb.init(
                project=self.cfg.wandb_project_name,
                entity=self.cfg.wandb_entity,
                config=self.cfg.to_dict(collapse=True),
            )
            self.wandb_run = run

    def teardown_experiment(self):
        """Cleanly finish any external experiment tracking (e.g., wandb)."""
        if self.cfg.get('use_wandb', False):
            # Ensure the wandb run is finalized to flush logs and release resources.
            self.wandb_run.finish()

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def log_result(self, result):
        """Log a single dictionary of results to the configured tracking backend.

        Currently supports wandb when enabled in the configuration.
        """
        if self.cfg.get('use_wandb', False):
            # Forward the result dict to wandb for visualization/monitoring.
            self.wandb_run.log(result)

        if self.cfg.get('print_results', True):
            # Print to console for immediate feedback.
            pprint(result)

    def hook_state_dict(self, state_dict):
        """Preprocess state_dict before loading (e.g., expand K/V for GQA models).

        If `n_key_value_heads` < `n_heads`, repeat K/V heads to match Q head count
        so that edge masks align with the actual compute graph.
        """
        if self.cfg.n_key_value_heads is not None:
            repeat_kv_heads = self.cfg.n_heads // self.cfg.n_key_value_heads

            for layer in range(self.cfg.n_layers):
                prefix = f"blocks.{layer}.attn."
                state_dict[prefix + "_W_K"] = torch.repeat_interleave(state_dict[prefix + "_W_K"], dim=0, repeats=repeat_kv_heads)
                state_dict[prefix + "_b_K"] = torch.repeat_interleave(state_dict[prefix + "_b_K"], dim=0, repeats=repeat_kv_heads)
                state_dict[prefix + "_W_V"] = torch.repeat_interleave(state_dict[prefix + "_W_V"], dim=0, repeats=repeat_kv_heads)
                state_dict[prefix + "_b_V"] = torch.repeat_interleave(state_dict[prefix + "_b_V"], dim=0, repeats=repeat_kv_heads)

    # --- Evaluation / bookkeeping --------------------------------------------

    @torch.no_grad
    def evaluate(self, dl=None, reverse: bool = False):
        """Evaluate accuracy/KL/faith on a given dataloader with deterministic masks.

        - If `reverse=True`, measures *completeness* by flipping masks.
        - Requires `prepare_origin_output` to have been called to compare KL/faith.
        """
        if dl is None:
            dl = self.dls.eval

        self.eval()

        # Use deterministic masks for evaluation
        self.turn_on_weight_masks(deterministic=True, reverse=reverse)
        if self.use_edge_masks:
            self.turn_on_edge_masks(deterministic=True, reverse=reverse)

        # Densities for reporting
        if self.cfg.use_weight_masks:
            _, _, weight_density = self.get_weight_density()
        else:
            weight_density = 'na'
        if self.cfg.use_edge_masks:
            _, _, edge_density = self.get_edge_density()
        else:
            edge_density = 'na'

        # Respect config toggles
        if not self.cfg.use_weight_masks:
            self.turn_off_weight_masks()
        if not self.cfg.use_edge_masks:
            self.turn_off_edge_masks()

        total = len(dl.dataset)
        correct = 0
        kls = []
        faith_losses = []
        for i, batch_inputs in enumerate(dl):
            # Original (unmasked) logits must be precomputed and cached on the loader
            original_logits = dl.original_output[i]

            encoder_out = self(batch_inputs['tokens'].to(self.cfg.device), batch_inputs["pad_mask"].to(self.cfg.device))[0]
            batch_logits_masked = F.adaptive_avg_pool1d(encoder_out.transpose(1,2), 1).squeeze(-1)
            eval_results = self.compute_loss(batch_logits_masked, batch_inputs, original_logits)
             
            correct += eval_results['n_correct']
            kls.append(eval_results['kl_div'].cpu())
            faith_losses.append(eval_results['faith'])
        
        self.turn_off_weight_masks()
        self.turn_off_edge_masks()

        acc = correct / total

        results = {
            'acc': acc,
            'kl': torch.stack(kls).mean().item(),
            'faith_loss': torch.stack(faith_losses).mean().item(),
            'weight_density': weight_density,
            'edge_density': edge_density,
            'n_correct': correct,
            'total': total,
        }
        return results

    @torch.no_grad
    def prepare_origin_output(self, dl=None):
        """Cache original (unmasked) logits per batch index onto the dataloader.

        This must be called prior to `evaluate` so that KL/faith can compare
        masked vs. original outputs fairly.
        """
        self.turn_off_weight_masks()
        self.turn_off_edge_masks()

        self.eval()

        if dl is None:
            dl = self.dls.eval

        record = {}

        for i, batch_inputs in enumerate(dl):
            encoder_out = self(batch_inputs['tokens'].to(self.cfg.device), batch_inputs["pad_mask"].to(self.cfg.device))[0]

            if self.cfg.task_type in binary_tasks or self.cfg.task_type in nonbinary_classification:
                pooled = F.adaptive_avg_pool1d(encoder_out.transpose(1,2), 1).squeeze(-1)
                record[i] = pooled.detach().cpu()

            else:
                raise NotImplementedError(f"Task {self.cfg.task_type} not implemented")

        # Attach to the DataLoader instance (okay in Python, albeit a bit unconventional)
        dl.original_output = record

    # --- Loss dispatchers -----------------------------------------------------

    def compute_faith_loss(self, batch_logits_masked, batch_inputs, original_logits=None):
        """Compute faithfulness loss for current task type.

        For PARArel, restrict logits to the known answer vocab.
        """
        if self.cfg.task_type in binary_tasks:
            return self._compute_faith_loss(batch_logits_masked, batch_inputs, original_logits)
            # return self.compute_faith_loss_binary_label(batch_logits_masked, batch_inputs, original_logits)
        elif self.cfg.task_type in nonbinary_classification:
            return self._compute_faith_loss(batch_logits_masked, batch_inputs, original_logits, is_binary=False)
        else:
            raise NotImplementedError(f"Faith loss not implemented for task type {self.cfg.task_type}")

    def compute_complete_loss(self, batch_logits_masked, batch_inputs):
        """Compute completeness loss for the current task type."""
        if self.cfg.task_type in binary_tasks:
            # return self._compute_complete_loss(batch_logits_masked, batch_inputs)
            return self.compute_complete_loss_binary_label(batch_logits_masked, batch_inputs)
        elif self.cfg.task_type in nonbinary_classification:
            return self._compute_complete_loss(batch_logits_masked, batch_inputs, is_binary=False)
        else:
            raise NotImplementedError(f"Complete loss not implemented for task type {self.cfg.task_type}")

    def compute_loss(self, batch_logits_masked, batch_inputs, original_logits=None):
        """Wrapper used in `evaluate`; currently returns just faithfulness results."""
        results = {}
        faith_results = self.compute_faith_loss(batch_logits_masked, batch_inputs, original_logits)
        results.update(faith_results)
        return results

    def compute_faith_loss_binary_label(self, batch_logits_masked, batch_inputs, original_logits=None): 
        """ Implements the pseudocode: produce log-sigmoid from self.head, compute prediction, compute a faithful loss (BCEWithLogits), 
        optional KL between original_logits and new logits, and count number correct. Args: batch_logits_masked: Tensor (B, ...) 
        -- input features to the head (or pre-head if you change) batch_inputs: dict with keys: 
        - 'labels': (B,) tensor with 0/1 labels 
        - 'seq_lens': (B,) sequence lengths (kept for compatibility) original_logits: optional baseline logits (either shape (B,) single-logit or (B,2) class logits) 
        Returns: dict with keys: 'faith' (loss tensor), 'kl_div' (CPU scalar tensor or None), 'n_correct' (int) 
        """ 
        # read seq_lens and batch size (kept from your proto) 
        batch_seq_lens = batch_inputs.get('seq_lens', None) 
        batch_size = batch_logits_masked.shape[0] 
        # produce single-logit outputs via the head 
        logits = self.head(batch_logits_masked).squeeze(-1) # expect (B,1) or (B,) 
        # log-probability of positive class (log-sigmoid) and probability 
        log_probs_target_masked = F.logsigmoid(logits) # (B,) 
        probs_target_masked = torch.sigmoid(logits) # (B,) 
        # predictions: 1 if prob>0.5 else 0 
        batch_pred = (probs_target_masked > 0.5).long() # (B,) 
        # ground-truth labels (ensure on same device) 
        labels = batch_inputs['labels'].float().to(logits.device) 
        # faithful loss: for single-logit binary output use BCEWithLogits 
        batch_faith_loss = F.binary_cross_entropy_with_logits(logits, labels, reduction='mean') 
        # optional KL: compute D_KL(p_orig || p_new) (averaged over batch) 
        batch_kl = None 
        if original_logits is not None: 
            batch_kl = F.kl_div( 
                original_logits.to(batch_logits_masked.device).log_softmax(dim=-1), 
                batch_logits_masked.log_softmax(dim=-1), log_target=True 
            ).cpu() 
        # number correct 
        batch_n_correct = int((batch_pred == labels).sum().item()) 
        results = { 
            'faith': batch_faith_loss, 
            'kl_div': batch_kl, 
            'n_correct': batch_n_correct, 
        } 
        return results


    def compute_complete_loss_binary_label(self, batch_logits, batch_inputs):
        """
        batch_logits: (B, seq_len, ...)  -- features you pass into self.head
        batch_inputs: dict with 'seq_lens' (unused) but kept for signature
        Returns: (loss, logits_gb) where logits_gb is detached logits on CPU
        """
        # produce single-logit outputs via the head (expect shape (B,1) or (B,))
        logits = self.head(batch_logits).squeeze(-1)   # (B,)
        device = logits.device

        # uninformative target: probability 0.5 for every example
        target_uniform = torch.full_like(logits, 0.5, device=device)  # floats in [0,1]

        # Use BCEWithLogits (logits in, probs target) — do NOT sigmoid first
        batch_complete_loss = F.binary_cross_entropy_with_logits(logits, target_uniform, reduction='mean')

        # a gradient-blocked copy for logging / return
        logits_gb = logits.detach().cpu()

        return batch_complete_loss, logits_gb

    def _compute_faith_loss(self,
                        batch_logits_masked: torch.Tensor,
                        batch_inputs: dict,
                        original_logits: Optional[torch.Tensor] = None,
                        is_binary: bool = True):
        """
        Flexible faithful loss: handles binary (single-logit) and single-label multiclass.

        Args:
            batch_logits_masked: (B, H) input features to the head (pooled features).
            batch_inputs: dict containing:
                - 'labels': for binary -> (B,) floats or ints 0/1; for multiclass -> (B,) longs 0..C-1
                - 'seq_lens': optional (kept for compatibility)
            original_logits: optional baseline logits (either shape (B,) single-logit, (B,1),
                            or (B, C) class logits). KL computed only when shapes are compatible.
            is_binary: whether to treat task as binary single-logit (True) or multiclass (False).
        Returns:
            dict with keys: 'faith' (loss tensor), 'kl_div' (CPU scalar tensor or None), 'n_correct' (int)
        """

        batch_seq_lens = batch_inputs.get('seq_lens', None)
        device = batch_logits_masked.device
        batch_size = batch_logits_masked.shape[0]

        # produce head outputs
        logits = self.head(batch_logits_masked)
        # Ensure we have tensor shapes:
        # - binary: logits -> (B,) or (B,1) -> squeeze to (B,)
        # - multiclass: logits -> (B, C)
        if is_binary:
            # normalize shape to (B,)
            logits = logits.view(batch_size)
        else:
            if logits.dim() != 2:
                raise ValueError(f"Expected multiclass logits of shape (B, C); got shape {tuple(logits.shape)}")

        batch_kl = None
        if is_binary:
            # log-prob and prob of positive class if needed
            probs_target_masked = torch.sigmoid(logits)     # (B,)
            # predictions: 1 if prob>0.5 else 0
            batch_pred = (probs_target_masked > 0.5).long()  # (B,)
            # batch_pred = torch.ones_like(batch_pred).long().to(device)

            # labels -> ensure floats for BCE and same device
            labels = batch_inputs['labels'].float().to(device)

            # batch_n_correct = int((batch_pred == labels).sum().item())

            # faithful loss: BCEWithLogits
            batch_faith_loss = F.binary_cross_entropy_with_logits(logits, labels, reduction='mean')
        else:
            # multiclass case
            # logits: (B, C)
            probs = torch.softmax(logits, dim=1)  # (B, C)
            batch_pred = probs.argmax(dim=1)     # (B,)
            # print(f"pred: {batch_pred}")

            # labels must be LongTensor for CrossEntropy
            labels = batch_inputs['labels'].long().to(device)
            # print(f"labels: {labels}")

            # faithful loss: CrossEntropy
            batch_faith_loss = F.cross_entropy(logits, labels, reduction='mean')

        # KL: if original_logits provided and compatible, convert both to 2-class log-probs and compute D_KL(orig || new)
        if original_logits is not None:
            batch_kl = F.kl_div(
                original_logits.to(device).log_softmax(dim=-1),
                batch_logits_masked.log_softmax(dim=-1),
                log_target=True
            ).cpu()

        # number correct
        batch_n_correct = int((batch_pred == labels).sum().item())
        

        results = {
            'faith': batch_faith_loss,
            'kl_div': batch_kl,
            'n_correct': batch_n_correct,
        }
        return results

    def _compute_complete_loss(self, batch_logits, batch_inputs, is_binary=True):
        logits = self.head(batch_logits)
        device = logits.device

        if is_binary:
            # (B,)
            logits = logits.squeeze(-1)
            target_uniform = torch.full_like(logits, 0.5, device=device)
            loss = F.binary_cross_entropy_with_logits(logits, target_uniform, reduction='mean')
        else:
            # ---- MULTICLASS LABEL TASK ----
            # logits: (B, C)
            if logits.dim() != 2:
                raise ValueError(f"Expected multiclass logits of shape (B, C); got shape {tuple(logits.shape)}")
            # logits: (B, C)
            log_probs = F.log_softmax(logits, dim=1)        # (B, C)
            uniform = torch.full_like(log_probs, 1.0 / log_probs.size(1))  # (B, C)
            # KL(P || Q) with input=log_probs, target=probs uses F.kl_div(input, target, reduction='batchmean')
            loss = F.kl_div(log_probs, uniform, reduction='batchmean')  # measures distance from uniform


        logits_gb = logits.detach().cpu()
        return loss, logits_gb

    def load_mask_logits(self, path, mode='w', map_location=None, strict=True):
        """
        Load a saved mask file into the model's mask_logits dict.

        - path: path to the .pt file you saved with torch.save(...)
        - mode: 'w' for weight masks, 'e' for edge masks
        - map_location: device mapping string or torch.device; defaults to self.cfg.device
        - strict: if True, raise on shape/key mismatches; if False, just report them.

        Returns: list of mismatch tuples (key, saved_shape, target_shape or 'missing')
        """
        map_location = map_location or self.cfg.device
        ckpt = torch.load(path, map_location=map_location)

        target = self.mask_logits_dict_weight if mode == 'w' else self.mask_logits_dict_edge

        # mismatches = []

        # case: saved a dict (most likely, since you did `weight_mask = self.mask_logits_dict_weight`)
        if isinstance(ckpt, dict):
            for k, saved_v in ckpt.items():
                if k not in target:
                    raise RuntimeError(f"{k} not a key")
                    # mismatches.append((k, getattr(saved_v, 'shape', None), 'missing_in_model'))
                    # continue

                tgt = target[k]
                # get tensor to copy into (support nn.Parameter or plain tensor)
                tgt_data = tgt.data if isinstance(tgt, torch.nn.Parameter) else tgt

                if tuple(saved_v.shape) != tuple(tgt_data.shape):
                    raise RuntimeError(f"{tuple(saved_v.shape)} vs. {tuple(tgt_data.shape)} shape mismatch")
                    # mismatches.append((k, tuple(saved_v.shape), tuple(tgt_data.shape)))
                    # continue

                # copy (preserve dtype/device of target)
                tgt_data.copy_(saved_v.to(tgt_data.device))

        # case: saved a list/tuple (less likely but handle it)
        # elif isinstance(ckpt, (list, tuple)):
        #     saved_list = list(ckpt)
        #     tgt_items = list(target.items())
        #     if len(saved_list) != len(tgt_items):
        #         if strict:
        #             raise RuntimeError(f"Saved mask list length {len(saved_list)} != target {len(tgt_items)}")
        #         mismatches.append(('__len__', len(saved_list), len(tgt_items)))

        #     for (k, tgt), saved_v in zip(tgt_items, saved_list):
        #         tgt_data = tgt.data if isinstance(tgt, torch.nn.Parameter) else tgt
        #         if tuple(saved_v.shape) != tuple(tgt_data.shape):
        #             mismatches.append((k, tuple(saved_v.shape), tuple(tgt_data.shape)))
        #             continue
        #         tgt_data.copy_(saved_v.to(tgt_data.device))
        else:
            raise RuntimeError(f"Unexpected checkpoint format: {type(ckpt)}")

        # Make sure requires_grad is preserved (if masks are parameters they retain it)
        for p in target.values():
            if isinstance(p, torch.nn.Parameter) and not p.requires_grad:
                p.requires_grad_(True)

        # return mismatches


    # --- Pruning loop ---------------------------------------------------------

    def search(self, modes='we'):
        """Run pruning for weights ('w'), edges ('e'), or both (default 'we')."""
        if 'w' in modes:
            self.run_prune(mode='w')

        gc.collect()
        torch.cuda.empty_cache()

        if 'e' in modes:
            return self.run_prune(mode='e')

    def evaluate_and_report(self, store_path=None, epoch=None, mode=None, meta={}):
        """Evaluate on train/eval/test splits and pretty-print a summary."""
        full_results = {}
        full_results.update(meta)

        # for split_name, dl in {'test': self.dls.test}.items():
        for split_name, dl in {'train': self.dls.train, 'eval': self.dls.eval, 'test': self.dls.test}.items():
            comp = self.evaluate(dl=dl, reverse=True)
            results = self.evaluate(dl=dl)
            results['comp'] = comp['acc']
            results['prune_mode'] = mode
            results['epoch'] = epoch
            full_results[split_name] = results

        self.log_result(full_results)
        if store_path:
            append_jsonl(store_path, full_results)
            print(f"Store result of epoch {epoch} to {store_path}")

    def run_prune(self, mode):
        """Optimize mask logits for sparsity + (faithfulness [+ completeness]).

        - For weights ('w'): minimize faith + λ_sparse * sparsity.
        - For edges   ('e'): additionally include completeness via reversed masks.
        """
        if mode == 'w':
            # weight pruning
            mask_logits_dict = self.mask_logits_dict_weight
            hparams = self.cfg.weight
        elif mode == 'e':
            # edge pruning
            mask_logits_dict = self.mask_logits_dict_edge
            hparams = self.cfg.edge

        mask_logits = [mask for _, mask in mask_logits_dict.items()]
        optimizer = torch.optim.AdamW(mask_logits, lr=hparams.lr)

        # Ensure we don't double-mask: disable edges when pruning weights, but keep weights fixed when pruning edges
        if mode == 'w':
            self.turn_off_edge_masks()
        elif mode == 'e':
            self.turn_on_weight_masks(deterministic=True)

        epoch_loop = tqdm(
            range(hparams.train_epochs),
            desc='Number of Epochs', leave=True, dynamic_ncols=True,
            disable=self.cfg.get('disable_tqdm', False))

        base_seed = getattr(self.cfg, "seed", 42)
        if base_seed is None:
            base_seed = 42

        for i, epoch in enumerate(epoch_loop):
            # Lambda scheduling (warmup/cooldown, etc.)
            lambda_sparse = schedule_epoch_lambda(
                epoch,
                lambda_0=hparams.lambda_sparse_init,
                max_times=hparams.max_times_lambda_sparse,
                min_times=hparams.min_times_lambda_sparse,
                n_epoch_warmup=hparams.n_epoch_warmup_lambda_sparse,
                n_epoch_cooldown=hparams.n_epoch_cooldown_lambda_sparse,
            )
            lambda_complete = schedule_epoch_lambda(epoch, hparams.lambda_complete_init)

            epoch_loop.set_description(f"Epoch {epoch} {mode} λ_s={lambda_sparse:.3f} λ_c={lambda_complete:.3f}")

            for batch_idx, batch_inputs in enumerate(self.dls.train):
                batch_input_ids = batch_inputs['tokens'].to(self.cfg.device)
                batch_pad_mask = batch_inputs["pad_mask"].to(self.cfg.device)

                # per_iter_seed = int(base_seed + epoch * 1_000_000 + batch_idx)
                # # set both CPU and CUDA RNGs (call on every rank)
                # torch.manual_seed(per_iter_seed)
                # torch.cuda.manual_seed_all(per_iter_seed)

                # Sample current masks and compute sparsity loss
                if mode == 'w':
                    self.turn_on_weight_masks(deterministic=False, reverse=False)
                    sparse_loss = self.weight_sparseness_loss()
                elif mode == 'e':
                    self.turn_on_edge_masks(deterministic=False, reverse=False)
                    sparse_loss = self.edge_sparseness_loss()

                # Faithfulness on masked model
                encoder_out = self(batch_input_ids, batch_pad_mask)[0] # (B, T, 768)
                batch_logits_masked = F.adaptive_avg_pool1d(encoder_out.transpose(1,2), 1).squeeze(-1)
                eval_results = self.compute_faith_loss(batch_logits_masked, batch_inputs)
                faith_loss = eval_results['faith']

                # Completeness (evaluate with reversed masks) — only for edge mode during this step
                if mode == 'e' and lambda_complete > 0:
                    self.turn_on_edge_masks(deterministic=False, reverse=True)
                    encoder_out = self(batch_input_ids, batch_pad_mask)[0]
                    batch_logits = F.adaptive_avg_pool1d(encoder_out.transpose(1,2), 1).squeeze(-1)
                    complete_loss, _ = self.compute_complete_loss(batch_logits, batch_inputs)
                else:
                    complete_loss = 0.0

                if mode == 'w':
                    loss = faith_loss + sparse_loss * lambda_sparse
                elif mode == 'e':
                    loss = faith_loss + sparse_loss * lambda_sparse + complete_loss * lambda_complete

                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

                if mode == 'w':
                    self.turn_off_weight_masks()

                # For weights, compute completeness in a second pass with reversed masks
                if mode == 'w' and lambda_complete > 0:
                    self.turn_on_weight_masks(deterministic=False, reverse=True)
                    encoder_out = self(batch_input_ids, batch_pad_mask)[0]
                    batch_logits = F.adaptive_avg_pool1d(encoder_out.transpose(1,2), 1).squeeze(-1)
                    complete_loss, _ = self.compute_complete_loss(batch_logits, batch_inputs)
                    loss = complete_loss * lambda_complete
                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad()
                    self.turn_off_weight_masks()
                
                # if batch_idx < 11:
                #     weight_mask = self.mask_logits_dict_weight
                #     output_dir = Path(self.cfg.output_dir_path) / self.cfg.exp_name
                #     output_dir.mkdir(parents=True, exist_ok=True)
                #     torch.save(weight_mask, output_dir / f'weight_mask_{mode}_{batch_idx}.pt')
                # if batch_idx >= 11:
                #     break

            # Periodic evaluation
            if i % self.cfg.evaluate_every == self.cfg.evaluate_every - 1:
                output_dir = Path(self.cfg.output_dir_path) / self.cfg.exp_name
                output_dir.mkdir(parents=True, exist_ok=True)
                self.evaluate_and_report(
                    store_path=f"{output_dir}/result.jsonl",
                    epoch=epoch, 
                    mode=mode,
                    meta={
                        'lambda_sparse': lambda_sparse,
                        'lambda_complete': lambda_complete
                    })

            weight_mask = self.mask_logits_dict_weight
            edge_mask = self.mask_logits_dict_edge


            # if self.cfg.has('save_every', 'output_dir_path') and self.cfg.save_every and i % self.cfg.save_every == self.cfg.save_every - 1:
            #     output_dir = Path(self.cfg.output_dir_path) / self.cfg.exp_name
            #     output_dir.mkdir(parents=True, exist_ok=True)

            #     if mode == 'w':
            #         torch.save(weight_mask, output_dir / f'weight_mask_{mode}_epoch{epoch}.pt')
            #     if mode == 'e':
            #         torch.save(edge_mask, output_dir / f'edge_mask_{mode}_epoch{epoch}.pt')

            if mode == 'w':
                if self.cfg.has('save_every', 'output_dir_path') and self.cfg.save_every and i % self.cfg.save_every == self.cfg.save_every - 1:
                    output_dir = Path(self.cfg.output_dir_path) / self.cfg.exp_name
                    output_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(weight_mask, output_dir / f'weight_mask_{mode}_epoch{epoch}.pt')
                # elif i > 30:
                #     output_dir = Path(self.cfg.output_dir_path) / self.cfg.exp_name
                #     output_dir.mkdir(parents=True, exist_ok=True)
                #     torch.save(weight_mask, output_dir / f'weight_mask_{mode}_epoch{epoch}.pt')
            elif mode == 'e' and epoch < 10:
                output_dir = Path(self.cfg.output_dir_path) / self.cfg.exp_name
                output_dir.mkdir(parents=True, exist_ok=True)
                torch.save(edge_mask, output_dir / f'edge_mask_{mode}_epoch{epoch}.pt')

        del mask_logits
        del optimizer
        gc.collect()
        torch.cuda.empty_cache()
