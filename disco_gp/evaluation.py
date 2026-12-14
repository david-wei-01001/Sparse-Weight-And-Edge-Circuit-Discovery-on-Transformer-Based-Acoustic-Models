import torch
import torch.nn.functional as F
import math

def compute_complete_loss_binary_label(batch_logits, batch_inputs):
    # batch_logits: (B, seq_len, vocab_size)
    batch_seq_lens = batch_inputs['seq_lens']
    batch_size = batch_logits.shape[0]

    logits_target_good = batch_logits[
        torch.arange(batch_size), batch_seq_lens - 1, batch_inputs['target good']]
    logits_target_bad = batch_logits[
        torch.arange(batch_size), batch_seq_lens - 1, batch_inputs['target bad']]
    logits_gb = torch.stack([logits_target_good, logits_target_bad], -1)  # (B,2)

    batch_probs_uniform = torch.ones(logits_gb.shape).to(logits_gb.device) * 0.5
    batch_complete_loss = F.cross_entropy(logits_gb, batch_probs_uniform)

    return batch_complete_loss, logits_gb


def compute_faith_loss_binary_label(batch_logits_masked, batch_inputs, original_logits=None):
    batch_seq_lens = batch_inputs['seq_lens']
    batch_size = batch_logits_masked.shape[0]

    logits_target_good_masked = batch_logits_masked[
        torch.arange(batch_size), batch_seq_lens - 1, batch_inputs['target good']]
    logits_target_bad_masked = batch_logits_masked[
        torch.arange(batch_size), batch_seq_lens - 1, batch_inputs['target bad']]

    logits_gb_masked = torch.stack([logits_target_good_masked, logits_target_bad_masked], -1)  # (B, 2)
    log_probs_target_masked = F.log_softmax(logits_gb_masked, -1)  # (B, 2)

    batch_pred = (logits_gb_masked[:, 0] > logits_gb_masked[:, 1]).long()
    batch_faith_loss = F.cross_entropy(logits_gb_masked,
        torch.zeros(batch_size).long().to(logits_gb_masked.device))
    
    if original_logits is not None:
        batch_kl = F.kl_div(
            original_logits.to(log_probs_target_masked.device).log_softmax(dim=-1),
            log_probs_target_masked,
            log_target=True
        ).cpu()
    else:
        batch_kl = None

    batch_n_correct = batch_pred.sum().item()

    results = {
        'faith': batch_faith_loss,
        'kl_div': batch_kl,
        'n_correct': batch_n_correct,
    }

    return results

import torch
import torch.nn.functional as F


def compute_complete_loss_CoT(
    batch_logits_reversed: torch.Tensor,
    batch_inputs: dict,
):
    """
    Completeness loss: encourage reversed-mask model to be uniform (max entropy).

    Parameters
    ----------
    batch_logits_reversed:
        Tensor [B, T, V], logits from reversed-mask model.
    batch_inputs:
        Must contain:
          - "input_ids": [B, T]
          - "loss_weights": [B, T]
        Optional:
          - "attention_mask": [B, T]

    Returns
    -------
    results : dict
        {
            'complete': scalar loss,
            'n_total': number of active weighted positions
        }
    """
    input_ids = batch_inputs["input_ids"]
    loss_weights = batch_inputs["loss_weights"].to(batch_logits_reversed.device)

    if "attention_mask" in batch_inputs:
        attention_mask = batch_inputs["attention_mask"].to(batch_logits_reversed.device).float()
    else:
        attention_mask = torch.ones_like(input_ids, dtype=torch.float32, device=batch_logits_reversed.device)

    # Teacher forcing shift
    logits = batch_logits_reversed[:, :-1, :]      # [B, T-1, V]
    weights = loss_weights[:, :-1] * attention_mask[:, 1:]  # [B, T-1]

    B, Tm1, V = logits.shape

    # log probs
    log_probs = F.log_softmax(logits, dim=-1)      # [B, T-1, V]

    # Cross-entropy with uniform target:
    # CE(U, p) = - (1/V) * sum_v log p(v)
    ce_uniform = -log_probs.mean(dim=-1)           # [B, T-1]

    weighted_ce = ce_uniform * weights
    denom = weights.sum().clamp_min(1.0)

    batch_complete_loss = weighted_ce.sum() / denom
    batch_n_total = int((weights > 0).sum().item())

    results = {
        "complete": batch_complete_loss,
        "n_total": batch_n_total,
    }

    return results


def compute_faith_loss_multi_label(batch_logits_masked, batch_inputs, original_logits=None):
    # batch_logits: (B, seq_len, answer_idx_vocab_size)
    batch_seq_lens = batch_inputs['seq_lens']
    batch_size = batch_logits_masked.shape[0]
    batch_labels = batch_inputs['answer_idx'].to(batch_logits_masked.device)

    batch_logits_masked_target = batch_logits_masked[torch.arange(batch_size), batch_seq_lens - 1]  # (B, answer_idx_vocab_size)
    batch_pred = torch.argsort(batch_logits_masked_target, -1)[:, -1]  # (B)
    
    batch_faith_loss = F.cross_entropy(batch_logits_masked_target, batch_labels)
    if original_logits is not None:
        batch_kl = F.kl_div(
            F.log_softmax(original_logits.to(batch_logits_masked.device), -1), 
            F.log_softmax(batch_logits_masked_target, -1),
            reduction='batchmean',
            log_target=True
        ).cpu()
    else:
        batch_kl = None

    batch_n_correct = (batch_labels == batch_pred).sum().cpu().item()

    results = {
        'faith': batch_faith_loss,
        'kl_div': batch_kl,
        'n_correct': batch_n_correct,
    }

    return results


def compute_complete_loss_multi_label(batch_logits_masked, batch_inputs):
    """
    batch_logits_masked: (B, seq_len, C)
    """
    batch_seq_lens = batch_inputs['seq_lens']
    B = batch_logits_masked.shape[0]
    C = batch_logits_masked.shape[-1]

    final_logits = batch_logits_masked[
        torch.arange(B), batch_seq_lens - 1
    ]  # (B, C)

    log_q = F.log_softmax(final_logits, dim=-1)
    q = torch.exp(log_q)

    log_uniform = -math.log(C)

    # KL(q || uniform)
    kl_q_u = (q * (log_q - log_uniform)).sum(dim=-1).mean()

    return kl_q_u, final_logits


# def compute_complete_loss_multi_label(batch_logits_masked, batch_inputs):
#     # batch_logits: (B, seq_len, answer_idx_vocab_size)
#     batch_seq_lens = batch_inputs['seq_lens']
#     batch_size = batch_logits_masked.shape[0]

#     batch_logits_masked_target = batch_logits_masked[torch.arange(batch_size), batch_seq_lens - 1]  # (B, answer_idx_vocab_size)

#     batch_probs_uniform = torch.ones(batch_logits_masked_target.shape).to(batch_logits_masked_target.device) * (1. / batch_logits_masked_target.shape[-1])
#     batch_complete_loss = F.cross_entropy(batch_logits_masked_target, batch_probs_uniform)
    
#     return batch_complete_loss, batch_logits_masked_target