import torch
import torch.nn as nn
from typing import Optional, Union, Dict, Any
import torch.nn.functional as F
import pathlib as Path

# from persist import neural_persistence_of_module_linears, mst_neural_persistence_of_module_linears


# your head class (copy/paste or import)
class TrainableHead(nn.Module):
    def __init__(self, hidden_dim: int = 768, out_dim: int = 1, dropout: float = 0.0):
        """
        out_dim:
          - 1 : binary (or single-value regression)
          - C (>1) : multiclass (single-label) or multi-label (choose loss accordingly)
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.ln = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(hidden_dim, out_dim)

    def forward(self, pooled: torch.Tensor):
        # pooled: (B, H)
        x = self.ln(pooled)
        x = self.drop(x)
        logits = self.fc(x)                   # (B, out_dim)
        # return shape (B,) for out_dim==1 (backwards-compatible) else (B, out_dim)
        return logits.squeeze(-1) if logits.shape[-1] == 1 else logits


def _strip_module_prefix(state_dict: dict, prefix: str = "module.") -> dict:
    """Strip a common prefix (like 'module.') from keys if present."""
    if not any(k.startswith(prefix) for k in state_dict.keys()):
        return state_dict
    new_sd = {}
    for k, v in state_dict.items():
        if k.startswith(prefix):
            new_sd[k[len(prefix):]] = v
        else:
            new_sd[k] = v
    return new_sd

def save_head(head: "TrainableHead", path: Union[str, Path], extra_meta: Optional[Dict[str, Any]] = None) -> None:
        payload = {
            "head_state_dict": head.state_dict(),
            "hidden_dim": head.hidden_dim,
            "out_dim": head.out_dim,
        }
        if extra_meta:
            payload.update(extra_meta)
        torch.save(payload, path)

def load_head(head_path: str,
              device: Optional[torch.device] = None,
              set_eval: bool = True,
              in_dim: int = 768,
              out_dim: int = 1,
              strict_load: bool = True) -> "TrainableHead":
    """
    Load a saved head state dict and return a TrainableHead(in_dim, out_dim=out_dim).

    Args:
      head_path: path to torch.save(...) file you created.
      device: torch.device or device string where you want the head placed (e.g. 'cuda:0' or 'cpu').
              If None, head is loaded to CPU.
      set_eval: if True, call head.eval() to disable dropout (recommended).
      out_dim: the desired output dimension for the instantiated head (e.g. 20).
      in_dim: the desired input/hidden dimension for the instantiated head (if provided,
              the loader will NOT attempt to infer hidden_dim from the checkpoint).
      strict_load: if True, require the saved state_dict to exactly match the instantiated head.
                   If False and the saved fc.* shapes mismatch, the fc.* keys will be skipped and
                   the rest loaded with strict=False (fc will be freshly initialized).
    Returns:
      instantiated and state-loaded TrainableHead with parameters frozen.
    """
    # resolve device
    target_device = torch.device(device) if device is not None else torch.device("cpu")
    ckpt = torch.load(head_path, map_location=target_device)

    # robustly find head state dict
    head_sd = None
    if isinstance(ckpt, dict):
        for key in ("head_state_dict", "head", "head_state", "state_dict"):
            if key in ckpt and isinstance(ckpt[key], dict):
                head_sd = ckpt[key]
                break
    # maybe the file *is* the state_dict (direct save)
    if head_sd is None and isinstance(ckpt, dict) and any(k.endswith(".fc.weight") or k == "fc.weight" or k.startswith("fc.") for k in ckpt.keys()):
        head_sd = ckpt
    if head_sd is None:
        raise KeyError("Could not find head state dict in checkpoint. Keys: " + ", ".join(sorted(ckpt.keys())))

    # strip common prefixes like "module."
    head_sd = _strip_module_prefix(head_sd)

    # instantiate head (TrainableHead must accept signature TrainableHead(hidden_dim, out_dim=...))
    head = TrainableHead(in_dim, out_dim)

    # attempt to load state_dict
    try:
        head.load_state_dict(head_sd)
    except Exception as e:
        if not strict_load:
            # drop fc.* keys (weight/bias) if they exist and might mismatch shapes
            filtered_sd = {k: v for k, v in head_sd.items()
                           if not (k.endswith(".fc.weight") or k.endswith(".fc.bias") or k == "fc.weight" or k == "fc.bias")}
            load_result = head.load_state_dict(filtered_sd, strict=False)
            # optionally: you can inspect load_result.missing_keys / unexpected_keys if needed
        else:
            raise RuntimeError(
                f"Failed to load head state_dict (strict=True). Error: {e}\n"
                f"Pass strict_load=False if you want to reuse non-fc params and reinitialize the final fc for new in_dim/out_dim."
            ) from e

    head.to(target_device)

    # freeze parameters
    for p in head.parameters():
        p.requires_grad = False

    if set_eval:
        head.eval()

    return head


def evaluate_and_snapshot(my_model, head, dataloader, device, p_num=2.0):
    """
    Runs one eval pass on `dataloader` to compute accuracy and F1, then computes persistence
    from the current head weights. Returns (accuracy, f1_micro, persist_dict_with_f1).
    """

    head.eval()
    my_model.eval()

    correct = 0
    total = 0

    # accumulators for F1 (float)
    tp_sum = 0.0
    fp_sum = 0.0
    fn_sum = 0.0

    # for macro per-class (only filled for multi-class case)
    per_class_tp = None
    per_class_fp = None
    per_class_fn = None
    num_classes_for_macro = None

    with torch.no_grad():
        for batch in dataloader:
            input_values = batch["tokens"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch.get("attention_mask", None)
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)

            my_model_out = my_model(input_values, attention_mask=attention_mask).last_hidden_state
            pooled = F.adaptive_avg_pool1d(my_model_out.transpose(1, 2), 1).squeeze(-1)

            logits = head(pooled)

            # Accuracy: handle standard multi-class prediction (argmax) if logits have >1 dim and labels are 1D
            if logits.dim() == 2 and logits.size(1) > 1 and labels.dim() == 1:
                probs = torch.softmax(logits, dim=1)  # (B, C)

                # multi-class classification (use argmax)
                preds_class = probs.argmax(dim=1)
                correct += int((preds_class == labels.long()).sum().item())
                total += labels.size(0)

                # Build one-hot representations for F1 counting
                # num_classes = logits.size(1)
                # num_classes_for_macro = num_classes

                # preds_oh = F.one_hot(preds_class.to(torch.long), num_classes=num_classes)  # (B, C)
                # labels_oh = F.one_hot(labels.to(torch.long), num_classes=num_classes)        # (B, C)

                # # accumulate per-class TP/FP/FN
                # tp = (preds_oh & labels_oh).sum(dim=0).float()            # (C,)
                # fp = (preds_oh & (1 - labels_oh)).sum(dim=0).float()
                # fn = ((1 - preds_oh) & labels_oh).sum(dim=0).float()

                # if per_class_tp is None:
                #     per_class_tp = tp.clone()
                #     per_class_fp = fp.clone()
                #     per_class_fn = fn.clone()
                # else:
                #     per_class_tp += tp
                #     per_class_fp += fp
                #     per_class_fn += fn

                # # also accumulate micro sums
                # tp_sum += tp.sum().item()
                # fp_sum += fp.sum().item()
                # fn_sum += fn.sum().item()

            else:
                # assert False
                # binary or multi-label case: labels and preds should have same shape
                # try to squeeze trailing singleton dims
                # Make binary predictions from sigmoid threshold unless we detect multi-class usage
                probs = torch.sigmoid(logits)

                # Normalize shapes: preds and labels should be comparable
                preds = (probs > 0.5).long()

                preds_tensor = preds
                labels_tensor = labels
                if preds_tensor.dim() == 2 and preds_tensor.size(1) == 1:
                    preds_tensor = preds_tensor.squeeze(1)
                if labels_tensor.dim() == 2 and labels_tensor.size(1) == 1:
                    labels_tensor = labels_tensor.squeeze(1)

                # If labels are class indices but preds are binary vectors (rare), try to handle,
                # but typical case here is preds and labels same shape.
                if preds_tensor.shape != labels_tensor.shape:
                    assert False
                    # fallback: try argmax on preds if preds has class dim and labels 1D
                    if preds_tensor.dim() == 2 and labels_tensor.dim() == 1 and preds_tensor.size(1) > 1:
                        preds_class = preds_tensor.argmax(dim=1)
                        correct += (preds_class == labels_tensor.long()).sum().item()
                        total += labels_tensor.size(0)
                        # convert to one-hot for accumulation
                        num_classes = preds_tensor.size(1)
                        preds_oh = F.one_hot(preds_class.to(torch.long), num_classes=num_classes)
                        labels_oh = F.one_hot(labels_tensor.to(torch.long), num_classes=num_classes)
                        tp = (preds_oh & labels_oh).sum(dim=0).float()
                        fp = (preds_oh & (1 - labels_oh)).sum(dim=0).float()
                        fn = ((1 - preds_oh) & labels_oh).sum(dim=0).float()

                        if per_class_tp is None:
                            per_class_tp = tp.clone()
                            per_class_fp = fp.clone()
                            per_class_fn = fn.clone()
                        else:
                            per_class_tp += tp
                            per_class_fp += fp
                            per_class_fn += fn

                        tp_sum += tp.sum().item()
                        fp_sum += fp.sum().item()
                        fn_sum += fn.sum().item()
                    else:
                        # shapes incompatible; try to flatten and compute binary F1
                        preds_flat = preds_tensor.view(-1).float()
                        labels_flat = labels_tensor.view(-1).float()
                        correct += (preds_flat.long() == labels_flat.long()).sum().item()
                        total += labels_flat.size(0)

                        tp = (preds_flat * labels_flat).sum().item()
                        fp = (preds_flat * (1 - labels_flat)).sum().item()
                        fn = ((1 - preds_flat) * labels_flat).sum().item()
                        tp_sum += tp
                        fp_sum += fp
                        fn_sum += fn
                else:
                    # shapes match -> binary or multi-label; accuracy for single-label binary needs special handling
                    if preds_tensor.dim() == 1:
                        # binary single-output
                        correct += (preds_tensor.long() == labels_tensor.long()).sum().item()
                        total += labels_tensor.size(0)
                    else:
                        assert False
                        # multi-label: define accuracy as exact-match on all labels? keep original behavior: elementwise compare
                        correct += (preds_tensor.long() == labels_tensor.long()).all(dim=1).sum().item()
                        total += labels_tensor.size(0)

                    preds_flat = preds_tensor.view(-1).float()
                    labels_flat = labels_tensor.view(-1).float()
                    tp = (preds_flat * labels_flat).sum().item()
                    fp = (preds_flat * (1 - labels_flat)).sum().item()
                    fn = ((1 - preds_flat) * labels_flat).sum().item()
                    tp_sum += tp
                    fp_sum += fp
                    fn_sum += fn

    # compute accuracy
    acc = correct / max(total, 1)

    # compute micro precision/recall/f1
    eps = 1e-8
    # micro_precision = tp_sum / (tp_sum + fp_sum + eps)
    # micro_recall = tp_sum / (tp_sum + fn_sum + eps)
    # f1_micro = 2 * micro_precision * micro_recall / (micro_precision + micro_recall + eps)

    # compute macro f1 if per-class counts are available (multi-class)
    # f1_macro = None
    # if per_class_tp is not None:
    #     prec_per_class = per_class_tp / (per_class_tp + per_class_fp + eps)
    #     rec_per_class = per_class_tp / (per_class_tp + per_class_fn + eps)
    #     f1_per_class = 2 * prec_per_class * rec_per_class / (prec_per_class + rec_per_class + eps)
    #     f1_macro = f1_per_class.mean().item()

    # persistence part (unchanged)
    # persist_dict = compute_head_persistence_details(head, p_num=p_num)
    # mst_persist_dict = compute_head_persistence_details(head, p_num=p_num, use_mst=True)
    # new_dict = {
    #     "overall_normalized": persist_dict["overall_normalized"],
    #     "mst_overall_normalized": mst_persist_dict["overall_normalized"],
    #     "f1_micro": float(f1_micro),
    # }
    # if f1_macro is not None:
    #     new_dict["f1_macro"] = float(f1_macro)

    # return acc, float(f1_micro)
    return acc, -1


# def compute_head_persistence_details(head_module, p_num=2.0, use_mst=False):
#     """
#     Returns dict:
#       {
#         "per_layer": {layer_name: (total, normalized), ...},
#         "overall_total": float,
#         "overall_normalized": float
#       }
#     """
#     if use_mst:
#         raw = mst_neural_persistence_of_module_linears(head_module, p_num=p_num)
#     else:
#         raw = neural_persistence_of_module_linears(head_module, p_num=p_num)
    
#     per_layer = {}
#     overall_total = 0.0
#     overall_norm = 0.0
#     for lname, info in raw.items():
#         t = float(info.get("total_persistence", 0.0))
#         tn = float(info.get("total_persistence_normalized", 0.0))
#         per_layer[lname or "<linear>"] = (t, tn)
#         overall_total += t
#         overall_norm += tn
#     return {"per_layer": per_layer, "overall_total": overall_total, "overall_normalized": overall_norm}


def evaluate_encoder(my_model, head, dataloader, device, p_num=2.0):
    """
    Runs one eval pass on `dataloader` to compute accuracy and F1, then computes persistence
    from the current head weights. Returns (accuracy, f1_micro, persist_dict_with_f1).
    """

    head.eval()
    my_model.eval()

    correct = 0
    total = 0

    # accumulators for F1 (float)
    tp_sum = 0.0
    fp_sum = 0.0
    fn_sum = 0.0

    # for macro per-class (only filled for multi-class case)
    per_class_tp = None
    per_class_fp = None
    per_class_fn = None
    num_classes_for_macro = None

    with torch.no_grad():
        for batch in dataloader:
            input_values = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch.get("pad_mask", None)
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)

            my_model_out = my_model(input_values, attention_mask)[0]

            logits = head(my_model_out)

            # Accuracy: handle standard multi-class prediction (argmax) if logits have >1 dim and labels are 1D
            if logits.dim() == 2 and logits.size(1) > 1 and labels.dim() == 1:
                probs = torch.softmax(logits, dim=1)  # (B, C)

                # multi-class classification (use argmax)
                preds_class = probs.argmax(dim=1)
                correct += int((preds_class == labels.long()).sum().item())
                total += labels.size(0)

                # Build one-hot representations for F1 counting
                num_classes = logits.size(1)
                num_classes_for_macro = num_classes

                preds_oh = F.one_hot(preds_class.to(torch.long), num_classes=num_classes)  # (B, C)
                labels_oh = F.one_hot(labels.to(torch.long), num_classes=num_classes)        # (B, C)

                # accumulate per-class TP/FP/FN
                tp = (preds_oh & labels_oh).sum(dim=0).float()            # (C,)
                fp = (preds_oh & (1 - labels_oh)).sum(dim=0).float()
                fn = ((1 - preds_oh) & labels_oh).sum(dim=0).float()

                if per_class_tp is None:
                    per_class_tp = tp.clone()
                    per_class_fp = fp.clone()
                    per_class_fn = fn.clone()
                else:
                    per_class_tp += tp
                    per_class_fp += fp
                    per_class_fn += fn

                # also accumulate micro sums
                tp_sum += tp.sum().item()
                fp_sum += fp.sum().item()
                fn_sum += fn.sum().item()

            else:
                # assert False
                # binary or multi-label case: labels and preds should have same shape
                # try to squeeze trailing singleton dims
                # Make binary predictions from sigmoid threshold unless we detect multi-class usage
                probs = torch.sigmoid(logits)

                # Normalize shapes: preds and labels should be comparable
                preds = (probs > 0.5).long()

                preds_tensor = preds
                labels_tensor = labels
                if preds_tensor.dim() == 2 and preds_tensor.size(1) == 1:
                    preds_tensor = preds_tensor.squeeze(1)
                if labels_tensor.dim() == 2 and labels_tensor.size(1) == 1:
                    labels_tensor = labels_tensor.squeeze(1)

                # If labels are class indices but preds are binary vectors (rare), try to handle,
                # but typical case here is preds and labels same shape.
                if preds_tensor.shape != labels_tensor.shape:
                    assert False
                    # fallback: try argmax on preds if preds has class dim and labels 1D
                    if preds_tensor.dim() == 2 and labels_tensor.dim() == 1 and preds_tensor.size(1) > 1:
                        preds_class = preds_tensor.argmax(dim=1)
                        correct += (preds_class == labels_tensor.long()).sum().item()
                        total += labels_tensor.size(0)
                        # convert to one-hot for accumulation
                        num_classes = preds_tensor.size(1)
                        preds_oh = F.one_hot(preds_class.to(torch.long), num_classes=num_classes)
                        labels_oh = F.one_hot(labels_tensor.to(torch.long), num_classes=num_classes)
                        tp = (preds_oh & labels_oh).sum(dim=0).float()
                        fp = (preds_oh & (1 - labels_oh)).sum(dim=0).float()
                        fn = ((1 - preds_oh) & labels_oh).sum(dim=0).float()

                        if per_class_tp is None:
                            per_class_tp = tp.clone()
                            per_class_fp = fp.clone()
                            per_class_fn = fn.clone()
                        else:
                            per_class_tp += tp
                            per_class_fp += fp
                            per_class_fn += fn

                        tp_sum += tp.sum().item()
                        fp_sum += fp.sum().item()
                        fn_sum += fn.sum().item()
                    else:
                        # shapes incompatible; try to flatten and compute binary F1
                        preds_flat = preds_tensor.view(-1).float()
                        labels_flat = labels_tensor.view(-1).float()
                        correct += (preds_flat.long() == labels_flat.long()).sum().item()
                        total += labels_flat.size(0)

                        tp = (preds_flat * labels_flat).sum().item()
                        fp = (preds_flat * (1 - labels_flat)).sum().item()
                        fn = ((1 - preds_flat) * labels_flat).sum().item()
                        tp_sum += tp
                        fp_sum += fp
                        fn_sum += fn
                else:
                    # shapes match -> binary or multi-label; accuracy for single-label binary needs special handling
                    if preds_tensor.dim() == 1:
                        # binary single-output
                        correct += (preds_tensor.long() == labels_tensor.long()).sum().item()
                        total += labels_tensor.size(0)
                    else:
                        assert False
                        # multi-label: define accuracy as exact-match on all labels? keep original behavior: elementwise compare
                        correct += (preds_tensor.long() == labels_tensor.long()).all(dim=1).sum().item()
                        total += labels_tensor.size(0)

                    preds_flat = preds_tensor.view(-1).float()
                    labels_flat = labels_tensor.view(-1).float()
                    tp = (preds_flat * labels_flat).sum().item()
                    fp = (preds_flat * (1 - labels_flat)).sum().item()
                    fn = ((1 - preds_flat) * labels_flat).sum().item()
                    tp_sum += tp
                    fp_sum += fp
                    fn_sum += fn

    # compute accuracy
    acc = correct / max(total, 1)

    # compute micro precision/recall/f1
    eps = 1e-8
    micro_precision = tp_sum / (tp_sum + fp_sum + eps)
    micro_recall = tp_sum / (tp_sum + fn_sum + eps)
    f1_micro = 2 * micro_precision * micro_recall / (micro_precision + micro_recall + eps)

    # compute macro f1 if per-class counts are available (multi-class)
    f1_macro = None
    if per_class_tp is not None:
        prec_per_class = per_class_tp / (per_class_tp + per_class_fp + eps)
        rec_per_class = per_class_tp / (per_class_tp + per_class_fn + eps)
        f1_per_class = 2 * prec_per_class * rec_per_class / (prec_per_class + rec_per_class + eps)
        f1_macro = f1_per_class.mean().item()

    # persistence part (unchanged)
    # persist_dict = compute_head_persistence_details(head, p_num=p_num)
    # mst_persist_dict = compute_head_persistence_details(head, p_num=p_num, use_mst=True)
    # new_dict = {
    #     "overall_normalized": persist_dict["overall_normalized"],
    #     "mst_overall_normalized": mst_persist_dict["overall_normalized"],
    #     "f1_micro": float(f1_micro),
    # }
    # if f1_macro is not None:
    #     new_dict["f1_macro"] = float(f1_macro)

    return acc, float(f1_micro)

