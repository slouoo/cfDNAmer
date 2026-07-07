import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

try:
    from sklearn.metrics import roc_auc_score, roc_curve
except ImportError:
    print("Please install scikit-learn: pip install scikit-learn")
    roc_auc_score = None
    roc_curve = None


def validate(model, val_loader, device, criterion_focal, config, phase, output_dir, step_num):
    model.eval()
    stats = defaultdict(lambda: torch.zeros(2, device=device))
    total_val_loss = 0.0
    val_steps = 0
    max_val_steps = 800

    all_targets, all_preds, all_covs = [], [], []

    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if i >= max_val_steps:
                break

            input_ids = batch["input_ids"].to(device)
            meth_val = batch["meth_val"].to(device)
            meth_ind = batch["meth_ind"].to(device)
            meth_cov = batch["meth_cov"].to(device)
            frag_len = batch["frag_len"].to(device)
            real_len = batch["real_len"].to(device)
            start_pos = batch["start_pos"].to(device)
            chrom_id = batch["chrom_id"].to(device)

            pad_mask = (input_ids != 5).long()
            bsz, _ = input_ids.shape

            input_ids_eval = input_ids.clone()
            labels_mlm = torch.full_like(input_ids, fill_value=-100)

            if phase == 1:
                prob_matrix = torch.full(labels_mlm.shape, 0.15, device=device)
                prob_matrix.masked_fill_(pad_mask == 0, 0.0)
                masked_indices = torch.bernoulli(prob_matrix).bool()
                labels_mlm[masked_indices] = input_ids[masked_indices]
                input_ids_eval[masked_indices] = 6
            elif phase == 3:
                for b in range(bsz):
                    length = real_len[b].item()
                    if length < 8:
                        continue
                    input_ids_eval[b, 0:4] = 6
                    labels_mlm[b, 0:4] = input_ids[b, 0:4]
                    input_ids_eval[b, length - 4 : length] = 6
                    labels_mlm[b, length - 4 : length] = input_ids[b, length - 4 : length]

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                meth_logits, lm_logits = model(
                    input_ids_eval,
                    meth_ind,
                    frag_len,
                    chrom_id,
                    start_pos,
                    attention_mask=pad_mask,
                )

            if phase == 2:
                valid_mask = (meth_ind == 1) & (pad_mask == 1)
                if valid_mask.sum() > 0:
                    loss = criterion_focal(
                        meth_logits.view(-1), meth_val.view(-1), valid_mask.view(-1)
                    )
                    total_val_loss += loss.item()

                    probs = torch.sigmoid(meth_logits).squeeze(-1)
                    valid_idx = torch.nonzero(valid_mask, as_tuple=True)
                    all_targets.append(meth_val[valid_idx].cpu())
                    all_preds.append(probs[valid_idx].cpu())
                    all_covs.append(meth_cov[valid_idx].cpu())
            elif phase == 1:
                loss = F.cross_entropy(
                    lm_logits.view(-1, config.vocab_size),
                    labels_mlm.view(-1),
                    ignore_index=-100,
                )
                if not torch.isnan(loss):
                    total_val_loss += loss.item()

                valid_mlm = labels_mlm != -100
                if valid_mlm.sum() > 0:
                    preds = torch.argmax(lm_logits, dim=-1)
                    stats["MLM_Acc"][0] += (preds[valid_mlm] == labels_mlm[valid_mlm]).sum()
                    stats["MLM_Acc"][1] += valid_mlm.sum()
            elif phase == 3:
                loss = F.cross_entropy(
                    lm_logits.view(-1, config.vocab_size),
                    labels_mlm.view(-1),
                    ignore_index=-100,
                )
                if not torch.isnan(loss):
                    total_val_loss += loss.item()

                preds = torch.argmax(lm_logits, dim=-1)
                for b in range(bsz):
                    length = real_len[b].item()
                    if length < 8:
                        continue
                    match_5p = (preds[b, 0:4] == labels_mlm[b, 0:4]).all().item()
                    stats["4mer_Exact_Acc"][0] += int(match_5p)
                    stats["4mer_Exact_Acc"][1] += 1

                    match_3p = (
                        preds[b, length - 4 : length] == labels_mlm[b, length - 4 : length]
                    ).all().item()
                    stats["4mer_Exact_Acc"][0] += int(match_3p)
                    stats["4mer_Exact_Acc"][1] += 1

            val_steps += 1

    results = {"Val Loss": total_val_loss / max(1, val_steps)}
    for key, value in stats.items():
        results[key] = (value[0] / value[1] * 100).item() if value[1] > 0 else 0.0

    if phase == 2 and len(all_targets) > 0 and roc_auc_score is not None:
        try:
            y_true = torch.cat(all_targets).float().numpy()
            y_score = torch.cat(all_preds).float().numpy()
            y_cov = torch.cat(all_covs).long().numpy()

            plt.figure(figsize=(10, 8))
            colors = {1: "blue", 3: "orange", 5: "green"}

            for threshold in [1, 3, 5]:
                mask = y_cov >= threshold
                if mask.sum() > 100 and len(np.unique(y_true[mask])) > 1:
                    auc_val = roc_auc_score(y_true[mask], y_score[mask])
                    results[f"AUC_Cov>={threshold}"] = auc_val
                    fpr, tpr, _ = roc_curve(y_true[mask], y_score[mask])
                    plt.plot(
                        fpr,
                        tpr,
                        color=colors[threshold],
                        lw=2,
                        label=f"Cov >= {threshold} (AUC = {auc_val:.4f})",
                    )
                else:
                    results[f"AUC_Cov>={threshold}"] = 0.0

            plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title(f"ROC Curves at Step {step_num}")
            plt.legend(loc="lower right")
            plt.grid(alpha=0.3)
            plt.savefig(os.path.join(output_dir, f"roc_step_{step_num}_phase{phase}.png"))
            plt.close()
        except Exception as exc:
            print(f"Plotting Error: {exc}")

    model.train()
    return results

