import argparse
import os
import time

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from .config import CfDNAConfig
from .data import JsonlStreamDataset
from .losses import BinaryFocalLoss
from .model import AdvancedCfDNAModel
from .validation import validate


def load_checkpoint_if_available(model, optimizer, scheduler, checkpoint_dir, phase, device):
    ckpt_path = os.path.join(checkpoint_dir, "latest.pt")
    start_step = 0
    best_metric = 0.0

    if os.path.exists(ckpt_path):
        print(f"Loading checkpoint from {ckpt_path} (Resuming current phase)...")
        ckpt = torch.load(ckpt_path, map_location=device)
        state_dict = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model_state_dict"].items()}
        model.load_state_dict(state_dict)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_step = ckpt["global_step"]
        best_metric = ckpt.get("best_metric", 0.0)
        print(f"Resumed successfully from step {start_step}.")
        return start_step, best_metric

    prev_phase = phase - 1
    prev_best_path = f"/root/autodl-tmp/checkpoints_26_4_14_phase{prev_phase}/best.pt"
    if os.path.exists(prev_best_path):
        print(
            f"Starting NEW Phase {phase}. "
            f"Initializing weights from Phase {prev_phase} best model..."
        )
        ckpt = torch.load(prev_best_path, map_location=device)
        state_dict = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model_state_dict"].items()}
        model.load_state_dict(state_dict)
        print(f"Initialized successfully. Starting Phase {phase} from step 0.")

    return start_step, best_metric


def training_step_phase1(model, input_ids, meth_ind, frag_len, chrom_id, start_pos, pad_mask, config):
    labels_mlm = input_ids.clone()
    input_ids_masked = input_ids.clone()

    prob_matrix = torch.full(labels_mlm.shape, 0.15, device=input_ids.device)
    prob_matrix.masked_fill_(pad_mask == 0, 0.0)
    masked_indices = torch.bernoulli(prob_matrix).bool()

    labels_mlm[~masked_indices] = -100
    input_ids_masked[masked_indices] = 6

    _, lm_logits = model(
        input_ids_masked,
        meth_ind,
        frag_len,
        chrom_id,
        start_pos,
        attention_mask=pad_mask,
    )
    return F.cross_entropy(
        lm_logits.view(-1, config.vocab_size),
        labels_mlm.view(-1),
        ignore_index=-100,
    )


def training_step_phase2(
    model, input_ids, meth_val, meth_ind, frag_len, chrom_id, start_pos, pad_mask, focal_loss_fn
):
    meth_logits, _ = model(
        input_ids, meth_ind, frag_len, chrom_id, start_pos, attention_mask=pad_mask
    )
    valid_mask = (meth_ind == 1) & (pad_mask == 1)
    if valid_mask.sum() > 0:
        return focal_loss_fn(meth_logits.view(-1), meth_val.view(-1), valid_mask.view(-1))
    return torch.tensor(0.0, device=input_ids.device)


def training_step_phase3(
    model, input_ids, meth_ind, frag_len, real_len, chrom_id, start_pos, pad_mask, config
):
    labels_mlm = torch.full_like(input_ids, fill_value=-100)
    input_ids_masked = input_ids.clone()
    batch_size, _ = input_ids.shape

    for b in range(batch_size):
        length = real_len[b].item()
        if length < 8:
            continue
        input_ids_masked[b, 0:4] = 6
        labels_mlm[b, 0:4] = input_ids[b, 0:4]
        input_ids_masked[b, length - 4 : length] = 6
        labels_mlm[b, length - 4 : length] = input_ids[b, length - 4 : length]

    _, lm_logits = model(
        input_ids_masked,
        meth_ind,
        frag_len,
        chrom_id,
        start_pos,
        attention_mask=pad_mask,
    )
    return F.cross_entropy(
        lm_logits.view(-1, config.vocab_size),
        labels_mlm.view(-1),
        ignore_index=-100,
    )


def main():
    parser = argparse.ArgumentParser(description="CfDNA Foundation Model Training")
    parser.add_argument(
        "--phase",
        type=int,
        choices=[1, 2, 3],
        required=True,
        help="1: MLM Pretrain | 2: Methylation | 3: End Motif Predict",
    )
    args = parser.parse_args()

    data_dir = "/root/autodl-tmp/Data/26_4_8"
    checkpoint_dir = f"/root/autodl-tmp/checkpoints_26_4_14_phase{args.phase}"
    train_file = os.path.join(data_dir, "final_train.jsonl")
    val_file = os.path.join(data_dir, "final_val.jsonl")

    batch_size = 64
    accum_steps = 16
    learning_rate = 3e-5

    os.makedirs(checkpoint_dir, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    config = CfDNAConfig()
    print(f"=== 启动阶段 {args.phase} 的训练 ===")
    print(f"Using device: {device}")

    train_ds = JsonlStreamDataset(train_file, config, is_training=True)
    val_ds = JsonlStreamDataset(val_file, config, is_training=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        num_workers=8,
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, num_workers=4)

    model = AdvancedCfDNAModel(config).to(device)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.01,
        betas=(0.9, 0.98),
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, 5000, config.total_steps)
    focal_loss_fn = BinaryFocalLoss(alpha=0.18, gamma=1.5).to(device)

    start_step, best_metric = load_checkpoint_if_available(
        model, optimizer, scheduler, checkpoint_dir, args.phase, device
    )

    model = torch.compile(model)
    model.train()
    optimizer.zero_grad()

    data_iter = iter(train_loader)
    pbar_loss = 0.0
    start_time = time.time()

    for step in range(start_step, config.total_steps):
        for _ in range(accum_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)

            input_ids = batch["input_ids"].to(device, non_blocking=True)
            meth_val = batch["meth_val"].to(device, non_blocking=True)
            meth_ind = batch["meth_ind"].to(device, non_blocking=True)
            frag_len = batch["frag_len"].to(device, non_blocking=True)
            real_len = batch["real_len"].to(device, non_blocking=True)
            start_pos = batch["start_pos"].to(device, non_blocking=True)
            chrom_id = batch["chrom_id"].to(device, non_blocking=True)

            pad_mask = (input_ids != 5).long()

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                if args.phase == 1:
                    loss_total = training_step_phase1(
                        model,
                        input_ids,
                        meth_ind,
                        frag_len,
                        chrom_id,
                        start_pos,
                        pad_mask,
                        config,
                    )
                elif args.phase == 2:
                    loss_total = training_step_phase2(
                        model,
                        input_ids,
                        meth_val,
                        meth_ind,
                        frag_len,
                        chrom_id,
                        start_pos,
                        pad_mask,
                        focal_loss_fn,
                    )
                else:
                    loss_total = training_step_phase3(
                        model,
                        input_ids,
                        meth_ind,
                        frag_len,
                        real_len,
                        chrom_id,
                        start_pos,
                        pad_mask,
                        config,
                    )

            loss_total = loss_total / accum_steps
            loss_total.backward()
            pbar_loss += loss_total.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        if step % 50 == 0:
            elapsed = time.time() - start_time
            speed = 50 / elapsed
            lr = scheduler.get_last_lr()[0]
            print(
                f"Step {step}/{config.total_steps} [Phase {args.phase}] | "
                f"Loss: {pbar_loss / 50:.4f} | LR: {lr:.2e} | {speed:.2f} it/s"
            )
            pbar_loss = 0.0
            start_time = time.time()

        if step % 1000 == 0 and step > 0:
            print(f"Validating at step {step}...")
            res = validate(
                model,
                val_loader,
                device,
                focal_loss_fn,
                config,
                args.phase,
                checkpoint_dir,
                step,
            )

            print(f"  >>> Val Loss: {res['Val Loss']:.4f}")
            if args.phase == 2:
                current_metric = res.get("AUC_Cov>=1", 0)
                print(f"  >>> AUC (Cov>=1): {current_metric:.4f}")
                print(f"  >>> AUC (Cov>=3): {res.get('AUC_Cov>=3', 0):.4f}")
            elif args.phase == 1:
                current_metric = res.get("MLM_Acc", 0)
                print(f"  >>> MLM Accuracy: {current_metric:.2f}%")
            else:
                current_metric = res.get("4mer_Exact_Acc", 0)
                print(f"  >>> 4-mer Exact Match Accuracy: {current_metric:.2f}%")

            ckpt = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "global_step": step,
                "best_metric": max(current_metric, best_metric),
            }
            torch.save(ckpt, os.path.join(checkpoint_dir, "latest.pt"))

            if current_metric > best_metric:
                print(
                    f"  >>> New Record! Metric improved from {best_metric:.4f} "
                    f"to {current_metric:.4f}. Saving best model..."
                )
                best_metric = current_metric
                ckpt["best_metric"] = best_metric
                torch.save(ckpt, os.path.join(checkpoint_dir, "best.pt"))


if __name__ == "__main__":
    main()

