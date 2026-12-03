import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, roc_auc_score

from data_utils import Dataset_ASVspoof2019_train, Dataset_ASVspoof2019_devNeval, genSpoof_list
from models.AASIST import Model


def compute_eer(bonafide_scores, spoof_scores):
    y_true = np.concatenate([np.ones(len(bonafide_scores)), np.zeros(len(spoof_scores))])
    y_score = np.concatenate([bonafide_scores, spoof_scores])
    fpr, tpr, _ = roc_curve(y_true, y_score, pos_label=1)
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.absolute((fnr - fpr)))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2.0
    auc = roc_auc_score(y_true, y_score)
    return eer * 100.0, auc


def evaluate(model, loader, protocol_path, device, use_amp):
    model.eval()
    scores_dict = {}
    with torch.inference_mode():
        for batch_x, utt_id in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                _, batch_out = model(batch_x)
            batch_score = batch_out[:, 1].float().cpu().numpy().ravel()
            for f_id, score in zip(utt_id, batch_score):
                scores_dict[f_id] = score

    bona_scores, spoof_scores = [], []
    with open(protocol_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            utt_id, label = parts[1], parts[-1]
            if label == "bonafide":
                bona_scores.append(scores_dict[utt_id])
            else:
                spoof_scores.append(scores_dict[utt_id])
    return compute_eer(bona_scores, spoof_scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="./config/AASIST-L.conf")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--train_proto", type=str, required=True)
    parser.add_argument("--val_proto", type=str, required=True)
    parser.add_argument("--save_path", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--resume_weights", type=str, default=None)
    parser.add_argument("--init_best_eer", type=float, default=100.0)
    parser.add_argument("--freeze_encoder", action="store_true")
    parser.add_argument("--log_interval_sec", type=int, default=300, help="Intervalo de feedback em segundos (300s = 5 min)")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = (device == "cuda")

    if use_amp:
        torch.backends.cudnn.benchmark = True

    print(f"Dispositivo: {device} | AMP FP16: {use_amp}", flush=True)

    with open(args.config, "r") as f:
        config = json.load(f)

    model = Model(config["model_config"]).to(device)
    weights_to_load = args.resume_weights if args.resume_weights else config["model_path"]
    model.load_state_dict(torch.load(weights_to_load, map_location=device))
    print(f"Pesos carregados de: {weights_to_load}", flush=True)

    if args.freeze_encoder:
        for name, param in model.named_parameters():
            if "encoder" in name or "first_bn" in name or "conv_time" in name:
                param.requires_grad = False

    n_workers = min(4, os.cpu_count() or 2)
    d_label_trn, file_train = genSpoof_list(dir_meta=args.train_proto, is_train=True, is_eval=False)
    train_set = Dataset_ASVspoof2019_train(list_IDs=file_train, labels=d_label_trn, base_dir=Path(args.data_dir))
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=n_workers,
        pin_memory=use_amp,
        persistent_workers=(n_workers > 0),
    )

    file_val = genSpoof_list(dir_meta=args.val_proto, is_train=False, is_eval=True)
    val_set = Dataset_ASVspoof2019_devNeval(list_IDs=file_val, base_dir=Path(args.data_dir))
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=n_workers,
        pin_memory=use_amp,
        persistent_workers=(n_workers > 0),
    )

    n_bona = sum(1 for v in d_label_trn.values() if v == 1)
    n_spoof = sum(1 for v in d_label_trn.values() if v == 0)
    weight = torch.FloatTensor([n_bona / (n_bona + n_spoof), n_spoof / (n_bona + n_spoof)]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight)

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-7)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    best_eer = args.init_best_eer
    total_batches = len(train_loader)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        samples_seen = 0
        epoch_start = time.monotonic()
        last_log_time = epoch_start

        for step, (batch_x, batch_y) in enumerate(train_loader, 1):
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.view(-1).type(torch.int64).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                _, batch_out = model(batch_x)
                loss = criterion(batch_out, batch_y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = batch_x.size(0)
            running_loss += loss.item() * bs
            samples_seen += bs

            now = time.monotonic()
            if (now - last_log_time) >= args.log_interval_sec:
                elapsed = now - epoch_start
                pct = (step / total_batches) * 100.0
                eta_min = ((elapsed / step) * (total_batches - step)) / 60.0
                print(
                    f"  [Época {epoch:02d}/{args.epochs:02d}] {pct:5.1f}% ({step}/{total_batches}) | "
                    f"Loss parcial: {running_loss / samples_seen:.4f} | Decorrido: {elapsed/60:.1f}m | ETA época: {eta_min:.1f}m",
                    flush=True,
                )
                last_log_time = now

        scheduler.step()
        val_eer, val_auc = evaluate(model, val_loader, args.val_proto, device, use_amp)
        avg_loss = running_loss / len(train_set)
        epoch_min = (time.monotonic() - epoch_start) / 60.0
        print(
            f"Época {epoch:02d}/{args.epochs:02d} ({epoch_min:.1f}m) | Loss: {avg_loss:.4f} | "
            f"Val EER: {val_eer:.2f}% | Val AUC: {val_auc:.4f}",
            flush=True,
        )

        if val_eer < best_eer:
            best_eer = val_eer
            torch.save(model.state_dict(), args.save_path)
            print(f"  -> Novo melhor modelo salvo em {args.save_path} (Val EER: {best_eer:.2f}%)", flush=True)


if __name__ == "__main__":
    main()