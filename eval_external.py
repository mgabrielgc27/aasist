import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, roc_auc_score
from tqdm import tqdm

from data_utils import Dataset_ASVspoof2019_devNeval, genSpoof_list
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="./config/AASIST.conf")
    parser.add_argument("--data_dir", type=str, required=True, help="Ex: ./DATA_FOR_NORM/")
    parser.add_argument("--protocol", type=str, required=True, help="Ex: ./DATA_FOR_NORM/protocol_testing.txt")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = json.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Model(config["model_config"]).to(device)
    model.load_state_dict(torch.load(config["model_path"], map_location=device))
    model.eval()

    file_eval = genSpoof_list(dir_meta=args.protocol, is_train=False, is_eval=True)
    eval_set = Dataset_ASVspoof2019_devNeval(list_IDs=file_eval, base_dir=Path(args.data_dir))
    eval_loader = DataLoader(eval_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    scores_dict = {}
    with torch.inference_mode():
        for batch_x, utt_id in tqdm(eval_loader, desc="Avaliando"):
            batch_x = batch_x.to(device)
            _, batch_out = model(batch_x)
            # Índice 1 corresponde ao logit da classe bona-fide
            batch_score = batch_out[:, 1].cpu().numpy().ravel()
            for f_id, score in zip(utt_id, batch_score):
                scores_dict[f_id] = score

    # Lê metadados para separar bonafide, spoof e grupos (ex: sotaques)
    bona_scores, spoof_scores = [], []
    group_scores = {}

    with open(args.protocol, "r") as f:
        for line in f:
            _, utt_id, _, group, label = line.strip().split()
            score = scores_dict[utt_id]
            group_scores.setdefault(group, {"bonafide": [], "spoof": []})
            if label == "bonafide":
                bona_scores.append(score)
                group_scores[group]["bonafide"].append(score)
            else:
                spoof_scores.append(score)
                group_scores[group]["spoof"].append(score)

    eer, auc = compute_eer(bona_scores, spoof_scores)
    print(f"\n=== Resultado Geral ({args.protocol}) ===")
    print(f"EER: {eer:.2f}% | AUC-ROC: {auc:.4f}")

    # Se houver grupos com ambas as classes (como os sotaques no Fake-BrAccent)
    for grp, vals in sorted(group_scores.items()):
        if len(vals["bonafide"]) > 0 and len(vals["spoof"]) > 0:
            g_eer, g_auc = compute_eer(vals["bonafide"], vals["spoof"])
            print(f"  -> Grupo [{grp}]: EER = {g_eer:.2f}% | AUC = {g_auc:.4f} "
                  f"(bona={len(vals['bonafide'])}, spoof={len(vals['spoof'])})")


if __name__ == "__main__":
    main()