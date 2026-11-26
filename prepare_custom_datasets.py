import argparse
import os
import glob
from math import gcd
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm


def resolve_kaggle_path(candidates):
    for path in candidates:
        if os.path.isdir(path):
            return path
    return candidates[0]


def convert_to_flac_16k(src_path, dst_path):
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    data, sr = sf.read(src_path, dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    if sr != 16000:
        g = gcd(16000, sr)
        data = resample_poly(data, 16000 // g, sr // g)
    sf.write(dst_path, data, 16000, format="FLAC")


def prepare_for_original(input_root="./for-original", output_root="DATA_FOR_ORIGINAL", splits=None):
    """
    Estrutura: <input_root>/{training,validation,testing}/{real,fake}/*.(wav|mp3|flac)
    """
    if not os.path.isdir(input_root):
        print(f"Aviso: Diretório '{input_root}' não encontrado. Pulando FoR.")
        return

    if splits is None:
        splits = ["training", "validation", "testing"]

    for split in splits:
        split_dir = os.path.join(input_root, split)
        if not os.path.isdir(split_dir):
            continue

        protocol_lines = []
        for label_folder, asv_label in [("real", "bonafide"), ("fake", "spoof")]:
            files = []
            for ext in ("*.wav", "*.mp3", "*.flac", "*.ogg"):
                files.extend(glob.glob(os.path.join(split_dir, label_folder, ext)))

            for idx, fpath in enumerate(tqdm(files, desc=f"FoR-orig {split}/{label_folder}")):
                audio_id = f"{split}_{label_folder}_{idx:06d}"
                dst_flac = os.path.join(output_root, "flac", f"{audio_id}.flac")
                try:
                    convert_to_flac_16k(fpath, dst_flac)
                    protocol_lines.append(f"SPK_FOR {audio_id} - {label_folder} {asv_label}\n")
                except Exception as e:
                    print(f"Erro em {fpath}: {e}")

        proto_path = os.path.join(output_root, f"protocol_{split}.txt")
        with open(proto_path, "w") as f:
            f.writelines(protocol_lines)
        print(f"Salvo: {proto_path} ({len(protocol_lines)} áudios)")


def prepare_fake_braccent(input_root="./Fake_BrAccent", output_root="./DATA_BRACCENT"):
    """
    Estrutura: <input_root>/<Sotaque>/<Feminino|Masculino>/<FAKE|REAL>/*.mp3
    """
    if not os.path.isdir(input_root):
        print(f"Aviso: Diretório '{input_root}' não encontrado. Pulando Fake-BrAccent.")
        return

    all_files = []
    for ext in ("*.mp3", "*.wav", "*.flac", "*.ogg", "*.MP3", "*.WAV"):
        all_files.extend(glob.glob(os.path.join(input_root, "**", ext), recursive=True))
    all_files = sorted(all_files)

    protocol_lines = []
    skipped_duplicates = 0

    for idx, fpath in enumerate(tqdm(all_files, desc="Convertendo Fake-BrAccent")):
        filename = os.path.basename(fpath)

        if "(" in filename and ")" in filename:
            skipped_duplicates += 1
            continue

        rel_parts = os.path.relpath(fpath, input_root).split(os.sep)
        if len(rel_parts) < 4:
            continue

        accent = rel_parts[0].strip().replace(" ", "_")
        gender = rel_parts[1].strip().replace(" ", "_")
        label_dir = rel_parts[2].strip().upper()

        if label_dir == "FAKE":
            asv_label = "spoof"
        elif label_dir == "REAL":
            asv_label = "bonafide"
        else:
            continue

        name_parts = filename.split("_")
        spk_id = name_parts[2] if len(name_parts) >= 3 else f"SPK_{idx:04d}"

        group_tag = f"{accent}_{gender}"
        audio_id = f"br_{accent.lower()}_{gender.lower()}_{idx:06d}"
        dst_flac = os.path.join(output_root, "flac", f"{audio_id}.flac")

        try:
            convert_to_flac_16k(fpath, dst_flac)
            protocol_lines.append(f"{spk_id} {audio_id} - {group_tag} {asv_label}\n")
        except Exception as e:
            print(f"Erro ao converter {fpath}: {e}")

    proto_path = os.path.join(output_root, "protocol_testing.txt")
    with open(proto_path, "w") as f:
        f.writelines(protocol_lines)

    n_bona = sum(1 for l in protocol_lines if l.endswith("bonafide\n"))
    n_spoof = sum(1 for l in protocol_lines if l.endswith("spoof\n"))
    print(f"Concluído! Total: {len(protocol_lines)} (bonafide={n_bona}, spoof={n_spoof})")
    print(f"Duplicados ignorados: {skipped_duplicates}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepara datasets externos para o AASIST.")
    parser.add_argument(
        "--env",
        type=str,
        choices=["local", "kaggle"],
        default="local",
        help="Ambiente de execução: 'local' (padrão) ou 'kaggle'",
    )
    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="No FoR, converte apenas o split 'testing' (economiza tempo e disco).",
    )
    args = parser.parse_args()

    if args.env == "kaggle":
        for_root = resolve_kaggle_path([
            "/kaggle/input/the-fake-or-real-dataset/for-original/for-original",
            "/kaggle/input/the-fake-or-real-dataset/for-original",
        ])
        br_root = resolve_kaggle_path([
            "/kaggle/input/fake-braccent/Fake_BrAccent",
            "/kaggle/input/fake-braccent",
        ])
    else:
        for_root = "./for-original"
        br_root = "./Fake_BrAccent"

    splits = ["testing"] if args.eval_only else ["training", "validation", "testing"]
    prepare_for_original(input_root=for_root, splits=splits)
    prepare_fake_braccent(input_root=br_root)