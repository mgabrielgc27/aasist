import os
import random
from collections import defaultdict

os.chdir("/kaggle/working/aasist")

if all(os.path.exists(f"DATA_BRACCENT/{p}") for p in ["protocol_train_split.txt", "protocol_val_split.txt", "protocol_test_split.txt"]):
    print("Splits do Fake-BrAccent já existem. Pulando etapa.")
else:
    random.seed(42)
    with open("DATA_BRACCENT/protocol_testing.txt", "r") as f:
        lines = [l.strip() for l in f if l.strip()]

    spk_to_lines = defaultdict(list)
    for line in lines:
        parts = line.split()
        spk_to_lines[(parts[3], parts[0])].append(line)

    group_to_spks = defaultdict(list)
    for (group, spk_id) in spk_to_lines.keys():
        group_to_spks[group].append(spk_id)

    train_lines, val_lines, test_lines = [], [], []
    for group, spks in sorted(group_to_spks.items()):
        random.shuffle(spks)
        n = len(spks)
        n_train = max(1, int(0.70 * n))
        n_val = max(1, int(0.15 * n))

        train_spks = set(spks[:n_train])
        val_spks = set(spks[n_train:n_train + n_val])
        test_spks = set(spks[n_train + n_val:])

        if not test_spks and len(spks) >= 3:
            test_spks.add(val_spks.pop())

        for spk in train_spks:
            train_lines.extend(spk_to_lines[(group, spk)])
        for spk in val_spks:
            val_lines.extend(spk_to_lines[(group, spk)])
        for spk in test_spks:
            test_lines.extend(spk_to_lines[(group, spk)])

    for name, split_lines in [
        ("protocol_train_split.txt", train_lines),
        ("protocol_val_split.txt", val_lines),
        ("protocol_test_split.txt", test_lines),
    ]:
        with open(f"DATA_BRACCENT/{name}", "w") as f:
            f.write("\n".join(split_lines) + "\n")
        n_b = sum(1 for l in split_lines if l.endswith("bonafide"))
        n_s = sum(1 for l in split_lines if l.endswith("spoof"))
        print(f"{name}: {len(split_lines)} áudios (bonafide={n_b}, spoof={n_s})")