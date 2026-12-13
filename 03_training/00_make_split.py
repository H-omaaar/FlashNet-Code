"""
FLASHNet — Patient-level train / validation / test split
=========================================================
Creates split.npy, the fixed patient split shared by every training and
evaluation script. Same procedure as split_patients() in the original training
pipeline (legacy/train_original_unsupervised_physics.py): patients that have
both a processed volume and a reference FMF map are sorted, shuffled with
random.Random(42), and split 78% / 11% / rest (131 / 18 / 19 of 168 patients).

Output: split.npy in SAVE_DIR  ({"train": [...], "val": [...], "test": [...]})
Requirements: pip install numpy
"""

import os
import random
import numpy as np

PROCESSED_DIR = ""  # REQUIRED: folder of processed patient volumes <pid>.npz (02_extract_and_classify.py)
FMF_DIR = ""        # REQUIRED: folder of reference FMF maps <pid>_fmf.npz (03_generate_fmf_reference.py)
SAVE_DIR = "."      # output folder

SEED = 42
TRAIN_RATIO = 0.78
VAL_RATIO = 0.11


def main():
    proc = set(os.path.splitext(f)[0] for f in os.listdir(PROCESSED_DIR) if f.endswith(".npz"))
    fmf = set(os.path.splitext(f)[0].replace("_fmf", "") for f in os.listdir(FMF_DIR) if f.endswith(".npz"))
    ids = sorted(proc & fmf)
    rng = random.Random(SEED)
    rng.shuffle(ids)
    n = len(ids)
    n_train, n_val = int(n * TRAIN_RATIO), int(n * VAL_RATIO)
    split = {"train": ids[:n_train], "val": ids[n_train:n_train + n_val], "test": ids[n_train + n_val:]}
    os.makedirs(SAVE_DIR, exist_ok=True)
    np.save(os.path.join(SAVE_DIR, "split.npy"), split, allow_pickle=True)
    print(f"  {n} patients -> {len(split['train'])} train / {len(split['val'])} val / {len(split['test'])} test")
    print(f"  Saved {os.path.join(SAVE_DIR, 'split.npy')}")


if __name__ == "__main__":
    main()
