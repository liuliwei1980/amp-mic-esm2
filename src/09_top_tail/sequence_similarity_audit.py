# --- path bootstrap (public release; see config/paths.py) ---
import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = Path(os.environ.get("AMP_MIC_BASE", _REPO_ROOT)).resolve()
WORK = Path(os.environ.get("AMP_MIC_WORK", BASE / "AMP_MIC_ESM2_final")).resolve()
# --- end path bootstrap ---

from pathlib import Path
import numpy as np
import pandas as pd
from qmap.toolkit import compute_maximum_identity

ROOT = WORK
OUT = ROOT / "sequence_similarity_audit"
OUT.mkdir(exist_ok=True)

rows = []

for species in ["EC", "SA", "PA", "KP"]:
    for split in range(5):
        train_path = ROOT / "splits" / species / f"split_{split}_train.csv"
        test_path = ROOT / "splits" / species / f"split_{split}_test.csv"

        train = pd.read_csv(train_path)
        test = pd.read_csv(test_path)

        train_seq = train["sequence"].tolist()
        test_seq = test["sequence"].tolist()

        assert not set(train_seq) & set(test_seq)

        print(f"开始：{species} split {split}", flush=True)

        identity = np.asarray(
            compute_maximum_identity(train_seq, test_seq),
            dtype=float
        )

        assert len(identity) == len(test_seq)
        assert np.isfinite(identity).all()

        rows.append({
            "species": species,
            "split": split,
            "n_train": len(train),
            "n_test": len(test),
            "exact_overlap": len(set(train_seq) & set(test_seq)),
            "nearest_identity_mean": identity.mean(),
            "nearest_identity_median": np.median(identity),
            "nearest_identity_q05": np.quantile(identity, 0.05),
            "nearest_identity_q25": np.quantile(identity, 0.25),
            "nearest_identity_q75": np.quantile(identity, 0.75),
            "nearest_identity_q95": np.quantile(identity, 0.95),
            "nearest_identity_max": identity.max(),
            "train_length_mean": train["length"].mean(),
            "test_length_mean": test["length"].mean(),
            "train_length_median": train["length"].median(),
            "test_length_median": test["length"].median()
        })

        pd.DataFrame({
            "test_sample_id": test["sample_id"],
            "nearest_train_identity": identity
        }).to_csv(
            OUT / f"{species}_split_{split}_per_test.csv",
            index=False
        )

summary = pd.DataFrame(rows)
summary.to_csv(OUT / "nearest_identity_summary.csv", index=False)

print("\n审计完成：")
print(summary.to_string(index=False))
print("\n保存位置：", OUT)
