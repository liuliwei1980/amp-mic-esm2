# --- path bootstrap (public release; see config/paths.py) ---
import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = Path(os.environ.get("AMP_MIC_BASE", _REPO_ROOT)).resolve()
WORK = Path(os.environ.get("AMP_MIC_WORK", BASE / "AMP_MIC_ESM2_final")).resolve()
# --- end path bootstrap ---

from pathlib import Path
import json
import numpy as np
import pandas as pd

from qmap.toolkit import train_test_split
from qmap.benchmark import DBAASPDataset

ROOT = WORK
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--species", choices=["EC", "SA", "PA", "KP"], default="EC")
parser.add_argument("--split", type=int, choices=range(5), default=0)
args = parser.parse_args()
code, split, seed = args.species, args.split, 42
source = ROOT / "splits" / code / f"split_{split}_train.csv"
out = ROOT / "inner_splits" / code / f"split_{split}"
out.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(source)
sequences = df["sequence"].tolist()

print(f"开始内部同源划分：{code} split {split}，输入 {len(df)} 条", flush=True)

train_seq, val_seq, train_idx, val_idx = train_test_split(
    sequences,
    list(range(len(df))),
    threshold=0.6,
    test_size=0.2,
    random_state=seed,
    post_filtering=True,
    matrix="blosum45",
    gap_open=5,
    gap_extension=1,
    verbose=True,
)

train_idx = np.asarray(train_idx, dtype=int)
val_idx = np.asarray(val_idx, dtype=int)

assert len(train_idx) > 0 and len(val_idx) > 0
assert not (set(train_idx) & set(val_idx))
assert not (set(train_seq) & set(val_seq))
assert df.iloc[train_idx]["sequence"].tolist() == list(train_seq)
assert df.iloc[val_idx]["sequence"].tolist() == list(val_seq)

# 使用 QMAP 同源筛选接口再次检查内部训练/验证边界。
validation = DBAASPDataset.FromSamples([])
validation.samples = [
    type("SequenceSample", (), {"sequence": s})()
    for s in val_seq
]
allowed = validation.get_train_mask(
    list(train_seq),
    threshold=0.6,
    matrix="blosum45",
    gap_open=5,
    gap_extension=1,
)
assert np.asarray(allowed).all(), "内部训练/验证仍存在超阈值同源关系"

used = set(train_idx) | set(val_idx)
excluded_idx = [i for i in range(len(df)) if i not in used]

df.iloc[train_idx].to_csv(out / "inner_train.csv", index=False)
df.iloc[val_idx].to_csv(out / "validation.csv", index=False)
df.iloc[excluded_idx].to_csv(out / "excluded.csv", index=False)

info = {
    "species_code": code,
    "outer_split": split,
    "seed": seed,
    "threshold": 0.6,
    "post_filtering": True,
    "n_outer_train": len(df),
    "n_inner_train": len(train_idx),
    "n_validation": len(val_idx),
    "n_excluded": len(excluded_idx),
    "homology_check_passed": True,
}
(out / "summary.json").write_text(json.dumps(info, indent=2))

print("\n检查通过，内部划分完成：")
print(json.dumps(info, indent=2))
print("保存位置：", out)
print("外层测试集未修改。")
