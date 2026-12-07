# --- path bootstrap (public release; see config/paths.py) ---
import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = Path(os.environ.get("AMP_MIC_BASE", _REPO_ROOT)).resolve()
WORK = Path(os.environ.get("AMP_MIC_WORK", BASE / "AMP_MIC_ESM2_final")).resolve()
# --- end path bootstrap ---

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from qmap.benchmark import DBAASPDataset, QMAPBenchmark

ROOT = BASE            # inputs: QMAP snapshot and the per-species caches
OUT = WORK / "splits"  # outputs: honours AMP_MIC_WORK
OUT.mkdir(parents=True, exist_ok=True)

REVISION = "cf5ff24fd963f293ff4bc24e5933b411bec1bf33"
SNAPSHOT = (
    ROOT / "huggingface_cache/hub/"
    "datasets--anthol42--qmap_benchmark_2025/snapshots"
) / REVISION

# The frozen snapshot shipped in data/ is byte-identical to the HuggingFace
# revision above (see data/manifest.json), so prefer it when present and fall
# back to the HF cache only if the repository copy is missing.
_LOCAL_DATA = _REPO_ROOT / "data"
if (_LOCAL_DATA / "dbaasp.json").exists():
    SNAPSHOT = _LOCAL_DATA

SPECIES = {
    "EC": ("Escherichia coli", "Linear_experiments"),
    "SA": ("Staphylococcus aureus", "SA_experiments"),
    "PA": ("Pseudomonas aeruginosa", "PA_experiments"),
    "KP": ("Klebsiella pneumoniae", "KP_experiments"),
}

def load_json(name):
    return json.loads((SNAPSHOT / name).read_text())

def filtered(dataset, species, test=False):
    dataset = (
        dataset.with_bacterial_targets([species])
        .with_canonical_only()
        .with_l_aa_only()
        .with_terminal_modification(False, False)
    )
    if test:
        dataset = dataset.with_length_range(None, 100)
    return dataset

def make_table(dataset, mapping):
    rows = []
    for sample in dataset:
        mic = float(sample.targets[species].consensus)
        if not np.isfinite(mic) or mic <= 0:
            raise ValueError(f"无效 MIC：{sample.id}")
        rows.append({
            "sample_id": sample.id,
            "sequence": sample.sequence,
            "length": len(sample.sequence),
            "mic_uM": mic,
            "log10_mic": np.log10(mic),
            "embedding_row": mapping[sample.sequence],
        })
    return pd.DataFrame(rows)

summary = []

for code, (species, folder) in SPECIES.items():
    cache = ROOT / folder / "cache"
    sequences = json.loads((cache / "sequences.json").read_text())
    x = np.load(cache / "embeddings.npy", mmap_mode="r")
    assert x.shape == (len(sequences), 1280)
    assert len(set(sequences)) == len(sequences)
    mapping = {seq: i for i, seq in enumerate(sequences)}

    candidates = filtered(
        DBAASPDataset(load_json("dbaasp.json")), species
    )
    destination = OUT / code
    destination.mkdir(exist_ok=True)

    for split in range(5):
        # 直接读取固定快照，避免重新下载其他版本。
        benchmark = filtered(
            DBAASPDataset(load_json(f"benchmark_split_{split}.json")),
            species,
            test=True,
        )

        mask = benchmark.get_train_mask(
            candidates.sequences,
            threshold=0.6,
            matrix="blosum45",
            gap_open=5,
            gap_extension=1,
        )
        train = candidates[np.asarray(mask, dtype=bool)]

        train_df = make_table(train, mapping)
        test_df = make_table(benchmark, mapping)

        overlap = set(train_df.sequence) & set(test_df.sequence)
        assert not overlap, f"{code} split {split} 存在相同序列交叉"

        train_df.to_csv(
            destination / f"split_{split}_train.csv", index=False
        )
        test_df.to_csv(
            destination / f"split_{split}_test.csv", index=False
        )

        summary.append({
            "species_code": code,
            "species": species,
            "split": split,
            "n_train": len(train_df),
            "n_test": len(test_df),
            "n_unique_train": train_df.sequence.nunique(),
            "n_unique_test": test_df.sequence.nunique(),
            "train_y_std": train_df.log10_mic.std(ddof=0),
            "test_y_std": test_df.log10_mic.std(ddof=0),
            "identical_sequence_overlap": len(overlap),
        })
        print(
            f"{code} split {split}: "
            f"train={len(train_df)}, test={len(test_df)}, "
            f"相同序列交叉={len(overlap)}",
            flush=True,
        )

pd.DataFrame(summary).to_csv(OUT / "split_summary.csv", index=False)

checksums = {
    str(path.relative_to(OUT)): hashlib.sha256(path.read_bytes()).hexdigest()
    for path in sorted(OUT.rglob("*.csv"))
}
(OUT / "manifest.json").write_text(json.dumps({
    "data_revision": REVISION,
    "label": "log10(MIC in uM)",
    "homology_threshold": 0.6,
    "test_max_length": 100,
    "train_max_length": None,
    "sha256": checksums,
}, indent=2))

print("\n完成。输出目录：", OUT)
print("注意：本步骤只固定外层训练/测试清单，尚未创建内部验证集。")
