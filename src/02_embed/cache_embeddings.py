"""Build the frozen ESM-2 embedding cache for one species.

Writes ``sequences.json`` and ``embeddings.npy`` into
``$AMP_MIC_BASE/<species folder>/cache`` so that every downstream script can
load the same, deterministic representation.  The cache is built from the union
of the training candidates and the five benchmark test sets, which is why a
single file serves all splits.

Usage
-----
    python src/02_embed/cache_embeddings.py --species EC
"""

# --- path bootstrap (public release; see config/paths.py) ---
import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = Path(os.environ.get("AMP_MIC_BASE", _REPO_ROOT)).resolve()
WORK = Path(os.environ.get("AMP_MIC_WORK", BASE / "AMP_MIC_ESM2_final")).resolve()
# --- end path bootstrap ---

import argparse
import json

import numpy as np

from qmap.benchmark import DBAASPDataset, QMAPBenchmark
from generate_esm_embeddings import generate_esm2_embeddings

SPECIES_MAP = {
    "EC": ("Escherichia coli", "Linear_experiments"),
    "SA": ("Staphylococcus aureus", "SA_experiments"),
    "PA": ("Pseudomonas aeruginosa", "PA_experiments"),
    "KP": ("Klebsiella pneumoniae", "KP_experiments"),
}

parser = argparse.ArgumentParser()
parser.add_argument("--species", choices=list(SPECIES_MAP), default="EC")
args = parser.parse_args()

SPECIES, FOLDER = SPECIES_MAP[args.species]
OUT = BASE / FOLDER / "cache"
OUT.mkdir(parents=True, exist_ok=True)


def filter_dataset(dataset, max_length=None):
    dataset = (
        dataset
        .with_bacterial_targets([SPECIES])
        .with_canonical_only()
        .with_l_aa_only()
        .with_terminal_modification(False, False)
    )
    if max_length is not None:
        dataset = dataset.with_length_range(None, max_length)
    return dataset


print(f"[{args.species}] 读取训练候选数据...")
dataset = filter_dataset(DBAASPDataset())

all_sequences = set(dataset.sequences)

for split in range(5):
    print(f"[{args.species}] 读取 benchmark split {split}...")
    benchmark = filter_dataset(
        QMAPBenchmark(split).with_bacterial_targets([SPECIES]),
        max_length=100
    )
    all_sequences.update(benchmark.sequences)

all_sequences = sorted(all_sequences)

print("需要提取的不同序列数:", len(all_sequences))

(OUT / "sequences.json").write_text(
    json.dumps(all_sequences, ensure_ascii=False)
)

np.save(OUT / "embeddings.npy", generate_esm2_embeddings(all_sequences))

print("特征缓存完成")
print("序列文件:", OUT / "sequences.json")
print("特征文件:", OUT / "embeddings.npy")
