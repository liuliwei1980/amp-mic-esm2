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
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

ROOT = WORK
CACHE = (BASE / "KP_experiments" / "cache")
OUT = ROOT / "diagnostics/KP_split_0"
OUT.mkdir(parents=True, exist_ok=True)

seqs = json.loads((CACHE / "sequences.json").read_text())
emb = np.load(CACHE / "embeddings.npy", mmap_mode="r")

def load(part):
    df = pd.read_csv(ROOT / "splits/KP" / f"split_0_{part}.csv")
    idx = df.embedding_row.to_numpy(dtype=int)
    assert [seqs[i] for i in idx] == df.sequence.tolist()
    return (
        np.asarray(emb[idx], dtype=np.float64),
        df.log10_mic.to_numpy(dtype=np.float64),
    )

X_train, y_train = load("train")
X_test, y_test = load("test")

with threadpool_limits(limits=4):
    model = LinearRegression().fit(X_train, y_train)
    pred = model.predict(X_test)
    train_pred = model.predict(X_train)

saved = pd.read_csv(
    ROOT / "test_results/KP/split_0/predictions.csv"
)["Raw_OLS"].to_numpy()

assert np.allclose(pred, saved, rtol=1e-8, atol=1e-8)

singular = model.singular_
rho = float(np.corrcoef(y_test, pred)[0, 1])
scale_ratio = float(pred.std() / y_test.std())
bias_ratio = float((pred.mean() - y_test.mean()) / y_test.std())

# R²的精确分解：1 - 标准化偏差² - 尺度比² + 2ρ×尺度比
decomposed_r2 = (
    -bias_ratio**2 - scale_ratio**2
    + 2 * rho * scale_ratio
)

report = {
    "n_train": len(y_train),
    "n_features": X_train.shape[1],
    "centered_matrix_rank": int(model.rank_),
    "train_r2": float(r2_score(y_train, train_pred)),
    "test_r2": float(r2_score(y_test, pred)),
    "test_pearson": rho,
    "prediction_std_over_target_std": scale_ratio,
    "standardized_mean_bias": bias_ratio,
    "r2_from_decomposition": float(decomposed_r2),
    "target_min": float(y_test.min()),
    "target_max": float(y_test.max()),
    "prediction_min": float(pred.min()),
    "prediction_max": float(pred.max()),
    "coefficient_l2_norm": float(np.linalg.norm(model.coef_)),
    "largest_singular_value": float(singular[0]),
    "smallest_singular_value": float(singular[-1]),
    "max_difference_from_saved_predictions": float(
        np.max(np.abs(pred - saved))
    ),
}

pd.DataFrame({"singular_value": singular}).to_csv(
    OUT / "singular_values.csv", index=False
)
(OUT / "report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
print("\n诊断保存至：", OUT)
print("未修改参数、原始结果或数据划分。")
