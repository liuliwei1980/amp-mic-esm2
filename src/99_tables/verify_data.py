#!/usr/bin/env python3
"""Verify the frozen data snapshot against ``data/manifest.json``.

The manifest records the upstream repository, the pinned revision and the
SHA-256 of every file in ``data/``.  Running this proves that the JSON files you
fetched are bit-identical to the ones the experiments were run on -- nothing was
edited or truncated on the way to publication.

The snapshot itself is third-party data and is not redistributed in this
repository, so when the files are absent the check is skipped (exit 0) with a
pointer to ``tools/fetch_qmap_snapshot.py``.

Exit status is 0 when every present hash matches, 1 on a mismatch.

Usage
-----
    python src/99_tables/verify_data.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    args = ap.parse_args()

    manifest_path = args.data_dir / "manifest.json"
    if not manifest_path.exists():
        print(f"找不到清单文件: {manifest_path}", file=sys.stderr)
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    hashes: dict[str, str] = manifest.get("sha256", {})
    print(f"上游仓库 : {manifest.get('repo_id', '?')}")
    print(f"固定版本 : {manifest.get('revision', '?')}")
    print(f"数据目录 : {args.data_dir}")
    print()

    ok, bad, missing = 0, [], []
    for name, expected in sorted(hashes.items()):
        path = args.data_dir / name
        if not path.exists():
            missing.append(name)
            print(f"  MISSING  {name}")
            continue
        actual = sha256(path)
        if actual == expected:
            ok += 1
            print(f"  ok       {name:26s} {actual[:16]}...")
        else:
            bad.append(name)
            print(f"  MISMATCH {name:26s} 期望 {expected[:16]}... 实际 {actual[:16]}...")

    print()
    print(f"通过 {ok} / 不符 {len(bad)} / 缺失 {len(missing)}")
    if not ok and missing:
        print("\n数据快照未下载（属正常：第三方数据不随仓库分发）。")
        print("运行  python tools/fetch_qmap_snapshot.py  下载并自动校验；")
        print("校验通过后本脚本应输出 6/6 一致。")
        return 0
    if bad or missing:
        print("\n数据快照与清单不一致。", file=sys.stderr)
        return 1
    print("\n数据快照完整，与清单一致。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
