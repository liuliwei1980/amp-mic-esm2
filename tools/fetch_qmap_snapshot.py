#!/usr/bin/env python3
"""Download the frozen QMAP snapshot and verify it against ``data/manifest.json``.

The six JSON files of the benchmark snapshot (``dbaasp.json`` and
``benchmark_split_0..4.json``) are third-party data and are therefore **not**
redistributed in this repository.  This script fetches them from the pinned
Hugging Face revision and checks every SHA-256 against the manifest that ships
with the code, so you get exactly the bytes the experiments were run on.

Usage
-----
    python tools/fetch_qmap_snapshot.py                 # into data/
    python tools/fetch_qmap_snapshot.py --out /tmp/qmap
    python tools/fetch_qmap_snapshot.py --check-only    # verify what is already there

Requires network access; no third-party Python packages.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "data"
MANIFEST = DEFAULT_OUT / "manifest.json"  # provenance always ships with the code


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(MANIFEST.read_text())
    repo_id, revision = manifest["repo_id"], manifest["revision"]
    expected = manifest["sha256"]
    base = f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}"

    args.out.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []

    for name, digest in expected.items():
        target = args.out / name
        if not target.exists() and not args.check_only:
            url = f"{base}/{name}"
            print(f"downloading {name} ...", flush=True)
            try:
                with urllib.request.urlopen(url) as response, target.open("wb") as fh:
                    fh.write(response.read())
            except Exception as exc:  # network, 401/403, 404 ...
                print(f"  failed: {exc}")
                problems.append(f"{name}: 下载失败（{exc}）")
                continue
        if not target.exists():
            problems.append(f"{name}: 缺失")
            continue
        got = sha256(target)
        status = "ok" if got == digest else "SHA256 不符"
        print(f"  {name:24s} {status}")
        if got != digest:
            problems.append(f"{name}: 期望 {digest[:16]}…，实际 {got[:16]}…")

    if problems:
        print(f"\n❌ {len(problems)} 个问题")
        for p in problems:
            print("   ", p)
        print("\n如果上游限制匿名下载，请先在浏览器登录 Hugging Face 并设置 HF_TOKEN，"
              "或手动下载后放到", args.out)
        return 1

    print(f"\n✅ 6/6 文件与 {MANIFEST.name} 一致，位于 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
