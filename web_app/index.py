"""构建/刷新图库索引并保存（独立命令，不启动 HTTP 服务）。

用法：
    cd web_app
    python index.py                 # 复用已有索引（默认）
    python index.py --mode demo     # 10 条演示案例
    python index.py --mode full     # 20,000 条原始记录（缺失图片会自动跳过）
    python index.py --mode full --limit 50
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from retrieval import CLIP, INDEX_META, INDEX_FEATURES, build_index


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 P4 图库检索索引")
    parser.add_argument("--mode", choices=["demo", "full", "extended"], default="extended")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    if INDEX_META.exists() and INDEX_FEATURES.exists():
        print(f"现有索引：{INDEX_META} / {INDEX_FEATURES}")
    print(f"开始构建索引：mode={args.mode} limit={args.limit} ...", flush=True)

    t0 = time.time()
    model = CLIP()
    print(f"模型加载完成 {time.time() - t0:.2f}s", flush=True)

    def progress(done: int, total: int) -> None:
        print(f"  编码 {done}/{total}", flush=True)

    rows, stats = build_index(model, mode=args.mode, limit=args.limit, batch=args.batch, progress=progress)
    print(f"完成：{stats.images} 张图片 / {stats.texts} 条 caption，用时 {stats.built_seconds}s")
    print(f"输出：{INDEX_META} 与 {INDEX_FEATURES}")


if __name__ == "__main__":
    main()
