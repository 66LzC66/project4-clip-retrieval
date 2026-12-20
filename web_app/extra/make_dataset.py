"""从 Lorem Picsum（Unsplash 照片，CC 授权）下载额外图库图片并生成说明文件。

用法：
    python extra/make_dataset.py                 # 下载 90 张（并行 12）
    python extra/make_dataset.py --count 200
    python extra/make_dataset.py --workers 8 --timeout 20

输出：
    extra/images/<id>.jpg      图片（300x200 JPEG）
    extra/records.json         每张图的 id / author / source_url / caption / headline
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMAGES = HERE / "images"
RECORDS = HERE / "records.json"
HEADERS = {"User-Agent": "Mozilla/5.0 (P4 CLIP course project)"}

# Unsplash/picsum 的图片本身没有文字描述；caption 统一用主题词 + 作者说明，
# 保证图搜文（查找描述）能返回一条有意义的英文描述。
THEMES = [
    "a photograph of a landscape",
    "a photograph of architecture and buildings",
    "a photograph of a person outdoors",
    "a photograph of animals in nature",
    "a photograph of food and drinks",
    "a photograph of a vehicle on a road",
    "a photograph of city streets",
    "a photograph of trees and plants",
    "a photograph of water and the sea",
    "a photograph of travel scenery",
]


def _get(url: str, timeout: float, retries: int = 3) -> bytes:
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"download failed: {url} ({last})")


def main() -> None:
    parser = argparse.ArgumentParser(description="下载 Picsum 图片图库")
    parser.add_argument("--count", type=int, default=90)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--width", type=int, default=300)
    parser.add_argument("--height", type=int, default=200)
    parser.add_argument("--timeout", type=float, default=25.0)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()

    IMAGES.mkdir(parents=True, exist_ok=True)
    records = json.loads(RECORDS.read_text(encoding="utf-8")) if RECORDS.exists() else []
    have = {r["id"] for r in records}
    wanted = [i for i in range(args.start, args.start + args.count) if str(i) not in have]

    def fetch(img_id: int) -> dict | None:
        try:
            info = json.loads(_get(f"https://picsum.photos/id/{img_id}/info", args.timeout))
            img_bytes = _get(f"https://picsum.photos/id/{img_id}/{args.width}/{args.height}", args.timeout)
            if len(img_bytes) < 2000 or img_bytes[:2] != b"\xff\xd8":
                return None
            path = IMAGES / f"{img_id}.jpg"
            path.write_bytes(img_bytes)
            theme = THEMES[img_id % len(THEMES)]
            author = (info.get("author") or "Unsplash contributor").strip()
            caption = f"{theme} by {author} (Unsplash)."
            headline = f"Picsum photo #{img_id}"
            return {
                "id": str(img_id),
                "author": author,
                "width": info.get("width"),
                "height": info.get("height"),
                "source_url": info.get("url", ""),
                "image": f"images/{img_id}.jpg",
                "caption": caption,
                "headline": headline,
                "topic": "picsum",
            }
        except Exception as exc:  # noqa: BLE001
            print(f"  id={img_id} FAIL {type(exc).__name__}: {str(exc)[:60]}", flush=True)
            return None

    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch, i): i for i in wanted}
        for fut in as_completed(futures):
            rec = fut.result()
            if rec:
                records.append(rec)
                done += 1
            if (done + 1) % 10 == 0:
                print(f"  {done}/{len(wanted)} 张下载完成 ({time.time() - t0:.0f}s)", flush=True)

    records.sort(key=lambda r: int(r["id"]))
    RECORDS.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成：{len(records)} 张记录，用时 {time.time() - t0:.0f}s -> {RECORDS}")


if __name__ == "__main__":
    main()
