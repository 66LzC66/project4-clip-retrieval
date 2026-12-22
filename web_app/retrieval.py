"""图文检索核心：复用 P4 的 CLIP 编码器与相似度，构建/加载图库索引并执行检索。

设计要点（对应课程 PPT 的四页）：
- 图库行结构 = 图片路径 + caption/headline + 512 维 image_feature / text_feature；
- 检索三步：编码查询 → query_feature @ 行特征 → rank 取 Top-K；
- 只依赖 P4 已实现的 clip.py / image_encoder.py / text_encoder.py，不修改任何作业文件。
"""

from __future__ import annotations

import csv
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

# 把 P4 学生包加入 import 路径（复用已实现的 CLIP）。
# 兼容两种目录布局：web_app/ 与 project4-学生版/ 同级（原始布局），
# 或 web_app/ 直接位于 project4-multimodal-student/ 内（仓库布局）。
_BASE = Path(__file__).resolve().parent.parent
P4_DIR = next(
    (cand for cand in (_BASE, _BASE / "project4-学生版" / "project4-multimodal-student")
     if (cand / "clip.py").exists()),
    _BASE,
)
if str(P4_DIR) not in sys.path:
    sys.path.insert(0, str(P4_DIR))

from clip import CLIP  # noqa: E402

INDEX_DIR = Path(__file__).resolve().parent / "index"
INDEX_IMAGES = INDEX_DIR / "images"
INDEX_META = INDEX_DIR / "index.json"
INDEX_FEATURES = INDEX_DIR / "features.npz"

INDEX_SOURCE = {
    "demo": P4_DIR / "demo_data",
    "full": P4_DIR,
}

# 额外图库（web_app/extra）：demo(10) + 本目录下载的图片，无需改动作业文件
EXTRA_DIR = Path(__file__).resolve().parent / "extra"
EXTRA_IMAGES = EXTRA_DIR / "images"
EXTRA_RECORDS = EXTRA_DIR / "records.json"


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass
class GalleryRow:
    """图库中的一行：一张图片 + 它的文字描述 + 两个 512 维特征。"""

    article_id: str
    image: str  # 相对 INDEX_IMAGES 的文件名
    caption: str
    headline: str
    text: str  # caption + headline（PPT 中的 text 字段）
    url: str = ""
    topic: str = ""
    credit: str = ""
    img_feature: np.ndarray | None = None  # [512] float32 单位向量
    text_feature: np.ndarray | None = None  # [512] float32 单位向量

    def meta(self) -> dict:
        """不包含特征数组的可 JSON 序列化元数据。"""
        return {
            "article_id": self.article_id,
            "image": self.image,
            "caption": self.caption,
            "headline": self.headline,
            "text": self.text,
            "url": self.url,
            "topic": self.topic,
            "credit": self.credit,
        }


@dataclass
class IndexStats:
    """索引统计信息（展示在页面顶部）。"""

    images: int = 0
    texts: int = 0
    mode: str = "demo"
    built_seconds: float = 0.0


# ---------------------------------------------------------------------------
# 图库来源：demo（10 条）/ full（20,000 条）
# ---------------------------------------------------------------------------
def _read_demo_rows() -> list[dict]:
    """10 条演示案例，来自 demo_data/cases.json + images/。"""
    cases = json.loads((P4_DIR / "demo_data" / "cases.json").read_text(encoding="utf-8"))
    rows = []
    for item in cases["gallery"]:
        rows.append(
            {
                "article_id": item["article_id"],
                "image_path": P4_DIR / "demo_data" / item["image"],
                "caption": item.get("caption", ""),
                "headline": item.get("headline", ""),
                "url": item.get("url", ""),
                "topic": item.get("topic", ""),
                "credit": "",
            }
        )
    return rows


def _read_full_rows(limit: int | None = None) -> list[dict]:
    """20,000 条原始记录（data.csv）；图片按 image_path 的 raw/images/xxx.jpg 查找。"""
    rows = []
    with open(P4_DIR / "data.csv", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for i, rec in enumerate(reader):
            if limit is not None and i >= limit:
                break
            rel = rec["image_path"].replace("\\", "/")
            name = rel.split("/")[-1]
            image_path = P4_DIR / rel
            if not image_path.exists():
                image_path = P4_DIR / "demo_data" / "images" / name
            rows.append(
                {
                    "article_id": rec["article_id"],
                    "image_path": image_path,
                    "caption": rec.get("caption", "") or "",
                    "headline": rec.get("headline", "") or "",
                    "url": rec.get("url", "") or "",
                    "topic": rec.get("topic", "") or "",
                    "credit": rec.get("credits", "") or "",
                }
            )
    return rows


def _read_extra_rows(limit: int | None = None) -> list[dict]:
    """额外图库：web_app/extra/records.json + images/（Picsum 下载的图片）。"""
    if not EXTRA_RECORDS.exists():
        return []
    records = json.loads(EXTRA_RECORDS.read_text(encoding="utf-8"))
    rows = []
    for rec in records[: limit if limit is not None else None]:
        image_path = EXTRA_DIR / rec["image"]
        if not image_path.exists():
            continue
        rows.append(
            {
                "article_id": f"picsum_{rec['id']}",
                "image_path": image_path,
                "caption": rec.get("caption", ""),
                "headline": rec.get("headline", ""),
                "url": rec.get("source_url", ""),
                "topic": rec.get("topic", "picsum"),
                "credit": rec.get("author", ""),
            }
        )
    return rows


def _read_extended_rows(limit: int | None = None) -> list[dict]:
    """demo(10) + 额外图库；limit=None 表示全部。"""
    rows = _read_demo_rows()
    if limit is not None:
        rows = rows[:limit]
    remaining = None if limit is None else max(0, limit - len(rows))
    rows = rows + _read_extra_rows(remaining)
    return rows


def list_source_rows(mode: str = "demo", limit: int | None = None) -> list[dict]:
    if mode == "demo":
        return _read_demo_rows()
    if mode == "full":
        return _read_full_rows(limit=limit)
    if mode == "extended":
        return _read_extended_rows(limit=limit)
    raise ValueError(f"未知图库来源: {mode}")


# ---------------------------------------------------------------------------
# 索引构建：把图片复制进索引目录 + 编码 image/text 特征
# ---------------------------------------------------------------------------
def build_index(
    model: CLIP,
    mode: str = "demo",
    limit: int | None = None,
    batch: int = 8,
    progress: callable | None = None,
) -> tuple[list[GalleryRow], IndexStats]:
    """构建图库索引。

    - 图片复制到 index/images/ 并改名为 index 序号（PPT 的 img 字段）；
    - 每张图编码一次 image_feature；caption 与 headline 拼接后编码一次 text_feature；
    - 特征以 features.npz 保存（float32，单位向量）。
    """
    INDEX_IMAGES.mkdir(parents=True, exist_ok=True)
    started = time.time()
    source = list_source_rows(mode, limit=limit)

    rows: list[GalleryRow] = []
    feats: list[tuple[np.ndarray, np.ndarray]] = []

    total = len(source)
    for start in range(0, total, batch):
        chunk = source[start : start + batch]
        # 逐张编码（CLIP.encode_image 接收路径），保持与 P4 test.py 完全一致的预处理
        for offset, rec in enumerate(chunk):
            idx = start + offset
            if not rec["image_path"].exists():
                continue
            target_name = f"{idx:05d}_{Path(rec['image_path']).name}"
            target = INDEX_IMAGES / target_name
            if not target.exists():
                import shutil

                shutil.copyfile(rec["image_path"], target)
            emb = model.encode_image(str(rec["image_path"]))[0]
            text_vec = np.zeros(512, dtype=np.float32)
            text = " ".join(x for x in (rec["caption"], rec["headline"]) if x).strip()
            if text:
                text_vec = model.encode_text(text)[0]

            feats.append((np.asarray(emb, dtype=np.float32), np.asarray(text_vec, dtype=np.float32)))
            rows.append(
                GalleryRow(
                    article_id=rec["article_id"],
                    image=target_name,
                    caption=rec["caption"],
                    headline=rec["headline"],
                    text=text or rec["headline"],
                    url=rec["url"],
                    topic=rec["topic"],
                    credit=rec["credit"],
                )
            )
        if progress:
            progress(min(start + batch, total), total)

    valid = len(rows)
    if valid:
        image_features = np.stack([f[0] for f in feats], axis=0)
        text_features = np.stack([f[1] for f in feats], axis=0)
    else:
        image_features = np.zeros((0, 512), dtype=np.float32)
        text_features = np.zeros((0, 512), dtype=np.float32)
    for i, row in enumerate(rows):
        row.img_feature = image_features[i]
        row.text_feature = text_features[i]

    meta = {
        "mode": mode,
        "images": valid,
        "texts": sum(1 for r in rows if r.text_feature is not None and np.any(r.text_feature)),
        "built_seconds": round(time.time() - started, 2),
        "rows": [r.meta() for r in rows],
    }
    INDEX_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez(INDEX_FEATURES, image_features=image_features, text_features=text_features)

    stats = IndexStats(
        images=valid,
        texts=meta["texts"],
        mode=mode,
        built_seconds=meta["built_seconds"],
    )
    return rows, stats


# ---------------------------------------------------------------------------
# 索引加载 + 检索
# ---------------------------------------------------------------------------
class RetrievalService:
    """加载索引（或按需构建）并执行文搜图 / 图搜文。"""

    def __init__(self, model: CLIP):
        self.model = model
        self.rows: list[GalleryRow] = []
        self.images: np.ndarray | None = None  # [N,512]
        self.texts: np.ndarray | None = None  # [N,512]
        self.stats = IndexStats()
        self.load()

    # -- 索引 ---------------------------------------------------------------
    def load(self) -> bool:
        if not (INDEX_META.exists() and INDEX_FEATURES.exists()):
            return False
        meta = json.loads(INDEX_META.read_text(encoding="utf-8"))
        data = np.load(INDEX_FEATURES)
        self.images = data["image_features"].astype(np.float32)
        self.texts = data["text_features"].astype(np.float32)
        self.rows = [
            GalleryRow(
                article_id=r["article_id"],
                image=r["image"],
                caption=r["caption"],
                headline=r["headline"],
                text=r["text"],
                url=r.get("url", ""),
                topic=r.get("topic", ""),
                credit=r.get("credit", ""),
                img_feature=self.images[i],
                text_feature=self.texts[i],
            )
            for i, r in enumerate(meta["rows"])
        ]
        self.stats = IndexStats(
            images=meta.get("images", len(self.rows)),
            texts=meta.get("texts", 0),
            mode=meta.get("mode", "demo"),
            built_seconds=meta.get("built_seconds", 0.0),
        )
        return True

    def rebuild(self, mode: str = "demo", limit: int | None = None, force: bool = False) -> IndexStats:
        if not self.rows or force or self.stats.mode != mode or (limit is not None and self.stats.images != limit):
            rows, stats = build_index(self.model, mode=mode, limit=limit)
            self.rows, self.stats = rows, stats
        return self.stats

    # -- 检索三步（与 PPT 一致）---------------------------------------------
    def search_text(self, query: str, top_k: int = 5) -> dict:
        """文搜图：encode_text → query @ image_feature → rank。"""
        started = time.time()
        q = self.model.encode_text(query)[0]  # [512] 单位向量
        scores = self.images @ q  # [N] 余弦相似度
        order = self.model.rank(scores)[:top_k]
        results = [self._describe(int(i), float(scores[i])) for i in order]
        return {
            "mode": "text",
            "query": query,
            "elapsed": round(time.time() - started, 3),
            "total_images": int(len(self.rows)),
            "results": results,
        }

    def search_image(self, image_path: str, top_k: int = 5) -> dict:
        """图搜文：encode_image → query @ text_feature → rank。"""
        started = time.time()
        q = self.model.encode_image(image_path)[0]
        scores = self.texts @ q
        order = self.model.rank(scores)[:top_k]
        results = [self._describe(int(i), float(scores[i])) for i in order]
        return {
            "mode": "image",
            "query": Path(image_path).name,
            "elapsed": round(time.time() - started, 3),
            "total_images": int(len(self.rows)),
            "results": results,
        }

    def search_text_image(self, image_path: str, top_k: int = 5) -> dict:
        """以图片为查询，在图库「图片」中找最相似的图（常用于演示上传图片）。"""
        started = time.time()
        q = self.model.encode_image(image_path)[0]
        scores = self.images @ q
        order = self.model.rank(scores)[:top_k]
        results = [self._describe(int(i), float(scores[i])) for i in order]
        return {
            "mode": "image_to_image",
            "query": Path(image_path).name,
            "elapsed": round(time.time() - started, 3),
            "total_images": int(len(self.rows)),
            "results": results,
        }

    def _describe(self, index: int, score: float) -> dict:
        row = self.rows[index]
        return {
            "index": index,
            "score": round(score, 4),
            "image": row.image,
            "image_url": f"/api/images/{row.image}",
            "caption": row.caption,
            "headline": row.headline,
            "text": row.text,
            "url": row.url,
            "topic": row.topic,
            "credit": row.credit,
        }


# ---------------------------------------------------------------------------
# 命令行入口（便于独立构建索引）
# ---------------------------------------------------------------------------
def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="构建 P4 图库索引")
    parser.add_argument("--mode", choices=["demo", "full", "extended"], default="extended")
    parser.add_argument("--limit", type=int, default=None, help="limit rows (full mode)")
    args = parser.parse_args()

    t0 = time.time()
    model = CLIP()
    print(f"[1/2] 模型加载完成 {time.time() - t0:.2f}s")

    def progress(done: int, total: int) -> None:
        print(f"     编码 {done}/{total}", flush=True)

    rows, stats = build_index(model, mode=args.mode, limit=args.limit, progress=progress)
    print(f"[2/2] 索引完成：{stats.images} 张图片 / {stats.texts} 条 caption，用时 {stats.built_seconds}s")


if __name__ == "__main__":
    main()
