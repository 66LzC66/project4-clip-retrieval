"""P4 图文检索 Web 应用（FastAPI + Uvicorn）。

页面功能对应课程演示视频：
- 英文文字搜索（文搜图）
- 上传图片搜索（图搜文 / 图搜图，JPEG/PNG ≤ 8 MB，无需先入库）
- 结果按余弦相似度排序，显示图片、余弦相似度、caption 与来源
- 每行匹配得分条形图（Matplotlib，Project 2）

启动：
    cd web_app
    python server.py --index demo      # 首次自动构建 10 条演示索引
    python server.py --index full      # 20,000 条（数据不足时会跳过缺失图片）
"""

from __future__ import annotations

import argparse
import base64
import io
import os
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from retrieval import INDEX_IMAGES, IndexStats, RetrievalService

APP_DIR = Path(__file__).resolve().parent
STATIC = APP_DIR / "static"
UPLOADS = APP_DIR / "uploads"
UPLOADS.mkdir(exist_ok=True)

MAX_UPLOAD_BYTES = 8 * 1024 * 1024  # 8 MB（与演示视频一致）
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png"}

SERVICE: RetrievalService | None = None
MODEL_LOCK = threading.Lock()  # 纯 NumPy 推理在单线程上串行，避免多请求并发争抢 CPU
STARTED_AT = time.time()


def get_service() -> RetrievalService:
    global SERVICE
    if SERVICE is None:
        raise HTTPException(status_code=503, detail="索引/模型尚未就绪")
    return SERVICE


def _init_service(mode: str, limit: int | None) -> RetrievalService:
    """加载模型 + 索引（缺失时自动构建）。"""
    global SERVICE
    if SERVICE is not None:
        return SERVICE
    from clip import CLIP

    model = CLIP()
    service = RetrievalService(model)
    if not service.rows:
        print(f"[init] 未找到索引，开始构建：mode={mode} limit={limit} ...", flush=True)
        service.rebuild(mode=mode, limit=limit, force=True)
    SERVICE = service
    print(
        f"[init] 服务就绪：{service.stats.images} 张图片 / {service.stats.texts} 条 caption "
        f"（mode={service.stats.mode}）",
        flush=True,
    )
    return service


# ---------------------------------------------------------------------------
# Matplotlib 得分条形图（Project 2）
# ---------------------------------------------------------------------------
def render_score_chart(results: list[dict]) -> str:
    """把匹配结果画成横向条形图，返回 base64 PNG。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = []
    scores = []
    for rank, r in enumerate(results, start=1):
        text = (r["headline"] or r["caption"] or f"#{r['index']}").strip()
        if len(text) > 34:
            text = text[:33] + "…"
        labels.append(f"#{rank} {text}")
        scores.append(r["score"])

    fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(results) + 1.1), dpi=110)
    y = np.arange(len(results))
    bars = ax.barh(y, scores, color="#2f6feb", height=0.62)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("cosine similarity (match score)")
    ax.set_title("Row scores for this query")
    ax.set_xlim(0, 1.0)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, score in zip(bars, scores):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{score:.3f}", va="center", fontsize=9)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _payload(result: dict) -> dict:
    result = dict(result)
    result["chart"] = render_score_chart(result["results"])
    return result


# ---------------------------------------------------------------------------
# 应用
# ---------------------------------------------------------------------------
app = FastAPI(title="NumPy CLIP · 图文检索", version="1.0")
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")

if INDEX_IMAGES.exists():
    app.mount("/api/images", StaticFiles(directory=str(INDEX_IMAGES)), name="images")
else:
    INDEX_IMAGES.mkdir(parents=True, exist_ok=True)
    app.mount("/api/images", StaticFiles(directory=str(INDEX_IMAGES)), name="images")
app.mount("/uploads", StaticFiles(directory=str(UPLOADS)), name="uploads")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status() -> JSONResponse:
    service = get_service()
    return JSONResponse(
        {
            "ready": True,
            "images": service.stats.images,
            "texts": service.stats.texts,
            "mode": service.stats.mode,
            "model": "OpenAI CLIP ViT-B/32 (fine-tuned, NumPy CPU)",
            "uptime": round(time.time() - STARTED_AT, 1),
        }
    )


@app.get("/api/topics")
def topics() -> JSONResponse:
    """图库中出现的 topic 列表（用于快捷筛选示例）。"""
    service = get_service()
    counts: dict[str, int] = {}
    for row in service.rows:
        counts[row.topic] = counts.get(row.topic, 0) + 1
    return JSONResponse({"topics": sorted(counts.items(), key=lambda kv: -kv[1])})


@app.get("/api/shutdown")
def shutdown() -> JSONResponse:
    """“停止服务”按钮：请求服务在 300ms 后退出。"""
    import threading

    def _stop() -> None:
        time.sleep(0.3)
        os._exit(0)

    threading.Thread(target=_stop, daemon=True).start()
    return JSONResponse({"ok": True, "message": "服务将在 1 秒内停止"})


@app.get("/api/index-info")
def index_info() -> JSONResponse:
    service = get_service()
    return JSONResponse(
        {
            "images": service.stats.images,
            "texts": service.stats.texts,
            "mode": service.stats.mode,
            "built_seconds": service.stats.built_seconds,
        }
    )


@app.post("/api/rebuild")
def rebuild(mode: str = Form("demo"), limit: int | None = Form(None)) -> JSONResponse:
    service = get_service()
    with MODEL_LOCK:
        stats: IndexStats = service.rebuild(mode=mode, limit=limit, force=True)
    return JSONResponse({"ok": True, "images": stats.images, "texts": stats.texts, "mode": stats.mode})


@app.post("/api/search")
async def search(
    mode: str = Form("text"),
    query: str = Form(""),
    top_k: int = Form(5),
    image: UploadFile | None = File(None),
) -> JSONResponse:
    service = get_service()
    top_k = max(1, min(int(top_k), 20))

    try:
        with MODEL_LOCK:
            if mode == "text":
                if not query.strip():
                    raise HTTPException(status_code=400, detail="请输入英文描述")
                result = service.search_text(query.strip(), top_k=top_k)
                payload = _payload(result)
            else:
                if image is None:
                    raise HTTPException(status_code=400, detail="请选择一张图片")
                suffix = Path(image.filename or "").suffix.lower()
                if suffix not in ALLOWED_SUFFIXES:
                    raise HTTPException(status_code=400, detail="仅支持 JPEG / PNG 图片")
                data = await image.read()
                if len(data) > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=400, detail="图片超过 8 MB 限制")
                tmp = UPLOADS / f"query_{uuid_hex()}{suffix}"
                tmp.write_bytes(data)
                # 页面内嵌入查询图片的数据 URI（data:image/...;base64），
                # 这样即使临时文件在查询结束后被删除，前端仍能显示缩略图。
                query_data_url = "data:image/" + (
                    "png" if suffix == ".png" else "jpeg"
                ) + ";base64," + base64.b64encode(data).decode("ascii")
                try:
                    if mode == "image":
                        result = service.search_image(str(tmp), top_k=top_k)
                    else:
                        result = service.search_text_image(str(tmp), top_k=top_k)
                    payload = _payload(result)
                    payload["query_image_url"] = query_data_url
                finally:
                    # 查询结束后移除临时文件（与演示视频“查询结束后移除临时文件”一致）
                    try:
                        tmp.unlink(missing_ok=True)
                    except OSError:
                        pass
    except HTTPException:
        raise
    except Exception as exc:  # 推理异常统一返回 500，页面可读
        raise HTTPException(status_code=500, detail=f"检索失败: {exc}") from exc

    return JSONResponse(payload)


def uuid_hex() -> str:
    import uuid

    return uuid.uuid4().hex[:12]


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="NumPy CLIP 图文检索 Web 服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--index", choices=["demo", "full", "extended"], default="extended")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--ready-check", action="store_true", help="只初始化并打印状态后退出")
    args = parser.parse_args()

    # 初始化模型与索引（放在启动前，避免首个请求长时间等待）
    _init_service(args.index, args.limit)
    if args.ready_check:
        service = get_service()
        print(f"[ready] {service.stats.images} images / {service.stats.texts} captions")
        return

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
