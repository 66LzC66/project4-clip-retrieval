"""端到端自测脚本：直接调用运行中的 Web 服务（HTTP）。

用法（先启动 server.py）：
    python -B test_client.py

兼容 demo(10) / extended(108) / full 三种索引；按索引里实际存在的行做断言。
"""

import json
import sys
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8765"
BOUNDARY = "----p4webappboundary"


def post(fields: dict, files: dict | None = None, path: str = "/api/search"):
    body = b""
    for k, v in fields.items():
        body += (
            f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'
        ).encode()
    for k, (name, data, ctype) in (files or {}).items():
        body += (
            f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="{k}"; '
            f'filename="{name}"\r\nContent-Type: {ctype}\r\n\r\n'
        ).encode()
        body += data + b"\r\n"
    body += f"--{BOUNDARY}--\r\n".encode()
    req = urllib.request.Request(
        BASE + path,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={BOUNDARY}"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read())
    return out, time.time() - t0


def get(path: str):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return json.loads(r.read())


def show(tag: str, out: dict, t: float, n: int = 5) -> None:
    print(f"\n[{tag}] {t:.2f}s elapsed={out['elapsed']}s total={out['total_images']}")
    for i, x in enumerate(out["results"][:n], 1):
        print(f"  #{i} {x['score']:.4f} {x['image'][:30]} | {(x['headline'] or x['caption'])[:60]}")


def main() -> int:
    status = get("/api/status")
    print("STATUS", status)
    assert status["ready"] and status["images"] >= 10 and status["texts"] >= 10, status
    mode = status["mode"]
    images = status["images"]

    # 1) 文搜图
    out, t = post({"mode": "text", "query": "a person riding a bicycle", "top_k": "5"})
    show("TEXT -> IMAGE", out, t)
    print(f"  chart_b64={len(out['chart'])} chars")
    assert out["mode"] == "text" and len(out["results"]) == 5
    assert out["total_images"] == images

    # 2) 图搜文（上传熊猫图）
    img = Path(
        r"project4-学生版\project4-multimodal-student\demo_data\images"
        r"\n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
    ).read_bytes()
    out, t = post({"mode": "image", "top_k": "5"}, {"image": ("panda.jpg", img, "image/jpeg")})
    show("IMAGE -> TEXT", out, t)
    assert out["mode"] == "image" and out["results"][0]["headline"].startswith("In Chengdu")
    assert out["query_image_url"].startswith("data:image/")

    # 3) 图搜图：查询图本身在图库中，第一名应为同一张图（余弦相似度 1.0）
    out, t = post({"mode": "image_to_text", "top_k": "3"}, {"image": ("panda.jpg", img, "image/jpeg")})
    show("IMAGE -> IMAGE", out, t)
    assert out["mode"] == "image_to_image" and out["results"][0]["score"] == 1.0
    assert out["results"][0]["image"].endswith("n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg")

    # 4) 页面与图片静态资源
    with urllib.request.urlopen(BASE + "/", timeout=30) as r:
        html = r.read().decode("utf-8")
    assert "NumPy CLIP · 图文检索" in html
    with urllib.request.urlopen(BASE + "/api/images/" + out["results"][0]["image"], timeout=30) as r:
        assert r.status == 200 and len(r.read()) > 1000
    topics = get("/api/topics")
    print("\n[TOPICS]", topics["topics"][:4])

    # 5) extended 模式下：文搜图能命中 Picsum 图片（非演示图库也能搜到）
    if mode == "extended":
        out, t = post({"mode": "text", "query": "a photograph of a landscape", "top_k": "3"})
        show("LANDSCAPE", out, t)
        assert any(x["image"].split("_", 1)[1] == "0.jpg" for x in out["results"]) or all(
            x["topic"] in ("picsum", "arts_culture", "homes_lifestyle", "food", "health_science")
            for x in out["results"]
        )

    print("\nALL WEB APP CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
