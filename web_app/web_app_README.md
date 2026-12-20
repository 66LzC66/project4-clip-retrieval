# NumPy CLIP · 图文检索 Web 应用（P4 最终项目）

用 P4 已实现的两个编码器（`image_encoder.py` / `text_encoder.py`）和相似度（`clip.py`）
搭出的「照片与文字互搜」网页应用，对应课程 PPT 的四页内容与演示视频里的页面。

## 功能

| 功能 | 入口 | 说明 |
| --- | --- | --- |
| 文搜图 | 文本框 + 示例词 | `encode_text` → `query @ image_feature` → `rank` 取 Top-K |
| 图搜文 | 上传图片（JPEG/PNG ≤ 8 MB） | `encode_image` → `query @ text_feature` → `rank`，显示 caption / headline |
| 图搜图 | 上传图片（图搜图模式） | `encode_image` → `query @ image_feature`，找库里最相似的图 |
| 相似度条形图 | 结果页 | Matplotlib 横向条形图（Project 2），每行一个匹配得分 |
| 图库维护 | `index.py` / `/api/rebuild` | 默认 `extended`：10 条演示 + 98 张 Unsplash（Picsum）图片；也可用 `full`（20,000 条原始记录，缺图自动跳过） |

页面元素与演示视频一致：顶部「教师模式 · 20,000 张图片 · 100,000 条 caption」状态条
（本机为实际索引规模）、左侧「英文文字 / 上传图片」标签、「开始检索」按钮
（推理中显示「正在推理与检索…」）、结果卡片（序号 + 余弦相似度 + caption + 来源链接）、
底部「本机运行 · 上传图片在本地处理，查询结束后移除临时文件」。

## 运行（给老师 / 评审看）

环境：Python 3.9+；依赖 `numpy`、`Pillow`、`matplotlib`、`fastapi`、`uvicorn`、`python-multipart`。

在**仓库根目录**（`project4-multimodal-student/`，即 `README.md` 所在目录）执行：

```bash
python -m pip install -r requirements.txt          # numpy + Pillow
python -m pip install matplotlib fastapi uvicorn python-multipart

cd web_app
python index.py --mode extended    # 构建 108 条扩展图库索引（第一次约 90 秒）
python server.py --port 8765       # 启动服务：http://127.0.0.1:8765
```

然后用浏览器打开 <http://127.0.0.1:8765>，在页面里输入英文文字或上传图片即可检索。

> 注意：`retrieval.py` 用 `Path(__file__).parent.parent / "project4-学生版" / "project4-multimodal-student"` 找 `clip.py` 与 `demo_data/`，所以 `web_app/` 必须与 `project4-学生版/` 同级（仓库里已放在 `project4-multimodal-student/web_app/`，克隆后直接 `cd web_app` 运行即可）。
> 索引目录 `web_app/index/` 不随仓库提交（`.gitignore` 已忽略），首次运行前先跑一遍上面的 `index.py`（约 90 秒），之后启动直接读缓存。

打开 <http://127.0.0.1:8765> 即可使用。启动参数：

```bash
python server.py --index extended          # 默认：10 条演示 + 98 张 Picsum 图片（108 条）
python server.py --index demo              # 仅 10 条演示案例
python server.py --index full --limit 50   # 20,000 条中取前 50 条（图片不全时自动跳过）
python server.py --ready-check             # 只初始化模型与索引，打印状态后退出
```

> 说明：学生包只附带 10 张演示图片，`data.csv` 的 20,000 条记录中多数图片不在本机。
> 为了把图库做到 100+ 张，`web_app/extra/` 用 `make_dataset.py` 从 Lorem Picsum
> （Unsplash 照片，CC 授权）下载了 98 张 300×200 图片，并人工写了英文描述；
> `extended` 模式 = 10 条演示 + 这 98 张。

## 目录结构

```
web_app/
├─ server.py            FastAPI + Uvicorn 服务与页面路由
├─ retrieval.py         图库索引构建/加载 + 三种检索（复用 P4 的 CLIP）
├─ index.py             独立构图库索引命令行
├─ test_client.py       端到端自测（直接打 HTTP 接口）
├─ static/index.html    单文件前端（HTML/CSS/JS）
├─ extra/               额外图库：images/（98 张）、records.json（描述元数据）、
│                        make_dataset.py（下载）、relabel_captions.py（人工描述）
├─ index/               索引输出：index.json（行元数据）+ features.npz（[N,512] 特征）+ images/
└─ uploads/             上传查询图片的临时目录（查询后删除）
```

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 页面 |
| GET | `/api/status` | 当前索引规模与模型信息 |
| POST | `/api/search` | `mode=text|image|image_to_text`、`query`、`top_k`、`image`（文件） |
| POST | `/api/rebuild` | 重建索引（`mode`、`limit`） |
| GET | `/api/topics` | 图库 topic 统计 |
| GET | `/api/shutdown` | 停止服务（页面右上角「停止服务」） |

## 自测

```bash
python -B web_app/index.py --mode extended     # 构建扩展索引（108 条）
python -B web_app/server.py --port 8765 --index extended   # 启动服务
python -B web_app/test_client.py               # 端到端检查
```

实测结果（extended 索引，108 图 / 108 caption）：

- 文搜图 `a bicycle leaning against a wooden wall` → #1 0.7487（Picsum #76，绿色自行车）；
- 文搜图 `a panda in the park` → #1 0.7498（演示图库熊猫图）；
- 图搜文（上传熊猫图）→ #1 0.8119 `In Chengdu, Finding Peace in Parks and Heat in Cuisine`；
- 图搜图（上传熊猫图）→ #1 1.0000（同一张图）；
- 页面与图片静态资源均 200；上传的临时文件在查询结束后被删除。

> 单张编码约 0.8 s（NumPy CPU），108 张索引约 90 s 构建一次，之后启动直接读缓存。

## 与 P4 的关系

- 直接复用 `project4-学生版/project4-multimodal-student` 里的 `CLIP`，**不改动任何作业文件**；
- 图库行结构与 PPT 一致：`img`、`text`、`img_feature`、`text_feature`（各 512 个 float）；
- 检索三步与 PPT 一致：编码查询 → `query_feature @ 行特征` → `rank(scores)[:k]`；
- 得分含义与演示视频一致：余弦相似度表示匹配程度，不表示成功概率。
