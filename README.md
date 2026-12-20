# P4：NumPy 图文编码与检索（学生版）

完成真实 OpenCLIP ViT-B-32 的图像编码、文本编码、相似度和目标函数练习。学生模型代码直接来自课程原学生版：保留 **TODO-01 至 TODO-09，共 45 处步骤空位**。只填写 `image_encoder.py`、`text_encoder.py`、`clip.py` 中标记的步骤；预处理、已有步骤、参数和参考数据保持原样。

> ✅ 本项目已完成：TODO-01 ~ TODO-09 全部实现，`python -B test.py --check` 全绿（3 处 PASS + 10/10 案例）。实测结果与说明见下文「验收结果」。

| 练习 | 文件与方法 | 保留的步骤空位 | 内容 |
| --- | --- | ---: | --- |
| TODO-01 | `image_encoder.py` / `ImageEncoder.patchify` | 3 | Patch 分块与轴顺序 |
| TODO-02 | `image_encoder.py` / `MultiHeadAttention.split_heads` | 2 | 多头拆分 |
| TODO-03 | `image_encoder.py` / `MultiHeadAttention.__call__` | 11 | Q/K/V、注意力分数、系数与输出 |
| TODO-04 | `image_encoder.py` / `TransformerBlock.__call__` | 8 | Norm、MLP 与两次残差 |
| TODO-05 | `image_encoder.py` / `ImageEncoder.embed` | 3 | Patch 投影、CLS 与位置 |
| TODO-06 | `image_encoder.py` / `ImageEncoder.__call__` | 7 | 图像编码与单位化 |
| TODO-07 | `text_encoder.py` / `TextEncoder.__call__` | 4 | 因果文本编码与 EOT 池化 |
| TODO-08 | `clip.py` / `CLIP.similarity` | 1 | 图文相似度 |
| TODO-09 | `clip.py` / `CLIP.contrastive_loss` | 6 | 对称 CLIP 目标函数 |

## 环境与运行

使用 Python 3.9 或更新版本；仅需 NumPy 和 Pillow。无需 GPU。先安装依赖，再在本 README 所在目录运行命令：

```bash
python -m pip install -r requirements.txt
python -B test.py --check
python -B test.py --text "a person riding a bicycle"
python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
python -B test.py --interactive
python -B test.py --text "a basketball player" --output results
```

直接运行 `python -B test.py` 会进入连续交互，输入 `q` 退出。文搜图返回最佳图片路径；图搜文返回最佳 caption 和 headline。学生版尚未完成时会以退出码 2 提示首个缺失步骤；填完后再运行完整检查。可以从其他目录用脚本的相对路径启动，模型和演示数据会按脚本位置查找；查询图片及 `--output` 路径按当前工作目录解释。

## 复用已完成的 P1 图像编码器

如果已经完成并通过 P1 检查，可将**自己完成的 P1 `image_encoder.py`** 与 P1 给定的 **`helpers.py`** 一起复制到本目录，覆盖对应文件。两版 P4 都已附带同一份给定 `helpers.py`，它是 P1 的数值辅助代码，供复用时直接导入。

`ImageEncoder(weights)`、`LayerNorm`、`TransformerBlock(weights, prefix, heads)` 及 `causal` 开关保持兼容。覆盖后继续使用本包完整的 `openclip.npz`，并运行 `python -B test.py --check`；P1 的仅图像参数文件不能替换它。保留本包 `text_encoder.py`、`clip.py` 和预处理/检查入口，继续完成 TODO-07 至 TODO-09。基础学生包仍保留原九组、45 处空位；复用自己已完成的 P1 是另一条完成图像部分的路径。

## 模型与文件

图像输入为 `[B,3,224,224]`，文本输入为 `[B,77]`；图像和文本各输出归一化的 `[B,512]`。使用现有完整微调权重，图像塔 12 层、宽度 768、12 个头；文本塔 12 层、宽度 512、8 个头。保留原有英文 Step 注释及尺寸约定，使用基础 NumPy 与 Python 完成题目。

- 六个原始 Python 模块：图像/文本预处理、图像/文本编码、CLIP 运算、检索与检查入口；另附给定 `helpers.py`，供复用完成的 P1 图像编码器。
- `openclip.npz`：原有完整图像与文本参数及 BPE merges，两版相同。不要用 P1 的仅图像权重替代。
- `requirements.txt`：NumPy、Pillow；其余依赖来自 Python 标准库。
- 根目录 `data.csv`：原始 20,000 条记录，字节不变；用于保留完整数据来源。
- `demo_data/data.csv`：按既有十条案例顺序抽取的完整源记录，包含原始文本、网址与图片 SHA-256。
- `demo_data/images/`、`cases.json`、`reference.npz`：完整的十案例本地运行材料，参考来自已有教师 FP32 文件。
- `SOURCE-MANIFEST.json`：每个文件的来源、SHA-256、复制/链接动作与有意改动。

本便携发放包只附十条演示的图片与运行材料；`test.py` 的外部 `--full-gallery` 模式已移除。根 CSV 保留 20,000 条原始记录，并不表示随包附带全部图片或全量候选特征。训练工程及大数据训练材料未附带；这里保留原推理与目标函数练习。

运行、检查均使用本地文件，无需联网。十个精选案例用于代码核对，不代表完整数据集准确率。请保留整个目录结构，并将 `openclip.npz` 与六个原始模块及 `helpers.py` 置于同一目录；`demo_data/` 不可拆走。数据恢复说明见 [demo_data/README.md](demo_data/README.md)。

## 完成与提交

依据每个空位旁的 Step 说明实现计算，并运行独立参考与十案例检查。记录运行方法、检查结果、主要维度变化及调试过程；保留原九组练习。评分、报告、展示及截止时间以课程已发布要求为准。

作者信息：课程 Python 程序设计（人工智能02）· 报告人 廖梓辰 · 学号 2025681008 · 指导教师 张军。

学生包不包含完整实现或逐步答案。

## 验收结果（实测）

环境：Python 3.14.7 · NumPy 2.5.4 · Pillow 13.0.0 · Windows（终端 GBK）。

```
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921942248535493e-05
T2I-01 PASS  For Naomi Watts, Art Is Like a Tattoo. She Explains How.
T2I-02 PASS  Celebrating America, Scoop by Frosty Scoop
T2I-03 PASS  Was Mary Todd Lincoln Driven 'Mad' by a Vitamin Deficiency?
T2I-04 PASS  Millennial Moms-to-Be Don't Hide the Bump
T2I-05 PASS  Using the Airbnb Model to Protect the Environment
I2T-01 PASS  The Athletic Lays Off 8 Percent of Staff
I2T-02 PASS  Weekend Auto Calendar: Pebble, Pebble Everywhere
I2T-03 PASS  In Chengdu, Finding Peace in Parks and Heat in Cuisine
I2T-04 PASS  Met Museum Plans Michelangelo Exhibition
I2T-05 PASS  Preserving the Past for Museum Visitors of the Future
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

文搜图样例：`a person riding a bicycle` → `demo_data/images/n24_03abf0c4-….jpg`；图搜文样例：熊猫图 → *A panda relaxing at the Chengdu Research Base of Giant Panda Breeding.* / *In Chengdu, Finding Peace in Parks and Heat in Cuisine*。10/10 仅说明精选案例代码核对通过，不代表全数据集准确率。

> 说明：`test.py` 的 `show()` 在 Windows GBK 终端打印含特殊字符（NBSP `\xa0`）的 caption 时曾出现 `UnicodeEncodeError`。此为终端编码问题、非作业实现问题，已用 `sys.stdout.buffer` 显式 UTF-8 + `errors='replace'` 容错，不影响任何数值验收。

## 权重与数据说明（Git 提交）

`openclip.npz`（约 585 MB）通过 **Git LFS** 跟踪（见 `.gitattributes`）。克隆时请先安装 LFS 并拉取大文件：

```bash
git lfs install
git lfs pull
```

根目录 `data.csv`（20,000 条、24 MB）默认不纳入版本控制（`.gitignore` 已忽略），演示运行只需 `demo_data/` 即可；如需在仓库保留完整原始数据，删除 `.gitignore` 中 `/data.csv` 一行后重新提交。

## 实验报告素材（写报告用）

- **环境**：Python 3.14.7 · NumPy 2.5.4 · Pillow 13.0.0 · Windows。
- **关键结果**：图像/文本嵌入与教师 FP32 参考容差内一致（图像部分最大绝对误差 ≈ 4.1e-7）；对称 CLIP loss = 1.2921942248535493e-05；10/10 精选案例通过。
- **维度变化**：
  - 图像 `[B,3,224,224] → [B,49,3072] → [B,50,768] → [B,50,768] → [B,768] → [B,512]`
  - 文本 `[B,77] → [B,77,512] → [B,77,512] → [B,512] → [B,512]`
  - 注意力内部 `[B,L,D] → [B,H,L,64] → [B,L,D]`
- **调试要点**：softmax 先减行最大防溢出；`visual.proj`/`text_projection` 为 `[in,out]` 不转置、其余线性层 `.T`；EOT 用 `argmax` 定位（上游保证每行必有 EOT）；Windows GBK 终端 NBSP 编码容错。
- **报告模板**：深圳大学实验报告模板 <https://github.com/ChaoFan996/Experiment-Report-Template-SZU>（Overleaf 编译；XeLaTeX + fontspec/xeCJK，中文字体 Noto Serif CJK SC）。

## Web App（图文检索网页应用）

在 P4 的 CLIP 基础上增加了一个本地网页应用 `web_app/`：上传图片或输入英文文字，在本地图库中按 CLIP 相似度检索图片与图注。编码与检索仍复用 P4 的 NumPy 实现，页面与接口用 FastAPI + Uvicorn，完全本机运行、无需联网。

**功能**

| 功能 | 说明 |
| --- | --- |
| 图搜文 | 上传图片 → 返回最匹配的英文 caption 与 headline |
| 文搜图 | 输入英文描述 → 返回按余弦相似度排序的图片 |
| 图搜图 | 上传图片 → 找图库里最相似的图片 |
| 图库浏览 | `/api/topics` 显示各来源数量；结果卡片显示图片、caption、分数与来源 |

**图库规模（extended）**：10 条本地演示数据 + 98 张 Lorem Picsum（Unsplash、CC 授权）图片，共 **108 张图片 / 108 条 caption**。图片与人工英文描述在 `web_app/extra/`。也可切换 `--index demo`（10 条）或 `--index full`（本地有图时取 `data.csv` 记录）。

**运行（老师 / 评审一步一步）**

1. 克隆仓库并进入 `project4-multimodal-student/`（本 README 所在目录）
2. 安装依赖：
   ```bash
   python -m pip install -r requirements.txt
   python -m pip install matplotlib fastapi uvicorn python-multipart
   ```
3. 构建图库索引并启动服务：
   ```bash
   cd web_app
   python index.py --mode extended                    # 第一次约 90 秒，之后跳过
   python server.py --port 8765 --index extended      # 看到 Uvicorn running on http://127.0.0.1:8765
   ```
4. 浏览器打开 <http://127.0.0.1:8765>，在页面输入英文描述或上传图片检索。
5. 可选：另一个终端跑 `python test_client.py` 做端到端自测（需要服务在运行）。

> 索引目录 `web_app/index/` 不随仓库提交（已在 `.gitignore`），所以首次运行要先跑第 3 步的 `index.py`；之后启动直接读缓存索引。`web_app/` 必须与 `project4-学生版/` 同级（相对位置已在仓库中保持）。

**实测（extended，108 张图库）**

| 查询 | Top-1 | 分数 |
| --- | --- | --- |
| 文搜图 `a bicycle leaning against a wooden wall` | 绿色自行车图（Picsum #76） | 0.7487 |
| 文搜图 `a person riding a bicycle` | 绿色自行车图（Picsum #76） | 0.6502 |
| 文搜图 `a panda in the park` | 演示图库熊猫图 | 0.7498 |
| 图搜文（上传熊猫图） | *In Chengdu, Finding Peace in Parks and Heat in Cuisine* | 0.8119 |
| 图搜图（上传熊猫图） | 同一张图 | 1.0000 |

`test_client.py` 端到端检查全部通过（页面与静态资源 200，上传的临时文件查询后被删除）。

**文件**

- `web_app/retrieval.py`：图库索引构建/加载 + 三种检索（复用 `clip.py` 的 CLIP）。
- `web_app/server.py`：FastAPI + Uvicorn 服务与页面路由。
- `web_app/index.py`：独立构图库索引命令行。
- `web_app/test_client.py`：直接打 HTTP 接口的端到端自测。
- `web_app/static/index.html`：单文件前端（HTML/CSS/JS）。
- `web_app/extra/`：额外图库（`images/` 98 张、`records.json` 描述元数据、`make_dataset.py` 下载脚本、`relabel_captions.py` 人工 caption）。
- `web_app/index/`：索引输出（`index.json`、`features.npz`、`images/` 缓存），不随仓库提交，首次运行 `index.py` 生成。
- `web_app/web_app_README.md`：Web App 详细说明（环境、接口、自测）。
