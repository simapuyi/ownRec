# TSRec-Lite: Colab 轻量版生成式推荐复现项目

这个项目用于保研复试准备，目标不是完整复现 MiniOneRec / TS-Rec 的大规模实验，而是在 Google Colab 上完成一个能讲清楚、能跑通、能做消融的轻量闭环。

核心思路：

```text
Amazon 商品交互数据
-> 商品文本向量
-> RQ-KMeans 构造多级 SID
-> TF-IDF 关键词提取
-> SID token 语义初始化
-> QLoRA 监督微调
-> HR / NDCG 评测
```

## 项目定位

结合两篇论文的方式：

- MiniOneRec：采用“用户历史 SID -> 生成下一商品 SID”的生成式推荐主干。
- TS-Rec：借鉴“SID token 不应随机初始化、需要 token 级语义对齐”的思想。
- 本项目改动：用 TF-IDF 从 SID 商品簇中提取关键词，替代教师大模型，形成低资源语义初始化版本。

暂时不做 GRPO 强化学习。Colab 版优先保证完整闭环和可解释实验。

## 目录结构

```text
ownRec/
├── configs/
│   └── colab_lite.json
├── scripts/
│   ├── 01_prepare_data.py
│   ├── 02_build_sid.py
│   ├── 03_build_sft_data.py
│   ├── 04_train_lora.py
│   ├── 05_evaluate.py
│   └── colab_commands.md
├── src/
│   └── ownrec_lite/
│       ├── data.py
│       ├── keywords.py
│       ├── metrics.py
│       ├── sft_data.py
│       ├── sid.py
│       └── utils.py
└── requirements-colab.txt
```

## 本地开发流程

建议先初始化 Git：

```powershell
git init
git add .
git commit -m "init tsrec lite colab project"
```

之后本地主要做三件事：

1. 修改 `src/ownrec_lite/` 中的通用逻辑。
2. 修改 `scripts/` 中的阶段脚本。
3. 把代码推到 GitHub，或上传到 Google Drive 后在 Colab 执行。

## Colab 运行方式

Colab 中先挂载 Google Drive：

```python
from google.colab import drive
drive.mount("/content/drive")
```

然后安装依赖：

```bash
%cd /content/ownRec
!pip -q install -r requirements-colab.txt
```

完整命令见：

```text
scripts/colab_commands.md
```

建议按顺序跑：

1. `01_prepare_data.py`：下载并过滤 Amazon Office 子集。
2. `02_build_sid.py`：商品文本编码并构造三级 SID。
3. `03_build_sft_data.py`：构造推荐任务和 token 级对齐任务。
4. `04_train_lora.py`：分别训练三个模型版本。
5. `05_evaluate.py`：计算 HR@5/10 和 NDCG@5/10。

## 三个对照实验

| 实验 | SID 初始化 | 训练数据 |
|---|---|---|
| `random_init` | 随机初始化 | 下一商品预测 |
| `semantic_init` | TF-IDF 关键词均值初始化 | 下一商品预测 |
| `semantic_align` | TF-IDF 关键词均值初始化 | 下一商品预测 + 双向 token 对齐 |

你最终要比较：

- 语义初始化是否提升推荐效果；
- token 级对齐是否继续提升；
- 训练 loss 是否更快下降；
- SID embedding 是否更靠近关键词语义区域。

## 复试介绍口径

可以这样概括：

> 我基于 MiniOneRec 的生成式推荐流程，将商品文本编码为连续向量，并用残差 K-Means 构造多级语义标识符 SID。针对 TS-Rec 指出的 SID token 随机初始化和细粒度语义对齐不足问题，我设计了一个适合 Colab 的低资源版本：不调用教师大模型，而是从每个 SID token 对应的商品簇中使用 TF-IDF 提取关键词，并用这些关键词在预训练语言模型中的 embedding 均值初始化 SID token。同时构造语义到 SID、SID 到语义的双向辅助任务，通过消融实验分析语义初始化和 token 级对齐对 HR、NDCG 的影响。

## 后续可加的内容

- 增加 SID embedding 的 PCA / t-SNE 可视化；
- 比较不同 SID 层数：2 层、3 层、4 层；
- 比较不同 codebook 大小：32、64、128；
- 比较 TF-IDF 和教师大模型关键词；
- 小规模实现 constrained beam search。
