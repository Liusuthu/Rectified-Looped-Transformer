<h1 align="center">Rectified Looped Transformer</h1>

<p align="center">Musheng Li · Jiawei Zhang · Ziyuan Liu · Yuantao Gu</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.16265"><strong>📄 论文</strong></a>
  &nbsp;·&nbsp;
  <a href="https://mushengli.dev/blogs/rectified-looped-transformer/"><strong>🌐 项目主页</strong></a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/collections/Liusuthu/rectified-looped-transformer-rlt"><strong>🤗 模型</strong></a>
</p>

Rectified Looped Transformer（RLT）改变了共享 Transformer 模块将输出反馈给下一轮的方式。若还剩 `r` 轮，RLT 就在当前状态与模块输出之间做线性插值，其中模块输出的权重为 `1/r`。Standard Looped Transformer（SLT）则直接将模块输出作为下一轮的输入。两种模型采用相同的架构和训练目标。

<p align="center">
  <a href="assets/rlt-overview.png">
    <img src="assets/rlt-overview.png" width="960" alt="左图展示共享 Transformer 模块以及 SLT 和 RLT 的反馈规则。右图展示推理轮数等于、少于或多于训练轮数时的状态轨迹示意图。">
  </a>
</p>

<p align="center"><em>图 1　（a）共享循环架构。（b）不同推理深度下的状态轨迹示意图。</em></p>

## 安装

在 Python 3.10 或更高版本的环境中，进入项目根目录并运行以下命令。训练示例使用 Linux 和支持 CUDA 的 PyTorch。

```bash
python -m pip install -e .
```

## 评测

下面的示例准备 COPA 验证集，并用训练深度为八轮的 RLT 模型评测其中的 100 个样本。

```bash
python scripts/prepare_eval_data.py --output-dir data/eval --tasks copa
python evaluate.py --model Liusuthu/RLT-3layers-8loops --data-dir data/eval \
    --suite tasks --tasks copa --output results/rlt-copa.json
```

也可以在 Python 中直接加载同一个 checkpoint，预测下一个 token。

```python
import tiktoken
import torch
from rlt.checkpoint import load_model

encoding = tiktoken.get_encoding("gpt2")
device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model("Liusuthu/RLT-3layers-8loops", device=device)
tokens = torch.tensor([encoding.encode_ordinary("The capital of France is")], device=device)
with torch.inference_mode():
    logits = model(tokens, num_loops=8)
    next_id = logits[0, -1, :encoding.n_vocab].argmax().item()
print(encoding.decode([next_id]))
```

模型集合收录了分别以 2、4、8 轮训练的 RLT 和 SLT。评测时，推理轮数默认与该 checkpoint 的训练轮数相同。通过 `--loops` 可以在多个推理深度下评测同一组权重。

```bash
python scripts/prepare_eval_data.py --output-dir data/eval --corpora pile_test
python evaluate.py --model Liusuthu/SLT-3layers-8loops --data-dir data/eval \
    --suite ppl --corpora pile_test --loops 2 4 8 16 32 --output results/slt-pile.json
```

要在训练与推理深度相同的设置下评测全部三个语料和十项下游任务，可运行以下命令。评测脚本也支持加载本地训练 checkpoint，或从包含已发布的 `config.json` 和 `model.safetensors` 的目录加载模型。在 CUDA 上评测时，模型权重使用 BF16，交叉熵和对数概率使用 FP32 计算。在 CPU 上评测时默认使用 FP32。

```bash
python scripts/prepare_eval_data.py --output-dir data/eval
python evaluate.py --model Liusuthu/RLT-3layers-8loops --data-dir data/eval \
    --output results/rlt-8-matched.json
```

指定 `--output` 后，每个推理深度下的每项语料或任务评测完成时，结果都会写入 JSON。评测中断后，重新运行同一条命令即可从首个未完成的项目继续。

| 困惑度评测语料 | 窗口数 | 目标 token 数 |
| --- | ---: | ---: |
| The Pile | 364,548 | 373,297,026 |
| FineWeb-Edu | 8,437 | 8,639,009 |
| OpenWebText | 4,331 | 4,434,605 |

每个窗口最多计入 1,024 个目标 token，末尾不足 1,024 个目标 token 的窗口也计入评测。计算困惑度时，先将总负对数似然除以目标 token 总数，再取指数。从头准备 OpenWebText 需要读取 80 个原始数据分片。如果已有对应的验证集 token 流，可以通过 `--openwebtext-bin /path/to/val.bin` 指定。

下游评测包括 COPA、HellaSwag、LAMBADA、OpenBookQA、PIQA、RACE-high、SciQ、ARC、Social IQa 和 WinoGrande。ARC 得分是 ARC-Easy 和 ARC-Challenge 两项得分的算术平均值，整体下游得分是十项基准得分的未加权平均值。

## 训练

默认训练配置使用去重后的 The Pile 语料和 GPT-2 分词器。数据准备脚本在每篇非空文档末尾添加一个 EOS token，并留出完整文档作为验证集。训练窗口按打乱后的顺序读取。只要窗口的输入或预测目标与验证文档重叠，该窗口就会被排除，即使重叠的只是最后一个目标 token。

```bash
python scripts/prepare_train_data.py --output data/pile
```

从头准备原始 token 流时，仅 `train.bin` 就需要约 463 GB 磁盘空间。编码器每处理完一个原始数据分片就保存一次进度。如果已有用 GPT-2 分词、在文档末尾附加 EOS 并以小端序 uint16 存储的 token 流，可以运行 `python scripts/prepare_train_data.py --output data/pile --tokens /path/to/train.bin` 直接复用。

```bash
torchrun --standalone --nproc-per-node=4 train.py \
    --config configs/278m.json --data-dir data/pile --output-dir runs/rlt-8 \
    --feedback rlt --num-loops 8 --seed 3407
```

使用 `--feedback slt` 选择直接反馈。训练深度用 `--num-loops 2` 指定，也可将轮数设为 `4` 或 `8`，对应其余已发布的训练配置。每次训练使用独立的输出目录。单卡训练时，将 `torchrun --standalone --nproc-per-node=4` 替换为 `python` 即可。梯度累积使全局批量大小保持不变。

| 训练设置 | 论文配置 |
| --- | --- |
| 共享模块 | 3 层，隐藏维度 2,048，32 个注意力头 |
| 参数量 | 278,169,600，token 嵌入层与输出层共享权重 |
| 训练预算 | 14,000 次更新 × 每次 480 条序列 × 每条 1,024 个 token = 6,881,280,000 个 token |
| 训练目标 | 在每一轮的模块输出上计算下一 token 预测的交叉熵，再对各轮取平均 |
| 精度 | BF16 混合精度训练，交叉熵使用 FP32 计算 |
| 优化器 | AdamW，峰值学习率为 0.0006，预热 4,000 步，随后按余弦调度衰减至 0.00006 |

每完成 500 次参数更新，就按训练时的循环轮数运行验证，并在最后一轮输出上计算交叉熵。`best.pt` 保存验证损失最低的 checkpoint。`latest.pt` 包含优化器状态和各进程的随机数生成器状态。要恢复训练，在原训练命令中加上 `--resume` 即可。控制数据顺序的随机种子与模型随机种子分别设置，前者保持固定。

## 代码

- [模型实现](rlt/model.py)包含共享模块、反馈更新规则和各轮的训练损失。
- [训练脚本](train.py)和 [278M 模型配置](configs/278m.json)共同定义训练方案。
- [评测脚本](evaluate.py)调用[语料困惑度计算模块](rlt/perplexity.py)和[零样本任务评分模块](rlt/tasks.py)。

本模型基于 [LoopFormer](https://github.com/armenjeddi/loopformer) 和 [nanoGPT](https://github.com/karpathy/nanoGPT) 开发。零样本任务模板沿用[论文实验使用的 lm-evaluation-harness 版本](https://github.com/EleutherAI/lm-evaluation-harness/tree/d6de81643928d653435c431bae19945d41d32520)。许可条款见 [MIT 许可证](LICENSE)。

## Citation

```bibtex
@misc{li2026rectifiedloopedtransformer,
  title = {Rectified Looped Transformer},
  author = {Musheng Li and Jiawei Zhang and Ziyuan Liu and Yuantao Gu},
  year = {2026},
  eprint = {2611.16265},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```
