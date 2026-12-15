<h1 align="center">Rectified Looped Transformer</h1>

<p align="center">Musheng Li · Jiawei Zhang · Ziyuan Liu · Yuantao Gu</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.16265"><strong>📄 Paper</strong></a>
  &nbsp;·&nbsp;
  <a href="https://mushengli.dev/blogs/rectified-looped-transformer/"><strong>🌐 Project Page</strong></a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/collections/Liusuthu/rectified-looped-transformer-rlt"><strong>🤗 Models</strong></a>
</p>

https://github.com/user-attachments/assets/b0e5412b-0638-48ff-8f15-f010070064d9

Rectified Looped Transformer (RLT) changes how a shared Transformer block feeds its output back into the next loop. With `r` loops remaining, RLT moves `1/r` of the way from the current state toward the block output. Standard Looped Transformer (SLT) feeds the block output directly into the next loop. Both models use the same architecture and training objective.

<p align="center">
  <a href="assets/rlt-overview.png">
    <img src="assets/rlt-overview.png" width="960" alt="Left: shared Transformer block and the SLT and RLT feedback rules. Right: schematic state trajectories under matched, shorter and longer inference depths.">
  </a>
</p>

<p align="center"><em>Figure 1. Shared loop architecture (a) and schematic state trajectories at different inference depths (b).</em></p>

## Install

From the project root, install the package in a Python 3.10+ environment. The training examples use Linux and PyTorch with CUDA.

```bash
python -m pip install -e .
```

## Evaluate

This example prepares the COPA validation split and scores its 100 examples with the eight-loop RLT checkpoint.

```bash
python scripts/prepare_eval_data.py --output-dir data/eval --tasks copa
python evaluate.py --model Liusuthu/RLT-3layers-8loops --data-dir data/eval \
    --suite tasks --tasks copa --output results/rlt-copa.json
```

The same checkpoint can be used directly in Python for a next-token prediction.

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

The collection contains RLT and SLT at 2, 4 and 8 training loops. Evaluation defaults to the checkpoint's training depth. Pass `--loops` to evaluate the same weights at several inference depths.

```bash
python scripts/prepare_eval_data.py --output-dir data/eval --corpora pile_test
python evaluate.py --model Liusuthu/SLT-3layers-8loops --data-dir data/eval \
    --suite ppl --corpora pile_test --loops 2 4 8 16 32 --output results/slt-pile.json
```

For all three corpora and all ten downstream tasks at matched depth, use the commands below. The evaluator also accepts a local training checkpoint or a directory containing the published `config.json` and `model.safetensors`. CUDA evaluation uses BF16 weights and computes cross-entropy and log probabilities in FP32. CPU evaluation defaults to FP32.

```bash
python scripts/prepare_eval_data.py --output-dir data/eval
python evaluate.py --model Liusuthu/RLT-3layers-8loops --data-dir data/eval \
    --output results/rlt-8-matched.json
```

With `--output`, each completed corpus or task is saved at its inference depth. If evaluation is interrupted, rerun the same command to resume from the first unfinished item.

| Perplexity corpus | Windows | Target tokens |
| --- | ---: | ---: |
| The Pile | 364,548 | 373,297,026 |
| FineWeb-Edu | 8,437 | 8,639,009 |
| OpenWebText | 4,331 | 4,434,605 |

Each window contributes up to 1,024 target tokens, including the short final window. Perplexity is the exponential of total negative log-likelihood divided by total target tokens. Preparing OpenWebText from scratch reads 80 source shards. If you already have the matching validation stream, supply `--openwebtext-bin /path/to/val.bin`.

The downstream suite comprises COPA, HellaSwag, LAMBADA, OpenBookQA, PIQA, RACE-high, SciQ, ARC, Social IQa and WinoGrande. The ARC score is the arithmetic mean of the ARC-Easy and ARC-Challenge scores, and the overall downstream score is the unweighted mean across the ten benchmarks.

## Train

The default recipe uses the deduplicated Pile and GPT-2 tokenization. It appends an EOS token to each nonempty document and reserves complete documents for validation. The shuffled training windows exclude any overlap with those documents, including the final next-token target.

```bash
python scripts/prepare_train_data.py --output data/pile
```

Preparing the original token stream requires about 463 GB for `train.bin` alone. The encoder saves progress after each source shard. To reuse an existing GPT-2 + EOS little-endian uint16 stream, run `python scripts/prepare_train_data.py --output data/pile --tokens /path/to/train.bin` instead.

```bash
torchrun --standalone --nproc-per-node=4 train.py \
    --config configs/278m.json --data-dir data/pile --output-dir runs/rlt-8 \
    --feedback rlt --num-loops 8 --seed 3407
```

Use `--feedback slt` for direct feedback and `--num-loops 2`, `4` or `8` for the published training depths. Give each run a separate output directory. For a single GPU, replace `torchrun --standalone --nproc-per-node=4` with `python`. Gradient accumulation keeps the global batch size fixed.

| Training setting | Paper recipe |
| --- | --- |
| Shared stack | 3 layers, width 2,048, 32 attention heads |
| Parameters | 278,169,600 with tied token embeddings and output head |
| Training budget | 14,000 updates × 480 sequences × 1,024 tokens = 6,881,280,000 tokens |
| Objective | Mean next-token cross-entropy over the block output at every loop |
| Precision | BF16 mixed precision, FP32 cross-entropy |
| Optimizer | AdamW, peak learning rate 0.0006, 4,000 warmup steps, cosine decay to 0.00006 |

Training evaluates final-loop cross-entropy at the training depth every 500 updates. `best.pt` keeps the checkpoint with the lowest validation loss. `latest.pt` includes the optimizer and per-rank random states. To resume, add `--resume` to the same training command. The data-order seed is fixed separately from the model seed.

## Code

- [Model](rlt/model.py) contains the shared block, feedback update and all-loop loss.
- [Training](train.py) and [the 278M configuration](configs/278m.json) define the training recipe.
- [Evaluation](evaluate.py) calls the [corpus scorer](rlt/perplexity.py) and the [zero-shot task scorer](rlt/tasks.py).

The model builds on [LoopFormer](https://github.com/armenjeddi/loopformer) and [nanoGPT](https://github.com/karpathy/nanoGPT). The zero-shot task templates follow the [lm-evaluation-harness revision used in the paper](https://github.com/EleutherAI/lm-evaluation-harness/tree/d6de81643928d653435c431bae19945d41d32520). See the [MIT license](LICENSE).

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
