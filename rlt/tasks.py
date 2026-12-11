"""Zero-shot scoring with the task templates used in the RLT experiments."""

import ast
from dataclasses import dataclass
import math
import re

import numpy as np
import pyarrow.parquet as pq
import tiktoken
import torch
import torch.nn.functional as F


TASKS = (
    "copa", "hellaswag", "lambada_openai", "openbookqa", "piqa", "race",
    "sciq", "arc_easy", "arc_challenge", "social_iqa", "winogrande",
)
NORMALIZED = {"hellaswag", "openbookqa", "piqa", "sciq", "arc_easy", "arc_challenge"}


def macro_accuracy(scores):
    """Average 10 task accuracies, weighting ARC-Easy and ARC-Challenge equally within ARC."""
    if set(scores) != set(TASKS):
        raise ValueError("The paper macro average requires all eleven splits")
    arc = (scores["arc_easy"] + scores["arc_challenge"]) / 2
    return (sum(scores[name] for name in TASKS if name not in ("arc_easy", "arc_challenge")) + arc) / 10


def clean_hellaswag(text):
    text = text.strip().replace(" [title]", ". ")
    return re.sub(r"\[.*?\]", "", text).replace("  ", " ")


def task_doc(task, doc):
    """Return context(s), choices, gold index and delimiter; preserve benchmark whitespace."""
    if task == "copa":
        connector = {"cause": "because", "effect": "therefore"}[doc["question"]]
        context = doc["premise"].strip()[:-1] + " " + connector
        choices = [" " + s[0].lower() + s[1:] for s in (doc["choice1"], doc["choice2"])]
        return [context], choices, int(doc["label"]), " "
    if task == "hellaswag":
        context = doc["activity_label"] + ": " + doc["ctx_a"] + " " + doc["ctx_b"].capitalize()
        choices = [clean_hellaswag(s) for s in doc["endings"]]
        return [clean_hellaswag(context)], choices, int(doc["label"]), " "
    if task == "lambada_openai":
        context, word = doc["text"].rsplit(" ", 1)
        return [context], [" " + word], 0, ""
    if task in ("openbookqa", "arc_easy", "arc_challenge"):
        if task == "openbookqa":
            context = doc["question_stem"]
        else:
            context = "Question: " + doc["question"] + "\nAnswer:"
        labels = list(doc["choices"]["label"])
        return [context], list(doc["choices"]["text"]), labels.index(doc["answerKey"].lstrip()), " "
    if task == "piqa":
        context = "Question: " + doc["goal"] + "\nAnswer:"
        return [context], [doc["sol1"], doc["sol2"]], int(doc["label"]), " "
    if task == "race":
        problems = ast.literal_eval(doc["problems"])
        context = "Article: " + doc["article"] + "\n\n"
        for item in problems[:-1]:
            question = item["question"]
            answer = item["options"]["ABCD".index(item["answer"])]
            if question.endswith("  _  ."):
                context += question[:-5] + answer + "\n"
            else:
                context += "Question: " + question + "\nAnswer: " + answer + "\n"
        last = problems[-1]
        return [context + last["question"]], list(last["options"]), "ABCD".index(last["answer"]), " "
    if task == "sciq":
        context = doc["support"].lstrip() + "\nQuestion: " + doc["question"] + "\nAnswer:"
        choices = [doc["distractor1"], doc["distractor2"], doc["distractor3"], doc["correct_answer"]]
        return [context], choices, 3, " "
    if task == "social_iqa":
        context = "Q: " + doc["context"] + " " + doc["question"] + "\nA:"
        return [context], [doc["answerA"], doc["answerB"], doc["answerC"]], int(doc["label"]) - 1, " "
    if task == "winogrande":
        before, after = doc["sentence"].split("_", 1)
        contexts = [before + doc["option1"], before + doc["option2"]]
        return contexts, [after.strip()] * 2, int(doc["answer"]) - 1, " "
    raise ValueError(f"Unknown task {task!r}")


@dataclass
class Request:
    inputs: list[int]
    targets: list[int]
    characters: int


def encode_pair(encoding, context, continuation, max_length=1024):
    """Use the joint GPT-2 tokenization and preserve spaces at the continuation boundary."""
    spaces = len(context) - len(context.rstrip())
    if spaces:
        continuation = context[-spaces:] + continuation
        context = context[:-spaces]
    if context:
        prefix = encoding.encode_ordinary(context)
        suffix = encoding.encode_ordinary(context + continuation)[len(prefix):]
    else:
        prefix = [encoding.eot_token]
        suffix = encoding.encode_ordinary(continuation)
    if not suffix:
        raise ValueError("Zero-shot continuation is empty after tokenization")
    full = (prefix + suffix)[-(max_length + 1):]
    count = min(len(suffix), len(full) - 1)
    return full[:-1], full[-count:]


def score_batch(model, requests, num_loops, pad_id):
    """Return log-likelihood and greedy correctness for each continuation."""
    device = next(model.parameters()).device
    length = max(len(r.inputs) for r in requests)
    inputs = np.full((len(requests), length), pad_id, dtype=np.int64)
    rows, positions, targets = [], [], []
    for row, req in enumerate(requests):
        end = len(req.inputs)
        inputs[row, :end] = req.inputs
        rows.extend([row] * len(req.targets))
        positions.extend(range(end - len(req.targets), end))
        targets.extend(req.targets)
    hidden = model.final_hidden(torch.from_numpy(inputs).to(device), num_loops=num_loops)
    picked = hidden[torch.tensor(rows, device=device), torch.tensor(positions, device=device)]
    targets = torch.tensor(targets, device=device)
    log_probs, greedy = [], []
    for start in range(0, len(targets), 256):
        logits = model.lm_head(picked[start : start + 256]).float()
        gold = targets[start : start + 256]
        log_probs.append(F.log_softmax(logits, dim=-1).gather(1, gold[:, None]).flatten().cpu().numpy())
        greedy.append(logits.argmax(-1).eq(gold).cpu().numpy())
    log_probs, greedy = np.concatenate(log_probs), np.concatenate(greedy)
    if not np.isfinite(log_probs).all():
        raise FloatingPointError("Non-finite zero-shot log-likelihood")
    offset = 0
    for req in requests:
        end = offset + len(req.targets)
        yield float(log_probs[offset:end].sum()), bool(greedy[offset:end].all())
        offset = end


@torch.inference_mode()
def score_task(model, path, name, *, num_loops, max_length=1024):
    encoding = tiktoken.get_encoding("gpt2")
    requests, groups = [], []
    for doc in pq.read_table(path).to_pylist():
        contexts, choices, gold, delimiter = task_doc(name, doc)
        first = len(requests)
        for j, choice in enumerate(choices):
            context = contexts[j] if len(contexts) > 1 else contexts[0]
            inputs, targets = encode_pair(encoding, context, delimiter + choice, max_length)
            requests.append(Request(inputs, targets, len(choice)))
        groups.append((slice(first, len(requests)), gold))
    if not groups:
        raise ValueError(f"Empty task split: {name}")
    order = sorted(range(len(requests)), key=lambda i: len(requests[i].inputs))
    scores = np.empty(len(requests), dtype=np.float64)
    greedy = np.empty(len(requests), dtype=bool)
    start = 0
    while start < len(order):
        # The paper batches sorted choices with up to 32 sequences and 8,192 padded tokens.
        stop = min(start + 32, len(order))
        while stop > start + 1 and (stop - start) * len(requests[order[stop - 1]].inputs) > 8192:
            stop -= 1
        batch = order[start:stop]
        predictions = score_batch(model, [requests[k] for k in batch], num_loops, encoding.eot_token)
        for index, (score, exact) in zip(batch, predictions):
            scores[index], greedy[index] = score, exact
        start = stop
    # LAMBADA counts a word as correct only if every target token is the greedy choice.
    correct = 0
    for group, gold in groups:
        if name == "lambada_openai":
            correct += int(greedy[group.start])
            continue
        values = scores[group]
        if name in NORMALIZED:
            values = values / [r.characters for r in requests[group]]
        correct += int(values.argmax() == gold)
    key = "acc_norm" if name in NORMALIZED else "acc"
    result = {
        "examples": len(groups), "correct": correct, "metric": key, "accuracy": correct / len(groups),
    }
    if name == "lambada_openai":
        result["target_word_ppl"] = math.exp(-float(scores.mean()))
    return result
