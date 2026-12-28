"""Standalone inference for the published jev-urdu checkpoint format."""

import json
import math
import os
import threading
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoTokenizer

from ._checkpoint import (
    QTYPES, build_model, build_sequence, clamp_temperature, collate_items,
    confidence_from_probs, encode_text, render_options, serialize_state,
    temp_bucket, unpermute_probs,
)


def _question(qid, definition):
    if not isinstance(definition, Mapping):
        raise ValueError(f"Question {qid!r} must be a mapping.")
    kind = definition.get("type")
    if not isinstance(kind, str) or kind not in QTYPES:
        raise ValueError(f"Question {qid!r}: type must be choice, score, or noul.")
    instructions = definition.get("instructions")
    if not isinstance(instructions, str) or not instructions.strip():
        raise ValueError(f"Question {qid!r} needs non-empty string instructions.")
    criteria = definition.get("criteria")
    if kind == "choice":
        if isinstance(criteria, list):
            if not all(isinstance(label, str) and label.strip() for label in criteria):
                raise ValueError(f"Question {qid!r}: choice labels must be non-empty strings.")
            if len(set(criteria)) != len(criteria):
                raise ValueError(f"Question {qid!r}: choice labels must be unique.")
            criteria = dict.fromkeys(criteria)
        if not isinstance(criteria, Mapping) or not criteria:
            raise ValueError(f"Question {qid!r}: choice needs at least one option.")
        if not all(isinstance(label, str) and label.strip() for label in criteria):
            raise ValueError(f"Question {qid!r}: choice labels must be non-empty strings.")
        criteria = dict(criteria)
    elif kind == "score":
        if not isinstance(criteria, list) or len(criteria) < 2:
            raise ValueError(f"Question {qid!r}: score needs at least two ordered levels.")
    elif criteria is not None:
        if not isinstance(criteria, Mapping):
            raise ValueError(f"Question {qid!r}: noul criteria must map false and true.")
        criteria = {str(key).lower(): value for key, value in criteria.items()}
        if set(criteria) - {"false", "true"}:
            raise ValueError(f"Question {qid!r}: noul criteria accept only false and true.")
    internal = {"t": kind, "ins": instructions, "crit": criteria}
    if "labels" in definition:
        internal["labels"] = definition["labels"]
    count = len(render_options(internal))
    if "option_order" in definition:
        order = definition["option_order"]
        if not isinstance(order, list) or any(type(i) is not int for i in order):
            raise ValueError(f"Question {qid!r}: option_order must contain integer indices.")
        if sorted(order) != list(range(count)):
            raise ValueError(f"Question {qid!r}: option_order must be a permutation of all options.")
        internal["option_order"] = order
    return internal


class Agent:
    """Typed decision inference with strict checkpoint loading and bounded batching."""

    def __init__(self, model, *, device=None, token=None, revision=None,
                 local_files_only=False):
        source = os.fspath(model)
        directory = Path(source).expanduser()
        if not directory.is_dir():
            if directory.exists() or isinstance(model, Path) or directory.is_absolute() or source.startswith(("./", "../", ".\\", "..\\")):
                raise FileNotFoundError(f"Local checkpoint directory not found: {source}")
            directory = Path(snapshot_download(
                repo_id=source, token=token, revision=revision,
                local_files_only=local_files_only,
                allow_patterns=["rl_agent_config.json", "model.safetensors", "encoder/*", "tokenizer/*"],
            ))
        required = ["rl_agent_config.json", "model.safetensors", "encoder/config.json", "tokenizer/tokenizer.json"]
        for filename in required:
            if not (directory / filename).is_file():
                raise FileNotFoundError(f"Checkpoint {source!r} is missing {filename!r}.")
        self.cfg = json.loads((directory / "rl_agent_config.json").read_text(encoding="utf-8"))
        raw_temperature = self.cfg.get("temperature", [1.0, 1.0, 1.0])
        if not isinstance(raw_temperature, list) or len(raw_temperature) != 3:
            raise ValueError("Checkpoint temperature must contain three values.")
        if any(not isinstance(t, (int, float)) or not math.isfinite(t) or t <= 0 for t in raw_temperature):
            raise ValueError("Checkpoint temperatures must be finite positive numbers.")
        self.temperature = [clamp_temperature(t) for t in raw_temperature]
        overrides = self.cfg.get("temperature_by_options", {})
        if not isinstance(overrides, dict):
            raise ValueError("Checkpoint temperature_by_options must be a mapping.")
        if any(not isinstance(t, (int, float)) or not math.isfinite(t) or t <= 0 for t in overrides.values()):
            raise ValueError("Option temperatures must be finite positive numbers.")
        self.temperature_by_options = {k: clamp_temperature(t) for k, t in overrides.items()}
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else
                                  "mps" if torch.backends.mps.is_available() else "cpu"))
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Use device='cpu' or install a CUDA-enabled PyTorch build.")
        self.tok = AutoTokenizer.from_pretrained(directory / "tokenizer", local_files_only=True,
                                               trust_remote_code=False)
        if any(getattr(self.tok, name) is None for name in ("mask_token", "mask_token_id", "cls_token_id", "sep_token_id", "pad_token_id")):
            raise ValueError("Checkpoint tokenizer needs mask, CLS, SEP, and padding tokens.")
        self.model = build_model(self.cfg, encoder_dir=str(directory / "encoder"), pretrained=False)
        self.model.encoder.config.reference_compile = False
        weights = load_file(str(directory / "model.safetensors"), device="cpu")
        self.model.load_state_dict(weights, strict=True)
        del weights
        self.model.to(self.device).eval()
        self.model_id = source
        self.revision = directory.name if directory.parent.name == "snapshots" else revision
        self._lock = threading.RLock()

    def _items(self, state, questions, max_len, head_max_len):
        if not isinstance(state, (str, dict, list)):
            raise TypeError("State must be text, a dictionary, or a list.")
        state_ids = encode_text(self.tok, serialize_state(state).replace(self.tok.mask_token, " "),
                                add_special_tokens=False)["input_ids"]
        items = []
        for qid, question in questions.items():
            ids, markers, stats, truncation = build_sequence(
                self.tok, state, question, max_len=max_len, head_max_len=head_max_len,
                state_ids=state_ids, truncate_left=isinstance(state, list),
                option_order=question.get("option_order"),
                return_stats=True, return_truncation_stats=True,
            )
            if len(markers) != stats["options"]:
                raise ValueError(f"Question {qid!r}: options do not fit in max_len={max_len}.")
            if stats["options_distinct"] != stats["options"]:
                raise ValueError(f"Question {qid!r}: option text becomes identical after token truncation.")
            items.append({"ids": ids, "markers": markers, "qtype": QTYPES[question["t"]],
                          "state_stats": truncation})
        return items

    def _decode(self, logits, act, items, questions):
        answers = {}
        for row, (qid, question) in enumerate(questions.items()):
            count = len(items[row]["markers"])
            qt = QTYPES[question["t"]]
            scale = self.temperature_by_options.get(temp_bucket(qt, count), self.temperature[qt])
            values = logits[row][:count] / scale
            probabilities = np.exp(values - values.max())
            probabilities /= probabilities.sum()
            probabilities = unpermute_probs(probabilities, question.get("option_order"))
            common = {
                "type": question["t"],
                "answer_confidence": round(float(probabilities.max()), 4),
                "action": {"act_probability": round(float(act[row][0]), 4)},
            }
            if question["t"] == "choice":
                labels = list(question["crit"])
                common.update(choice=labels[int(probabilities.argmax())],
                              probabilities={label: round(float(p), 4) for label, p in zip(labels, probabilities)},
                              confidence=round(confidence_from_probs(probabilities, count), 4))
            elif question["t"] == "noul":
                common.update(noul=round(float(probabilities[1]), 4),
                              confidence=common["answer_confidence"])
            else:
                common.update(score=round(float(np.arange(count) @ probabilities), 4),
                              probabilities={str(i): round(float(p), 4) for i, p in enumerate(probabilities)},
                              confidence=round(confidence_from_probs(probabilities, count), 4))
            answers[qid] = common
        return {"answers": answers, "truncated": any(item["state_stats"]["truncated"] for item in items)}

    def predict(self, state, questions, *, max_len=None, head_max_len=None):
        return self.predict_batch([state], questions, batch_size=1,
                                  max_len=max_len, head_max_len=head_max_len)[0]

    def predict_batch(self, states, questions, *, batch_size=8, max_len=None, head_max_len=None):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        if not isinstance(states, (list, tuple)):
            raise TypeError("states must be a list or tuple of states.")
        if not isinstance(questions, Mapping) or not questions:
            raise ValueError("questions must be a non-empty mapping.")
        if not all(isinstance(qid, str) and qid for qid in questions):
            raise ValueError("Question IDs must be non-empty strings.")
        internal = {qid: _question(qid, definition) for qid, definition in questions.items()}
        limit = self.cfg.get("max_len", 1024) if max_len is None else max_len
        head_limit = self.cfg.get("head_max_len", 256) if head_max_len is None else head_max_len
        capacity = self.model.encoder.config.max_position_embeddings
        if type(limit) is not int or not 8 <= limit <= capacity:
            raise ValueError(f"max_len must be an integer between 8 and {capacity}.")
        if type(head_limit) is not int or not 16 <= head_limit <= limit:
            raise ValueError("head_max_len must be an integer between 16 and max_len.")
        results = []
        dtype = torch.bfloat16 if self.device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
        with self._lock, torch.inference_mode():
            for start in range(0, len(states), batch_size):
                groups = [self._items(state, internal, limit, head_limit)
                          for state in states[start:start + batch_size]]
                flattened = [item for group in groups for item in group]
                # Bound forward-pass rows even when a request contains many questions.
                logit_rows, act_rows = [], []
                for row_start in range(0, len(flattened), batch_size):
                    rows = flattened[row_start:row_start + batch_size]
                    batch = collate_items([rows], self.tok.pad_token_id)
                    tensors = {name: batch[name].to(self.device) for name in
                               ("input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype")}
                    amp = torch.autocast("cuda", dtype=dtype) if self.device.type == "cuda" else nullcontext()
                    with amp:
                        logits, act_logits = self.model(**tensors)
                    acts = act_logits.float().softmax(-1).cpu().numpy()
                    logits = logits.float().cpu().numpy()
                    for row, item in enumerate(rows):
                        logit_rows.append(logits[row, :len(item["markers"])])
                        act_rows.append(acts[row])
                width = len(internal)
                for index, items in enumerate(groups):
                    offset = index * width
                    results.append(self._decode(logit_rows[offset:offset + width],
                                                act_rows[offset:offset + width], items, internal))
        return results
