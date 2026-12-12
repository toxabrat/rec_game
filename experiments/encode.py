"""One-off CPU encoding of public catalog text. No profiles, labels or remote code."""
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"
import argparse
import hashlib
import json
import statistics
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
import torch
from tokenizers import Tokenizer
from safetensors.torch import load_file
from transformers import BertConfig, BertModel

from .vision.original_catalog import GAMES
from backend.dense import docs, fingerprint
from .fetch_weights import REPOS

HERE = Path(__file__).resolve().parent
THREADS = 4


def torch_encoder(root, model):
    config = BertConfig.from_json_file(str(root / "config.json"))
    weights = load_file(root / "model.safetensors", device="cpu")
    bert = BertModel(config, add_pooling_layer="pooler.dense.weight" in weights)
    bert.load_state_dict(weights, strict=True)
    bert.eval()
    if model == "gamespace":
        dense = load_file(root / "2_Dense/model.safetensors", device="cpu")
        cfg = json.loads((root / "2_Dense/config.json").read_text())
        assert cfg["activation_function"].endswith("Identity")

    @torch.inference_mode()
    def apply(ids, mask):
        attention = torch.from_numpy(mask)
        h = bert(input_ids=torch.from_numpy(ids), attention_mask=attention).last_hidden_state
        if model == "bge":
            return h[:, 0].numpy()
        v = (h * attention.unsqueeze(-1)).sum(dim=1) / attention.sum(dim=1, keepdim=True)
        return torch.nn.functional.linear(v, dense["linear.weight"], dense["linear.bias"]).numpy()
    return apply


def onnx_encoder(root):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = THREADS
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(root / "onnx/model_quantized.onnx"), opts,
                                   providers=["CPUExecutionProvider"])
    def apply(ids, mask):
        tensors = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        h = session.run(None, {v.name: tensors[v.name] for v in session.get_inputs()})[0]
        if h.ndim != 3:
            raise ValueError(f"Expected last hidden state, got {h.shape}")
        return (h * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
    return apply


def encode(model, tokenizer, apply, documents):
    vecs = []
    step = 8
    for start in range(0, len(documents), step):
        texts = documents[start:start + step]
        if model == "e5":
            texts = ["query: " + t for t in texts]
        rows = tokenizer.encode_batch(texts)
        ids = np.asarray([row.ids for row in rows], dtype=np.int64)
        masks = np.asarray([row.attention_mask for row in rows], dtype=np.int64)
        vecs.append(apply(ids, masks))
    out = np.vstack(vecs)
    out = out / np.linalg.norm(out, axis=1, keepdims=True)
    assert np.isfinite(out).all() and out.shape == (len(documents), 128 if model == "gamespace" else 384)
    return out


def build(directory):
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    expected = json.loads((HERE / "weights.sha256.json").read_text())
    for name, digest in expected.items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected checksum: {name}")
    results = {}
    for model,(repo,rev,_) in REPOS.items():
        root = directory / model
        start = perf_counter()
        tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        pad = "<pad>" if model == "e5" else "[PAD]"
        tokenizer.enable_padding(pad_id=tokenizer.token_to_id(pad), pad_token=pad)
        tokenizer.enable_truncation(128 if model == "gamespace" else 256)
        apply = onnx_encoder(root) if model == "e5" else torch_encoder(root, model)
        load_ms = 1000*(perf_counter()-start)
        for lang in (["ru"] if model == "e5" else ["ru", "en"]):
            texts = docs(lang,GAMES)
            times = []
            for _ in range(6):
                start = perf_counter()
                vectors = encode(model, tokenizer, apply, list(texts.values()))
                times.append((perf_counter()-start)*1000)
            key = model + "_" + lang
            info = {"repo": repo, "revision":rev, "language":lang, "fingerprint":fingerprint(texts),
                    "threads":THREADS,"dimensions":vectors.shape[1],"load_ms":round(load_ms,2),
                    "encode_ms":round(statistics.median(times[1:]),2)}
            print(key, info, flush=True)
            results[key] = dict(info, vectors={name:[round(float(x),7) for x in v]
                                              for name,v in zip(texts,vectors)})
    (HERE / "vectors.json").write_text(json.dumps(results,ensure_ascii=False,separators=(",",":"))+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("directory", type=Path)
    build(cli.parse_args().directory)
