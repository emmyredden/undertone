"""Shrink docs/model.onnx (~45 MB) to about a quarter of the size, so the website loads faster.

    python scripts/10_shrink_model.py

How it works: every layer's weights are stored as 8-bit integers plus one scale per
output channel, instead of 32-bit floats. The browser turns them back into floats when
it runs the model, so nothing about the website changes except the download size.

Then it checks the small model against the original on the whole test split. It only
replaces docs/model.onnx if the two pick the same season for at least 99% of the photos
(--min-agree), not counting near 50/50 ties. The original is kept at runs/model_full.onnx, so you can always undo:

    cp runs/model_full.onnx docs/model.onnx
"""
import argparse
import shutil
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from onnx import helper, numpy_helper
from PIL import Image

from undertone.model import build_transforms
from undertone.skin import load_rgb

ROOT = Path(__file__).resolve().parents[1]


def quantize_weights(src, dst, min_size=1024):
    """Weight-only int8: W -> DequantizeLinear(W_int8, scale_per_channel, 0)."""
    m = onnx.load(str(src))
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    done, new_nodes = set(), []
    for node in g.node:
        if node.op_type not in ("Conv", "Gemm", "MatMul") or len(node.input) < 2:
            continue
        name = node.input[1]
        if name not in inits or name in done:
            continue
        w = numpy_helper.to_array(inits[name]).astype(np.float32)
        if w.size < min_size:
            continue
        if node.op_type == "Conv":
            axis = 0
        elif node.op_type == "Gemm":
            trans_b = next((a.i for a in node.attribute if a.name == "transB"), 0)
            axis = 0 if trans_b else 1
        else:
            axis = w.ndim - 1
        other = tuple(d for d in range(w.ndim) if d != axis)
        scale = np.abs(w).max(axis=other) / 127.0
        scale[scale == 0] = 1e-8
        shape = [1] * w.ndim
        shape[axis] = -1
        q = np.clip(np.round(w / scale.reshape(shape)), -127, 127).astype(np.int8)

        g.initializer.remove(inits[name])
        g.initializer.extend([
            numpy_helper.from_array(q, name + "_q"),
            numpy_helper.from_array(scale.astype(np.float32), name + "_scale"),
            numpy_helper.from_array(np.zeros(scale.shape, np.int8), name + "_zp"),
        ])
        new_nodes.append(helper.make_node("DequantizeLinear", [name + "_q", name + "_scale", name + "_zp"],
                                          [name], axis=axis, name=name + "_dequant"))
        done.add(name)
    # the dequantize steps must run before the layers that use them
    old = list(g.node)
    del g.node[:]
    g.node.extend(new_nodes + old)
    for inp in [i for i in g.input if i.name in done]:
        g.input.remove(inp)
    onnx.checker.check_model(m)
    onnx.save(m, str(dst))
    return len(done)


def run(session, x):
    return session.run(None, {session.get_inputs()[0].name: x})[0]


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "docs" / "model.onnx"))
    ap.add_argument("--labels", default="data/labels.csv")
    ap.add_argument("--splits", default="data/splits.csv")
    ap.add_argument("--min-agree", type=float, default=0.99)
    a = ap.parse_args()

    src = Path(a.model)
    small = src.with_name("model_small.onnx")
    n = quantize_weights(src, small)
    mb_old, mb_new = src.stat().st_size / 1e6, small.stat().st_size / 1e6
    print(f"Compressed {n} weight tensors: {mb_old:.1f} MB -> {mb_new:.1f} MB")

    import json
    meta = json.loads((src.parent / "meta.json").read_text())
    classes, size = meta["classes"], meta["img_size"]
    tf = build_transforms(size, train=False)
    df = pd.read_csv(a.labels).merge(pd.read_csv(a.splits), on="path")
    test = df[df["split"] == "test"].reset_index(drop=True)
    print(f"Checking both models on {len(test)} test photos...")

    full_s = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
    small_s = ort.InferenceSession(str(small), providers=["CPUExecutionProvider"])
    p_full, p_small = [], []
    for i in range(0, len(test), 64):
        x = np.stack([tf(Image.fromarray(load_rgb(p))).numpy() for p in test["path"][i:i + 64]]).astype(np.float32)
        p_full.append(softmax(run(full_s, x)))
        p_small.append(softmax(run(small_s, x)))
    p_full, p_small = np.concatenate(p_full), np.concatenate(p_small)

    same = p_full.argmax(1) == p_small.argmax(1)
    agree = same.mean()
    # a flip only counts if the original model was clearly decided (top two seasons 3+ points apart);
    # on a near 50/50 tie, either answer is as good as the other
    top2 = np.sort(p_full, 1)[:, -2:]
    near_tie = (top2[:, 1] - top2[:, 0]) < 0.03
    real_agree = (same | near_tie).mean()
    diff = np.abs(p_full - p_small).max(1)
    truth = test["season"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    acc_full, acc_small = (p_full.argmax(1) == truth).mean(), (p_small.argmax(1) == truth).mean()
    print(f"Same season:          {agree * 100:.2f}% of photos ({(~same).sum()} flipped, {(~same & near_tie).sum()} of them near 50/50 ties)")
    print(f"Agreement, ties aside: {real_agree * 100:.2f}%")
    print(f"Match % change:       average {diff.mean() * 100:.2f} points, largest {diff.max() * 100:.1f} points")
    print(f"Accuracy (full/small): {acc_full * 100:.1f}% / {acc_small * 100:.1f}%")

    if real_agree >= a.min_agree:
        backup = ROOT / "runs" / "model_full.onnx"
        backup.parent.mkdir(exist_ok=True)
        shutil.copy2(src, backup)
        small.replace(src)
        print(f"\nKept the small model: docs/model.onnx is now {mb_new:.1f} MB.")
        print(f"The original is saved at {backup.relative_to(ROOT)} (undo: cp runs/model_full.onnx docs/model.onnx).")
    else:
        small.unlink()
        print(f"\nAgreement is under {a.min_agree * 100:.0f}%, so docs/model.onnx was left unchanged.")


if __name__ == "__main__":
    main()
