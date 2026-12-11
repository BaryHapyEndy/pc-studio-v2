#!/usr/bin/env python3
"""14 个 kernel 与 numpy 逐个对拍（研究侧 S1 确认意见 §3 附表③）。

流程：
  1. 跑 ``build/pc_batch --dump <tmp> 16``，拿到「初始值 / op 序列 / 最终值」；
  2. 在 numpy 里按同一 op 序列重放；
  3. 逐张量比较 ``max_rel``，阈值 1e-6。

覆盖：逐元素 7 个（含 b=1 广播）、``sum_rows`` 的两种语义（每样本 / 沿 batch 求和）、
``axpy`` 的两种语义、``mm`` 三条形状（共享×批量、``mmtb``、``mmta`` 的 batch 规约）。

用法：``python3 tests/check_ops_numpy.py [--exe path/to/pc_batch]``；numpy 缺失时返回 77（CTest 记为 skip）。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import numpy as np
except ImportError:  # pragma: no cover
    print("skip: numpy 未安装（pip install numpy 后可跑）")
    raise SystemExit(77)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TOL = 1e-6


def _maybe_reduce(out: np.ndarray, d: np.ndarray) -> np.ndarray:
    """d.b==1 且结果是按样本堆的 → 沿 batch 求和（引擎的 collapse/逐样本累加语义）。"""
    return out.sum(axis=0, keepdims=True) if d.shape[0] == 1 and out.shape[0] > 1 else out


def replay(tensors: dict[str, np.ndarray], op: dict) -> np.ndarray:
    """按一条 op 算出目标新值（全部 float32，与引擎同序累加由 numpy 负责）。"""
    name = op["op"]
    a = tensors[op["a"]] if op["a"] else None
    b = tensors[op["b"]] if op["b"] else None
    d = tensors[op["d"]]
    v = np.float32(op["v"])

    if name == "clear":
        return np.zeros_like(d)
    if name == "copy":
        return a.copy()
    if name == "add":
        return a + b
    if name == "sub":
        return a - b
    if name == "mul":
        return a * b
    if name == "mulc":
        return v * a
    if name == "tanh":
        return np.tanh(a)
    if name == "one_minus_sq":
        return 1 - a * a
    if name == "clamp":
        return np.clip(a, -v, v)
    if name == "sum_rows":
        if d.shape[0] == 1 and a.shape[0] > 1:  # 沿 batch 求和
            return a.sum(axis=0).sum(axis=0, keepdims=True).reshape(1, 1, -1)
        return a.sum(axis=1, keepdims=True)
    if name == "axpy":
        if d.shape[0] == 1 and a.shape[0] > 1:  # 沿 batch 求和
            return d + v * a.sum(axis=0, keepdims=True)
        return d + v * a
    if name == "mm":
        return _maybe_reduce(np.matmul(a, b), d)
    if name == "mmtb":
        return _maybe_reduce(np.matmul(a, np.swapaxes(b, -1, -2)), d)
    if name == "mmta":  # (B,K,M)ᵀ × (B,K,N)
        return _maybe_reduce(np.matmul(np.swapaxes(a, -1, -2), b), d)
    if name == "extract_row":  # dump 里只用第 0 行
        return a[:, 0:1, :].copy()
    if name == "row_broadcast":
        src = a if a.shape[0] == d.shape[0] else np.broadcast_to(a, d.shape)
        return np.repeat(src[:, 0:1, :], d.shape[1], axis=1)
    if name == "embed_row0":
        out = np.zeros_like(d)
        out[:, 0:1, :] = a[:, 0:1, :]
        return out
    if name == "div":
        return a / b if b.shape[0] == a.shape[0] else a / b[0:1]
    if name == "recip":
        return np.float32(1.0) / a
    if name == "sigmoid":
        return np.float32(1.0) / (np.float32(1.0) + np.exp(-a))
    if name == "d_sigmoid":
        return a * (np.float32(1.0) - a)
    if name == "d2_tanh":
        return np.float32(-2.0) * a * b
    if name == "concat":
        B = d.shape[0]
        aa = a if a.shape[0] == B else np.broadcast_to(a, (B,) + a.shape[1:])
        bb = b if b.shape[0] == B else np.broadcast_to(b, (B,) + b.shape[1:])
        return np.concatenate([aa, bb], axis=1)
    if name == "shift":  # v1: out[k]=in[k+1]，末行 ×−0.1
        out = np.empty_like(d)
        out[:, :-1, :] = a[:, 1:, :]
        out[:, -1:, :] = np.float32(-0.1) * a[:, -1:, :]
        return out
    if name == "tanh_fast":
        return np.tanh(a)
    raise SystemExit(f"未知 op: {name}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=str(ROOT / "build" / "pc_batch"))
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    exe = Path(args.exe)
    if not exe.exists():
        print(f"找不到 {exe}，先 ./build.sh")
        return 2

    with tempfile.TemporaryDirectory() as td:
        dump = Path(td) / "ops.json"
        subprocess.run([str(exe), "--dump", str(dump), str(args.batch)], check=True,
                       stdout=subprocess.DEVNULL)
        data = json.loads(dump.read_text())

    tensors: dict[str, np.ndarray] = {}
    finals: dict[str, np.ndarray] = {}
    for t in data["tensors"]:
        shape = tuple(t["shape"])
        tensors[t["name"]] = np.asarray(t["init"], dtype=np.float32).reshape(shape)
        finals[t["name"]] = np.asarray(t["final"], dtype=np.float32).reshape(shape)

    print(f"B={data['B']}  ops={len(data['ops'])}  tensors={len(tensors)}")
    print(f"{'tensor':<14}{'max_rel':>12}  status")
    bad = 0
    for op in data["ops"]:
        if op["op"] == "p_update":  # 同时写回 s 和 p（v1 executor.hpp::exec_p_update）
            sv = tensors[op["a"]]
            ev = tensors[op["b"]]
            pv = tensors[op["d"]]
            sv = sv + pv * pv * ev * ev - pv
            pv = np.float32(0.5) - np.float32(0.5) * np.tanh(sv - np.float32(1.0))
            pv = np.where(pv <= np.float32(0.5), np.float32(0.0), pv).astype(np.float32)
            tensors[op["a"]] = sv.astype(np.float32)
            tensors[op["d"]] = pv
            continue
        out = replay(tensors, op)
        tensors[op["d"]] = np.asarray(out, dtype=np.float32)

    for name, want in finals.items():
        got = tensors[name]
        scale = max(1e-6, float(np.abs(want).max()), float(np.abs(got).max()))
        rel = float(np.abs(want - got).max() / scale) if want.size else 0.0
        ok = rel <= TOL
        bad += 0 if ok else 1
        print(f"{name:<14}{rel:12.3e}  {'ok' if ok else 'FAIL'}")
    print("OPS_NUMPY_OK" if bad == 0 else f"OPS_NUMPY_FAIL ({bad})")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
