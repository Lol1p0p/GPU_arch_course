#!/usr/bin/env python3
"""Lab03 参考答案：计算图算子融合。

先自己做完 starter.py 再来看！
核心结论: 融合省下的是中间张量 T1、T2 的"写+读", 计算量不变,
访存减少 → 算术强度提高 → 从 memory bound 推向 compute bound。
"""

from __future__ import annotations

import sys

import numpy as np


def forward_unfused(X, W, b):
    """三步分开, 中间张量 T1、T2 显式落盘。"""
    T1 = X @ W              # 写 T1
    T2 = T1 + b             # 读 T1, 写 T2
    Y = np.maximum(T2, 0.0)  # 读 T2, 写 Y
    return Y


def forward_fused(X, W, b):
    """一次完成, 中间结果就地操作, 无中间张量。"""
    T = X @ W                # 唯一的大计算, 结果在寄存器
    T += b                   # 就地加偏置, 复用同一块内存
    np.maximum(T, 0.0, out=T)  # 就地 ReLU
    return T


def count_intermediate_bytes(M, N, K, elem_bytes=4):
    """T1(M×N)、T2(M×N) 各写一次 + 读一次 = 4 次搬运。"""
    return 4 * M * N * elem_bytes


def main():
    M = N = K = 1024
    rng = np.random.default_rng(0)
    X = rng.standard_normal((M, K)).astype(np.float32)
    W = rng.standard_normal((K, N)).astype(np.float32)
    b = rng.standard_normal((N,)).astype(np.float32)

    print(f"Lab03 参考答案  Y = ReLU(X @ W + b),  X:{M}×{K}, W:{K}×{N} (FP32)\n")

    Yu = forward_unfused(X, W, b)
    Yf = forward_fused(X, W, b)
    err = float(np.max(np.abs(Yu - Yf)))
    print(f"正确性: 两版最大误差 = {err:.2e}  {'✅' if err < 1e-6 else '❌'}")

    bytes_unfused = count_intermediate_bytes(M, N, K)
    flops = 2 * M * N * K
    ai_unfused = flops / ((M*K + K*N + N + M*N) * 4 + bytes_unfused)
    ai_fused = flops / ((M*K + K*N + N + M*N) * 4)
    print(f"未融合中间张量访存: {bytes_unfused/1e6:.1f} MB,  AI={ai_unfused:.1f} FLOP/Byte")
    print(f"融合后中间张量访存: 0.0 MB,           AI={ai_fused:.1f} FLOP/Byte  (↑{ai_fused/ai_unfused:.2f}×)")

    import time
    t0 = time.perf_counter(); forward_unfused(X, W, b); tu = time.perf_counter() - t0
    t0 = time.perf_counter(); forward_fused(X, W, b);   tf = time.perf_counter() - t0
    print(f"\n未融合: {tu*1000:.2f} ms")
    print(f"融合后: {tf*1000:.2f} ms  (加速 {tu/tf:.2f}×)")
    print("\n💡 融合省下的是中间张量读写, 算术强度从 memory bound 推向 compute bound。")


if __name__ == "__main__":
    sys.exit(main())
