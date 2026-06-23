#!/usr/bin/env python3
"""计算图算子融合演示（Ch03 配套）。

手写一个极简的计算图执行器，对比「未融合」（三算子分开跑，各读写中间张量）
与「融合」（一次遍历完成 matmul+bias+ReLU）的访存量与耗时。

本文件刻意保留两套实现 + 一个统计中间张量字节数的函数，让学生看到：
  - 融合省下的不是「计算」，而是「中间张量的读写」。
  - 用 Ch01 的算术强度看，融合提高了整体 AI，从 memory bound 拉向 compute bound。

运行:
    python code/software/graph_fusion_demo.py
"""

from __future__ import annotations

import sys
import time


# ---------------------------------------------------------------------------
# 三个基础算子（未融合版：各自独立，读写中间张量）
# ---------------------------------------------------------------------------


def matmul(X, W):
    """Y = X @ W。返回新张量（中间张量 T1 会落盘）。"""
    return X @ W


def add_bias(T, b):
    """T + b（广播）。返回新张量（中间张量 T2 会落盘）。"""
    return T + b


def relu(T):
    """逐元素 ReLU。返回新张量。"""
    import numpy as np

    return np.maximum(T, 0.0)


# ---------------------------------------------------------------------------
# 未融合版：按图顺序逐步执行，中间张量显式流转
# ---------------------------------------------------------------------------


def forward_unfused(X, W, b):
    """未融合：matmul → add_bias → relu，三步各读写中间张量。

    本质上模拟了「每个算子是一个独立 kernel，中间结果写回显存再读出」。
    """
    T1 = matmul(X, W)        # 中间张量：写入
    T2 = add_bias(T1, b)     # 读 T1，写 T2
    Y = relu(T2)             # 读 T2，写 Y
    return Y


# ---------------------------------------------------------------------------
# 融合版：一次遍历完成 matmul + bias + relu
# ---------------------------------------------------------------------------


def forward_fused(X, W, b):
    """融合：把 matmul + bias + relu 合成一次操作。

    真实编译器会把它们编进同一个 kernel：matmul 写寄存器，bias/relu 在寄存器里
    接着做，不落回显存。这里用 NumPy 近似：先算 matmul（结果仍在寄存器/cache），
    紧接着就地加偏置与 ReLU。
    """
    import numpy as np

    T = X @ W                 # 仅此一次"大"计算
    T += b                    # 就地加偏置（复用同一块内存，无中间张量）
    np.maximum(T, 0.0, out=T)  # 就地 ReLU
    return T


# ---------------------------------------------------------------------------
# 访存量统计：量化融合省下了什么
# ---------------------------------------------------------------------------


def bytes_of_unfused(M, N, K, elem_bytes=4):
    """未融合版的中间张量访存字节数。

    中间张量 T1(M×N)、T2(M×N) 各被"写一次 + 读一次" = 4 次完整搬运。
    （这里只统计中间张量，不算输入 X/W/b 和输出 Y，因为融合前后它们相同。）
    """
    return 4 * M * N * elem_bytes   # 2 个中间张量 × (写+读)


def bytes_of_fused(M, N, K, elem_bytes=4):
    """融合版的中间张量访存字节数：0（中间结果只在寄存器里流转）。"""
    return 0


# ---------------------------------------------------------------------------
# 计时工具
# ---------------------------------------------------------------------------


def _time(fn, *args, repeat=5):
    best = float("inf")
    res = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        res = fn(*args)
        best = min(best, time.perf_counter() - t0)
    return res, best


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main():
    import numpy as np

    # 用一个有代表性的尺寸：M=N=K=1024（足够大，让中间张量搬运有意义）
    M = N = K = 1024
    elem_bytes = 4  # FP32

    rng = np.random.default_rng(0)
    X = rng.standard_normal((M, K)).astype(np.float32)
    W = rng.standard_normal((K, N)).astype(np.float32)
    b = rng.standard_normal((N,)).astype(np.float32)

    print("=" * 64)
    print(" 计算图算子融合演示（Ch03）")
    print(f" 算子序列: Y = ReLU(X @ W + b)")
    print(f" X: {M}×{K}, W: {K}×{N}, b: {N}  (FP32)")
    print("=" * 64)

    # 正确性校验
    Y_unfused, t_unfused = _time(forward_unfused, X, W, b)
    Y_fused, t_fused = _time(forward_fused, X, W, b)
    err = float(np.max(np.abs(Y_unfused - Y_fused)))
    print(f"\n正确性: 两版本最大误差 = {err:.2e}（应为 ~0，仅浮点舍入）")

    # 访存统计
    b_unfused = bytes_of_unfused(M, N, K, elem_bytes)
    b_fused = bytes_of_fused(M, N, K, elem_bytes)
    saved = b_unfused - b_fused

    print("\n" + "-" * 64)
    print(" 中间张量访存统计（仅中间张量 T1, T2，不含输入/输出）：")
    print(f"   未融合: {b_unfused/1e6:8.1f} MB  (T1,T2 各写一次+读一次)")
    print(f"   融合后: {b_fused/1e6:8.1f} MB  (中间结果只在寄存器流转)")
    print(f"   节省  : {saved/1e6:8.1f} MB  ({saved/b_unfused*100:.0f}% 减少)")

    # 算术强度对比
    flops_matmul = 2 * M * N * K
    print("\n" + "-" * 64)
    print(" 算术强度 AI = FLOPs / Bytes（含全部输入+输出+中间）：")
    # 未融合：输入(X+W+b) + 输出 Y + 中间 T1,T2 各读写
    total_bytes_unfused = (M * K + K * N + N + M * N) * elem_bytes + b_unfused
    total_bytes_fused = (M * K + K * N + N + M * N) * elem_bytes + b_fused
    ai_unfused = flops_matmul / total_bytes_unfused
    ai_fused = flops_matmul / total_bytes_fused
    print(f"   未融合 AI = {ai_unfused:6.1f} FLOP/Byte")
    print(f"   融合后 AI = {ai_fused:6.1f} FLOP/Byte  (↑ {ai_fused/ai_unfused:.2f}×)")
    print("   → 融合把算子整体从更靠近 memory bound 推向 compute bound。")

    # 耗时对比
    print("\n" + "-" * 64)
    print(" 耗时对比（NumPy 近似；真实 GPU 上融合收益更大）：")
    print(f"   未融合: {t_unfused*1000:7.2f} ms")
    print(f"   融合后: {t_fused*1000:7.2f} ms   (加速 {t_unfused/t_fused:.2f}×)")

    print("\n" + "=" * 64)
    print("💡 融合省下的不是计算量（两者 FLOP 相同），而是中间张量的显存搬运。")
    print("   在 GPU 上，未融合版要为 T1、T2 各启动一次 kernel + 一次全局读写；")
    print("   融合版把这些都吃进寄存器，这正是 XLA/Inductor 的核心优化。")


if __name__ == "__main__":
    sys.exit(main())
