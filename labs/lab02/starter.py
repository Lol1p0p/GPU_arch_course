#!/usr/bin/env python3
"""Lab02 起手代码：用 NumPy 向量化与分块逼近峰值带宽。

对应章节: Ch02
目标: 在 Lab01 基础上加入分块(tiling)与 NumPy 向量化,
      画出从纯 Python 三重循环到 NumPy @ 的性能阶梯。

说明:
  - matmul_blocked: 实现 B×B 分块 GEMM, 内层子块乘法用 A_blk @ B_blk (向量化)。
  - 找到最优 block 大小并解释 (提示: 让 3*B^2*bytes 放进 L2)。
  - 全部须与 numpy @ 误差 < 1e-9。

运行:
    python labs/lab02/starter.py
"""

from __future__ import annotations

import sys
import time

import numpy as np


# ===========================================================================
# TODO 1: 分块 GEMM
# ===========================================================================
def matmul_blocked(A, B, block=64):
    """分块 GEMM。

    把 A(M×K)、B(K×N) 切成 block×block 子块, 对每个子块三元组 (ii,jj,kk):
        C[ii:.., jj:..] += A[ii:.., kk:..] @ B[kk:.., jj:..]
    内层用 NumPy @ (向量化), 外层分块让工作集放进 cache。

    提示: 注意边界, 最后一个块可能不足 block。
    """
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)
    # TODO: 实现三重分块循环
    raise NotImplementedError("请实现分块 GEMM")


# ===========================================================================
# TODO 2 (可选): 探索最优 block 大小
# ===========================================================================
def find_best_block(A, B, candidates=(16, 32, 64, 128, 256)):
    """在候选 block 大小中找最快的, 返回 (最佳block, 耗时)。"""
    # TODO: 遍历 candidates, 计时 matmul_blocked, 返回最优
    raise NotImplementedError("请实现 block 大小搜索")


# ===========================================================================
# 测试框架 (无需修改)
# ===========================================================================

def _gflops(M, N, K, s):
    return 2 * M * N * K / s / 1e9 if s > 0 else float("inf")


def main():
    M = N = K = 2048
    rng = np.random.default_rng(0)
    A = rng.standard_normal((M, K))
    B = rng.standard_normal((K, N))
    ref = A @ B

    print(f"Lab02 自测  (尺寸 {M}×{K}×{N})\n")

    # 测试分块正确性
    try:
        t0 = time.perf_counter()
        C = matmul_blocked(A, B, block=64)
        dt = time.perf_counter() - t0
        err = float(np.max(np.abs(C - ref)))
        ok = err < 1e-9
        print(f"分块 block=64: {dt*1000:7.2f} ms  {_gflops(M,N,K,dt):7.2f} GFLOPS  "
              f"err={err:.1e}  {'✅' if ok else '❌'}")
    except NotImplementedError:
        print("⚠️  matmul_blocked 未实现")

    # 探索最优 block
    try:
        best_b, best_t = find_best_block(A, B)
        print(f"最优 block = {best_b}, 耗时 {best_t*1000:.2f} ms")
    except NotImplementedError:
        print("⚠️  find_best_block 未实现（可选）")

    # 对照天花板
    t0 = time.perf_counter()
    _ = A @ B
    dt_np = time.perf_counter() - t0
    print(f"\nnumpy @ (天花板): {dt_np*1000:7.2f} ms  {_gflops(M,N,K,dt_np):7.2f} GFLOPS")
    print("\n💡 你的分块版应接近 numpy @ 的性能 (差距 < 2×)。")


if __name__ == "__main__":
    sys.exit(main())
