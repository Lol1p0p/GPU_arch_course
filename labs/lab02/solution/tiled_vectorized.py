#!/usr/bin/env python3
"""Lab02 参考答案：分块 GEMM + block 大小搜索。

先自己做完 starter.py 再来看！
核心结论: 分块让大矩阵保持 cache 友好, 内层用向量化子块乘法逼近 BLAS。
最优 block 由 L2 容量决定 (让 3*B^2*bytes 放进 L2)。
"""

from __future__ import annotations

import sys
import time

import numpy as np


def matmul_blocked(A, B, block=64):
    """分块 GEMM: 外层分块, 内层向量化子块乘法。"""
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)
    for ii in range(0, M, block):
        for jj in range(0, N, block):
            for kk in range(0, K, block):
                # 子块乘法: 交给 NumPy @ (向量化 + cache 友好小 GEMM)
                a_blk = A[ii:ii + block, kk:kk + block]
                b_blk = B[kk:kk + block, jj:jj + block]
                C[ii:ii + block, jj:jj + block] += a_blk @ b_blk
    return C


def find_best_block(A, B, candidates=(16, 32, 64, 128, 256)):
    """遍历候选 block, 返回最快的。"""
    best_b, best_t = None, float("inf")
    for b in candidates:
        t0 = time.perf_counter()
        matmul_blocked(A, B, block=b)
        dt = time.perf_counter() - t0
        if dt < best_t:
            best_b, best_t = b, dt
    return best_b, best_t


def _gflops(M, N, K, s):
    return 2 * M * N * K / s / 1e9 if s > 0 else float("inf")


def main():
    M = N = K = 2048
    rng = np.random.default_rng(0)
    A = rng.standard_normal((M, K))
    B = rng.standard_normal((K, N))
    ref = A @ B

    print(f"Lab02 参考答案  (尺寸 {M}×{K}×{N})\n")

    C = matmul_blocked(A, B, block=64)
    err = float(np.max(np.abs(C - ref)))
    t0 = time.perf_counter()
    matmul_blocked(A, B, block=64)
    dt = time.perf_counter() - t0
    print(f"分块 block=64: {dt*1000:7.2f} ms  {_gflops(M,N,K,dt):7.2f} GFLOPS  err={err:.1e}")

    best_b, best_t = find_best_block(A, B)
    print(f"最优 block = {best_b}, 耗时 {best_t*1000:.2f} ms, "
          f"{_gflops(M,N,K,best_t):.2f} GFLOPS")

    t0 = time.perf_counter()
    _ = A @ B
    dt_np = time.perf_counter() - t0
    print(f"numpy @ (天花板): {dt_np*1000:7.2f} ms  {_gflops(M,N,K,dt_np):7.2f} GFLOPS")
    print(f"\n分块版 / 天花板 = {best_t/dt_np:.2f}×  (越接近 1 越好)")
    print("💡 最优 block 受 L2 容量约束: 3*B^2*8 字节 ≤ L2。")


if __name__ == "__main__":
    sys.exit(main())
