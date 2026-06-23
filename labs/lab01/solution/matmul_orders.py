#!/usr/bin/env python3
"""Lab01 参考答案：六种顺序的 GEMM。

先自己做完 starter.py 再来看！本文件提供一种正确实现。
核心结论: 行主序下让内层循环沿"第二个下标 j"走 = 连续访问 → 快。
故 IKJ、KIJ 最快; IJK、JIK 最慢。
"""

from __future__ import annotations

import sys
import time

import numpy as np


def matmul_ijk(A, B):
    """IJK: 内层 k, B[k][j] 跨步访问 → 最慢之一。"""
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)
    for i in range(M):
        for j in range(N):
            s = 0.0
            for k in range(K):
                s += A[i, k] * B[k, j]
            C[i, j] = s
    return C


def matmul_ikj(A, B):
    """IKJ: 内层 j, B[k][:] 连续访问 → 最快之一。"""
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)
    for i in range(M):
        for k in range(K):
            C[i, :] += A[i, k] * B[k, :]   # 标量乘行 + 行加
    return C


def matmul_jik(A, B):
    """JIK: 内层 k, 跨步访问 → 慢。"""
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)
    for j in range(N):
        for i in range(M):
            s = 0.0
            for k in range(K):
                s += A[i, k] * B[k, j]
            C[i, j] = s
    return C


def matmul_kij(A, B):
    """KIJ: 内层 j, 连续访问 → 快。"""
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)
    for k in range(K):
        for i in range(M):
            C[i, :] += A[i, k] * B[k, :]
    return C


def matmul_jki(A, B):
    """JKI: 内层 i, 访问 A[:,k] 列(跨步) → 中等。"""
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)
    for j in range(N):
        for k in range(K):
            C[:, j] += A[:, k] * B[k, j]
    return C


def matmul_kji(A, B):
    """KJI: 内层 i, 列跨步 → 中等。"""
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)
    for k in range(K):
        for j in range(N):
            C[:, j] += A[:, k] * B[k, j]
    return C


# ---- 自测 ----

ORDERS = {
    "IJK": matmul_ijk, "IKJ": matmul_ikj, "JIK": matmul_jik,
    "KIJ": matmul_kij, "JKI": matmul_jki, "KJI": matmul_kji,
}


def _gflops(M, N, K, s):
    return 2 * M * N * K / s / 1e9 if s > 0 else float("inf")


def main():
    M = N = K = 128
    rng = np.random.default_rng(0)
    A = rng.standard_normal((M, K))
    B = rng.standard_normal((K, N))
    ref = A @ B

    print(f"Lab01 参考答案  (尺寸 {M}×{K}×{N})\n")
    print(f"{'顺序':<6}{'耗时(ms)':>12}{'GFLOPS':>12}{'最大误差':>14}")
    print("-" * 44)
    results = {}
    for name, fn in ORDERS.items():
        t0 = time.perf_counter()
        C = fn(A, B)
        dt = time.perf_counter() - t0
        err = float(np.max(np.abs(C - ref)))
        results[name] = dt
        print(f"{name:<6}{dt*1000:>12.1f}{_gflops(M,N,K,dt):>12.3f}{err:>14.2e}")
    fastest = min(results, key=results.get)
    slowest = max(results, key=results.get)
    print(f"\n最快: {fastest}  最慢: {slowest}  比值: {results[slowest]/results[fastest]:.1f}×")
    print("预期 IKJ/KIJ 最快, IJK/JIK 最慢 ✅")


if __name__ == "__main__":
    sys.exit(main())
