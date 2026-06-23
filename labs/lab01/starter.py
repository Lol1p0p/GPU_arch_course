#!/usr/bin/env python3
"""Lab01 起手代码：手写六种顺序的 GEMM 并画出性能阶梯。

对应章节: Ch01, Ch02
目标: 实现 IJK/IKJ/JIK/KIJ/JKI/KJI 六种循环顺序的矩阵乘法,
      测量并解释性能差异, 建立"访存友好"的直觉。

说明:
  - 只允许用 Python 原生循环 + NumPy 数组, 不许直接用 @ / np.matmul / np.dot
    （那是天花板, 留作对照）。
  - 每个函数返回 C (M×N ndarray), 必须与参考 numpy @ 逐元素一致 (误差 < 1e-9)。
  - 在下方 TODO 处填代码, 然后运行本文件自测。

运行:
    python labs/lab01/starter.py
"""

from __future__ import annotations

import sys
import time

import numpy as np


# ===========================================================================
# TODO 1: 实现六种循环顺序的 GEMM
# ===========================================================================
# 提示:
#   - 行主序下, 让内层循环沿"第二个下标 j"走 = 连续访问 → 快。
#   - 故 IKJ、KIJ 最快; IJK、JIK 最慢。
#   - 内层可用标量运算 s += A[i,k]*B[k,j]; 也可用 NumPy 的标量×行 + 行加。

def matmul_ijk(A, B):
    """IJK 顺序: for i: for j: for k: C[i,j] += A[i,k]*B[k,j]"""
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)
    # TODO: 填入三重循环
    raise NotImplementedError("请实现 IJK 顺序")


def matmul_ikj(A, B):
    """IKJ 顺序: for i: for k: for j: C[i,j] += A[i,k]*B[k,j]"""
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)
    # TODO: 填入三重循环（内层 j 连续访问, 应最快）
    raise NotImplementedError("请实现 IKJ 顺序")


def matmul_jik(A, B):
    """JIK 顺序"""
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)
    # TODO
    raise NotImplementedError("请实现 JIK 顺序")


def matmul_kij(A, B):
    """KIJ 顺序"""
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)
    # TODO
    raise NotImplementedError("请实现 KIJ 顺序")


def matmul_jki(A, B):
    """JKI 顺序"""
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)
    # TODO
    raise NotImplementedError("请实现 JKI 顺序")


def matmul_kji(A, B):
    """KJI 顺序"""
    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)
    # TODO
    raise NotImplementedError("请实现 KJI 顺序")


# ===========================================================================
# 下方为测试与计时框架, 不需要修改
# ===========================================================================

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

    print(f"Lab01 自测  (尺寸 {M}×{K}×{N})\n")
    print(f"{'顺序':<6}{'耗时(ms)':>12}{'GFLOPS':>12}{'最大误差':>14}{'判定':>8}")
    print("-" * 52)

    results = {}
    all_pass = True
    for name, fn in ORDERS.items():
        try:
            t0 = time.perf_counter()
            C = fn(A, B)
            dt = time.perf_counter() - t0
            err = float(np.max(np.abs(C - ref)))
            ok = err < 1e-9
            all_pass = all_pass and ok
            results[name] = dt
            print(f"{name:<6}{dt*1000:>12.1f}{_gflops(M,N,K,dt):>12.3f}{err:>14.2e}"
                  f"{'  ✅' if ok else '  ❌':>8}")
        except NotImplementedError:
            all_pass = False
            print(f"{name:<6}{'—':>12}{'—':>12}{'未实现':>14}{'  ⏳':>8}")

    # 对照天花板
    t0 = time.perf_counter()
    _ = A @ B
    dt_np = time.perf_counter() - t0
    print(f"{'np@':<6}{dt_np*1000:>12.1f}{_gflops(M,N,K,dt_np):>12.3f}{'(天花板)':>14}")

    if results:
        fastest = min(results, key=results.get)
        slowest = max(results, key=results.get)
        print(f"\n最快: {fastest}  最慢: {slowest}  比值: {results[slowest]/results[fastest]:.1f}×")
        print("预期: IKJ/KIJ 最快, IJK/JIK 最慢。符合吗？")

    print("\n" + ("🎉 全部通过！" if all_pass else "⚠️  还有未实现或误差过大的, 继续！"))
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
