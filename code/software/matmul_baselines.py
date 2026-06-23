#!/usr/bin/env python3
"""矩阵乘法基线实现（性能阶梯第 0 级）。

本文件是整个项目的「起点」：用一个最朴素的三重循环实现 GEMM，
建立性能基线。后续 Ch01/Ch02 的所有优化都要和这里的版本对比。

本文件刻意保留多个版本，形成"性能阶梯"，让学生在 Ch02 看到
优化的累积效果：
    - matmul_naive_ijk    最朴素（纯 Python list + 三重循环）
    - matmul_ijk_numpy    NumPy 数组但仍是三重循环
    - matmul_ikj          调整循环顺序（Ch02 的优化点之一，预告）
    - matmul_numpy        NumPy dot（向量化，预告）

运行:
    python code/software/matmul_baselines.py
"""

from __future__ import annotations

import sys
import time
from typing import List

# ---------------------------------------------------------------------------
# 第 0 级：最朴素的 GEMM（纯 Python 列表 + 三重循环）
# ---------------------------------------------------------------------------


def matmul_naive_ijk(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    """最朴素的矩阵乘法。C = A @ B。

    A: M×K，B: K×N，返回 C: M×N。
    用纯 Python 嵌套 list 实现，没有任何优化——这是性能阶梯的"第 0 级"。

    为什么它慢？因为最内层循环逐元素累加，每个 A[i][k]、B[k][j] 都是
    一次 Python 字典查找 + 引用计数；2*M*N*K 次这样的操作慢得惊人。
    这正是 Ch02 要解决的"访存不友好 + 解释器开销"。
    """
    M = len(A)
    K = len(B)          # 假设 A 的列数 == B 的行数
    N = len(B[0])
    # 先把 C 初始化为全 0（注意：必须深拷贝行，不能用 [[0]*N]*M）
    C = [[0.0] * N for _ in range(M)]
    for i in range(M):
        for j in range(N):
            s = 0.0
            for k in range(K):
                s += A[i][k] * B[k][j]
            C[i][j] = s
    return C


# ---------------------------------------------------------------------------
# 第 0.5 级：用 NumPy 数组但保留三重循环（隔离"数据结构"与"算法"的影响）
# ---------------------------------------------------------------------------


def matmul_ijk_numpy(A, B):
    """三重循环 + NumPy 数组。

    和 naive 版本算法完全一样，只是把 Python list 换成 NumPy ndarray。
    用它隔离"数据结构"和"算法"的影响：你会发现它仍然很慢，
    说明瓶颈在"循环顺序 + 解释器"，而不只是"数据结构"。
    """
    import numpy as np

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


# ---------------------------------------------------------------------------
# 预告：Ch02 的两个优化（这里先给出，供 Ch02 详细分析）
# ---------------------------------------------------------------------------


def matmul_ikj_numpy(A, B):
    """IJK → IKJ：调换循环顺序，让内层循环连续访问 B 的同一行。

    这是 Ch02 的核心优化点之一。IKJ 让 B[k, :] 这一行在内存里连续，
    大幅提升 cache 命中与向量化机会。这里用 NumPy 的内积做最内层。
    """
    import numpy as np

    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)
    for i in range(M):
        for k in range(K):
            # A[i,k] 是标量；B[k,:] 是长度 N 的连续行 —— 整行乘标量加到 C[i,:]
            C[i, :] += A[i, k] * B[k, :]
    return C


def matmul_numpy(A, B):
    """NumPy 的 @ 运算符：直接调用底层 BLAS，向量化 + 多线程。

    这是性能阶梯的"天花板"（CPU 上）。Ch02 会讲清楚它为什么快。
    """
    return A @ B


# ---------------------------------------------------------------------------
# 第 1 级：六种循环顺序（NumPy 数组版，用于对比顺序的影响）
# ---------------------------------------------------------------------------
# 行主序下，让内层循环沿"第二个下标 j"走 = 连续访问 → 快。
# 故 IKJ、KIJ 最快；IJK、JIK 最慢。详见 Ch02。


def matmul_ijk(A, B):
    """IJK：内层 k，B[k][j] 跨步访问 → 最慢之一。"""
    import numpy as np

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


def matmul_jik(A, B):
    """JIK：内层 k，同样跨步访问 B → 慢。"""
    import numpy as np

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
    """KIJ：内层 j，连续访问 B[k,:] → 快（与 IKJ 同档）。"""
    import numpy as np

    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)
    for k in range(K):
        for i in range(M):
            C[i, :] += A[i, k] * B[k, :]   # 标量乘行 + 行加
    return C


def matmul_jki(A, B):
    """JKI：内层 i，访问 A[:,k] 列（跨步）→ 中等偏慢。"""
    import numpy as np

    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)
    for j in range(N):
        for k in range(K):
            C[:, j] += A[:, k] * B[k, j]   # 列加
    return C


def matmul_kji(A, B):
    """KJI：内层 i，访问 A[:,k] 列（跨步）→ 中等偏慢。"""
    import numpy as np

    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)
    for k in range(K):
        for j in range(N):
            C[:, j] += A[:, k] * B[k, j]
    return C


def matmul_ikj(A, B):
    """IKJ：内层 j，连续访问 B[k,:] → 快。与 matmul_ikj_numpy 相同，六阶完整版。"""
    import numpy as np

    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)
    for i in range(M):
        for k in range(K):
            C[i, :] += A[i, k] * B[k, :]
    return C


# ---------------------------------------------------------------------------
# 第 1.5 级：分块 GEMM（blocking / tiling）
# ---------------------------------------------------------------------------
# 把矩阵切成 B×B 子块，让"一个子块乘法的工作集"放进 L2 cache。
# 内层子块乘法用 IKJ 顺序（cache 友好）+ NumPy 向量化。详见 Ch02/Lab02。


def matmul_blocked(A, B, block: int = 64):
    """分块 GEMM：外层分块、内层用向量化小 GEMM。

    block：子块边长。选让 3*block^2*bytes 放进 L2 的值（FP64 常取 32~64）。
    """
    import numpy as np

    M, K = A.shape
    _, N = B.shape
    C = np.zeros((M, N), dtype=A.dtype)
    for ii in range(0, M, block):
        for jj in range(0, N, block):
            for kk in range(0, K, block):
                # 子块乘法：C[ii:ii+bM, jj:jj+bN] += A[ii:.., kk:..] @ B[kk:.., jj:..]
                # 内部交给 NumPy 的 @（向量化 + cache 友好小 GEMM）
                a_blk = A[ii:ii + block, kk:kk + block]
                b_blk = B[kk:kk + block, jj:jj + block]
                C[ii:ii + block, jj:jj + block] += a_blk @ b_blk
    return C


# ---------------------------------------------------------------------------
# 计时与正确性校验工具
# ---------------------------------------------------------------------------


def _gflops(M: int, N: int, K: int, seconds: float) -> float:
    """计算 GFLOPS = 2MNK / 时间 / 1e9。"""
    return 2 * M * N * K / seconds / 1e9 if seconds > 0 else float("inf")


def _random_arrays(M, N, K, seed: int = 0):
    """生成随机 A(M×K)、B(K×N) 的 NumPy 数组版本（单一事实来源）。"""
    import numpy as np

    rng = np.random.default_rng(seed)
    return rng.standard_normal((M, K)), rng.standard_normal((K, N))


def _arrays_to_lists(A, B):
    """把 NumPy 数组转成嵌套 list，保证两套实现拿到【完全相同的数值】。

    正确性校验必须用相同输入：朴素版（list）和 NumPy 版若各用各的随机数，
    则误差比较毫无意义。这里以 NumPy 数组为单一来源，派生出 list 版。
    """
    return A.tolist(), B.tolist()


def _time_it(fn, *args, repeat: int = 1):
    """计时一个函数，返回（结果, 平均秒数）。"""
    best = float("inf")
    result = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        result = fn(*args)
        dt = time.perf_counter() - t0
        best = min(best, dt)
    return result, best


# ---------------------------------------------------------------------------
# main：演示
# ---------------------------------------------------------------------------


def main():
    import numpy as np

    # 用一个较小的尺寸，让六种顺序的朴素版都能在合理时间内跑完
    M = N = K = 128

    print("=" * 70)
    print(" 矩阵乘法 · 软件层性能阶梯（Ch02）")
    print(f" 矩阵尺寸: A({M}×{K}) × B({K}×{N}) = C({M}×{N})")
    print(f" 总 FLOPs: {2 * M * N * K:,} (2MNK)")
    print("=" * 70)

    # --- 黄金参考（NumPy，正确性基准）---
    A_np, B_np = _random_arrays(M, N, K)
    ref = A_np @ B_np
    A_list, B_list = _arrays_to_lists(A_np, B_np)

    def run(label, fn, *args, repeat=1, **kw):
        """跑一个版本，打印耗时/GFLOPS/误差，返回耗时。

        repeat 控制 _time_it 的重复次数（取最快）；其余 kw（如 block=64）
        会局部应用成无参 callable 传给被测函数。
        """
        if kw:
            target = lambda: fn(*args, **kw)
            C, t = _time_it(target, repeat=repeat)
        else:
            C, t = _time_it(fn, *args, repeat=repeat)
        # 兼容 list 返回值与 ndarray 返回值
        if isinstance(C, list):
            err = max(abs(C[i][j] - ref[i, j]) for i in range(M) for j in range(N))
        else:
            err = float(np.max(np.abs(np.asarray(C) - ref)))
        print(f"  {label:24s} {t*1000:9.1f} ms   {_gflops(M,N,K,t):8.3f} GFLOPS   err={err:.1e}")
        return t

    print(f"\n  {'版本':<24s} {'耗时':>11s}   {'性能':>14s}   误差")
    print("  " + "-" * 66)

    t_naive = run("naive_ijk (list)", matmul_naive_ijk, A_list, B_list)

    print("\n  —— 六种循环顺序（ndarray，隔离『顺序』的影响）——")
    t_ijk = run("IJK (内层k,跨步)", matmul_ijk, A_np, B_np)
    t_jik = run("JIK (内层k,跨步)", matmul_jik, A_np, B_np)
    t_ikj = run("IKJ (内层j,连续)★", matmul_ikj, A_np, B_np)
    t_kij = run("KIJ (内层j,连续)★", matmul_kij, A_np, B_np)
    t_jki = run("JKI (内层i,列跨步)", matmul_jki, A_np, B_np)
    t_kji = run("KJI (内层i,列跨步)", matmul_kji, A_np, B_np)

    print("\n  —— 分块 + 向量化 ——")
    t_blk = run("blocked B=64", matmul_blocked, A_np, B_np, block=64)

    print("\n  —— CPU 天花板 ——")
    t_np = run("numpy @ (BLAS)", matmul_numpy, A_np, B_np, repeat=3)

    # --- 总结：相对加速比 ---
    print("\n" + "=" * 70)
    print(" 性能阶梯（相对 naive_ijk 基线的加速比）：")
    print(f"   naive_ijk (基线)   :   1.0×")
    for label, t in [("IJK", t_ijk), ("JIK", t_jik), ("IKJ ★", t_ikj),
                     ("KIJ ★", t_kij), ("JKI", t_jki), ("KJI", t_kji),
                     ("blocked", t_blk), ("numpy @", t_np)]:
        if t > 0:
            ratio = t_naive / t
            tag = "加速" if ratio >= 1 else "减速"
            print(f"   {label:18s}:   {ratio:8.1f}×  ({tag})")
    print("=" * 70)
    print("\n💡 观察：")
    print("   1. IKJ/KIJ（内层连续访问）远快于 IJK/JIK（内层跨步）—— cache 局部性。")
    print("   2. 分块让大矩阵也保持 cache 友好；numpy @ 用 BLAS 榨干 SIMD。")
    print("   3. 若 ndarray+IJK 比纯 list 还慢，是标量索引开销——印证『瓶颈在算法』。")
    print("\n   运行 benchmarks/roofline.py 看它们落在 Roofline 图的哪里。")


if __name__ == "__main__":
    sys.exit(main())
