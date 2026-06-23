#!/usr/bin/env python3
"""2:4 结构化稀疏演示（Ch11 配配）。

对权重矩阵做 2:4 剪枝（每连续 4 个权重保留 2 个绝对值最大的），
做稀疏 GEMM（跳过零值），对比密集 GEMM 的有效乘加次数与结果误差。

运行:
    python code/software/sparsity_demo.py
"""

from __future__ import annotations

import sys

import numpy as np


# ---------------------------------------------------------------------------
# 2:4 剪枝：每 4 个权重保留 2 个绝对值最大的
# ---------------------------------------------------------------------------


def prune_2_4(W: np.ndarray) -> np.ndarray:
    """对 W 按 2:4 结构化稀疏剪枝。

    沿最后一个轴（行），每连续 4 个元素保留 2 个绝对值最大的，其余置零。
    返回剪枝后的矩阵（与 W 同形状）。要求最后一维是 4 的倍数。
    """
    assert W.shape[-1] % 4 == 0, "最后一维必须是 4 的倍数"
    W_out = W.copy()
    flat = W_out.reshape(-1, 4)              # 每 4 个一组
    for row in flat:
        # 找绝对值最小的 2 个, 置零 (即保留最大的 2 个)
        idx = np.argsort(np.abs(row))[:2]    # 最小 2 个的索引
        row[idx] = 0.0
    return W_out.reshape(W.shape)


def count_nonzeros(W: np.ndarray) -> int:
    return int(np.count_nonzero(W))


def sparse_gemm(A, B_pruned):
    """稀疏 GEMM: 只对 B_pruned 的非零元素做乘加 (模拟硬件跳过零)。

    返回 (结果, 有效 MAC 次数)。一次 MAC = 一次乘 + 一次加。
    """
    M, K = A.shape
    _, N = B_pruned.shape
    C = np.zeros((M, N), dtype=A.dtype)
    macs = 0
    # 对 B 的非零元素逐个累加外积 (模拟跳过零)
    for k in range(K):
        nz = np.nonzero(B_pruned[k])[0]
        if len(nz) == 0:
            continue
        for j in nz:
            C[:, j] += A[:, k] * B_pruned[k, j]
            macs += M     # 对 M 个 A 元素各做一次乘加
    return C, macs


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main():
    rng = np.random.default_rng(0)
    M, K, N = 128, 128, 128
    A = rng.standard_normal((M, K)).astype(np.float32) * 0.1
    B = rng.standard_normal((K, N)).astype(np.float32) * 0.1

    print("=" * 56)
    print(" 2:4 结构化稀疏演示 (Ch11)")
    print(f" GEMM: A({M}x{K}) @ B({K}x{N})")
    print("=" * 56)

    # 密集参考
    C_dense = (A @ B).astype(np.float32)
    dense_macs = M * K * N          # 密集 MAC 次数 (一次 MAC = 乘+加)

    # 2:4 剪枝 B
    B_sparse = prune_2_4(B)
    nz = count_nonzeros(B_sparse)
    total = B.size
    sparsity = 1.0 - nz / total

    print(f"\n2:4 剪枝后 B: 非零 {nz}/{total} = {nz/total*100:.1f}% 非零 "
          f"(稀疏度 {sparsity*100:.1f}%)")

    # 稀疏 GEMM
    C_sparse, sparse_macs = sparse_gemm(A, B_sparse)
    err = float(np.max(np.abs(C_sparse - C_dense)))
    rel = err / (float(np.max(np.abs(C_dense))) + 1e-12)

    print(f"\n密集 GEMM:   {dense_macs:,} 次乘加")
    print(f"稀疏 GEMM:   {sparse_macs:,} 次乘加  (跳过零值)")
    print(f"计算量节省:  {dense_macs/sparse_macs:.2f}×  (理论 2×)")

    print(f"\n稀疏 vs 密集 误差: 绝对 {err:.2e}, 相对 {rel:.2e} ({rel*100:.3f}%)")
    print("  注: 这里是训练后一次性剪枝(未做稀疏感知重训), 误差偏大;")
    print("  实际 2:4 部署会在训练中引入稀疏约束(sparse-aware training), 误差可控(<1%)。")

    # 对比: 随机 50% 稀疏(非结构化) —— 同样计算量但硬件难加速
    print("\n" + "-" * 56)
    print(" 对比: 非结构化 50% 稀疏 (同样稀疏度, 但零位置随机):")
    mask = rng.random(B.shape) > 0.5    # 随机保留 ~50%
    B_rand = B * mask
    nz_rand = count_nonzeros(B_rand)
    print(f"  随机稀疏非零: {nz_rand}/{total} = {nz_rand/total*100:.1f}% (与 2:4 相近)")
    print(f"  但零位置随机 → 脉动阵列/Tensor Core 难跳过, 实际无加速。")
    print(f"  2:4 的规则性(每4留2)才是硬件可 ~2× 加速的关键。")

    print("\n" + "=" * 56)
    print("💡 2:4 稀疏: 50% 零 + 规则分布 → 硬件跳过零值, 近 2× 算力。")
    print("   代价: 剪枝引入误差(可控), 权重需满足 2:4 格式约束。")
    print("   权重稀疏(静态)易工程化; 激活稀疏(动态)仍难加速。")


if __name__ == "__main__":
    sys.exit(main())
