#!/usr/bin/env python3
"""量化演示（Ch10 配套）。

实现对称量化（FP32 → INT8）与反量化，对比量化前后 GEMM 的误差，
并展示量化如何改变 Roofline 上的算子位置（更高算力、更低带宽）。

运行:
    python code/software/quantization_demo.py
"""

from __future__ import annotations

import sys

import numpy as np


# ---------------------------------------------------------------------------
# 对称量化 / 反量化
# ---------------------------------------------------------------------------


def quantize_symmetric(x: np.ndarray, n_bits: int = 8):
    """对称量化: FP32 -> 有符号整数 (-2^(n-1)+1 .. 2^(n-1)-1)。

    返回 (q, scale): q 是量化整数(float 存, 模拟整数运算), scale = max|x|/(2^(n-1)-1)。
    """
    qmax = 2 ** (n_bits - 1) - 1          # 127 for INT8
    scale = np.max(np.abs(x)) / qmax if np.max(np.abs(x)) > 0 else 1.0
    q = np.round(x / scale)
    q = np.clip(q, -qmax, qmax)           # 截断到范围
    return q, scale


def dequantize(q: np.ndarray, scale: float) -> np.ndarray:
    """反量化: 量化整数 * scale -> 近似 FP32。"""
    return q * scale


def quantized_gemm(A_fp, B_fp, n_bits=8):
    """量化 GEMM: 把 A、B 量化到 INT8, 用整数乘累加, 最后反量化。

    C = (A_q * B_q) * (scaleA * scaleB)
    """
    Aq, sA = quantize_symmetric(A_fp, n_bits)
    Bq, sB = quantize_symmetric(B_fp, n_bits)
    # 整数矩阵乘。用 int64 累加避免高位宽(N=256, INT16)时 int32 溢出。
    # (真实 INT8 加速器有专门的双倍位宽累加器, 这里用 int64 模拟该保证。)
    Cq = Aq.astype(np.int64) @ Bq.astype(np.int64)
    C_approx = Cq * (sA * sB)             # 反量化
    return C_approx


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main():
    rng = np.random.default_rng(0)
    N = 256
    A = rng.standard_normal((N, N)).astype(np.float32) * 0.1   # 缩小, 模拟权重
    B = rng.standard_normal((N, N)).astype(np.float32) * 0.1

    print("=" * 56)
    print(" 量化演示 (Ch10)  对称量化 FP32 -> INT8")
    print("=" * 56)

    # FP32 参考
    C_ref = (A @ B).astype(np.float32)

    # INT8 量化 GEMM
    C_int8 = quantized_gemm(A, B, n_bits=8).astype(np.float32)
    err_int8 = float(np.max(np.abs(C_int8 - C_ref)))
    rel_int8 = err_int8 / (float(np.max(np.abs(C_ref))) + 1e-12)

    # 量化前后单元素误差示例
    Aq, sA = quantize_symmetric(A, 8)
    A_deq = dequantize(Aq, sA)
    elem_err = float(np.max(np.abs(A_deq - A)))

    print(f"\n矩阵尺寸: {N}x{N} (FP32), 量化到 INT8")
    print(f"单元素量化误差 (A): max = {elem_err:.2e}")
    print(f"INT8 GEMM vs FP32 GEMM:")
    print(f"  最大绝对误差 = {err_int8:.4e}")
    print(f"  最大相对误差 = {rel_int8:.2e}  ({rel_int8*100:.3f}%)")

    # Roofline 视角: 量化改变算力与带宽
    print("\n" + "-" * 56)
    print(" Roofline 视角 (量化如何移动算子位置):")
    flops = 2 * N ** 3
    bytes_fp32 = 3 * N * N * 4
    bytes_int8 = 3 * N * N * 1
    ai_fp32 = flops / bytes_fp32
    ai_int8 = flops / bytes_int8
    print(f"  FP32: AI = {ai_fp32:6.1f} FLOP/Byte  (4 字节/元素)")
    print(f"  INT8: AI = {ai_int8:6.1f} FLOP/Byte  (1 字节/元素)  ↑{ai_int8/ai_fp32:.0f}×")
    print(f"  → 量化让算子向右移(更高算术强度), 更易 compute bound,")
    print(f"    且 INT8 算力本身更高(更多 PE) → 性能双重提升。")

    # 不同位宽对比
    print("\n" + "-" * 56)
    print(" 不同量化位宽的 GEMM 误差:")
    for bits in (16, 8, 4):
        Cb = quantized_gemm(A, B, n_bits=bits).astype(np.float32)
        e = float(np.max(np.abs(Cb - C_ref)))
        r = e / (float(np.max(np.abs(C_ref))) + 1e-12)
        print(f"  INT{bits:2d}: 相对误差 {r:.2e}  ({r*100:.4f}%)")

    print("\n" + "=" * 56)
    print("💡 INT8 量化 GEMM 误差通常 <1%, 换来 ~4x 算力 + 4x 带宽效率。")
    print("   这就是量化推理的性价比来源。训练用 FP16/BF16(保精度), 推理用 INT8(换性能)。")


if __name__ == "__main__":
    sys.exit(main())
