#!/usr/bin/env python3
"""Lab03 起手代码：计算图算子融合 —— 消除中间缓冲。

对应章节: Ch03
目标: 实现 matmul → bias → ReLU 的未融合版与融合版,
      统计两种版本的中间张量访存量, 亲眼看到融合省下了什么。

说明:
  - forward_unfused: 三步分开, 每步产生一个中间张量 (会"落盘")。
  - forward_fused:   一次完成, 中间结果只留在寄存器, 无中间张量。
  - count_intermediate_bytes: 统计未融合版的中间张量读写字节数。
  - 两版结果必须逐元素一致 (误差 < 1e-6)。

运行:
    python labs/lab03/starter.py
"""

from __future__ import annotations

import sys
import time

import numpy as np


# ===========================================================================
# TODO 1: 未融合版 (三步分开, 中间张量显式流转)
# ===========================================================================
def forward_unfused(X, W, b):
    """Y = ReLU(X @ W + b), 三步分开执行。

    T1 = X @ W          (中间张量: 写)
    T2 = T1 + b         (读 T1, 写 T2)
    Y  = ReLU(T2)       (读 T2, 写 Y)
    """
    # TODO: 实现三步
    raise NotImplementedError("请实现未融合版")


# ===========================================================================
# TODO 2: 融合版 (一次遍历, 无中间张量)
# ===========================================================================
def forward_fused(X, W, b):
    """Y = ReLU(X @ W + b), 融合成一次操作。

    提示: 先算 T = X @ W (结果在寄存器), 然后就地 T += b, 再就地 ReLU。
    用 out= 参数避免产生中间数组。
    """
    # TODO: 实现融合版
    raise NotImplementedError("请实现融合版")


# ===========================================================================
# TODO 3: 统计中间张量访存
# ===========================================================================
def count_intermediate_bytes(M, N, K, elem_bytes=4):
    """未融合版的中间张量访存字节数。

    中间张量 T1(M×N)、T2(M×N) 各被"写一次 + 读一次" = 4 次完整搬运。
    融合版为 0。返回未融合版的字节数。
    """
    # TODO: 计算并返回
    raise NotImplementedError("请实现访存统计")


# ===========================================================================
# 测试框架 (无需修改)
# ===========================================================================

def main():
    M = N = K = 1024
    rng = np.random.default_rng(0)
    X = rng.standard_normal((M, K)).astype(np.float32)
    W = rng.standard_normal((K, N)).astype(np.float32)
    b = rng.standard_normal((N,)).astype(np.float32)

    print(f"Lab03 自测  Y = ReLU(X @ W + b),  X:{M}×{K}, W:{K}×{N} (FP32)\n")

    # 正确性
    try:
        Yu = forward_unfused(X, W, b)
        Yf = forward_fused(X, W, b)
        err = float(np.max(np.abs(Yu - Yf)))
        print(f"正确性: 两版最大误差 = {err:.2e}  {'✅' if err < 1e-6 else '❌'}")
    except NotImplementedError as e:
        print(f"⚠️  {e}")
        return 1

    # 访存统计
    try:
        bytes_unfused = count_intermediate_bytes(M, N, K)
        print(f"未融合中间张量访存: {bytes_unfused/1e6:.1f} MB")
        print(f"融合后中间张量访存: 0.0 MB  (省 {bytes_unfused/1e6:.1f} MB, 100%)")
    except NotImplementedError:
        print("⚠️  count_intermediate_bytes 未实现")

    # 耗时
    t0 = time.perf_counter(); forward_unfused(X, W, b); tu = time.perf_counter() - t0
    t0 = time.perf_counter(); forward_fused(X, W, b);   tf = time.perf_counter() - t0
    print(f"\n未融合: {tu*1000:.2f} ms")
    print(f"融合后: {tf*1000:.2f} ms  (加速 {tu/tf:.2f}×)")
    print("\n💡 融合省下的是中间张量的读写, 不是计算量。GPU 上收益更大。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
