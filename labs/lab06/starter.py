#!/usr/bin/env python3
"""Lab06 起手代码：脉动阵列仿真器 —— 让数据「流」起来。

对应章节: Ch07, Ch08
目标: 用 Python 实现二维 Output Stationary 脉动阵列, 逐拍演示数据流,
      验证结果 == A @ B。

说明:
  - 实现 PE.tick() 与 SystolicArray.step() 两个核心方法。
  - 注入延迟: A 第 i 行延迟 i 拍, B 第 j 列延迟 j 拍 -> wavefront 对角线。
  - 总周期应 == M+N+K-2。结果与 numpy @ 误差 < 1e-9。

运行:
    python labs/lab06/starter.py
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np


# ===========================================================================
# TODO 1: PE 的 tick (一拍运算)
# ===========================================================================
@dataclass
class PE:
    acc: float = 0.0
    a_in: float = 0.0
    b_in: float = 0.0
    a_out: float = 0.0
    b_out: float = 0.0
    active: bool = False

    def tick(self):
        """一拍: acc += a_in*b_in; 转发 a_in->a_out, b_in->b_out; 设 active。"""
        # TODO: 实现
        raise NotImplementedError("请实现 PE.tick")


# ===========================================================================
# TODO 2: 阵列的 step (推进一拍)
# ===========================================================================
class SystolicArray:
    def __init__(self, size, A, B):
        self.S = size
        self.A = np.asarray(A, dtype=float)
        self.B = np.asarray(B, dtype=float)
        self.M, self.K = self.A.shape
        _, self.N = self.B.shape
        self.pe = [[PE() for _ in range(size)] for _ in range(size)]
        self.cycle = 0
        self.total_cycles = self.M + self.N + self.K - 2
        self._build_injection()

    def _build_injection(self):
        """构造延迟注入序列。A[i][k] 在第 (i+k) 拍注入第 i 行。"""
        T = self.total_cycles + 1
        self.a_inject = np.zeros((T, self.M))
        self.b_inject = np.zeros((T, self.N))
        for i in range(self.M):
            for k in range(self.K):
                t = i + k
                if t < T:
                    self.a_inject[t, i] = self.A[i, k]
        for j in range(self.N):
            for k in range(self.K):
                t = j + k
                if t < T:
                    self.b_inject[t, j] = self.B[k, j]

    def step(self):
        """推进一拍:
           1. 把注入值/邻居转发值送到各 PE 的 a_in/b_in
           2. 所有 PE 同时 tick
        A 流向右: PE[i][j].a_in 来自 PE[i][j-1].a_out (或左边缘注入)
        B 流向下: PE[i][j].b_in 来自 PE[i-1][j].b_out (或顶边缘注入)
        """
        S = self.S
        # TODO: 实现注入与转发, 然后调用所有 PE 的 tick
        raise NotImplementedError("请实现 SystolicArray.step")

    def run(self):
        while self.cycle < self.total_cycles:
            self.step()
        C = np.zeros((self.M, self.N))
        for i in range(self.M):
            for j in range(self.N):
                C[i, j] = self.pe[i][j].acc
        return self.cycle, C


# ===========================================================================
# 测试 (无需修改)
# ===========================================================================
def main():
    S = 4
    rng = np.random.default_rng(0)
    A = rng.integers(-3, 4, size=(S, S)).astype(float)
    B = rng.integers(-3, 4, size=(S, S)).astype(float)
    print(f"Lab06 自测  阵列 {S}x{S}\nA=\n{A.astype(int)}\nB=\n{B.astype(int)}\n")
    try:
        sa = SystolicArray(S, A, B)
        cycles, C = sa.run()
        ref = A @ B
        err = float(np.max(np.abs(C - ref)))
        print(f"周期: {cycles}  (理论 {S+S+S-2})")
        print(f"仿真 C=\n{C.astype(int) if err < 1e-9 else C}")
        print(f"误差: {err:.2e}  {'✅ PASS' if err < 1e-9 else '❌ FAIL'}")
    except NotImplementedError as e:
        print(f"⚠️  {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
