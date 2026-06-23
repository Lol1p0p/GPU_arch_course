#!/usr/bin/env python3
"""Lab06 参考答案：脉动阵列仿真器 (Output Stationary)。

先自己做完 starter.py 再来看！
核心: PE 每拍 acc += a_in*b_in 并转发; 阵列用注入延迟形成 wavefront。
结果与 numpy @ 精确一致, 周期 = M+N+K-2。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np


@dataclass
class PE:
    acc: float = 0.0
    a_in: float = 0.0
    b_in: float = 0.0
    a_out: float = 0.0
    b_out: float = 0.0
    active: bool = False

    def tick(self):
        self.acc += self.a_in * self.b_in
        self.active = (self.a_in != 0.0) or (self.b_in != 0.0)
        self.a_out = self.a_in
        self.b_out = self.b_in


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
        S = self.S
        # 1. 收集每个 PE 的 a_in/b_in (来自注入或邻居转发)
        a_from_left = [[0.0] * S for _ in range(S)]
        b_from_top = [[0.0] * S for _ in range(S)]
        for i in range(S):
            for j in range(S):
                if j == 0:
                    a_from_left[i][j] = self.a_inject[self.cycle, i] if i < self.M else 0.0
                else:
                    a_from_left[i][j] = self.pe[i][j - 1].a_out
                if i == 0:
                    b_from_top[i][j] = self.b_inject[self.cycle, j] if j < self.N else 0.0
                else:
                    b_from_top[i][j] = self.pe[i - 1][j].b_out
        # 2. 写入并 tick
        for i in range(S):
            for j in range(S):
                self.pe[i][j].a_in = a_from_left[i][j]
                self.pe[i][j].b_in = b_from_top[i][j]
        for i in range(S):
            for j in range(S):
                self.pe[i][j].tick()
        self.cycle += 1

    def run(self):
        while self.cycle < self.total_cycles:
            self.step()
        C = np.zeros((self.M, self.N))
        for i in range(self.M):
            for j in range(self.N):
                C[i, j] = self.pe[i][j].acc
        return self.cycle, C


def main():
    S = 4
    rng = np.random.default_rng(0)
    A = rng.integers(-3, 4, size=(S, S)).astype(float)
    B = rng.integers(-3, 4, size=(S, S)).astype(float)
    print(f"Lab06 参考答案  阵列 {S}x{S}\nA=\n{A.astype(int)}\nB=\n{B.astype(int)}\n")
    sa = SystolicArray(S, A, B)
    cycles, C = sa.run()
    ref = A @ B
    err = float(np.max(np.abs(C - ref)))
    print(f"周期: {cycles}  (理论 {S+S+S-2})")
    print(f"仿真 C=\n{C.astype(int)}")
    print(f"误差: {err:.2e}  {'PASS' if err < 1e-9 else 'FAIL'}")


if __name__ == "__main__":
    sys.exit(main())
