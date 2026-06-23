#!/usr/bin/env python3
"""脉动阵列可视化仿真器（Ch08 配套）—— 本项目最出彩的教学工具。

逐拍（cycle-by-cycle）模拟 Output Stationary 二维脉动阵列做 GEMM，
用 matplotlib 动画展示数据如何像心跳一样「流」过阵列：
  - 每个 PE 持有一个累加寄存器，每拍做 acc += a*b
  - A 的各行从左侧注入（向右流），B 的各列从顶部注入（向下流）
  - 注入时给 A 第 i 行延迟 i 拍、B 第 j 列延迟 j 拍 → 形成 wavefront 对角线
  - 颜色编码：PE 的累加进度（从浅到深 = 0% → 100%）

用法:
    python code/simulator/systolic_sim.py --size 4 --dataflow os --animate
    python code/simulator/systolic_sim.py --size 4 --dataflow os --out wave.gif
    python code/simulator/systolic_sim.py --size 4 --dataflow os   # 仅打印+校验, 不动画
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

try:
    import numpy as np
except ImportError:
    print("需要 numpy: pip install numpy", file=sys.stderr)
    sys.exit(1)


# ===========================================================================
# PE（Processing Element）
# ===========================================================================

@dataclass
class PE:
    """单个乘累加单元（Output Stationary）。

    - acc: 累加寄存器，持有部分和（OS 中固定不动）
    - a_in/a_out, b_in/b_out: 数据输入与转发（向右/向下）
    - target: 该 PE 负责的 C 元素最终值（用于进度着色）
    - active: 本拍是否有有效乘加（用于动画高亮）
    """
    acc: float = 0.0
    a_in: float = 0.0
    b_in: float = 0.0
    a_out: float = 0.0
    b_out: float = 0.0
    target: float = 0.0
    active: bool = False
    mac_count: int = 0  # 累计乘加次数（用于校验是否算够 K 次）

    def tick(self):
        """一拍：累加 + 转发。返回是否有有效乘加。"""
        self.acc += self.a_in * self.b_in
        self.active = (self.a_in != 0.0 or self.b_in != 0.0) and self.mac_count < 1e9
        # 转发（数据继续流给邻居）
        self.a_out = self.a_in
        self.b_out = self.b_in
        if self.active:
            self.mac_count += 1


# ===========================================================================
# 脉动阵列
# ===========================================================================

class SystolicArray:
    """N×N Output Stationary 脉动阵列，算 C = A @ B。

    A: M×K, B: K×N（这里取 M=N=阵列尺寸 S, K 任意）。
    A 的第 i 行从左注入 PE[i][0]，向右流；B 的第 j 列从顶注入 PE[0][j]，向下流。
    注入延迟：A 第 i 行延迟 i 拍，B 第 j 列延迟 j 拍，形成对角 wavefront。
    """

    def __init__(self, size: int, A, B):
        self.S = size
        self.A = np.asarray(A, dtype=float)
        self.B = np.asarray(B, dtype=float)
        self.M, self.K = self.A.shape
        _, self.N = self.B.shape
        assert self.M <= size and self.N <= size, "矩阵维度不得超过阵列尺寸"
        # PE 网格
        self.pe = [[PE() for _ in range(size)] for _ in range(size)]
        # 设置每个 PE 的 target（用于着色进度）
        ref = self.A @ self.B
        for i in range(self.M):
            for j in range(self.N):
                self.pe[i][j].target = ref[i, j]
        self.ref = ref
        # 注入队列：A 的第 i 行整行作为一个流；B 的第 j 列整列作为一个流
        # 用延迟填充：A 行 i 延迟 i 拍，B 列 j 延迟 j 拍
        self.cycle = 0
        self.total_cycles = self.M + self.N + self.K - 2
        # 准备注入序列（每拍给阵列左/上边缘各注入一个元素）
        self._build_injection()

    def _build_injection(self):
        """构造每拍的左边缘（A）和上边缘（B）注入值。

        A[i][k] 应在第 (i + k) 拍注入到 PE[i][0]（先延迟 i 拍，再逐 k）。
        B[k][j] 应在第 (j + k) 拍注入到 PE[0][j]。
        """
        S, M, N, K = self.S, self.M, self.N, self.K
        T = self.total_cycles + 1
        # a_inject[t][i] = 第 t 拍注入 PE[i][0] 的 A 值（0 表示无）
        self.a_inject = np.zeros((T, M))
        self.b_inject = np.zeros((T, N))
        for i in range(M):
            for k in range(K):
                t = i + k
                if t < T:
                    self.a_inject[t, i] = self.A[i, k]
        for j in range(N):
            for k in range(K):
                t = j + k
                if t < T:
                    self.b_inject[t, j] = self.B[k, j]

    def step(self):
        """推进一拍。返回本拍各 PE 状态快照（用于动画）。"""
        S = self.S
        # 1. 把注入值送到边缘 PE 的 a_in / b_in
        #    内部 PE 的 a_in 来自左邻 a_out，b_in 来自上邻 b_out
        # 先读所有 a_out/b_out（上一拍的结果），再写 a_in/b_in
        # 收集上一拍转发值
        a_from_left = [[0.0] * S for _ in range(S)]
        b_from_top = [[0.0] * S for _ in range(S)]
        for i in range(S):
            for j in range(S):
                # a 流向右：PE[i][j] 的 a_in 来自 PE[i][j-1].a_out（或注入）
                if j == 0:
                    a_from_left[i][j] = self.a_inject[self.cycle, i] if i < self.M else 0.0
                else:
                    a_from_left[i][j] = self.pe[i][j - 1].a_out
                # b 流向下：PE[i][j] 的 b_in 来自 PE[i-1][j].b_out（或注入）
                if i == 0:
                    b_from_top[i][j] = self.b_inject[self.cycle, j] if j < self.N else 0.0
                else:
                    b_from_top[i][j] = self.pe[i - 1][j].b_out
        # 写入 a_in/b_in
        for i in range(S):
            for j in range(S):
                self.pe[i][j].a_in = a_from_left[i][j]
                self.pe[i][j].b_in = b_from_top[i][j]
        # 2. 所有 PE 同时 tick
        for i in range(S):
            for j in range(S):
                self.pe[i][j].tick()
        self.cycle += 1

    def run(self):
        """跑到所有结果完成。返回 (周期数, 输出矩阵)。"""
        while self.cycle < self.total_cycles:
            self.step()
        # 读取各 PE 的 acc 作为输出
        C = np.zeros((self.M, self.N))
        for i in range(self.M):
            for j in range(self.N):
                C[i, j] = self.pe[i][j].acc
        return self.cycle, C

    def snapshot(self):
        """返回当前各 PE 的 (acc, active, target) 用于绘图。"""
        acc = np.zeros((self.S, self.S))
        active = np.zeros((self.S, self.S), dtype=bool)
        target = np.zeros((self.S, self.S))
        for i in range(self.S):
            for j in range(self.S):
                acc[i, j] = self.pe[i][j].acc
                active[i, j] = self.pe[i][j].active
                target[i, j] = self.pe[i][j].target
        return acc, active, target


# ===========================================================================
# 动画绘制
# ===========================================================================

def animate(sa: SystolicArray, out: Optional[str]):
    import matplotlib
    if out and not out.endswith((".gif", ".mp4")):
        out = out + ".gif"
    if out:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    from matplotlib.colors import LinearSegmentedColormap

    # 中文字体
    for f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
        try:
            matplotlib.rcParams["font.sans-serif"] = [f] + matplotlib.rcParams["font.sans-serif"]
            break
        except Exception:
            continue
    matplotlib.rcParams["axes.unicode_minus"] = False

    # 颜色：白(0进度) → 蓝(满进度)
    cmap = LinearSegmentedColormap.from_list("acc", ["white", "#2196F3", "#0d47a1"])

    S = sa.S
    fig, ax = plt.subplots(figsize=(6, 6))
    # 先重置仿真器（动画从头跑）
    sa2 = SystolicArray(sa.S, sa.A, sa.B)

    def draw_frame(cycle):
        acc, active, target = sa2.snapshot()
        # 进度 = acc / target（target=0 时若 acc=0 视为 0，避免除零）
        with np.errstate(divide="ignore", invalid="ignore"):
            prog = np.where(np.abs(target) > 1e-12, acc / target, 0.0)
        prog = np.clip(prog, 0, 1)
        # 未参与计算的 PE 用灰色
        display = np.where(np.abs(target) < 1e-12, -0.1, prog)
        ax.clear()
        im = ax.imshow(display, cmap=cmap, vmin=-0.1, vmax=1.0,
                       extent=[-0.5, S - 0.5, S - 0.5, -0.5])
        # 标注每个 PE 的当前 acc 值与活跃高亮
        for i in range(S):
            for j in range(S):
                if abs(target[i, j]) > 1e-12:
                    val = acc[i, j]
                    txt = f"{val:.1f}" if abs(val) > 0.01 else "·"
                    color = "red" if active[i, j] else "black"
                    ax.text(j, i, txt, ha="center", va="center",
                            fontsize=9, color=color, fontweight="bold" if active[i, j] else "normal")
        # 画网格
        for g in range(S + 1):
            ax.axhline(g - 0.5, color="gray", lw=0.5)
            ax.axvline(g - 0.5, color="gray", lw=0.5)
        ax.set_title(f"Output Stationary 脉动阵列  cycle {cycle} / {sa2.total_cycles}\n"
                     f"(红=本拍活跃, 颜色深浅=累加进度)", fontsize=11)
        ax.set_xlabel("← B 各列从顶部注入 →  (向下流)")
        ax.set_ylabel("← A 各行从左侧注入 →  (向右流)")
        ax.set_xticks(range(S))
        ax.set_yticks(range(S))
        return [im]

    def update(cycle):
        if cycle > 0:
            sa2.step()
        draw_frame(cycle)
        return []

    frames = sa2.total_cycles + 2
    ani = animation.FuncAnimation(fig, update, frames=frames, interval=800,
                                  blit=False, repeat=False)
    if out:
        ani.save(out, writer="pillow", fps=2)
        print(f"动画已保存: {out}")
    else:
        plt.show()


# ===========================================================================
# main
# ===========================================================================

def main(argv=None):
    p = argparse.ArgumentParser(description="脉动阵列可视化仿真器 (Output Stationary)")
    p.add_argument("--size", type=int, default=4, help="阵列边长 N (默认 4)")
    p.add_argument("--dataflow", default="os", choices=["os"],
                   help="数据流类型 (目前支持 os = Output Stationary)")
    p.add_argument("--animate", action="store_true", help="弹窗播放逐拍动画")
    p.add_argument("--out", default=None, help="保存动画到文件 (gif/mp4)")
    p.add_argument("--seed", type=int, default=0, help="随机种子")
    args = p.parse_args(argv if argv is not None else sys.argv[1:])

    S = args.size
    rng = np.random.default_rng(args.seed)
    # 生成 A(S×K)、B(K×S)，K 取 S 让 GEMM 方阵
    K = S
    A = rng.integers(-3, 4, size=(S, K)).astype(float)
    B = rng.integers(-3, 4, size=(K, S)).astype(float)

    print("=" * 56)
    print(f" 脉动阵列仿真器  阵列 {S}×{S}  GEMM {S}×{K} × {K}×{S}")
    print(f" 数据流: Output Stationary (OS, TPU 风格)")
    print("=" * 56)
    print(f"\nA =\n{A.astype(int)}")
    print(f"\nB =\n{B.astype(int)}")

    sa = SystolicArray(S, A, B)
    cycles, C = sa.run()

    ref = A @ B
    err = float(np.max(np.abs(C - ref)))
    print(f"\n仿真完成: {cycles} 拍  (理论值 M+N+K-2 = {S+S+K-2})")
    print(f"\n仿真结果 C =\n{C.astype(int) if err < 1e-6 else C}")
    print(f"\nNumPy 参考 A@B =\n{ref.astype(int)}")
    print(f"\n最大误差 = {err:.2e}  {'✅ PASS' if err < 1e-6 else '❌ FAIL'}")
    print(f"\n💡 总周期 = M+N+K-2 = {S}+{S}+{K}-2 = {S+S+K-2} 拍")
    print(f"   wavefront 沿对角线传播, 红 PE = 本拍活跃(正在乘加)。")

    if args.animate or args.out:
        try:
            animate(sa, args.out)
        except ImportError as e:
            print(f"\n⚠️  动画需要 matplotlib: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
