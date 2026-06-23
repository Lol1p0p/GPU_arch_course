#!/usr/bin/env python3
"""Roofline 模型可视化（Ch01 配套）。

画出给定硬件的 Roofline 模型，并在图上标注常见算子（GEMM / GEMV / ReLU）
的算术强度位置。这是全项目的「性能标尺」。

用法:
    python benchmarks/roofline.py                 # 用默认参数画图并保存
    python benchmarks/roofline.py --peak 42e12 --bw 640e9   # 自定义硬件
    python benchmarks/roofline.py --no-show        # 不弹窗，只存图

图表保存到 benchmarks/results/roofline.png。
"""

from __future__ import annotations

import argparse
import math
import os
import sys

# ---------------------------------------------------------------------------
# 硬件模型参数（默认值取自 RTX 5070 近似值；可按你的机器改）
# ---------------------------------------------------------------------------

DEFAULTS = {
    # 峰值算力（FLOP/s）。RTX 5070 FP16+TensorCore 约 42 TFLOPS
    "peak": 42e12,
    # 峰值带宽（Byte/s）。GDDR7 约 640 GB/s
    "bw": 640e9,
    # 数据精度字节数（影响算子 AI 标注）
    "bytes_per_elem": 2,   # FP16
}


# ---------------------------------------------------------------------------
# 算子算术强度模型
# ---------------------------------------------------------------------------


def ai_gemm(N: int, bytes_per_elem: int) -> float:
    """N×N×N GEMM 的算术强度。Bytes ≈ 3N² × b，FLOPs = 2N³。"""
    return 2 * N ** 3 / (3 * N ** 2 * bytes_per_elem)


def ai_gemv(N: int, bytes_per_elem: int) -> float:
    """N×N GEMV（矩阵-向量乘）的算术强度。Bytes ≈ N² × b，FLOPs = 2N²。"""
    return 2 * N ** 2 / (N ** 2 * bytes_per_elem)


def ai_elementwise(bytes_per_elem: int) -> float:
    """逐元素算子（如 ReLU、向量加）的算术强度：~1/b。"""
    return 1.0 / bytes_per_elem


# ---------------------------------------------------------------------------
# Roofline 计算
# ---------------------------------------------------------------------------


def attainable(ai: float, peak: float, bw: float) -> float:
    """给定算术强度 AI，返回可达性能 = min(peak, AI*bw)。"""
    return min(peak, ai * bw)


def ridge_point(peak: float, bw: float) -> float:
    """拐点 AI* = peak / bw。"""
    return peak / bw


# ---------------------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------------------


def draw_roofline(peak: float, bw: float, bytes_per_elem: int, out: str, show: bool):
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    # 中文字体：避免图表中文显示为方块（DejaVu Sans 不含 CJK）。
    # 把多个 CJK 字体都加入候选表，matplotlib 会自动降级查找缺失字形。
    cjk_candidates = ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                       "WenQuanYi Micro Hei", "AR PL UMing CN")
    from matplotlib.font_manager import FontProperties
    found = False
    for font in cjk_candidates:
        try:
            fp = FontProperties(family=font)
            found = True
            # 插入到 sans-serif 列表最前，但不 break：让后续字体都加入降级链
            if font not in matplotlib.rcParams["font.sans-serif"]:
                matplotlib.rcParams["font.sans-serif"].insert(0, font)
        except Exception:
            continue
    # 同时用 axes.unicode_minus 避免负号方块
    matplotlib.rcParams["axes.unicode_minus"] = False
    if not found:
        # 降级：至少尝试一个常见名
        matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"] + \
            matplotlib.rcParams["font.sans-serif"]

    # 横轴：算术强度（FLOP/Byte），对数坐标
    ai_min, ai_max = 0.1, 1e5
    ai = np.logspace(math.log10(ai_min), math.log10(ai_max), 500)

    # 纵轴：可达性能（FLOP/s），转 TFLOP/s
    perf = np.array([attainable(a, peak, bw) for a in ai]) / 1e12

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.loglog(ai, perf, color="#1f77b4", linewidth=2.5, label="Roofline")

    # 拐点计算
    rp = ridge_point(peak, bw)
    ax.axvline(rp, color="gray", linestyle="--", alpha=0.6)
    ax.scatter([rp], [peak / 1e12], color="red", zorder=5, s=60)

    # 标注拐点 — 回到原位置（GEMM N=128 已向左避让，不再冲突）
    ax.annotate(
        f"拐点 AI*={rp:.0f} FLOP/Byte\n(peak={peak/1e12:.0f} TFLOP/s)",
        xy=(rp, peak / 1e12),
        xytext=(rp * 1.3, peak / 1e12 / 4),
        fontsize=8,
        arrowprops=dict(arrowstyle="->", color="red", lw=0.8),
        color="red",
        ha="left",
    )

    # 标注常见算子 — GEMM N=128 在拐点左侧，标签向左避让
    operators = [
        (f"GEMM N=4096 (FP{bytes_per_elem*8})", ai_gemm(4096, bytes_per_elem), "#2ca02c"),
        (f"GEMM N=128 (FP{bytes_per_elem*8})", ai_gemm(128, bytes_per_elem), "#2ca02c"),
        (f"GEMV N=4096 (FP{bytes_per_elem*8})", ai_gemv(4096, bytes_per_elem), "#ff7f0e"),
        (f"ReLU/逐元素 (FP{bytes_per_elem*8})", ai_elementwise(bytes_per_elem), "#d62728"),
    ]
    for name, a, color in operators:
        p = attainable(a, peak, bw) / 1e12
        ax.scatter([a], [p], color=color, zorder=5, s=50)
        # GEMM N=128 落在拐点左侧，标签往左放避免覆盖
        if "N=128" in name:
            ax.annotate(name, xy=(a, p), xytext=(a * 0.35, p * 0.4),
                        fontsize=8, color=color, ha="right",
                        arrowprops=dict(arrowstyle="->", color=color, lw=0.6))
        else:
            ax.annotate(name, xy=(a, p), xytext=(a * 1.2, p * 0.6),
                        fontsize=8, color=color, ha="left")

    # 区域标注 — 不用 italic (CJK 字体常缺斜体, 会导致降级到无中文的字体)
    ax.text(rp / 5, peak / 1e12 / 50, "memory bound\n(优化搬运)", fontsize=10,
            color="#d62728", ha="center", fontweight="bold")
    ax.text(rp * 20, peak / 1e12 / 50, "compute bound\n(优化算力)", fontsize=10,
            color="#2ca02c", ha="center", fontweight="bold")

    ax.set_xlabel("算术强度 AI (FLOP / Byte)", fontsize=12)
    ax.set_ylabel("可达性能 (TFLOP/s)", fontsize=12)
    ax.set_title(
        f"Roofline 模型  (peak={peak/1e12:.0f} TFLOP/s, bw={bw/1e9:.0f} GB/s, "
        f"FP{bytes_per_elem*8})",
        fontsize=13,
    )
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.set_xlim(ai_min, ai_max)
    ax.set_ylim(min(perf) / 2, peak / 1e12 * 2)

    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"✅ Roofline 图已保存到: {out}")
    if show:
        plt.show()


# ---------------------------------------------------------------------------
# 命令行入口
# ---------------------------------------------------------------------------


def parse_args(argv):
    p = argparse.ArgumentParser(description="画出给定硬件的 Roofline 模型")
    p.add_argument("--peak", type=float, default=DEFAULTS["peak"],
                   help="峰值算力 FLOP/s（默认 42e12 ≈ RTX5070 FP16）")
    p.add_argument("--bw", type=float, default=DEFAULTS["bw"],
                   help="峰值带宽 Byte/s（默认 640e9 ≈ GDDR7）")
    p.add_argument("--bytes", type=int, default=DEFAULTS["bytes_per_elem"],
                   help="每个元素字节数（2=FP16, 4=FP32, 1=INT8）")
    p.add_argument("--out", default=os.path.join("benchmarks", "results", "roofline.png"))
    p.add_argument("--no-show", action="store_true", help="不弹窗，只存图")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv if argv is not None else sys.argv[1:])

    # 同时打印一份文字报告
    rp = ridge_point(args.peak, args.bw)
    print("=" * 60)
    print(" Roofline 模型参数")
    print("=" * 60)
    print(f"  峰值算力 π      : {args.peak/1e12:8.1f} TFLOP/s")
    print(f"  峰值带宽 β      : {args.bw/1e9:8.1f} GB/s")
    print(f"  拐点 AI* = π/β  : {rp:8.1f} FLOP/Byte")
    print(f"  精度            : FP{args.bytes*8} ({args.bytes} 字节)")
    print("-" * 60)
    print(" 常见算子的算术强度与可达性能：")
    for name, ai_val in [
        ("GEMM N=4096", ai_gemm(4096, args.bytes)),
        ("GEMM N=128", ai_gemm(128, args.bytes)),
        ("GEMV N=4096", ai_gemv(4096, args.bytes)),
        ("逐元素/ReLU", ai_elementwise(args.bytes)),
    ]:
        p = attainable(ai_val, args.peak, args.bw)
        region = "compute bound" if ai_val > rp else "memory bound"
        print(f"  {name:14s}: AI={ai_val:8.1f}  → {p/1e12:7.1f} TFLOP/s  ({region})")
    print("=" * 60)

    try:
        draw_roofline(args.peak, args.bw, args.bytes, args.out, show=not args.no_show)
    except ImportError:
        print("\n⚠️  未安装 matplotlib，跳过绘图。pip install matplotlib 后可画图。")
        print("   上面的文字报告已足够理解 Roofline。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
