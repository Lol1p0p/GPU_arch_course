#!/usr/bin/env python3
"""环境检测脚本 —— 一键查明你能在本项目中做哪些实验。

本项目的代码分三层（Python / CUDA / RTL），每一层对工具链的要求不同。
本脚本逐项探测，最后给出一份"你能跑通哪些部分"的建议清单。

用法:
    python tools/check_env.py
    python tools/check_env.py --json     # 机器可读输出，供其它脚本解析
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import unicodedata
from dataclasses import dataclass, field, asdict
from typing import Optional

# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class CheckResult:
    """单项检测结果。"""

    name: str
    found: bool
    version: str = ""
    detail: str = ""
    # 该项可用时能解锁的学习内容（人类可读）
    enables: list[str] = field(default_factory=list)

    @property
    def status_mark(self) -> str:
        return "[OK]  " if self.found else "[MISS]"


# ---------------------------------------------------------------------------
# 探测原语
# ---------------------------------------------------------------------------


def _run(cmd: list[str], timeout: float = 8.0) -> Optional[str]:
    """静默运行命令，返回拼接后的 stdout。失败返回 None。"""
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            text=True,
            shell=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
        # 命令存在但报错也返回 stderr，便于诊断
        return proc.stderr.strip() or None
    except FileNotFoundError:
        return None
    except (subprocess.TimeoutExpired, OSError):
        return None


def _which(name: str) -> Optional[str]:
    """shutil.which 的薄封装。"""
    return shutil.which(name)


# ---------------------------------------------------------------------------
# 各项探测
# ---------------------------------------------------------------------------


def check_python() -> CheckResult:
    return CheckResult(
        name="Python",
        found=True,
        version=platform.python_version(),
        detail=sys.executable,
        enables=[
            "软件层全部实验 (code/software/)",
            "脉动阵列可视化仿真器 (code/simulator/)",
            "Roofline 模型绘图 (benchmarks/)",
        ],
    )


def check_numpy() -> CheckResult:
    try:
        import numpy as np  # noqa: F401

        return CheckResult(
            name="NumPy",
            found=True,
            version=np.__version__,
            enables=[
                "向量化 GEMM 基准 (code/software/matmul_baselines.py)",
                "仿真器矩阵运算后端",
            ],
        )
    except ImportError as exc:
        return CheckResult(name="NumPy", found=False, detail=str(exc))


def check_matplotlib() -> CheckResult:
    try:
        import matplotlib  # noqa: F401

        return CheckResult(
            name="Matplotlib",
            found=True,
            version=matplotlib.__version__,
            enables=[
                "脉动阵列动画演示 (code/simulator/)",
                "Roofline / 性能曲线绘图",
            ],
        )
    except ImportError as exc:
        return CheckResult(name="Matplotlib", found=False, detail=str(exc))


def check_torch() -> CheckResult:
    try:
        import torch  # noqa: F401

        return CheckResult(
            name="PyTorch",
            found=True,
            version=torch.__version__,
            enables=["Ch06 GPU GEMM 对照基线", "Ch03 计算图融合实验"],
        )
    except ImportError:
        return CheckResult(name="PyTorch", found=False, detail="可选：仅部分章节用到")


def check_nvidia_smi() -> CheckResult:
    out = _run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    if out is None:
        return CheckResult(name="nvidia-smi (GPU)", found=False, detail="未检测到 NVIDIA GPU/驱动")
    first_line = out.splitlines()[0]
    return CheckResult(
        name="nvidia-smi (GPU)",
        found=True,
        detail=first_line,
        enables=["确认硬件存在；能否跑 CUDA 另见 nvcc"],
    )


def check_nvcc() -> CheckResult:
    path = _which("nvcc")
    out = _run(["nvcc", "--version"]) if path else None
    if not out:
        return CheckResult(
            name="nvcc (CUDA Toolkit)",
            found=False,
            detail="未找到 nvcc。CUDA 章节将作为阅读材料。",
        )
    # 从输出里抓 release 行，如 "Cuda compilation tools, release 12.4"
    version = ""
    for line in out.splitlines():
        if "release" in line.lower():
            version = line.strip()
            break
    return CheckResult(
        name="nvcc (CUDA Toolkit)",
        found=True,
        version=version,
        detail=path or "",
        enables=[
            "编译运行 code/cuda/*.cu",
            "Ch05 CUDA 编程 / Ch06 GPU GEMM 实机实验",
            "benchmarks/ 中 GEMM vs cuBLAS 对比",
        ],
    )


def check_iverilog() -> CheckResult:
    path = _which("iverilog")
    out = _run(["iverilog", "-V"]) if path else None
    if not out:
        return CheckResult(
            name="iverilog (RTL 仿真)",
            found=False,
            detail="未找到 iverilog。RTL 章节可作为代码阅读。",
        )
    version = out.splitlines()[0] if out else ""
    return CheckResult(
        name="iverilog (RTL 仿真)",
        found=True,
        version=version,
        detail=path or "",
        enables=[
            "仿真 code/rtl/ 脉动阵列，查看波形 (make wave)",
            "Ch08/Ch09 PE 与阵列实验",
        ],
    )


def check_verilator() -> CheckResult:
    path = _which("verilator")
    out = _run(["verilator", "--version"]) if path else None
    if not out:
        return CheckResult(name="Verilator", found=False, detail="可选：比 iverilog 更快，非必需")
    return CheckResult(
        name="Verilator",
        found=True,
        version=out,
        detail=path or "",
        enables=["RTL 仿真加速（可选，二选一即可）"],
    )


def check_make() -> CheckResult:
    path = _which("make")
    out = _run(["make", "--version"]) if path else None
    if not out:
        return CheckResult(
            name="GNU Make",
            found=False,
            detail="Windows 建议装 Make for Windows 或改用各目录 README 里的手动命令",
        )
    return CheckResult(
        name="GNU Make",
        found=True,
        version=out.splitlines()[0] if out else "",
        detail=path or "",
        enables=["一键 make run / make wave / make bench"],
    )


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------

HEADER = r"""
================================================================
  GPU架构与矩阵乘法硬件加速器 —— 教学项目
  环境检测报告
================================================================
"""


def _display_width(s: str) -> int:
    """计算字符串在等宽终端中的显示宽度（CJK 字符算 2 列）。"""
    w = 0
    for ch in s:
        if unicodedata.east_asian_width(ch) in ("F", "W"):
            w += 2
        else:
            w += 1
    return w


def _pad(s: str, width: int) -> str:
    """按显示宽度右补空格对齐。"""
    pad = width - _display_width(s)
    return s + " " * max(pad, 0)


def _box(title: str, lines: list[str]) -> str:
    width = max(_display_width(title), *(_display_width(l) for l in lines)) if lines else _display_width(title)
    width = max(width, 40)
    border = "+" + "-" * (width + 2) + "+"
    out = [border, "| " + _pad(title, width) + " |", border]
    for l in lines:
        out.append("| " + _pad(l, width) + " |")
    out.append(border)
    return "\n".join(out)


def render_human(results: list[CheckResult]) -> str:
    lines = [HEADER, "检测结果：", ""]
    for r in results:
        lines.append(f"  {r.status_mark} {r.name}")
        if r.version:
            lines.append(f"        版本: {r.version}")
        if r.detail:
            lines.append(f"        详情: {r.detail}")
        if r.found and r.enables:
            lines.append("        解锁:")
            for e in r.enables:
                lines.append(f"          - {e}")
        lines.append("")

    # 汇总建议
    by_name = {r.name: r for r in results}
    ready: list[str] = []
    blocked: list[str] = []

    if by_name["Python"].found and by_name["NumPy"].found:
        ready.append("软件层全部可跑 (code/software/)")
    else:
        blocked.append("软件层：需要 Python + NumPy")

    if by_name["Matplotlib"].found:
        ready.append("脉动阵列仿真器动画 (code/simulator/)")
    else:
        blocked.append("仿真器动画：需要 Matplotlib")

    if by_name["nvcc (CUDA Toolkit)"].found:
        ready.append("CUDA 实机实验 (code/cuda/)")
    else:
        blocked.append("CUDA 实验：缺 nvcc，相关章节当阅读材料（仍可学）")

    if by_name["iverilog (RTL 仿真)"].found:
        ready.append("RTL 仿真与波形 (code/rtl/)")
    else:
        blocked.append("RTL 仿真：缺 iverilog，相关章节当代码阅读（仍可学）")

    lines.append(_box("你可以立即开始", ready) if ready else "")
    if blocked:
        lines.append(_box("受限项（不影响理论学习）", blocked))
    lines.append("")
    lines.append("提示: pip install -r requirements.txt 可补齐 Python 依赖。")
    lines.append("      整个项目的设计是「缺什么当阅读材料」，CUDA/RTL 缺失不阻断主线学习。")
    return "\n".join(l for l in lines if l != "")


def main() -> int:
    results = [
        check_python(),
        check_numpy(),
        check_matplotlib(),
        check_torch(),
        check_nvidia_smi(),
        check_nvcc(),
        check_iverilog(),
        check_verilator(),
        check_make(),
    ]

    if "--json" in sys.argv:
        print(json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=2))
        return 0

    print(render_human(results))
    # 缺关键项时返回非零，方便 CI 脚本判断
    critical = ["NumPy", "Matplotlib"]
    missing_critical = [r.name for r in results if r.name in critical and not r.found]
    return 1 if missing_critical else 0


if __name__ == "__main__":
    sys.exit(main())
