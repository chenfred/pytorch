#!/usr/bin/env python3
"""
PyTorch CUDA Kernel Finder — 在 PyTorch 源码中查找 CUDA kernel 文件。

用法:
  python find_cuda_kernels.py                    # 列出所有 .cu 文件
  python find_cuda_kernels.py softmax             # 按关键词搜索
  python find_cuda_kernels.py --dir aten          # 限定目录
  python find_cuda_kernels.py --stats             # 统计各目录文件数
  python find_cuda_kernels.py --category          # 按类别汇总
  python find_cuda_kernels.py --ops               # 提取 .cu 文件中的算子注册名

输出为 markdown 格式，可直接落盘。
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from collections import defaultdict

# 项目根目录 (脚本所在位置向上两级)
ROOT = Path(__file__).resolve().parent.parent.parent

# CUDA kernel 搜索目录 (相对于项目根)
SEARCH_DIRS = [
    "aten/src/ATen/native/cuda",
    "aten/src/ATen/native/transformers/cuda",
    "aten/src/ATen/native/sparse/cuda",
    "aten/src/ATen/native/quantized/cuda",
    "aten/src/ATen/native/nested/cuda",
    "aten/src/ATen/cuda",
    "c10/cuda",
    "caffe2",
    "torch/csrc",
]

# 类别映射: 目录关键字 -> 显示名称
CATEGORY_MAP = {
    "native/cuda": "ATen 核心算子",
    "transformers/cuda": "Transformer 注意力",
    "sparse/cuda": "稀疏张量",
    "quantized/cuda": "量化",
    "nested/cuda": "Nested Tensor",
    "ATen/cuda": "ATen CUDA 基础设施",
    "c10/cuda": "C10 基础设施",
    "caffe2/operators": "Caffe2 算子",
    "caffe2/sgd": "Caffe2 优化器",
    "caffe2/utils": "Caffe2 工具",
    "caffe2/core": "Caffe2 核心",
    "distributed": "分布式",
}


def find_cu_files(search_root: Path, subdir: str = "") -> list[Path]:
    """查找 .cu 和 .cuh 文件。"""
    base = search_root / subdir if subdir else search_root
    if not base.exists():
        return []
    return sorted(p for p in base.rglob("*.cu") if p.is_file())


def classify_path(rel_path: str) -> str:
    """根据路径判断类别。"""
    for key, name in CATEGORY_MAP.items():
        if key in rel_path:
            return name
    return "其他"


def cmd_list(args):
    """列出所有 .cu 文件。"""
    results = []
    for d in SEARCH_DIRS:
        subdir = d if args.dir is None else (d if args.dir in d else None)
        if subdir is None:
            continue
        for p in find_cu_files(ROOT, subdir):
            rel = p.relative_to(ROOT)
            results.append(rel)

    if args.keyword:
        kw = args.keyword.lower()
        results = [r for r in results if kw in str(r).lower()]

    for r in results:
        print(f"- `{r}`")
    print(f"\n共 {len(results)} 个文件")


def cmd_stats(args):
    """按目录统计 .cu 文件数。"""
    dir_counts = defaultdict(int)
    for d in SEARCH_DIRS:
        for p in find_cu_files(ROOT, d):
            rel = str(p.relative_to(ROOT))
            cat = classify_path(rel)
            dir_counts[cat] += 1

    print("| 类别 | .cu 文件数 |")
    print("|------|-----------|")
    total = 0
    for cat, cnt in sorted(dir_counts.items(), key=lambda x: -x[1]):
        print(f"| {cat} | {cnt} |")
        total += cnt
    print(f"| **总计** | **{total}** |")


def cmd_category(args):
    """按类别分组列出文件。"""
    groups = defaultdict(list)
    for d in SEARCH_DIRS:
        for p in find_cu_files(ROOT, d):
            rel = str(p.relative_to(ROOT))
            cat = classify_path(rel)
            groups[cat].append(os.path.basename(str(p)))

    for cat in sorted(groups):
        files = sorted(groups[cat])
        print(f"\n### {cat} ({len(files)} 个)")
        for f in files:
            print(f"- {f}")


def cmd_find(args):
    """按关键词搜索，输出匹配文件及路径。"""
    kw = args.keyword.lower()
    for d in SEARCH_DIRS:
        for p in find_cu_files(ROOT, d):
            rel = str(p.relative_to(ROOT))
            if kw in rel.lower():
                cat = classify_path(rel)
                print(f"- [{cat}] `{rel}`")


def cmd_ops(args):
    """从 .cu 文件中提取算子注册名 (TORCH_IMPL_FUNC / REGISTER_CUDA_OPERATOR 等)。"""
    patterns_aten = [
        (r"TORCH_IMPL_FUNC\s*\(\s*(\w+)\s*\)", "TORCH_IMPL_FUNC"),
        (r"REGISTER_DISPATCH\s*\(\s*(\w+)\s*,", "REGISTER_DISPATCH"),
    ]
    patterns_caffe2 = [
        (r"REGISTER_CUDA_OPERATOR\s*\(\s*(\w+)\s*,", "REGISTER_CUDA_OPERATOR"),
        (r"REGISTER_CUDNN_OPERATOR\s*\(\s*(\w+)\s*,", "REGISTER_CUDNN_OPERATOR"),
        (r"REGISTER_CUDA_GRADIENT_OPERATOR\s*\(\s*(\w+)\s*,", "REGISTER_CUDA_GRADIENT_OPERATOR"),
    ]
    patterns_torch_lib = [
        (r'm\.impl\(\s*"([^"]+)"\s*,', "TORCH_LIBRARY_IMPL"),
        (r'm\.impl\s*\(\s*TORCH_SELECTIVE_CLASS\(\s*"([^"]+)"\s*\)', "TORCH_LIBRARY_IMPL"),
    ]

    test_dirs = {"test", "c10/cuda/test"}

    for d in SEARCH_DIRS:
        for p in sorted(find_cu_files(ROOT, d)):
            rel = str(p.relative_to(ROOT))
            if any(td in rel for td in test_dirs):
                continue

            ops_found = []
            try:
                text = p.read_text(errors="replace")
            except Exception:
                continue

            all_patterns = patterns_aten + patterns_caffe2 + patterns_torch_lib
            for pat, src in all_patterns:
                for m in re.finditer(pat, text):
                    name = m.group(1)
                    ops_found.append(f"{name} ({src})")

            # Deduplicate while preserving order
            seen = set()
            unique_ops = []
            for op in ops_found:
                base = op.split(" (")[0]
                if base not in seen:
                    seen.add(base)
                    unique_ops.append(op)

            if unique_ops:
                cat = classify_path(rel)
                short_rel = rel.replace(str(ROOT) + "/", "")
                ops_str = ", ".join(unique_ops)
                print(f"[{cat}] {os.path.basename(rel)}: {ops_str}")


def main():
    parser = argparse.ArgumentParser(description="PyTorch CUDA Kernel Finder")
    parser.add_argument("keyword", nargs="?", help="搜索关键词")
    parser.add_argument("--dir", help="限定搜索子目录")
    parser.add_argument("--stats", action="store_true", help="按目录统计")
    parser.add_argument("--category", action="store_true", help="按类别分组")
    parser.add_argument("--find", action="store_true", help="按关键词搜索 (需提供 keyword)")
    parser.add_argument("--ops", action="store_true", help="提取算子注册名")

    args = parser.parse_args()

    if args.stats:
        cmd_stats(args)
    elif args.category:
        cmd_category(args)
    elif args.ops:
        cmd_ops(args)
    elif args.find and args.keyword:
        cmd_find(args)
    else:
        cmd_list(args)


if __name__ == "__main__":
    main()
