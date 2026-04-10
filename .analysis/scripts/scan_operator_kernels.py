#!/usr/bin/env python3
"""
Scan PyTorch .cu files to extract per-operator kernel details:
  - Operator registration name (TORCH_IMPL_FUNC / REGISTER_DISPATCH / REGISTER_CUDA_OPERATOR)
  - Explicit __global__ kernel functions
  - Framework-generated kernels (gpu_kernel / gpu_kernel_with_scalars)
  - AT_DISPATCH dtype instance counts
  - Macro-generated operators (Foreach* patterns)

Output: structured JSON for report generation.
"""

import json
import os
import re
import sys
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent.parent

# Dtype dispatch macro patterns and their type counts
DTYPE_MACROS = {
    "AT_DISPATCH_ALL_TYPES": 14,  # byte, char, short, int, long, half, float, double, complex32, complex64, complex128, bool, bfloat16, float16
    "AT_DISPATCH_ALL_TYPES_AND": "variable",  # base 14 + N extra
    "AT_DISPATCH_ALL_TYPES_AND2": 16,  # 14 + 2
    "AT_DISPATCH_ALL_TYPES_AND3": 17,
    "AT_DISPATCH_ALL_TYPES_AND4": 18,
    "AT_DISPATCH_ALL_TYPES_AND5": 19,
    "AT_DISPATCH_ALL_TYPES_AND6": 20,
    "AT_DISPATCH_ALL_TYPES_AND_COMPLEX": 16,
    "AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND": "variable",
    "AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND2": 18,
    "AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3": 19,
    "AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND4": 20,
    "AT_DISPATCH_FLOATING_TYPES": 3,  # float, double, half
    "AT_DISPATCH_FLOATING_TYPES_AND": "variable",
    "AT_DISPATCH_FLOATING_TYPES_AND2": 5,  # float, double, half + 2 extras
    "AT_DISPATCH_FLOATING_TYPES_AND_HALF": 4,  # float, double, half, bfloat16 -> actually 3+half = but HALF is already in FLOATING_TYPES on CUDA
    "AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES": 5,  # float, double, half, complex64, complex128
    "AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND1": 6,
    "AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2": 7,
    "AT_DISPATCH_INTEGRAL_TYPES": 8,  # byte, char, short, int, long, bool + ?
    "AT_DISPATCH_INDEX_TYPES": 3,  # int32, int64, and maybe int16
    "AT_DISPATCH_QINT_TYPES": 3,  # qint8, quint8, qint32
    "AT_DISPATCH_SWITCH": "variable",
}

# Actual dtype counts for common macros
ACTUAL_DTYPE_COUNTS = {
    "AT_DISPATCH_ALL_TYPES": 14,
    "AT_DISPATCH_ALL_TYPES_AND2(kHalf, kBFloat16": 16,
    "AT_DISPATCH_ALL_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16": 16,
    "AT_DISPATCH_ALL_TYPES_AND3(kHalf, kBFloat16, kBool": 17,
    "AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND2(kHalf, kBFloat16": 18,
    "AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3(kHalf, kBFloat16, kBool": 19,
    "AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND4(kHalf, kBFloat16, kComplexHalf, kBool": 20,
    "AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND6": 20,
    "AT_DISPATCH_FLOATING_TYPES": 3,
    "AT_DISPATCH_FLOATING_TYPES_AND2(kHalf, kBFloat16": 5,
    "AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16": 5,
    "AT_DISPATCH_FLOATING_TYPES_AND2(kBFloat16, kHalf": 5,
    "AT_DISPATCH_FLOATING_TYPES_AND_HALF": 4,
    "AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES": 5,
    "AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND1(kHalf": 6,
    "AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2(kHalf, kBFloat16": 7,
    "AT_DISPATCH_INTEGRAL_TYPES": 8,
    "AT_DISPATCH_INDEX_TYPES": 3,
    "AT_DISPATCH_QINT_TYPES": 3,
    "AT_DISPATCH_SWITCH": 1,  # variable, mark as special
}

def extract_global_functions(text):
    """Extract __global__ function names and line numbers."""
    results = []
    lines_list = text.split('\n')

    # Phase 1: handle cutlass-style multi-line __global__ with __launch_bounds__
    # Pattern: __global__ void __launch_bounds__(\n...\n)\n kernel_name(
    skip_lines = set()
    for i in range(len(lines_list)):
        line = lines_list[i].strip()
        if '__global__' in line and '__launch_bounds__' in line:
            # Find the closing ')' then the function name
            # Could be several lines ahead
            depth = 0
            for j in range(i, min(i + 10, len(lines_list))):
                lj = lines_list[j].strip()
                depth += lj.count('(') - lj.count(')')
                if depth <= 0 and j > i:
                    # Next non-empty line should have function name
                    for k in range(j + 1, min(j + 3, len(lines_list))):
                        lk = lines_list[k].strip()
                        m = re.match(r'(\w+)\s*\(', lk)
                        if m:
                            name = m.group(1)
                            if name not in ('kNumThreads', 'kMinBlocksPerSm', '__launch_bounds__'):
                                results.append({"name": name, "line": k + 1})
                                skip_lines.add(k)
                            break
                    break
                elif depth <= 0 and '(' in lines_list[i]:
                    # Single line case: __global__ void __launch_bounds__(...) func_name(
                    m = re.search(r'\)\s*(\w+)\s*\(', line)
                    if m and m.group(1) not in ('kNumThreads', 'kMinBlocksPerSm'):
                        results.append({"name": m.group(1), "line": i + 1})
                        skip_lines.add(i)
                    break

    # Phase 2: standard single-line __global__ patterns
    for i, line in enumerate(lines_list):
        if i in skip_lines:
            continue
        stripped = line.strip()
        if stripped.startswith('//'):
            continue
        # Standard: __global__ void func_name(
        m = re.match(r'(?:template\s*<[^>]*>\s*)?(?:static\s+)?__global__\s+(?:__inline__\s+)?void\s+(\w+)\s*\(', stripped)
        if m:
            name = m.group(1)
            if name not in ('__launch_bounds__',):
                results.append({"name": name, "line": i + 1})
        elif '__global__' in stripped:
            m3 = re.search(r'void\s+(\w+)\s*\(', stripped)
            if m3 and m3.group(1) not in ('__launch_bounds__', 'kNumThreads', 'kMinBlocksPerSm'):
                results.append({"name": m3.group(1), "line": i + 1})

    # Deduplicate by name (keep first occurrence)
    seen = set()
    deduped = []
    for r in results:
        if r["name"] not in seen:
            seen.add(r["name"])
            deduped.append(r)
    return deduped


def extract_gpu_kernel_calls(text):
    """Extract gpu_kernel / gpu_kernel_with_scalars calls."""
    results = []
    for i, line in enumerate(text.split('\n'), 1):
        stripped = line.strip()
        m = re.search(r'(gpu_kernel(?:_with_scalars|_multiple_outputs)?)\s*\(', stripped)
        if m:
            results.append({"call": m.group(1), "line": i})
    return results


def extract_dispatch_calls(text):
    """Extract AT_DISPATCH macro calls and their dtype set sizes."""
    results = []
    for i, line in enumerate(text.split('\n'), 1):
        stripped = line.strip()
        for macro in ["AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND4",
                       "AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3",
                       "AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND2",
                       "AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND",
                       "AT_DISPATCH_ALL_TYPES_AND_COMPLEX",
                       "AT_DISPATCH_ALL_TYPES_AND6",
                       "AT_DISPATCH_ALL_TYPES_AND5",
                       "AT_DISPATCH_ALL_TYPES_AND4",
                       "AT_DISPATCH_ALL_TYPES_AND3",
                       "AT_DISPATCH_ALL_TYPES_AND2",
                       "AT_DISPATCH_ALL_TYPES_AND",
                       "AT_DISPATCH_ALL_TYPES",
                       "AT_DISPATCH_FLOATING_TYPES_AND2",
                       "AT_DISPATCH_FLOATING_TYPES_AND_HALF",
                       "AT_DISPATCH_FLOATING_TYPES_AND",
                       "AT_DISPATCH_FLOATING_TYPES",
                       "AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2",
                       "AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND1",
                       "AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES",
                       "AT_DISPATCH_INTEGRAL_TYPES",
                       "AT_DISPATCH_INDEX_TYPES",
                       "AT_DISPATCH_QINT_TYPES",
                       "AT_DISPATCH_SWITCH"]:
            if macro + '(' in stripped or macro + ' (' in stripped:
                results.append({"macro": macro, "line": i})
                break
    return results


def extract_torch_impl_func(text):
    """Extract TORCH_IMPL_FUNC registrations."""
    results = []
    for i, line in enumerate(text.split('\n'), 1):
        m = re.match(r'\s*TORCH_IMPL_FUNC\s*\(\s*(\w+)\s*\)', line)
        if m:
            results.append({"name": m.group(1), "line": i})
    return results


def extract_register_dispatch(text):
    """Extract REGISTER_DISPATCH calls."""
    results = []
    for i, line in enumerate(text.split('\n'), 1):
        m = re.search(r'REGISTER_DISPATCH\s*\(\s*(\w+)\s*,', line)
        if m:
            results.append({"name": m.group(1), "line": i})
    return results


def extract_register_cuda_operator(text):
    """Extract REGISTER_CUDA_OPERATOR / REGISTER_CUDNN_OPERATOR calls."""
    results = []
    for i, line in enumerate(text.split('\n'), 1):
        m = re.search(r'REGISTER_(?:CUDA|CUDNN|CUDA_GRADIENT)_OPERATOR\s*\(\s*(\w+)\s*,', line)
        if m:
            results.append({"name": m.group(1), "line": i})
    return results


def extract_torch_library_impl(text):
    """Extract TORCH_LIBRARY_IMPL registrations."""
    results = []
    for i, line in enumerate(text.split('\n'), 1):
        m = re.search(r'm\.impl\s*\(\s*"([^"]+)"\s*,', line)
        if m:
            results.append({"name": m.group(1), "line": i})
    return results


def extract_foreach_macros(text):
    """Extract Foreach macro invocations."""
    results = []
    for i, line in enumerate(text.split('\n'), 1):
        m = re.match(r'\s*(FOREACH_\w+)\s*\(', line)
        if m:
            results.append({"macro": m.group(1), "line": i, "text": line.strip()})
    return results


def scan_file(filepath):
    """Scan a single .cu file and return structured results."""
    try:
        text = filepath.read_text(errors="replace")
    except Exception:
        return None

    rel = str(filepath.relative_to(ROOT))
    basename = filepath.name

    result = {
        "file": rel,
        "basename": basename,
        "global_functions": extract_global_functions(text),
        "gpu_kernel_calls": extract_gpu_kernel_calls(text),
        "dispatch_calls": extract_dispatch_calls(text),
        "torch_impl_func": extract_torch_impl_func(text),
        "register_dispatch": extract_register_dispatch(text),
        "register_cuda_operator": extract_register_cuda_operator(text),
        "torch_library_impl": extract_torch_library_impl(text),
        "foreach_macros": extract_foreach_macros(text),
        "has_no_operators_assert": "TORCH_ASSERT_NO_OPERATORS" in text,
    }

    return result


def classify_file(result):
    """Classify file into category."""
    f = result["file"]
    categories = [
        ("native/cuda", "ATen核心"),
        ("transformers/cuda", "Transformer注意力"),
        ("sparse/cuda", "稀疏张量"),
        ("quantized/cuda", "量化"),
        ("nested/cuda", "NestedTensor"),
        ("ATen/cuda", "基础设施"),
        ("c10/cuda", "C10"),
        ("caffe2/operators/rnn", "Caffe2-RNN"),
        ("caffe2/operators", "Caffe2算子"),
        ("caffe2/sgd", "Caffe2优化器"),
        ("caffe2/utils", "Caffe2工具"),
        ("caffe2/core", "Caffe2核心"),
        ("caffe2/image", "Caffe2图像"),
        ("distributed", "分布式"),
    ]
    for key, name in categories:
        if key in f:
            return name
    return "其他"


def get_operator_names(result):
    """Extract operator names from registration patterns."""
    names = []
    for r in result["torch_impl_func"]:
        names.append(("TORCH_IMPL_FUNC", r["name"]))
    for r in result["register_dispatch"]:
        names.append(("REGISTER_DISPATCH", r["name"]))
    for r in result["register_cuda_operator"]:
        names.append(("REGISTER_CUDA_OPERATOR", r["name"]))
    for r in result["torch_library_impl"]:
        names.append(("TORCH_LIBRARY_IMPL", r["name"]))
    return names


def determine_kernel_type(result):
    """Determine if file uses explicit __global__, framework-generated, or both."""
    has_global = len(result["global_functions"]) > 0
    has_gpu_kernel = len(result["gpu_kernel_calls"]) > 0
    has_foreach = len(result["foreach_macros"]) > 0

    if has_foreach:
        return "宏生成(Foreach)"
    elif has_global and has_gpu_kernel:
        return "混合(显式__global__+框架gpu_kernel)"
    elif has_global:
        return "显式__global__"
    elif has_gpu_kernel:
        return "框架生成(gpu_kernel)"
    else:
        return "其他(无直接kernel)"


def main():
    search_dirs = [
        "aten/src/ATen/native/cuda",
        "aten/src/ATen/native/transformers/cuda",
        "aten/src/ATen/native/sparse/cuda",
        "aten/src/ATen/native/quantized/cuda",
        "aten/src/ATen/native/nested/cuda",
        "aten/src/ATen/cuda",
        "caffe2/operators",
        "caffe2/sgd",
        "caffe2/utils",
        "caffe2/core",
        "caffe2/image",
        "torch/csrc",
    ]

    test_patterns = ["/test/", "c10/cuda/test"]

    all_results = []
    for d in search_dirs:
        base = ROOT / d
        if not base.exists():
            continue
        for p in sorted(base.rglob("*.cu")):
            rel = str(p.relative_to(ROOT))
            if any(tp in rel for tp in test_patterns):
                continue
            r = scan_file(p)
            if r:
                all_results.append(r)

    # Output structured results
    print(f"Scanned {len(all_results)} non-test .cu files\n")

    # Group by category
    by_category = defaultdict(list)
    for r in all_results:
        cat = classify_file(r)
        by_category[cat].append(r)

    # Summary stats
    print("=== SUMMARY ===")
    total_globals = 0
    total_gpu_kernels = 0
    total_operators = 0
    total_foreach = 0

    for cat in sorted(by_category.keys()):
        files = by_category[cat]
        n_globals = sum(len(f["global_functions"]) for f in files)
        n_gpu_kernels = sum(len(f["gpu_kernel_calls"]) for f in files)
        n_ops = sum(len(get_operator_names(f)) for f in files)
        n_foreach = sum(len(f["foreach_macros"]) for f in files)
        total_globals += n_globals
        total_gpu_kernels += n_gpu_kernels
        total_operators += n_ops
        total_foreach += n_foreach
        print(f"  {cat}: {len(files)} files, {n_ops} ops, {n_globals} __global__, {n_gpu_kernels} gpu_kernel(), {n_foreach} foreach macros")

    print(f"\n  TOTAL: {total_operators} ops, {total_globals} __global__, {total_gpu_kernels} gpu_kernel(), {total_foreach} foreach")

    # Detailed output as JSON
    json_output = []
    for r in all_results:
        cat = classify_file(r)
        ops = get_operator_names(r)
        ktype = determine_kernel_type(r)
        dispatch_macros = [d["macro"] for d in r["dispatch_calls"]]
        entry = {
            "category": cat,
            "file": r["file"],
            "kernel_type": ktype,
            "operators": [(t, n) for t, n in ops],
            "global_functions": [{"name": g["name"], "line": g["line"]} for g in r["global_functions"]],
            "gpu_kernel_calls": len(r["gpu_kernel_calls"]),
            "dispatch_macros": dispatch_macros,
            "foreach_macros": [{"macro": fm["macro"], "text": fm["text"]} for fm in r["foreach_macros"]],
            "is_infrastructure": r["has_no_operators_assert"] or (not ops and not r["global_functions"] and not r["gpu_kernel_calls"]),
        }
        json_output.append(entry)

    out_path = ROOT / ".analysis" / "reports" / "kernel_scan_data.json"
    with open(out_path, "w") as f:
        json.dump(json_output, f, indent=2, ensure_ascii=False)
    print(f"\nJSON data written to {out_path}")

    # Print detailed per-file listing
    print("\n=== DETAILED PER-FILE ===\n")
    for cat in sorted(by_category.keys()):
        print(f"\n## {cat}")
        for r in sorted(by_category[cat], key=lambda x: x["file"]):
            ktype = determine_kernel_type(r)
            ops = get_operator_names(r)
            op_names = ", ".join(f"{n}" for _, n in ops) if ops else "(无注册算子)"
            globals_str = ", ".join(f'{g["name"]}(L{g["line"]})' for g in r["global_functions"]) or "无"
            gpu_k_count = len(r["gpu_kernel_calls"])
            dispatch_str = ", ".join(r["dispatch_calls"][i]["macro"] for i in range(len(r["dispatch_calls"]))) or "无"

            print(f"  {r['basename']}:")
            print(f"    类型: {ktype}")
            print(f"    算子: [{op_names}]")
            print(f"    __global__: [{globals_str}]")
            print(f"    gpu_kernel调用: {gpu_k_count}")
            print(f"    AT_DISPATCH: [{dispatch_str}]")


if __name__ == "__main__":
    main()
