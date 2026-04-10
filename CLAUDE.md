# PyTorch CUDA Kernel Analysis Project

## Project Context
This is a PyTorch repository checked out from `release/2.1` branch, used specifically for analyzing CUDA kernel source code.

## Working Rules
- All analysis output goes to `.analysis/` directory
- Do NOT modify any source code outside `.analysis/`
- When analyzing CUDA kernels, verify all knowledge-based assumptions against actual source code
- Keep reports concise — operator category, name, source path (skip implementation details to save context)

## CUDA Kernel Key Directories (verified)
- `aten/src/ATen/native/cuda/` — Primary ATen native CUDA kernels (~206 files, ~358 unique ops)
- `aten/src/ATen/native/transformers/cuda/` — Transformer/Attention kernels (~55 files, 17 unique ops)
- `aten/src/ATen/native/sparse/cuda/` — Sparse tensor CUDA ops (~6 files, ~17 unique ops)
- `aten/src/ATen/native/quantized/cuda/` — Quantized CUDA ops (~7 files, ~16 unique ops)
- `aten/src/ATen/native/nested/cuda/` — Nested tensor CUDA ops (~3 files, ~4 unique ops)
- `aten/src/ATen/cuda/` — ATen CUDA infrastructure (0 registered ops, utilities only)
- `caffe2/operators/` — Caffe2 operators with CUDA (~141 files, ~243 unique ops)
- `caffe2/sgd/` — Caffe2 SGD optimizer CUDA ops (~10 files, ~24 unique ops)
- `caffe2/utils/math/` — Caffe2 math primitives (0 registered ops)
- `c10/cuda/` — C10 CUDA utilities (all tests)
- `torch/csrc/distributed/c10d/quantization/` — Distributed quantization CUDA (2 ops)

## Total: ~543 unique CUDA operators across ~443 non-test .cu files

## Key Findings (v2 report)
- ATen 文件通常一个文件对应一个或少量相关算子 (如 forward+backward)
- 多算子聚合的典型文件: Normalization.cu (~10 ops), ForeachUnaryOp.cu (~29 ops), IndexKernel.cu (~8 ops)
- Caffe2 使用 REGISTER_CUDA_OPERATOR 宏，文件和算子基本 1:1 或 1:2 (forward+backward)
- Flash/Mem-Eff Attention 的 .cu 文件是同一算子的模板实例化，不是独立算子
- Foreach 系列同名算子在不同文件中是输入类型变体

## Key Infrastructure Headers
- `aten/src/ATen/cuda/CUDAApplyUtils.cuh` — kernel launch macros
- `aten/src/ATen/cuda/Atomic.cuh` — atomic operations
- `aten/src/ATen/cuda/OffsetCalculator.cuh` — offset calculation
- `aten/src/ATen/cuda/TensorInfo.cuh` — tensor indexing

## Tools
- `.analysis/scripts/find_cuda_kernels.py` — Find and categorize CUDA kernels
  - `--stats` — 按类别统计
  - `--find <keyword>` — 按关键词搜索
  - `--category` — 按类别分组
  - `--ops` — 提取算子注册名
- `.analysis/scripts/scan_operator_kernels.py` — Deep scan: __global__ functions, gpu_kernel calls, AT_DISPATCH, Foreach macros
  - Outputs `.analysis/reports/kernel_scan_data.json`
- `.analysis/reports/cuda_kernels_report_v4.md` — **v4 完整报告** (~714行, 438表行, 全部展开无占位符)
  - 11个类别 + 附录，含精确行号和核函数入口名
  - 已通过源码抽查验证 (30+条目全部PASS)
- `.analysis/reports/cuda_kernels_report_v3.md` — v3 详细报告 (逐文件核函数+dtype实例)
- `.analysis/reports/cuda_kernels_report.md` — v1 报告 (仅目录+文件列表)
- `.analysis/reports/cuda_kernels_report_v2.md` — v2 报告 (逐文件算子+实例数统计)
