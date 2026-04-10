# PyTorch CUDA 算子核函数详细报告 (v3)

> 基于 release/2.1 分支，442 个非测试 .cu 文件逐文件扫描。
> 每个 `__global__` 函数 = 一个显式 GPU 核函数；`gpu_kernel()` 调用 = 框架通过 TensorIterator 自动生成的核函数。

## 全局统计

| 指标 | 数值 |
|------|------|
| 扫描文件数 | 442 |
| 有算子/核函数的文件 | 374 |
| 去重显式 `__global__` 核函数 | 740 |
| 框架 `gpu_kernel()` 调用 | 278 |
| Foreach 宏调用 | 26 |
| 注册算子数 (stub/impl_func) | 461 |

### 核函数生成方式分布

| 生成方式 | 文件数 | 说明 |
|----------|--------|------|
| 显式__global__ | 226 | 手写 __global__ CUDA kernel |
| 其他(无直接kernel) | 109 | 外部库(cub/cutlass/thrust)或纯 host |
| 框架生成(gpu_kernel) | 92 | 通过 Loops.cuh 的 gpu_kernel() 自动生成 |
| 混合(显式__global__+框架gpu_kernel) | 10 | 部分手写，部分框架生成 |
| 宏生成(Foreach) | 5 | 通过 FOREACH_* 宏批量生成 |

### 框架生成的核函数说明

`gpu_kernel()` 定义在 `aten/src/ATen/native/cuda/Loops.cuh`，实际 kernel 入口在 `CUDALoops.cuh`：
- `vectorized_elementwise_kernel<N, func_t>` — 向量化逐元素 kernel
- `unrolled_elementwise_kernel<N, func_t>` — 非向量化逐元素 kernel

### Flash Attention 核函数（在头文件中定义）

Flash Attention 的 `__global__` 核函数不在 .cu 文件中，而在头文件 `flash_attn/fmha_*_launch_template.h` 中：
- `fmha_fwd_loop_kernel` (fmha_fwd_launch_template.h:45)
- `fmha_bwd_dot_do_o_kernel` (fmha_bwd_launch_template.h:36)
- `fmha_bwd_dq_dk_dv_loop_kernel` (fmha_bwd_launch_template.h:41)
- `fmha_bwd_q_dk_dv_loop_seqparallel_kernel` (fmha_bwd_launch_template.h:46)

每个 .cu 文件（如 fmha_fwd_hdim32.cu）只是通过模板参数组合实例化这些 kernel。

### Cutlass 核函数（自动生成）

Memory-Efficient Attention 的 cutlassB/cutlassF .cu 文件由 `generate_kernels.py` 脚本自动生成（见文件头注释）。
每个文件包含若干 `fmha_cutlass*` 核函数，按 dtype × alignment × k-dim × SM arch 组合。

---
## ATen核心 (170 文件)

#### `AbsKernel.cu`
- 注册名: abs_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND3`x1

#### `ActivationEluKernel.cu`
- 注册名: elu_stub, elu_backward_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `ActivationGeluKernel.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 4x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x4

#### `ActivationGluKernel.cu`
- 注册名: glu_stub, glu_jvp_stub
- 核函数方式: `混合(显式__global__+框架gpu_kernel)`
- `__global__` 核函数 (1): `glu_backward_kernel`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x3

#### `ActivationHardshrinkKernel.cu`
- 注册名: hardshrink_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x1

#### `ActivationHardsigmoidKernel.cu`
- 注册名: hardsigmoid_stub, hardsigmoid_backward_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `ActivationHardswishKernel.cu`
- 注册名: hardswish_stub, hardswish_backward_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `ActivationHardtanhKernel.cu`
- 注册名: hardtanh_backward_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x1

#### `ActivationLeakyReluKernel.cu`
- 注册名: leaky_relu_stub, leaky_relu_backward_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `ActivationLogSigmoidKernel.cu`
- 注册名: log_sigmoid_backward_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `ActivationMishKernel.cu`
- 注册名: mish_stub, mish_backward_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `ActivationPreluKernel.cu`
- 注册名: prelu_stub, prelu_backward_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `ActivationSiluKernel.cu`
- 注册名: silu_stub, silu_backward_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2`x1, `AT_DISPATCH_FLOATING_TYPES_AND2`x1

#### `ActivationSoftplusKernel.cu`
- 注册名: softplus_stub, softplus_backward_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `ActivationSoftshrinkKernel.cu`
- 注册名: softshrink_stub, shrink_backward_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `ActivationThresholdKernel.cu`
- 注册名: threshold_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND2`x1

#### `AdaptiveAveragePooling.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (5): `adaptive_average_pool, adaptive_average_gradinput, atomic_adaptive_average_gradinput, adaptive_average_pool_nhwc, adaptive_average_gradinput_nhwc`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x4

#### `AdaptiveAveragePooling3d.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `adaptiveaveragepool, adaptiveaveragegradinput, atomicadaptiveaveragegradinput`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x3

#### `AdaptiveMaxPooling2d.cu`
- 注册名: adaptive_max_pool2d_out_cuda, adaptive_max_pool2d_backward_out_cuda
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `adaptivemaxpool, adaptivemaxgradinput, atomicadaptivemaxgradinput`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x4

#### `AdaptiveMaxPooling3d.cu`
- 注册名: adaptive_max_pool3d_out_cuda, adaptive_max_pool3d_backward_out_cuda
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `adaptivemaxpool, adaptivemaxgradinput, atomicadaptivemaxgradinput`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x3

#### `AmpKernels.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `混合(显式__global__+框架gpu_kernel)`
- `__global__` 核函数 (1): `amp_update_scale_cuda_kernel`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND_HALF`x2

#### `AveragePool2d.cu`
- 注册名: avg_pool2d_out_cuda, avg_pool2d_backward_out_cuda
- 核函数方式: `显式__global__`
- `__global__` 核函数 (4): `avg_pool2d_out_cuda_frame, avg_pool2d_out_cuda_frame_nhwc, avg_pool2d_backward_out_cuda_frame, avg_pool2d_backward_out_cuda_frame_nhwc`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `AveragePool3d.cu`
- 注册名: avg_pool3d_out_cuda, avg_pool3d_backward_out_cuda
- 核函数方式: `显式__global__`
- `__global__` 核函数 (4): `avg_pool3d_cuda_update_output, avg_pool3d_single_backward_out_frame_stride1, avg_pool3d_cuda_update_grad_input_atomic, avg_pool3d_cuda_update_grad_input`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x3

#### `BinaryBitwiseOpsKernels.cu`
- 注册名: bitwise_and_stub, bitwise_or_stub, bitwise_xor_stub
- 核函数方式: `其他(无直接kernel)`

#### `BinaryDivFloorKernel.cu`
- 注册名: div_floor_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 3x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_INTEGRAL_TYPES`x1, `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `BinaryDivTrueKernel.cu`
- 注册名: div_true_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2`x2

#### `BinaryDivTruncKernel.cu`
- 注册名: div_trunc_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 3x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_INTEGRAL_TYPES`x1, `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `BinaryGeometricKernels.cu`
- 注册名: atan2_stub, hypot_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `BinaryLogicalOpsKernels.cu`
- 注册名: logical_and_stub, logical_or_stub, logical_xor_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND3`x3

#### `BinaryMiscBackwardOpsKernels.cu`
- 注册名: sigmoid_backward_stub, logit_backward_stub, tanh_backward_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 6x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x3

#### `BinaryMiscOpsKernels.cu`
- 注册名: smooth_l1_stub, huber_stub, mse_stub, xlogy_stub, xlog1py_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 5x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND_HALF`x1, `AT_DISPATCH_FLOATING_TYPES_AND2`x4

#### `BinaryMulKernel.cu`
- 注册名: mul_stub
- 核函数方式: `其他(无直接kernel)`
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3`x1

#### `BinaryRemainderKernel.cu`
- 注册名: remainder_stub, fmod_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 4x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_INTEGRAL_TYPES`x2, `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `BinaryShiftOpsKernels.cu`
- 注册名: lshift_stub, rshift_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_INTEGRAL_TYPES`x2

#### `Bucketization.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `searchsorted_cuda_kernel`
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND2`x2

#### `CompareEQKernel.cu`
- 注册名: eq_stub, ne_stub
- 核函数方式: `其他(无直接kernel)`

#### `CompareKernels.cu`
- 注册名: ge_stub, gt_stub, le_stub, lt_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND3`x1

#### `ComplexKernel.cu`
- 注册名: complex_stub, polar_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND`x1, `AT_DISPATCH_FLOATING_TYPES`x1

#### `Copy.cu`
- 注册名: copy_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 3x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_QINT_TYPES`x1

#### `CopysignKernel.cu`
- 注册名: copysign_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x1

#### `CrossKernel.cu`
- 注册名: cross_stub
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `cross_kernel`
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND`x1

#### `DepthwiseConv2d.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `conv_depthwise2d_forward_kernel, conv_depthwise2d_backward_kernel, conv_depthwise2d_grad_weight_kernel`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x3

#### `DepthwiseConv3d.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `conv_depthwise3d_cuda_kernel`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x3

#### `DilatedMaxPool2d.cu`
- 注册名: max_pool2d_with_indices_out_cuda, max_pool2d_with_indices_backward_out_cuda
- 核函数方式: `显式__global__`
- `__global__` 核函数 (4): `max_pool_forward_nchw, max_pool_forward_nhwc, max_pool_backward_nchw, max_pool_backward_nhwc`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `DilatedMaxPool3d.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `max_pool3d_with_indices_single_out_frame, max_pool3d_with_indices_backward_single_out_frame`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `DistanceKernel.cu`
- 注册名: pdist_forward_stub, pdist_backward_stub, cdist_stub, cdist_backward_stub
- 核函数方式: `显式__global__`
- `__global__` 核函数 (4): `pdist_kernel_cuda_impl, cdist_backward_kernel_cuda_impl, pdist_backward_kernel_cuda_impl, cdist_kernel_cuda_impl`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x4

#### `DistributionBernoulli.cu`
- 注册名: bernoulli_tensor_stub, bernoulli_scalar_stub
- 核函数方式: `其他(无直接kernel)`

#### `DistributionCauchyKernel.cu`
- 注册名: cauchy_stub
- 核函数方式: `其他(无直接kernel)`

#### `DistributionExponentialKernel.cu`
- 注册名: exponential_stub
- 核函数方式: `其他(无直接kernel)`

#### `DistributionGeometricKernel.cu`
- 注册名: geometric_stub
- 核函数方式: `其他(无直接kernel)`

#### `DistributionLogNormalKernel.cu`
- 注册名: log_normal_stub
- 核函数方式: `其他(无直接kernel)`

#### `DistributionNormal.cu`
- 注册名: normal_stub
- 核函数方式: `其他(无直接kernel)`

#### `DistributionRandomKernel.cu`
- 注册名: random_from_to_stub, random_stub, random_full_64_bits_range_stub
- 核函数方式: `其他(无直接kernel)`

#### `DistributionUniform.cu`
- 注册名: uniform_stub
- 核函数方式: `其他(无直接kernel)`

#### `Distributions.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 3x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x4, `AT_DISPATCH_FLOATING_TYPES_AND_HALF`x1, `AT_DISPATCH_FLOATING_TYPES`x1

#### `Dropout.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `Embedding.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `embedding_backward_kernel, renorm_kernel`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x2, `AT_DISPATCH_INDEX_TYPES`x5

#### `EmbeddingBackwardKernel.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (5): `compute_grad_weight_bags, compute_grad_weight, sum_and_scatter, compute_num_of_partial_segments, write_num_of_segments_for_legacy_thrust_path`
- dtype 分发: `AT_DISPATCH_INDEX_TYPES`x3, `AT_DISPATCH_FLOATING_TYPES_AND2`x1

#### `EmbeddingBag.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (4): `EmbeddingBag_updateOutputKernel_max, EmbeddingBag_updateOutputKernel_sum_mean, EmbeddingBag_accGradParametersKernel_max, _embedding_bag_per_sample_weights_backward_kernel`
- dtype 分发: `AT_DISPATCH_INDEX_TYPES`x6, `AT_DISPATCH_FLOATING_TYPES_AND_HALF`x2, `AT_DISPATCH_FLOATING_TYPES_AND2`x1

#### `FillKernel.cu`
- 注册名: fill_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)

#### `FlattenIndicesKernel.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)

#### `ForeachReduceOp.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `lpnorm_cleanup`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `FractionalMaxPool2d.cu`
- 注册名: fractional_max_pool2d_out_cuda, fractional_max_pool2d_backward_cuda
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `fractional_max_pool2d_out_cuda_frame, fractional_max_pool2d_backward_out_cuda_frame`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND_HALF`x2

#### `FractionalMaxPool3d.cu`
- 注册名: fractional_max_pool3d_out_cuda
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `fractional_max_pool3d_out_frame, fractional_max_pool3d_backward_out_frame`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND_HALF`x2

#### `FunctionOfAMatrixUtilsKernel.cu`
- 注册名: _compute_linear_combination_stub
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `_elemwise_kernel`
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3`x1

#### `GcdLcmKernel.cu`
- 注册名: gcd_stub, lcm_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_INTEGRAL_TYPES`x4

#### `GridSampler.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (4): `grid_sampler_2d_kernel, grid_sampler_3d_kernel, grid_sampler_2d_backward_kernel, grid_sampler_3d_backward_kernel`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND_HALF`x4

#### `IGammaKernel.cu`
- 注册名: igamma_stub, igammac_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `IndexKernel.cu`
- 注册名: index_stub, index_fill_stub, index_copy_stub, index_put_stub, put_stub, take_stub, flip_stub
- 核函数方式: `混合(显式__global__+框架gpu_kernel)`
- `__global__` 核函数 (2): `index_elementwise_kernel, masked_scatter_size_check`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND4`x4, `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3`x4, `AT_DISPATCH_INDEX_TYPES`x2

#### `Indexing.cu`
- 注册名: index_add_cuda_out, index_reduce_cuda_out
- 核函数方式: `混合(显式__global__+框架gpu_kernel)`
- `__global__` 核函数 (8): `indexing_backward_kernel, indexing_backward_kernel_stride_1, indexing_backward_kernel_small_stride, indexing_backward_kernel_quantized, indexFuncSmallIndex, indexFuncLargeIndex, indexSelectSmallIndex, indexSelectLargeIndex`
- 框架生成: 5x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND4`x6, `AT_DISPATCH_QINT_TYPES`x3, `AT_DISPATCH_INDEX_TYPES`x9, `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3`x1, `AT_DISPATCH_ALL_TYPES_AND2`x3

#### `Lerp.cu`
- 注册名: lerp_kernel_tensor_weight, lerp_kernel_scalar_weight
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 4x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `LinearAlgebra.cu`
- 注册名: unpack_pivots_stub, addr_stub
- 核函数方式: `混合(显式__global__+框架gpu_kernel)`
- `__global__` 核函数 (1): `_elementwise_kernel`
- 框架生成: 4x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND2`x1

#### `LogAddExpKernel.cu`
- 注册名: logaddexp_stub, logaddexp2_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x1, `AT_DISPATCH_FLOATING_TYPES_AND`x1

#### `Loss.cu`
- 注册名: nll_loss_forward_out_cuda, nll_loss_backward_out_cuda
- 核函数方式: `混合(显式__global__+框架gpu_kernel)`
- `__global__` 核函数 (6): `nll_loss_forward_no_reduce_cuda_kernel, nll_loss_forward_reduce_cuda_kernel_1d, nll_loss_forward_reduce_cuda_kernel_2d, nll_loss_backward_no_reduce_cuda_kernel, nll_loss_backward_reduce_cuda_kernel_1d, nll_loss_backward_reduce_cuda_kernel_2d`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x8, `AT_DISPATCH_SWITCH`x1

#### `LossCTC.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 4x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `MaxMinElementwiseKernel.cu`
- 注册名: maximum_stub, minimum_stub, fmax_stub, fmin_stub
- 核函数方式: `其他(无直接kernel)`
- dtype 分发: `AT_DISPATCH_INTEGRAL_TYPES`x2, `AT_DISPATCH_FLOATING_TYPES_AND2`x4

#### `MaxUnpooling.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (4): `max_unpooling2d_forward_kernel, max_unpooling3d_forward_kernel, max_unpooling2d_backward_kernel, max_unpooling3d_backward_kernel`
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND`x4

#### `MultiLabelMarginCriterion.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `multilabel_margin_loss_forward_kernel, multilabel_margin_loss_backward_kernel`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x5

#### `MultiMarginLoss.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `MultiMarginLoss_forward_kernel, MultiMarginLoss_backward_kernel`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `MultinomialKernel.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `renormRowsL1, sampleMultinomialOnce`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND_HALF`x2

#### `NLLLoss2d.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (5): `nll_loss2d_forward_no_reduce_kernel, nll_loss2d_forward_kernel, nll_loss2d_forward_size_average_kernel, nll_loss2d_backward_no_reduce_kernel, nll_loss2d_backward_kernel`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x4

#### `NaiveConvolutionTranspose2d.cu`
- 注册名: slow_conv_transpose2d_structured_cuda
- 核函数方式: `其他(无直接kernel)`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x3

#### `Nonzero.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `write_indices`
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND4`x1

#### `Normalization.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 7x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x16

#### `PointwiseOpsKernel.cu`
- 注册名: addcdiv_stub, addcmul_stub, smooth_l1_backward_stub, huber_backward_stub, mse_backward_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 7x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND2`x2, `AT_DISPATCH_ALL_TYPES_AND`x1, `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `PowKernel.cu`
- 注册名: pow_tensor_tensor_stub, pow_tensor_scalar_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 11x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND2`x1, `AT_DISPATCH_ALL_TYPES_AND2`x1

#### `RNN.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (4): `lstm_cell_forward, lstm_cell_backward, gru_cell_forward, gru_cell_backward`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND_HALF`x4

#### `RangeFactories.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `elementwise_kernel_with_index`
- dtype 分发: `AT_DISPATCH_INTEGRAL_TYPES`x2, `AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2`x2, `AT_DISPATCH_ALL_TYPES_AND`x1, `AT_DISPATCH_ALL_TYPES_AND2`x1

#### `ReduceArgMaxKernel.cu`
- 注册名: argmax_stub
- 核函数方式: `其他(无直接kernel)`
- dtype 分发: `AT_DISPATCH_ALL_TYPES`x1

#### `ReduceArgMinKernel.cu`
- 注册名: argmin_stub
- 核函数方式: `其他(无直接kernel)`
- dtype 分发: `AT_DISPATCH_ALL_TYPES`x1

#### `ReduceLogicKernel.cu`
- 注册名: and_stub, or_stub
- 核函数方式: `其他(无直接kernel)`
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3`x2

#### `ReduceMaxValuesKernel.cu`
- 注册名: max_values_stub
- 核函数方式: `其他(无直接kernel)`
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND3`x3

#### `ReduceMinValuesKernel.cu`
- 注册名: min_values_stub
- 核函数方式: `其他(无直接kernel)`
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND3`x3

#### `ReduceMomentKernel.cu`
- 注册名: std_var_stub, mean_stub
- 核函数方式: `其他(无直接kernel)`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x1, `AT_DISPATCH_ALL_TYPES_AND_COMPLEX`x1

#### `ReduceSumProdKernel.cu`
- 注册名: sum_stub, nansum_stub, prod_stub
- 核函数方式: `其他(无直接kernel)`
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND2`x2, `AT_DISPATCH_FLOATING_TYPES`x1

#### `ReflectionPad.cu`
- 注册名: reflection_pad1d_out_cuda, reflection_pad1d_backward_out_cuda, reflection_pad3d_out_cuda, reflection_pad3d_backward_out_cuda
- 核函数方式: `显式__global__`
- `__global__` 核函数 (6): `reflection_pad1d_out_kernel, reflection_pad1d_backward_out_kernel, reflection_pad2d_out_kernel, reflection_pad2d_backward_out_kernel, reflection_pad3d_out_kernel, reflection_pad3d_backward_out_kernel`
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND2`x3, `AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2`x3

#### `RenormKernel.cu`
- 注册名: renorm_scale_factor_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x1

#### `Repeat.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `compute_cuda_kernel`
- dtype 分发: `AT_DISPATCH_INDEX_TYPES`x1

#### `ReplicationPadding.cu`
- 注册名: replication_pad1d_out_cuda, replication_pad1d_backward_out_cuda, replication_pad2d_out_cuda, replication_pad3d_out_cuda
- 核函数方式: `显式__global__`
- `__global__` 核函数 (4): `replication_pad_forward_kernel1d, replication_pad_backward_kernel, replication_pad_forward_kernel2d, replication_pad_forward_kernel3d`
- dtype 分发: `AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND1`x3, `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND`x3

#### `RreluWithNoise.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `rrelu_with_noise_cuda_kernel`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x1

#### `ScatterGatherKernel.cu`
- 注册名: gather_stub, scatter_stub, scatter_fill_stub, scatter_add_stub, scatter_reduce_stub, scatter_scalar_reduce_stub, scatter_reduce_two_stub
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `_scatter_gather_elementwise_kernel`
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3`x3, `AT_DISPATCH_ALL_TYPES_AND2`x2

#### `SegmentReduce.cu`
- 注册名: _segment_reduce_lengths_stub, _segment_reduce_offsets_stub
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `post_sum_div_kernel, segment_reduce_forward_kernel, segment_reduce_backward_kernel`
- dtype 分发: `AT_DISPATCH_INDEX_TYPES`x2, `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `Shape.cu`
- 注册名: cat_out_cuda
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `CatArrayBatchedCopy, CatArrayBatchedCopy_aligned16_contig`
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND4`x2

#### `SoftMax.cu`
- 注册名: log_softmax_cuda_out, log_softmax_backward_cuda_out, softmax_cuda_out, softmax_backward_cuda_out
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `cunn_SpatialSoftMaxForward, cunn_SpatialSoftMaxBackward`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x9

#### `SortStable.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `sort_postprocess_kernel, fill_index_and_segment_kernel, fill_reverse_indices_kernel`
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND3`x1

#### `Sorting.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `gatherKthValue, gatherMedian`
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND`x2, `AT_DISPATCH_INDEX_TYPES`x1

#### `SparseBinaryOpIntersectionKernel.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `混合(显式__global__+框架gpu_kernel)`
- `__global__` 核函数 (1): `apply_kernel`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND4`x1

#### `SpectralOps.cu`
- 注册名: fft_fill_with_conjugate_symmetry_stub
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `_fft_conjugate_copy_kernel`

#### `StepKernel.cu`
- 注册名: nextafter_stub, heaviside_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND`x1, `AT_DISPATCH_ALL_TYPES_AND3`x1

#### `SummaryOps.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `kernelHistogram1D`
- dtype 分发: `AT_DISPATCH_INTEGRAL_TYPES`x1, `AT_DISPATCH_ALL_TYPES`x1

#### `TensorCompare.cu`
- 注册名: where_kernel, isposinf_stub, isneginf_stub, clamp_stub, clamp_scalar_stub, clamp_min_scalar_stub, clamp_max_scalar_stub
- 核函数方式: `混合(显式__global__+框架gpu_kernel)`
- `__global__` 核函数 (1): `_assert_async_cuda_kernel`
- 框架生成: 5x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND4`x1, `AT_DISPATCH_FLOATING_TYPES_AND2`x2, `AT_DISPATCH_ALL_TYPES_AND2`x2, `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3`x1

#### `TensorTopK.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (5): `gatherTopK, fill, radixFindKthValues, computeBlockwiseWithinKCounts, computeBlockwiseKthCounts`
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND2`x1

#### `TensorTransformations.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `kernel_pointwise_flip_apply2, flip_cuda_kernel, roll_cuda_kernel`
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND4`x1

#### `TriangularOps.cu`
- 注册名: tril_cuda, triu_cuda
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `triu_tril_kernel`
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND4`x1

#### `UnaryComplexKernels.cu`
- 注册名: angle_stub, conj_physical_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 4x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x1, `AT_DISPATCH_SWITCH`x1

#### `UnaryFractionKernels.cu`
- 注册名: ceil_stub, frac_stub, floor_stub, reciprocal_stub, round_stub, round_decimals_stub, trunc_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 7x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x6, `AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2`x1

#### `UnaryGammaKernels.cu`
- 注册名: digamma_stub, polygamma_stub, lgamma_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 4x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND_HALF`x8

#### `UnaryGeometricAcosKernel.cu`
- 注册名: acos_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x1

#### `UnaryGeometricAcoshKernel.cu`
- 注册名: acosh_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x1

#### `UnaryGeometricAsinKernel.cu`
- 注册名: asin_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x1

#### `UnaryGeometricAsinhKernel.cu`
- 注册名: asinh_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x1

#### `UnaryGeometricAtanKernel.cu`
- 注册名: atan_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x1

#### `UnaryGeometricAtanhKernel.cu`
- 注册名: atanh_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x1

#### `UnaryGeometricCosKernel.cu`
- 注册名: cos_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x1

#### `UnaryGeometricCoshKernel.cu`
- 注册名: cosh_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x1

#### `UnaryGeometricSinKernel.cu`
- 注册名: sin_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x1

#### `UnaryGeometricSinhKernel.cu`
- 注册名: sinh_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x1

#### `UnaryGeometricTanKernel.cu`
- 注册名: tan_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x1

#### `UnaryGeometricTanhKernel.cu`
- 注册名: tanh_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 2x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x1

#### `UnaryLogKernels.cu`
- 注册名: log_stub, log10_stub, log2_stub, log1p_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 7x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x3, `AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2`x1

#### `UnaryOpsKernel.cu`
- 注册名: bitwise_not_stub, exp_stub, expm1_stub, rsqrt_stub, sqrt_stub, nan_to_num_stub, frexp_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 15x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_INTEGRAL_TYPES`x1, `AT_DISPATCH_FLOATING_TYPES_AND2`x4, `AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2`x1, `AT_DISPATCH_ALL_TYPES_AND2`x3, `AT_DISPATCH_FLOATING_TYPES_AND`x1

#### `UnarySignKernels.cu`
- 注册名: logical_not_stub, neg_stub, sign_stub, signbit_stub, sgn_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 8x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3`x2, `AT_DISPATCH_ALL_TYPES_AND2`x2, `AT_DISPATCH_INTEGRAL_TYPES`x1, `AT_DISPATCH_FLOATING_TYPES_AND2`x1

#### `UnarySpecialOpsKernel.cu`
- 注册名: exp2_stub, i0_stub, special_i0e_stub, special_i1_stub, special_i1e_stub, sigmoid_stub, sinc_stub, logit_stub, erf_stub, erfc_stub, erfinv_stub, kaiser_window_stub, special_entr_stub, special_ndtri_stub, special_log_ndtr_stub, special_erfcx_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 18x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND2`x4, `AT_DISPATCH_FLOATING_TYPES_AND2`x13, `AT_DISPATCH_FLOATING_TYPES`x10, `AT_DISPATCH_FLOATING_TYPES_AND_HALF`x2

#### `UnfoldBackwardKernel.cu`
- 注册名: unfold_backward_stub
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `_unfold_backward_elementwise_kernel`
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND3`x1

#### `UniqueCub.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (4): `adjacent_difference_kernel, scatter_kernel, unique_bool_write_inverse_indices, unique_bool_write_output`

#### `UpSampleBicubic2d.cu`
- 注册名: upsample_bicubic2d_out_cuda, upsample_bicubic2d_backward_out_cuda
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `upsample_bicubic2d_out_frame, upsample_bicubic2d_backward_out_frame`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `UpSampleBilinear2d.cu`
- 注册名: upsample_bilinear2d_out_cuda, upsample_bilinear2d_backward_out_cuda, _upsample_bilinear2d_aa_out_cuda, _upsample_bilinear2d_aa_backward_out_cuda, _upsample_bicubic2d_aa_out_cuda, _upsample_bicubic2d_aa_backward_out_cuda
- 核函数方式: `显式__global__`
- `__global__` 核函数 (6): `upsample_bilinear2d_out_frame, upsample_bilinear2d_nhwc_out_frame, upsample_bilinear2d_backward_out_frame, upsample_bilinear2d_backward_nhwc_out_frame, upsample_gen2d_aa_out_frame, upsample_gen2d_aa_backward_out_frame`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x4

#### `UpSampleLinear1d.cu`
- 注册名: upsample_linear1d_out_cuda, upsample_linear1d_backward_out_cuda
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `upsample_linear1d_out_frame, upsample_linear1d_out_frame_backward`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `UpSampleNearest1d.cu`
- 注册名: upsample_nearest1d_out_cuda, _upsample_nearest_exact1d_out_cuda, upsample_nearest1d_backward_out_cuda, _upsample_nearest_exact1d_backward_out_cuda
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `upsample_nearest1d_out_frame, upsample_nearest1d_backward_out_frame`

#### `UpSampleNearest2d.cu`
- 注册名: upsample_nearest2d_out_cuda, _upsample_nearest_exact2d_out_cuda, upsample_nearest2d_backward_out_cuda, _upsample_nearest_exact2d_backward_out_cuda
- 核函数方式: `显式__global__`
- `__global__` 核函数 (4): `upsample_nearest2d_out_frame, upsample_nearest2d_nhwc_out_frame, upsample_nearest2d_backward_out_frame, upsample_nearest2d_backward_nhwc_out_frame`

#### `UpSampleNearest3d.cu`
- 注册名: upsample_nearest3d_out_cuda, _upsample_nearest_exact3d_out_cuda, upsample_nearest3d_backward_out_cuda, _upsample_nearest_exact3d_backward_out_cuda
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `upsample_nearest3d_out_frame, upsample_nearest3d_backward_out_frame`

#### `UpSampleTrilinear3d.cu`
- 注册名: upsample_trilinear3d_out_cuda, upsample_trilinear3d_backward_out_cuda
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `upsample_trilinear3d_out_frame, upsample_trilinear3d_backward_out_frame`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `ValidateCompressedIndicesKernel.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)

#### `ZetaKernel.cu`
- 注册名: zeta_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `airy_ai.cu`
- 注册名: special_airy_ai_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `bessel_j0.cu`
- 注册名: special_bessel_j0_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `bessel_j1.cu`
- 注册名: special_bessel_j1_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `bessel_y0.cu`
- 注册名: special_bessel_y0_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `bessel_y1.cu`
- 注册名: special_bessel_y1_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `chebyshev_polynomial_t.cu`
- 注册名: chebyshev_polynomial_t_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `chebyshev_polynomial_u.cu`
- 注册名: chebyshev_polynomial_u_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `chebyshev_polynomial_v.cu`
- 注册名: chebyshev_polynomial_v_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `chebyshev_polynomial_w.cu`
- 注册名: chebyshev_polynomial_w_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `group_norm_kernel.cu`
- 注册名: GroupNormKernel, GroupNormBackwardKernel
- 核函数方式: `混合(显式__global__+框架gpu_kernel)`
- `__global__` 核函数 (9): `RowwiseMomentsCUDAKernel, ComputeFusedParamsCUDAKernel, Compute1dBackwardFusedParamsCUDAKernel, GammaBeta1dBackwardCUDAKernel1, GammaBeta1dBackwardCUDAKernel2, ComputeInternalGradientsCUDAKernel, ComputeBackwardFusedParamsCUDAKernel, GammaBetaBackwardCUDAKernel1, GammaBetaBackwardCUDAKernel2`
- 框架生成: 11x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `hermite_polynomial_h.cu`
- 注册名: hermite_polynomial_h_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `hermite_polynomial_he.cu`
- 注册名: hermite_polynomial_he_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `laguerre_polynomial_l.cu`
- 注册名: laguerre_polynomial_l_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `layer_norm_kernel.cu`
- 注册名: LayerNormKernel, LayerNormBackwardKernel
- 核函数方式: `显式__global__`
- `__global__` 核函数 (7): `RowwiseMomentsCUDAKernel, LayerNormForwardCUDAKernel, vectorized_layer_norm_kernel, layer_norm_grad_input_kernel, GammaBetaBackwardSimpleCUDAKernel, GammaBetaBackwardCUDAKernel_32x32, GammaBetaBackwardCUDAKernel`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x2

#### `legendre_polynomial_p.cu`
- 注册名: legendre_polynomial_p_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `modified_bessel_i0.cu`
- 注册名: special_modified_bessel_i0_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `modified_bessel_i1.cu`
- 注册名: special_modified_bessel_i1_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `modified_bessel_k0.cu`
- 注册名: special_modified_bessel_k0_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `modified_bessel_k1.cu`
- 注册名: special_modified_bessel_k1_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `scaled_modified_bessel_k0.cu`
- 注册名: special_scaled_modified_bessel_k0_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `scaled_modified_bessel_k1.cu`
- 注册名: special_scaled_modified_bessel_k1_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `shifted_chebyshev_polynomial_t.cu`
- 注册名: shifted_chebyshev_polynomial_t_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `shifted_chebyshev_polynomial_u.cu`
- 注册名: shifted_chebyshev_polynomial_u_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `shifted_chebyshev_polynomial_v.cu`
- 注册名: shifted_chebyshev_polynomial_v_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `shifted_chebyshev_polynomial_w.cu`
- 注册名: shifted_chebyshev_polynomial_w_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

#### `spherical_bessel_j0.cu`
- 注册名: special_spherical_bessel_j0_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x2

---
## Transformer注意力 (48 文件)

#### `attention.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `transform_bias_rescale_qkv_kernel, transform_bias_rescale_qkv_add_padding_kernel, rand_uniform_kernel`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND2`x1

#### `cutlassB_bf16_aligned_k128.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (4): `fmha_cutlassB_bf16_aligned_128x128_k128_seqaligned_sm80, fmha_cutlassB_bf16_aligned_128x128_k128_sm80, fmha_cutlassB_bf16_aligned_64x64_k128_seqaligned_sm80, fmha_cutlassB_bf16_aligned_64x64_k128_sm80`

#### `cutlassB_bf16_aligned_k128_dropout.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `fmha_cutlassB_bf16_aligned_128x128_k128_dropout_sm80, fmha_cutlassB_bf16_aligned_64x64_k128_dropout_sm80`

#### `cutlassB_bf16_aligned_k32.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `fmha_cutlassB_bf16_aligned_64x64_k32_seqaligned_sm80, fmha_cutlassB_bf16_aligned_64x64_k32_sm80`

#### `cutlassB_bf16_aligned_k32_dropout.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `fmha_cutlassB_bf16_aligned_64x64_k32_dropout_sm80`

#### `cutlassB_bf16_aligned_k64.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `fmha_cutlassB_bf16_aligned_64x64_k64_seqaligned_sm80, fmha_cutlassB_bf16_aligned_64x64_k64_sm80`

#### `cutlassB_bf16_aligned_k64_dropout.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `fmha_cutlassB_bf16_aligned_64x64_k64_dropout_sm80`

#### `cutlassB_bf16_aligned_k65536.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `fmha_cutlassB_bf16_aligned_128x64_k65536_sm80, fmha_cutlassB_bf16_aligned_64x64_k65536_sm80`

#### `cutlassB_bf16_aligned_k65536_dropout.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `fmha_cutlassB_bf16_aligned_128x64_k65536_dropout_sm80, fmha_cutlassB_bf16_aligned_64x64_k65536_dropout_sm80`

#### `cutlassB_bf16_aligned_k96.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `fmha_cutlassB_bf16_aligned_128x64_k96_sm80`

#### `cutlassB_f16_aligned_k128.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (11): `fmha_cutlassB_f16_aligned_128x64_k128_seqaligned_sm70, fmha_cutlassB_f16_aligned_128x128_k128_seqaligned_sm80, fmha_cutlassB_f16_aligned_128x64_k128_sm70, fmha_cutlassB_f16_aligned_128x64_k128_sm75, fmha_cutlassB_f16_aligned_128x128_k128_sm80, fmha_cutlassB_f16_aligned_64x64_k128_seqaligned_sm70, fmha_cutlassB_f16_aligned_64x64_k128_seqaligned_sm80, fmha_cutlassB_f16_aligned_64x64_k128_sm50, fmha_cutlassB_f16_aligned_64x64_k128_sm70, fmha_cutlassB_f16_aligned_64x64_k128_sm75, fmha_cutlassB_f16_aligned_64x64_k128_sm80`

#### `cutlassB_f16_aligned_k128_dropout.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (7): `fmha_cutlassB_f16_aligned_128x64_k128_dropout_sm70, fmha_cutlassB_f16_aligned_128x64_k128_dropout_sm75, fmha_cutlassB_f16_aligned_128x128_k128_dropout_sm80, fmha_cutlassB_f16_aligned_64x64_k128_dropout_sm50, fmha_cutlassB_f16_aligned_64x64_k128_dropout_sm70, fmha_cutlassB_f16_aligned_64x64_k128_dropout_sm75, fmha_cutlassB_f16_aligned_64x64_k128_dropout_sm80`

#### `cutlassB_f16_aligned_k32.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (6): `fmha_cutlassB_f16_aligned_64x64_k32_seqaligned_sm70, fmha_cutlassB_f16_aligned_64x64_k32_seqaligned_sm80, fmha_cutlassB_f16_aligned_64x64_k32_sm50, fmha_cutlassB_f16_aligned_64x64_k32_sm70, fmha_cutlassB_f16_aligned_64x64_k32_sm75, fmha_cutlassB_f16_aligned_64x64_k32_sm80`

#### `cutlassB_f16_aligned_k32_dropout.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (4): `fmha_cutlassB_f16_aligned_64x64_k32_dropout_sm50, fmha_cutlassB_f16_aligned_64x64_k32_dropout_sm70, fmha_cutlassB_f16_aligned_64x64_k32_dropout_sm75, fmha_cutlassB_f16_aligned_64x64_k32_dropout_sm80`

#### `cutlassB_f16_aligned_k64.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (6): `fmha_cutlassB_f16_aligned_64x64_k64_seqaligned_sm70, fmha_cutlassB_f16_aligned_64x64_k64_seqaligned_sm80, fmha_cutlassB_f16_aligned_64x64_k64_sm50, fmha_cutlassB_f16_aligned_64x64_k64_sm70, fmha_cutlassB_f16_aligned_64x64_k64_sm75, fmha_cutlassB_f16_aligned_64x64_k64_sm80`

#### `cutlassB_f16_aligned_k64_dropout.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (4): `fmha_cutlassB_f16_aligned_64x64_k64_dropout_sm50, fmha_cutlassB_f16_aligned_64x64_k64_dropout_sm70, fmha_cutlassB_f16_aligned_64x64_k64_dropout_sm75, fmha_cutlassB_f16_aligned_64x64_k64_dropout_sm80`

#### `cutlassB_f16_aligned_k65536.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (7): `fmha_cutlassB_f16_aligned_128x64_k65536_sm70, fmha_cutlassB_f16_aligned_128x64_k65536_sm75, fmha_cutlassB_f16_aligned_128x64_k65536_sm80, fmha_cutlassB_f16_aligned_64x64_k65536_sm50, fmha_cutlassB_f16_aligned_64x64_k65536_sm70, fmha_cutlassB_f16_aligned_64x64_k65536_sm75, fmha_cutlassB_f16_aligned_64x64_k65536_sm80`

#### `cutlassB_f16_aligned_k65536_dropout.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (7): `fmha_cutlassB_f16_aligned_128x64_k65536_dropout_sm70, fmha_cutlassB_f16_aligned_128x64_k65536_dropout_sm75, fmha_cutlassB_f16_aligned_128x64_k65536_dropout_sm80, fmha_cutlassB_f16_aligned_64x64_k65536_dropout_sm50, fmha_cutlassB_f16_aligned_64x64_k65536_dropout_sm70, fmha_cutlassB_f16_aligned_64x64_k65536_dropout_sm75, fmha_cutlassB_f16_aligned_64x64_k65536_dropout_sm80`

#### `cutlassB_f16_aligned_k96.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `fmha_cutlassB_f16_aligned_128x64_k96_sm80`

#### `cutlassB_f16_notaligned_k128.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (5): `fmha_cutlassB_f16_notaligned_128x64_k128_sm70, fmha_cutlassB_f16_notaligned_128x64_k128_sm75, fmha_cutlassB_f16_notaligned_64x64_k128_sm50, fmha_cutlassB_f16_notaligned_64x64_k128_sm70, fmha_cutlassB_f16_notaligned_64x64_k128_sm75`

#### `cutlassB_f16_notaligned_k128_dropout.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (5): `fmha_cutlassB_f16_notaligned_128x64_k128_dropout_sm70, fmha_cutlassB_f16_notaligned_128x64_k128_dropout_sm75, fmha_cutlassB_f16_notaligned_64x64_k128_dropout_sm50, fmha_cutlassB_f16_notaligned_64x64_k128_dropout_sm70, fmha_cutlassB_f16_notaligned_64x64_k128_dropout_sm75`

#### `cutlassB_f16_notaligned_k32.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `fmha_cutlassB_f16_notaligned_64x64_k32_sm50, fmha_cutlassB_f16_notaligned_64x64_k32_sm70, fmha_cutlassB_f16_notaligned_64x64_k32_sm75`

#### `cutlassB_f16_notaligned_k32_dropout.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `fmha_cutlassB_f16_notaligned_64x64_k32_dropout_sm50, fmha_cutlassB_f16_notaligned_64x64_k32_dropout_sm70, fmha_cutlassB_f16_notaligned_64x64_k32_dropout_sm75`

#### `cutlassB_f16_notaligned_k64.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `fmha_cutlassB_f16_notaligned_64x64_k64_sm50, fmha_cutlassB_f16_notaligned_64x64_k64_sm70, fmha_cutlassB_f16_notaligned_64x64_k64_sm75`

#### `cutlassB_f16_notaligned_k64_dropout.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `fmha_cutlassB_f16_notaligned_64x64_k64_dropout_sm50, fmha_cutlassB_f16_notaligned_64x64_k64_dropout_sm70, fmha_cutlassB_f16_notaligned_64x64_k64_dropout_sm75`

#### `cutlassB_f16_notaligned_k65536.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (5): `fmha_cutlassB_f16_notaligned_128x64_k65536_sm70, fmha_cutlassB_f16_notaligned_128x64_k65536_sm75, fmha_cutlassB_f16_notaligned_64x64_k65536_sm50, fmha_cutlassB_f16_notaligned_64x64_k65536_sm70, fmha_cutlassB_f16_notaligned_64x64_k65536_sm75`

#### `cutlassB_f16_notaligned_k65536_dropout.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (5): `fmha_cutlassB_f16_notaligned_128x64_k65536_dropout_sm70, fmha_cutlassB_f16_notaligned_128x64_k65536_dropout_sm75, fmha_cutlassB_f16_notaligned_64x64_k65536_dropout_sm50, fmha_cutlassB_f16_notaligned_64x64_k65536_dropout_sm70, fmha_cutlassB_f16_notaligned_64x64_k65536_dropout_sm75`

#### `cutlassB_f32_aligned_k128.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (5): `fmha_cutlassB_f32_aligned_128x64_k128_sm80, fmha_cutlassB_f32_aligned_64x64_k128_sm50, fmha_cutlassB_f32_aligned_64x64_k128_sm70, fmha_cutlassB_f32_aligned_64x64_k128_sm75, fmha_cutlassB_f32_aligned_64x64_k128_sm80`

#### `cutlassB_f32_aligned_k128_dropout.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (5): `fmha_cutlassB_f32_aligned_128x64_k128_dropout_sm80, fmha_cutlassB_f32_aligned_64x64_k128_dropout_sm50, fmha_cutlassB_f32_aligned_64x64_k128_dropout_sm70, fmha_cutlassB_f32_aligned_64x64_k128_dropout_sm75, fmha_cutlassB_f32_aligned_64x64_k128_dropout_sm80`

#### `cutlassB_f32_aligned_k32.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (4): `fmha_cutlassB_f32_aligned_64x64_k32_sm50, fmha_cutlassB_f32_aligned_64x64_k32_sm70, fmha_cutlassB_f32_aligned_64x64_k32_sm75, fmha_cutlassB_f32_aligned_64x64_k32_sm80`

#### `cutlassB_f32_aligned_k32_dropout.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (4): `fmha_cutlassB_f32_aligned_64x64_k32_dropout_sm50, fmha_cutlassB_f32_aligned_64x64_k32_dropout_sm70, fmha_cutlassB_f32_aligned_64x64_k32_dropout_sm75, fmha_cutlassB_f32_aligned_64x64_k32_dropout_sm80`

#### `cutlassB_f32_aligned_k64.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (4): `fmha_cutlassB_f32_aligned_64x64_k64_sm50, fmha_cutlassB_f32_aligned_64x64_k64_sm70, fmha_cutlassB_f32_aligned_64x64_k64_sm75, fmha_cutlassB_f32_aligned_64x64_k64_sm80`

#### `cutlassB_f32_aligned_k64_dropout.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (4): `fmha_cutlassB_f32_aligned_64x64_k64_dropout_sm50, fmha_cutlassB_f32_aligned_64x64_k64_dropout_sm70, fmha_cutlassB_f32_aligned_64x64_k64_dropout_sm75, fmha_cutlassB_f32_aligned_64x64_k64_dropout_sm80`

#### `cutlassB_f32_aligned_k65536.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (5): `fmha_cutlassB_f32_aligned_128x64_k65536_sm80, fmha_cutlassB_f32_aligned_64x64_k65536_sm50, fmha_cutlassB_f32_aligned_64x64_k65536_sm70, fmha_cutlassB_f32_aligned_64x64_k65536_sm75, fmha_cutlassB_f32_aligned_64x64_k65536_sm80`

#### `cutlassB_f32_aligned_k65536_dropout.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (5): `fmha_cutlassB_f32_aligned_128x64_k65536_dropout_sm80, fmha_cutlassB_f32_aligned_64x64_k65536_dropout_sm50, fmha_cutlassB_f32_aligned_64x64_k65536_dropout_sm70, fmha_cutlassB_f32_aligned_64x64_k65536_dropout_sm75, fmha_cutlassB_f32_aligned_64x64_k65536_dropout_sm80`

#### `cutlassB_f32_notaligned_k128.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `fmha_cutlassB_f32_notaligned_64x64_k128_sm50, fmha_cutlassB_f32_notaligned_64x64_k128_sm70, fmha_cutlassB_f32_notaligned_64x64_k128_sm75`

#### `cutlassB_f32_notaligned_k128_dropout.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `fmha_cutlassB_f32_notaligned_64x64_k128_dropout_sm50, fmha_cutlassB_f32_notaligned_64x64_k128_dropout_sm70, fmha_cutlassB_f32_notaligned_64x64_k128_dropout_sm75`

#### `cutlassB_f32_notaligned_k32.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `fmha_cutlassB_f32_notaligned_64x64_k32_sm50, fmha_cutlassB_f32_notaligned_64x64_k32_sm70, fmha_cutlassB_f32_notaligned_64x64_k32_sm75`

#### `cutlassB_f32_notaligned_k32_dropout.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `fmha_cutlassB_f32_notaligned_64x64_k32_dropout_sm50, fmha_cutlassB_f32_notaligned_64x64_k32_dropout_sm70, fmha_cutlassB_f32_notaligned_64x64_k32_dropout_sm75`

#### `cutlassB_f32_notaligned_k64.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `fmha_cutlassB_f32_notaligned_64x64_k64_sm50, fmha_cutlassB_f32_notaligned_64x64_k64_sm70, fmha_cutlassB_f32_notaligned_64x64_k64_sm75`

#### `cutlassB_f32_notaligned_k64_dropout.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `fmha_cutlassB_f32_notaligned_64x64_k64_dropout_sm50, fmha_cutlassB_f32_notaligned_64x64_k64_dropout_sm70, fmha_cutlassB_f32_notaligned_64x64_k64_dropout_sm75`

#### `cutlassB_f32_notaligned_k65536.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `fmha_cutlassB_f32_notaligned_64x64_k65536_sm50, fmha_cutlassB_f32_notaligned_64x64_k65536_sm70, fmha_cutlassB_f32_notaligned_64x64_k65536_sm75`

#### `cutlassB_f32_notaligned_k65536_dropout.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `fmha_cutlassB_f32_notaligned_64x64_k65536_dropout_sm50, fmha_cutlassB_f32_notaligned_64x64_k65536_dropout_sm70, fmha_cutlassB_f32_notaligned_64x64_k65536_dropout_sm75`

#### `cutlassF_bf16_aligned.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `fmha_cutlassF_bf16_aligned_64x64_rf_sm80, fmha_cutlassF_bf16_aligned_64x128_rf_sm80, fmha_cutlassF_bf16_aligned_32x128_gmem_sm80`

#### `cutlassF_f16_aligned.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (12): `fmha_cutlassF_f16_aligned_64x64_rf_sm50, fmha_cutlassF_f16_aligned_64x64_rf_sm70, fmha_cutlassF_f16_aligned_64x64_rf_sm75, fmha_cutlassF_f16_aligned_64x64_rf_sm80, fmha_cutlassF_f16_aligned_32x128_rf_sm50, fmha_cutlassF_f16_aligned_32x128_rf_sm70, fmha_cutlassF_f16_aligned_32x128_rf_sm75, fmha_cutlassF_f16_aligned_64x128_rf_sm80, fmha_cutlassF_f16_aligned_32x128_gmem_sm50, fmha_cutlassF_f16_aligned_32x128_gmem_sm70, fmha_cutlassF_f16_aligned_32x128_gmem_sm75, fmha_cutlassF_f16_aligned_32x128_gmem_sm80`

#### `cutlassF_f16_notaligned.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (9): `fmha_cutlassF_f16_notaligned_64x64_rf_sm50, fmha_cutlassF_f16_notaligned_64x64_rf_sm70, fmha_cutlassF_f16_notaligned_64x64_rf_sm75, fmha_cutlassF_f16_notaligned_32x128_rf_sm50, fmha_cutlassF_f16_notaligned_32x128_rf_sm70, fmha_cutlassF_f16_notaligned_32x128_rf_sm75, fmha_cutlassF_f16_notaligned_32x128_gmem_sm50, fmha_cutlassF_f16_notaligned_32x128_gmem_sm70, fmha_cutlassF_f16_notaligned_32x128_gmem_sm75`

#### `cutlassF_f32_aligned.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (12): `fmha_cutlassF_f32_aligned_64x64_rf_sm50, fmha_cutlassF_f32_aligned_64x64_rf_sm70, fmha_cutlassF_f32_aligned_64x64_rf_sm75, fmha_cutlassF_f32_aligned_64x64_rf_sm80, fmha_cutlassF_f32_aligned_32x128_rf_sm50, fmha_cutlassF_f32_aligned_32x128_rf_sm70, fmha_cutlassF_f32_aligned_32x128_rf_sm75, fmha_cutlassF_f32_aligned_64x128_rf_sm80, fmha_cutlassF_f32_aligned_32x128_gmem_sm50, fmha_cutlassF_f32_aligned_32x128_gmem_sm70, fmha_cutlassF_f32_aligned_32x128_gmem_sm75, fmha_cutlassF_f32_aligned_32x128_gmem_sm80`

#### `cutlassF_f32_notaligned.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (9): `fmha_cutlassF_f32_notaligned_64x64_rf_sm50, fmha_cutlassF_f32_notaligned_64x64_rf_sm70, fmha_cutlassF_f32_notaligned_64x64_rf_sm75, fmha_cutlassF_f32_notaligned_32x128_rf_sm50, fmha_cutlassF_f32_notaligned_32x128_rf_sm70, fmha_cutlassF_f32_notaligned_32x128_rf_sm75, fmha_cutlassF_f32_notaligned_32x128_gmem_sm50, fmha_cutlassF_f32_notaligned_32x128_gmem_sm70, fmha_cutlassF_f32_notaligned_32x128_gmem_sm75`

---
## 稀疏张量 (3 文件)

#### `SoftMax.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `cuda_sparse_coo_softmax_kernel, cuda_sparse_coo_softmax_backward_kernel`
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES`x4

#### `SparseCUDATensorMath.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `_sparse_sum_backward_cuda_kernel, search_end_matrix_indices_cuda_kernel`
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND4`x2, `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND2`x1, `AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES_AND1`x1, `AT_DISPATCH_FLOATING_AND_COMPLEX_TYPES`x1

#### `SparseCsrTensorMath.cu`
- 注册名: _convert_indices_from_coo_to_csr_structured_cuda, _convert_indices_from_csr_to_coo_structured_cuda
- 核函数方式: `显式__global__`
- `__global__` 核函数 (5): `convert_indices_from_coo_to_csr_cuda_kernel, convert_indices_from_csr_to_coo_cuda_kernel, reduce_sparse_csr_dim0_cuda_kernel, reduce_crow_indices_dim1_cuda_kernel, reduce_sparse_csr_dim1_cuda_kernel`
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND4`x1, `AT_DISPATCH_INDEX_TYPES`x3, `AT_DISPATCH_INTEGRAL_TYPES`x4, `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND2`x2

---
## 量化 (7 文件)

#### `Activation.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_QINT_TYPES`x1

#### `AffineQuantizer.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 6x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_QINT_TYPES`x6

#### `EmbeddingBag.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `embedding_bag_nbits_rowwise_offsets_kernel`
- dtype 分发: `AT_DISPATCH_INDEX_TYPES`x2

#### `FakeQuantizeCore.cu`
- 注册名: fake_quant_tensor_cachemask_stub, fake_quant_tensor_cachemask_tensor_qparams_stub, fake_quant_grad_learnable_tensor_stub, fake_quant_per_channel_cachemask_stub, fake_quant_grad_learnable_channel_stub
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 8x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_FLOATING_TYPES_AND_HALF`x4

#### `FusedObsFakeQuant.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `ChooseQuantizationParamsKernelImpl, MovingAverageMinMax`

#### `IntReprQuant.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_QINT_TYPES`x1

#### `MakePerTensorQuantizedTensor.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `框架生成(gpu_kernel)`
- 框架生成: 1x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)
- dtype 分发: `AT_DISPATCH_QINT_TYPES`x1

---
## NestedTensor (2 文件)

#### `NestedTensorBinaryOps.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `op_dense_esuhm`
- dtype 分发: `AT_DISPATCH_ALL_TYPES_AND2`x1

#### `NestedTensorTransformerFunctions.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (6): `remove_padding_transform0213_2, remove_padding_2, remove_padding, add_padding_1, add_padding_2, add_padding_3`

---
## Caffe2算子 (126 文件)

#### `accumulate_op.cu`
- 注册名: Accumulate
- 核函数方式: `其他(无直接kernel)`

#### `accuracy_op.cu`
- 注册名: Accuracy
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `AccuracyKernel, AccuracyDivideKernel`

#### `acos_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `AcosGradientCUDAKernel`

#### `affine_channel_op.cu`
- 注册名: AffineChannel
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `AffineChannelScaleBiasBackwardCUDAKernel`

#### `alias_with_name.cu`
- 注册名: AliasWithName
- 核函数方式: `其他(无直接kernel)`

#### `arg_ops.cu`
- 注册名: ArgMax, ArgMin
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `ComputeArgCUDAKernel`

#### `asin_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `AsinGradientCUDAKernel`

#### `assert_op.cu`
- 注册名: Assert
- 核函数方式: `其他(无直接kernel)`

#### `async_net_barrier_op.cu`
- 注册名: AsyncNetBarrier
- 核函数方式: `其他(无直接kernel)`

#### `batch_gather_ops.cu`
- 注册名: BatchGather, BatchGatherGradient
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `BatchGatherGradientKernel`

#### `batch_matmul_op.cu`
- 注册名: BatchMatMul
- 核函数方式: `其他(无直接kernel)`

#### `batch_moments_op.cu`
- 注册名: BatchMoments
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `BatchMomentsCUDAKernel, BatchMomentsGradientCUDAKernel`

#### `batch_permutation_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `BatchPermutationKernel`

#### `batch_sparse_to_dense_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `FillInDenseValuesKernel, FillInSparseValuesKernel`

#### `boolean_mask_ops.cu`
- 注册名: BooleanMask, SequenceMask
- 核函数方式: `显式__global__`
- `__global__` 核函数 (4): `BooleanMaskCopyKernel, sequenceMaskKernel, repeatedSequenceMaskKernel, windowMaskKernel`

#### `boolean_unmask_ops.cu`
- 注册名: BooleanUnmask
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `ComputeIndicesKernel, FillValuesKernel`

#### `bucketize_op.cu`
- 注册名: Bucketize
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `BucketizeOpKernel`

#### `cast_op.cu`
- 注册名: Cast
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `CastKernel`

#### `ceil_op.cu`
- 注册名: Ceil
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `CeilKernel`

#### `channel_backprop_stats_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `ChannelBackpropStatsBlockKernel, ChannelBackpropStatsFinalSumsKernel`

#### `channel_shuffle_op.cu`
- 注册名: ChannelShuffle
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `ChannelShuffleNCHWKernel`

#### `channel_stats_op.cu`
- 注册名: ChannelStats
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `ChannelStatsNCHWCUDAKernel, ChannelStatsNHWCCUDAKernel`

#### `channelwise_conv3d_op_cudnn.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `DepthwiseConv3dGPUKernelNCHW, DepthwiseConv3dBackpropFilterGPUKernelNCHW, DepthwiseConv3dBackpropInputGPUKernelNCHW`

#### `clip_op.cu`
- 注册名: Clip, ClipGradient
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `ClipKernel, ClipGradientKernel`

#### `copy_op.cu`
- 注册名: Copy
- 核函数方式: `其他(无直接kernel)`

#### `cosh_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `CoshGradientCUDAKernel`

#### `cosine_embedding_criterion_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `CECKernel, CECGradientKernel`

#### `cross_entropy_op.cu`
- 注册名: LabelCrossEntropy, LabelCrossEntropyGradient, MakeTwoClass, MakeTwoClassGradient, CrossEntropy, CrossEntropyGradient
- 核函数方式: `显式__global__`
- `__global__` 核函数 (8): `LabelCrossEntropyKernel, LabelCrossEntropyGradientKernel, MakeTwoClassKernel, MakeTwoClassGradientKernel, SigmoidCrossEntropyWithLogitsKernel, SigmoidCrossEntropyGradientWithLogitsKernel, WeightedSigmoidCrossEntropyWithLogitsKernel, WeightedSigmoidCrossEntropyGradientWithLogitsKernel`

#### `data_couple_gpu.cu`
- 注册名: DataCouple
- 核函数方式: `其他(无直接kernel)`

#### `deform_conv_op.cu`
- 注册名: DeformConv
- 核函数方式: `混合(显式__global__+框架gpu_kernel)`
- `__global__` 核函数 (3): `deformable_im2col_gpu_kernel, deformable_col2im_gpu_kernel, deformable_col2im_coord_gpu_kernel`
- 框架生成: 3x `gpu_kernel()` → `vectorized_elementwise_kernel`/`unrolled_elementwise_kernel` (CUDALoops.cuh)

#### `depthwise_3x3_conv_op_cudnn.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `DepthwiseConv2dGPUKernelNCHW, DepthwiseConv2dBackpropFilterGPUKernelNCHW, DepthwiseConv2dBackpropInputGPUKernelNCHW`

#### `distance_op.cu`
- 注册名: SquaredL2Distance, SquaredL2DistanceGradient, L1Distance, DotProduct
- 核函数方式: `显式__global__`
- `__global__` 核函数 (5): `SquaredL2DistanceKernel, L1DistanceKernel, L1DistanceGradientKernel, Scale2AxpyScale, DotProductGradientKernel`

#### `dropout_op.cu`
- 注册名: Dropout, DropoutGrad
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `DropoutKernel, DropoutGradientKernel`

#### `elementwise_div_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `ComputeDivAGradientCUDAKernel, ComputeSimpleDivBGradientCUDAKernel, ComputeDivBGradientCUDAKernel`

#### `elementwise_linear_op.cu`
- 注册名: ElementwiseLinear, ElementwiseLinearGradient
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `ElementwiseLinearKernel, ElementwiseLinearGradientKernel`

#### `elementwise_mul_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `ComputeMulGradientCUDAKernel, ComputeMulGradientOuterCUDAKernel`

#### `elementwise_ops.cu`
- 注册名: SumReduceLike
- 核函数方式: `其他(无直接kernel)`

#### `elu_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `EluCUDAKernel, EluGradientCUDAKernel`

#### `enforce_finite_op.cu`
- 注册名: EnforceFinite
- 核函数方式: `其他(无直接kernel)`

#### `ensure_cpu_output_op.cu`
- 注册名: EnsureCPUOutput
- 核函数方式: `其他(无直接kernel)`

#### `erf_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `ErfGradientCUDAKernel`

#### `filler_op.cu`
- 注册名: UniformFill, UniformIntFill, ConstantFill, DiagonalFill, GaussianFill, XavierFill, MSRAFill, RangeFill, LengthsRangeFill
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `FillRangeKernel, FillDiagonalKernel`

#### `find_op.cu`
- 注册名: Find
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `FindKernel`

#### `floor_op.cu`
- 注册名: Floor
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `FloorKernel`

#### `gather_op.cu`
- 注册名: Gather
- 核函数方式: `其他(无直接kernel)`

#### `gelu_op.cu`
- 注册名: Gelu, GeluGradient
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `GeluCUDAKernel, FastGeluCUDAKernel`

#### `generate_proposals_op.cu`
- 注册名: GenerateProposals
- 核函数方式: `显式__global__`
- `__global__` 核函数 (5): `GeneratePreNMSUprightBoxesKernel, GeneratePreNMSRotatedBoxesKernel, WriteUprightBoxesOutput, WriteRotatedBoxesOutput, InitializeDataKernel`

#### `given_tensor_fill_op.cu`
- 注册名: GivenTensorFill, GivenTensorIntFill
- 核函数方式: `其他(无直接kernel)`

#### `glu_op.cu`
- 注册名: Glu
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `glu_kernel`

#### `group_norm_op.cu`
- 注册名: GroupNorm
- 核函数方式: `显式__global__`
- `__global__` 核函数 (7): `ComputeFusedParamsCUDAKernel, GroupNormForwardCUDAKernel, ComputeInternalGradientsNCHWCUDAKernel, ComputeYGradientScaleCUDAKernel, ComputeXScaleAndBiasCUDAKernel, GroupNormBackwardCUDAKernel, GammaBetaBackwardCUDAKernel`

#### `gru_unit_op_gpu.cu`
- 注册名: GRUUnit, GRUUnitGradient
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `GRUUnitKernel, GRUUnitGradientKernel`

#### `half_float_ops.cu`
- 注册名: FloatToHalf, HalfToFloat, Float16UniformFill
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `FloatToHalfKernel, HalfToFloatKernel`

#### `hard_sigmoid_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `HardSigmoidCUDAKernel, HardSigmoidGradientCUDAKernel`

#### `instance_norm_op.cu`
- 注册名: InstanceNorm
- 核函数方式: `显式__global__`
- `__global__` 核函数 (6): `ComputeFusedParamsCUDAKernel, InstanceNormForwardCUDAKernel, ComputeInternalGradientsNCHWCUDAKernel, ComputeFusedParams, InstanceNormBackwardCUDAKernel, GammaBetaBackwardCUDAKernel`

#### `integral_image_op.cu`
- 注册名: IntegralImage
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `RowPassKernel, RowPassGradientKernel, ColPassGradientKernel`

#### `layer_norm_op.cu`
- 注册名: LayerNorm, LayerNormGradient
- 核函数方式: `显式__global__`
- `__global__` 核函数 (5): `ComputeSigmaAndFusedParamsCUDAKernel, LayerNormForwardCUDAKernel, ComputeInternalGradientsCUDAKernel, ComputeFusedParamsCUDAKernel, LayerNormBackwardCUDAKernel`

#### `leaky_relu_op.cu`
- 注册名: LeakyRelu
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `LeakyReluKernel, LeakyReluGradientKernel`

#### `lengths_pad_op.cu`
- 注册名: LengthsPad
- 核函数方式: `其他(无直接kernel)`

#### `lengths_tile_op.cu`
- 注册名: LengthsTile
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `lengthsTileKernel`

#### `local_response_normalization_op.cu`
- 注册名: LRN, LRNGradient
- 核函数方式: `显式__global__`
- `__global__` 核函数 (5): `LRNFillScaleNCHW, LRNFillScaleNHWC, LRNComputeOutput, LRNComputeDiffNCHW, LRNComputeDiffNHWC`

#### `logit_op.cu`
- 注册名: LogitGradient
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `LogitKernel, LogitGradientKernel`

#### `loss_op.cu`
- 注册名: AveragedLoss
- 核函数方式: `其他(无直接kernel)`

#### `lp_pool_op.cu`
- 注册名: LpPool
- 核函数方式: `显式__global__`
- `__global__` 核函数 (4): `LpPoolForwardNCHW, LpPoolForwardNHWC, LpPoolBackwardNCHW, LpPoolBackwardNHWC`

#### `lpnorm_op.cu`
- 注册名: LpNorm, LpNormGradient
- 核函数方式: `其他(无直接kernel)`

#### `lstm_unit_op_gpu.cu`
- 注册名: LSTMUnit
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `LSTMUnitKernel, LSTMUnitGradientKernel`

#### `margin_ranking_criterion_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `MRCKernel, MRCGradientKernel`

#### `max_pool_with_index.cu`
- 注册名: MaxPoolWithIndex, MaxPoolWithIndexGradient
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `MaxPoolForward, MaxPoolBackward`

#### `mean_op.cu`
- 注册名: Mean, MeanGradient
- 核函数方式: `其他(无直接kernel)`

#### `mem_query_op.cu`
- 注册名: GetGPUMemoryUsage
- 核函数方式: `其他(无直接kernel)`

#### `minmax_ops.cu`
- 注册名: Min, MinGradient, Max, MaxGradient
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `SelectGradientCUDAKernel`

#### `mod_op.cu`
- 注册名: Mod
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `ModOpSimpleKernel, ModOpKernel`

#### `moments_op.cu`
- 注册名: Moments, MomentsGradient
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `ComputeMomentsGradientCUDAKernel`

#### `multi_class_accuracy_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `MultiClassAccuracyKernel, MultiClassAccuracyDivideKernel`

#### `normalize_ops.cu`
- 注册名: Normalize, NormalizeL1
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `NormalizeKernel, NormalizeGradientKernel, NormalizeL1Kernel`

#### `one_hot_ops.cu`
- 注册名: OneHot
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `OneHotOpKernel`

#### `pack_segments.cu`
- 注册名: UnpackSegments, PackSegments
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `PackSegmentsKernel, UnpackSegmentsKernel`

#### `pad_op_gpu.cu`
- 注册名: PadImage, PadImageGradient
- 核函数方式: `显式__global__`
- `__global__` 核函数 (12): `PadImageConstNCHW, PadImageReflectNCHW, PadImageEdgeNCHW, PadImageConstNHWC, PadImageReflectNHWC, PadImageEdgeNHWC, PadImageGradientConstNCHW, PadImageGradientReflectNCHW, PadImageGradientEdgeNCHW, PadImageGradientConstNHWC, PadImageGradientReflectNHWC, PadImageGradientEdgeNHWC`

#### `perplexity_op.cu`
- 注册名: Perplexity
- 核函数方式: `其他(无直接kernel)`

#### `piecewise_linear_transform_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `PieceWiseLinearTransformGeneralKernel, PieceWiseLinearTransformBinaryKernel1, PieceWiseLinearTransformBinaryKernel2`

#### `pool_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (28): `AveragePool1DForwardNCHWCUDAKernel, AveragePool1DForwardNHWCCUDAKernel, AveragePool2DForwardNCHWCUDAKernel, AveragePool2DForwardNHWCCUDAKernel, AveragePool3DForwardNCHWCUDAKernel, AveragePool3DForwardNHWCCUDAKernel, GlobalAveragePoolingBackwardNCHWCUDAKernel, GlobalAveragePoolingBackwardNHWCCUDAKernel, AveragePool1DBackwardNCHWCUDAKernel, AveragePool1DBackwardNHWCCUDAKernel, AveragePool2DBackwardNCHWCUDAKernel, AveragePool2DBackwardNHWCCUDAKernel, AveragePool3DBackwardNCHWCUDAKernel, AveragePool3DBackwardNHWCCUDAKernel, MaxPool1DForwardNCHWCUDAKernel, MaxPool1DForwardNHWCCUDAKernel, MaxPool2DForwardNCHWCUDAKernel, MaxPool2DForwardNHWCCUDAKernel, MaxPool3DForwardNCHWCUDAKernel, MaxPool3DForwardNHWCCUDAKernel, GlobalMaxPoolingBackwardNCHWCUDAKernel, GlobalMaxPoolingBackwardNHWCCUDAKernel, MaxPool1DBackwardNCHWCUDAKernel, MaxPool1DBackwardNHWCCUDAKernel, MaxPool2DBackwardNCHWCUDAKernel, MaxPool2DBackwardNHWCCUDAKernel, MaxPool3DBackwardNCHWCUDAKernel, MaxPool3DBackwardNHWCCUDAKernel`

#### `pow_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `PowOpKernel, PowBroadcast2Kernel`

#### `prelu_op.cu`
- 注册名: PRelu, PReluGradient
- 核函数方式: `显式__global__`
- `__global__` 核函数 (7): `PReluKernel, PReluKernelNCHW, PReluGradientKernelNCHW, PReluGradientKernelNHWC, PReluSharedWGradientKernelNCHW, PReluWGradientKernelNCHW, PReluWGradientKernelNHWC`

#### `reduce_front_back_max_ops.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (4): `columnwise_max_kernel, rowwise_max_kernel, columnwise_max_grad_kernel, rowwise_max_grad_kernel`

#### `reduce_front_back_sum_mean_ops.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (4): `columnwise_fill_kernel, rowwise_fill_kernel, rowwise_sum_kernel, columnwise_sum_kernel`

#### `reduce_ops.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `ComputeReduceMinMaxGradientCUDAKernel`

#### `reduction_ops.cu`
- 注册名: SumElements, SumElementsInt, SumSqrElements, RowwiseMax, ColwiseMax
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `rowwise_max_gradient_kernel, colwise_max_gradient_kernel`

#### `relu_n_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `ReluNGradientCUDAKernel`

#### `relu_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `ReluCUDAKernel`

#### `replace_nan_op.cu`
- 注册名: ReplaceNaN
- 核函数方式: `其他(无直接kernel)`

#### `resize_3d_op.cu`
- 注册名: ResizeNearest3D
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `NearestNeighbor3DKernel, NearestNeighbor3DGradientKernel`

#### `resize_op.cu`
- 注册名: ResizeNearest
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `NearestNeighborKernel, NearestNeighborGradientKernel`

#### `reverse_packed_segs_op.cu`
- 注册名: ReversePackedSegs
- 核函数方式: `其他(无直接kernel)`

#### `rmac_regions_op.cu`
- 注册名: RMACRegions
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `NumRMACRegionsKernel, RMACRegionsKernel`

#### `rms_norm_op.cu`
- 注册名: RMSNorm, RMSNormGradient
- 核函数方式: `显式__global__`
- `__global__` 核函数 (5): `RowwiseRMSCUDAKernel, RMSNormForwardCUDAKernel, ComputeInternalGradientsCUDAKernel, RMSNormBackwardCUDAKernel, GammaBetaBackwardCUDAKernel`

#### `roi_align_gradient_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `RoIAlignBackwardFeature`

#### `roi_align_op.cu`
- 注册名: RoIAlign
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `RoIAlignForward`

#### `roi_align_rotated_gradient_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `RoIAlignRotatedBackward`

#### `roi_align_rotated_op.cu`
- 注册名: RoIAlignRotated
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `RoIAlignRotatedForward`

#### `roi_pool_op.cu`
- 注册名: RoIPool, RoIPoolGradient
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `ROIPoolForward, ROIPoolBackward`

#### `scale_blobs_op.cu`
- 注册名: ScaleBlobs
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `ScaleBlobsCUDAKernel, ScaleBlobsCUDAKernelManyTensors, ScaleBlobsCUDAKernelBalanced`

#### `segment_reduction_op_gpu.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (12): `length_sum_kernel, length_sum_gradient_kernel, length_max_kernel, length_weighted_sum_gradient_kernel, length_weighted_sum_with_main_input_gradient_kernel, sparse_length_max_kernel, sparse_length_weighted_sum_kernel, UnsortedSegmentSumKernel, segment_lengths_kernel, sorted_segment_mean_kernel, sorted_segment_mean_gradient_kernel, length_max_gradient_kernel`

#### `selu_op.cu`
- 注册名: Selu, SeluGradient
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `SeluKernel, SeluGradientKernel`

#### `sequence_ops.cu`
- 注册名: AddPadding, RemovePadding, GatherPadding
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `AddPaddingKernel, RemovePaddingKernel, gather_padding_kernel`

#### `sigmoid_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `SigmoidCUDAKernel`

#### `sinh_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `SinhGradientCUDAKernel`

#### `slice_op.cu`
- 注册名: Slice, SliceGradient
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `SliceCopyKernel`

#### `softmax_ops.cu`
- 注册名: SoftmaxWithLoss, Softmax, SoftmaxGradient
- 核函数方式: `显式__global__`
- `__global__` 核函数 (11): `LabelCrossEntropyKernel, LabelCrossEntropyGradientKernel, LabelCrossEntropyGradientKernelWeighted, ProbCrossEntropyKernel, ProbCrossEntropyGradientKernel, SpatialSoftmaxKernel, SpatialCrossEntropyLossKernel, SpatialSoftmaxLossGradientKernel, SoftmaxNormalizeLogsKernel, SoftmaxNormalizeKernel, softmax_gradient_kernel`

#### `softplus_op.cu`
- 注册名: Softplus
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `SoftplusKernel`

#### `softsign_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `SoftsignCUDAKernel`

#### `space_batch_op_gpu.cu`
- 注册名: SpaceToBatch, BatchToSpace
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `SpaceToBatch, BatchToSpace`

#### `sparse_lp_regularizer_op_gpu.cu`
- 注册名: SparseLpRegularizer
- 核函数方式: `其他(无直接kernel)`

#### `sparse_to_dense_op.cu`
- 注册名: SparseToDense
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `SparseToDenseKernel`

#### `spatial_batch_norm_op.cu`
- 注册名: SpatialBN, SpatialBNGradient
- 核函数方式: `其他(无直接kernel)`

#### `spatial_batch_norm_op_cudnn.cu`
- 注册名: SpatialBN, SpatialBNGradient
- 核函数方式: `其他(无直接kernel)`

#### `stump_func_op.cu`
- 注册名: StumpFunc
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `StumpFuncKernel`

#### `summarize_op.cu`
- 注册名: Summarize
- 核函数方式: `其他(无直接kernel)`

#### `swish_op.cu`
- 注册名: SwishGradient
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `SwishCUDAKernel, SwishGradientCUDAKernel`

#### `thresholded_relu_op.cu`
- 注册名: ThresholdedRelu
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `ThresholdedReluKernel`

#### `tile_op.cu`
- 注册名: Tile, TileGradient
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `TileCopyCUDAKernel`

#### `top_k.cu`
- 注册名: TopK, TopKGradient
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `FlattenIndicesCUDAKernel, SetTopKGradientCUDAKernel`

#### `transpose_op.cu`
- 注册名: Transpose
- 核函数方式: `其他(无直接kernel)`

#### `unique_ops.cu`
- 注册名: Unique
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `remap_kernel`

#### `unsafe_coalesce.cu`
- 注册名: UnsafeCoalesce
- 核函数方式: `其他(无直接kernel)`

#### `upsample_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `UpsampleBilinearKernel, UpsampleBilinearGradientKernel`

#### `utility_ops.cu`
- 注册名: Print, Flatten, FlattenToVec, Alias, ResizeLike, Sum, WeightedSum, EnsureDense, NanCheck, ScatterAssign, Size, Range
- 核函数方式: `显式__global__`
- `__global__` 核函数 (5): `NanCheckKernel, AxpySliceKernel, AxpySliceKernel2, scatter_assign_kernel, RangeKernel`

#### `weighted_sample_op.cu`
- 注册名: WeightedSample
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `WeightedSampleKernel`

---
## Caffe2优化器 (10 文件)

#### `adadelta_op_gpu.cu`
- 注册名: Adadelta, SparseAdadelta
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `AdadeltaUpdateKernel, SparseAdadeltaKernel`

#### `adagrad_fused_op_gpu.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (5): `gradient_mean_kernel, sparse_adagrad_fused_length_sum_gradient_kernel, sparse_adagrad_fused_length_weighted_sum_gradient_kernel, linear_index_weight_offsets_dedup_kernel, rowwise_sparse_adagrad_fused_length_sum_gradient_dedup_kernel`

#### `adagrad_op_gpu.cu`
- 注册名: Adagrad, SparseAdagrad
- 核函数方式: `显式__global__`
- `__global__` 核函数 (3): `AdagradUpdate, SparseAdagradKernel, RowWiseSparseAdagradKernel`

#### `adam_op_gpu.cu`
- 注册名: Adam, SparseAdam
- 核函数方式: `显式__global__`
- `__global__` 核函数 (7): `AdamUpdate, AdamCompute, AdamComputeOutputGrad, SparseAdamKernel, SparseAdamOutputGradKernel, RowWiseSparseAdamKernel, RowWiseSparseAdamOutputGradKernel`

#### `fp16_momentum_sgd_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `FP16MomentumSGDKernel, FP16MomentumSGDFP32Kernel`

#### `fp32_momentum_sgd_op.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `FP32MomentumSGDKernel`

#### `lars_op_gpu.cu`
- 注册名: Lars
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `ComputeLearningRateKernel`

#### `momentum_sgd_op_gpu.cu`
- 注册名: MomentumSGD, MomentumSGDUpdate, SparseMomentumSGDUpdate
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `MomentumSGDKernel, SparseMomentumSGDKernel`

#### `rmsprop_op_gpu.cu`
- 注册名: RmsProp
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `RmsPropUpdate`

#### `yellowfin_op_gpu.cu`
- 注册名: YellowFin
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `GetLrMuKernel, MomentumSgdKernel`

---
## Caffe2工具 (5 文件)

#### `broadcast.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `AffineChannelNCHWCUDAKernel, AffineChannelNHWCCUDAKernel`

#### `elementwise.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (4): `SinCosCUDAKernel, AxpyCUDAKernel, AxpbyCUDAKernel, ScaleCUDAKernel`

#### `math_gpu.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (15): `SimpleBinaryOpCUDAKernel, RowwiseBinaryOpCUDAKenel, ColwiseBinaryOpCUDAKenel, BroadcastBinaryOpCUDAKernel, AddStripedBatchKernel, SumKernel, SumConvertKernel, Im2ColNCHWCUDAKernel, Im2ColNHWCCUDAKernel, Col2ImNCHWCUDAKernel, Col2ImNHWCCUDAKernel, Im2ColNdNCHWCUDAKernel, RowwiseReduceKernel, ColwiseReduceKernel, BroadcastCUDAKernel`

#### `reduce.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (7): `RowwiseReduceCUDAKernel, ColwiseReduceCUDAKernel, BothEndsReduceCUDAKernel, ReduceTensorCUDAKernel, ColwiseMomentsCUDAKernel, BothEndsMomentsCUDAKernel, MomentsCUDAKernel`

#### `transpose.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `BatchTranspose2DCUDAKernel, TransposeCUDAKernel`

---
## Caffe2图像 (1 文件)

#### `transform_gpu.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `transform_kernel`

---
## 分布式 (1 文件)

#### `quantization_gpu.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (2): `_float_to_bfloat16_cuda_kernel, _bfloat16_to_float_cuda_kernel`

---
## 基础设施 (1 文件)

#### `Sleep.cu`
- 注册名: (DispatchStub/TORCH_IMPL_FUNC)
- 核函数方式: `显式__global__`
- `__global__` 核函数 (1): `spin_kernel`
