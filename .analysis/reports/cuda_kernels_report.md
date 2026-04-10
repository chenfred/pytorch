# PyTorch CUDA Kernel 源码结构报告

> 基于 `release/2.1` 分支，共发现 **461 个 `.cu` 文件**

## 一、总体分布

| 模块 | `.cu` 文件数 | 根路径 |
|------|-------------|--------|
| ATen (核心算子) | 295 | `aten/src/ATen/` |
| Caffe2 (旧算子) | 158 | `caffe2/` |
| C10 (基础设施) | 7 | `c10/cuda/` (均为测试) |
| Torch (分布式) | 1 | `torch/csrc/` |

---

## 二、ATen 核心算子 (`aten/src/ATen/native/cuda/`) — 175 个 .cu 文件

这是 PyTorch **最主要的 CUDA kernel 集合**，按功能分类如下：

### 2.1 激活函数 (Activation)
| 算子 | 源文件 |
|------|--------|
| Abs, Elu, Gelu, Glu | `Activation*:Kernel.cu` |
| Hardshrink, Hardsigmoid, Hardswish, Hardtanh | 同上 |
| LeakyReLU, PReLU, SiLU, Mish | 同上 |
| Softplus, Softshrink, Threshold | 同上 |
| LogSigmoid, Sigmoid | 同上 |

### 2.2 池化 (Pooling)
| 算子 | 源文件 |
|------|--------|
| AdaptiveAvgPool1d/2d, AdaptiveAvgPool3d | `AdaptiveAveragePooling*.cu` |
| AdaptiveMaxPool2d, AdaptiveMaxPool3d | `AdaptiveMaxPooling*.cu` |
| AvgPool2d, AvgPool3d | `AveragePool*.cu` |
| MaxPool2d (dilated), MaxPool3d (dilated) | `DilatedMaxPool*.cu` |
| FractionalMaxPool2d, FractionalMaxPool3d | `FractionalMaxPool*.cu` |
| MaxUnpool | `MaxUnpooling.cu` |

### 2.3 卷积 (Convolution)
| 算子 | 源文件 |
|------|--------|
| Conv2d (MM-based) | `ConvolutionMM2d.cu` |
| Depthwise Conv2d, Depthwise Conv3d | `DepthwiseConv*.cu` |
| Naive Conv Transpose2d/3d | `NaiveConvolutionTranspose*.cu` |
| Naive Dilated Conv | `NaiveDilatedConvolution.cu` |

### 2.4 归一化 (Normalization)
| 算子 | 源文件 |
|------|--------|
| LayerNorm | `layer_norm_kernel.cu` |
| GroupNorm | `group_norm_kernel.cu` |
| BatchNorm, InstanceNorm 等 | `Normalization.cu` |

### 2.5 线性代数 / 矩阵运算
| 算子 | 源文件 |
|------|--------|
| 矩阵乘法 (Sparse) | `SparseMM.cu` |
| 线性代数辅助 | `LinearAlgebra.cu` |
| 距离计算 | `DistanceKernel.cu` |

### 2.6 规约 (Reduction)
| 算子 | 源文件 |
|------|--------|
| ArgMax, ArgMin | `ReduceArg*Kernel.cu` |
| Sum, Prod | `ReduceSumProdKernel.cu` |
| Max, Min values | `ReduceMaxValuesKernel.cu`, `ReduceMinValuesKernel.cu` |
| Mean, Variance (Moments) | `ReduceMomentKernel.cu` |
| Norm | `ReduceNormKernel.cu` |
| Logic (All, Any) | `ReduceLogicKernel.cu` |
| AMin, AMax | `ReduceAMinMaxKernel.cu` |
| 通用 Reduce | `Reduce.cu` |

### 2.7 排序 / 查找 (Sorting / Search)
| 算子 | 源文件 |
|------|--------|
| Sort, SortStable | `Sort*.cu` |
| TopK | `TensorTopK.cu` |
| Unique | `Unique.cu`, `UniqueCub.cu` |
| Bucketization | `Bucketization.cu` |
| Mode | `TensorModeKernel.cu` |
| Nonzero | `Nonzero.cu` |

### 2.8 逐元素运算 (Pointwise / Unary / Binary)
| 类别 | 源文件 |
|------|--------|
| 通用 Pointwise | `PointwiseOpsKernel.cu` |
| 一元数学 (sin, cos, tan, log, sqrt...) | `Unary*:Kernel.cu` |
| 一元特殊函数 (Bessel, Chebyshev, Hermite...) | `bessel_*.cu`, `chebyshev_*.cu`, `hermite_*.cu` 等 |
| 二元算术 (add, sub, mul, div...) | `Binary*:Kernel.cu` |
| 幂运算 | `PowKernel.cu` |
| Copysign | `CopysignKernel.cu` |
| Lerp | `Lerp.cu` |
| Step | `StepKernel.cu` |

### 2.9 Scatter / Gather / Indexing
| 算子 | 源文件 |
|------|--------|
| Index (put_/take_) | `IndexKernel.cu` |
| Advanced Indexing | `Indexing.cu` |
| Scatter, Gather | `ScatterGatherKernel.cu` |
| Segment Reduce | `SegmentReduce.cu` |

### 2.10 形状操作 (Shape / Transform)
| 算子 | 源文件 |
|------|--------|
| Reshape, Expand, Repeat | `Shape.cu`, `Repeat.cu` |
| Col2Im, Im2Col | `Col2Im.cu`, `Im2Col.cu` |
| Tensor Transformations | `TensorTransformations.cu` |
| Triangular ops | `TriangularOps.cu` |
| Flatten Indices | `FlattenIndicesKernel.cu` |
| Unfold Backward | `UnfoldBackwardKernel.cu` |

### 2.11 上采样 (Upsampling)
| 算子 | 源文件 |
|------|--------|
| Bilinear2d, Bicubic2d | `UpSample*Bilinear*.cu`, `UpSample*Bicubic*.cu` |
| Nearest1d/2d/3d | `UpSampleNearest*.cu` |
| Linear1d, Trilinear3d | `UpSampleLinear1d.cu`, `UpSampleTrilinear3d.cu` |

### 2.12 Padding
| 算子 | 源文件 |
|------|--------|
| Reflection Pad | `ReflectionPad.cu` |
| Replication Pad | `ReplicationPadding.cu` |

### 2.13 Embedding
| 算子 | 源文件 |
|------|--------|
| Embedding (forward+backward) | `Embedding.cu`, `EmbeddingBackwardKernel.cu` |
| EmbeddingBag | `EmbeddingBag.cu` |

### 2.14 损失函数 (Loss)
| 算子 | 源文件 |
|------|--------|
| NLLLoss | `Loss.cu` |
| NLLLoss2d | `NLLLoss2d.cu` |
| CTC Loss | `LossCTC.cu` |
| MultiLabelMargin, MultiMargin | `MultiLabelMarginCriterion.cu`, `MultiMarginLoss.cu` |

### 2.15 分布采样 (Distribution / Random)
| 算子 | 源文件 |
|------|--------|
| Bernoulli, Cauchy, Exponential | `Distribution*.cu` |
| Geometric, LogNormal, Normal | 同上 |
| Uniform, Random | 同上 |
| Multinomial | `MultinomialKernel.cu` |
| Randperm | `Randperm.cu` |

### 2.16 Dropout
| 算子 | 源文件 |
|------|--------|
| Dropout, FeatureDropout | `Dropout.cu` |
| RReLU with noise | `RreluWithNoise.cu` |

### 2.17 RNN
| 算子 | 源文件 |
|------|--------|
| RNN (LSTM, GRU, RNN cells) | `RNN.cu` |

### 2.18 Fused 优化器
| 算子 | 源文件 |
|------|--------|
| FusedAdam | `FusedAdamKernel.cu`, `fused_adam*_impl.cu` |
| FusedAdamW | `FusedAdamWKernel.cu`, `fused_adamw*_impl.cu` |

### 2.19 Foreach (批量 tensor 运算)
| 算子 | 源文件 |
|------|--------|
| Foreach binary/ternary/unary/reduce/pointwise | `Foreach*.cu` |

### 2.20 其他
| 算子 | 源文件 |
|------|--------|
| Softmax | `SoftMax.cu` |
| CrossEntropy | `CrossKernel.cu` |
| Cumsum, Cumprod | `CumsumKernel.cu`, `CumprodKernel.cu` |
| Cummin, Cummax | `CumminmaxKernel.cu` |
| GridSampler | `GridSampler.cu` |
| Spectral ops (FFT相关) | `SpectralOps.cu` |
| WeightNorm | `WeightNorm.cu` |
| Copy (dtype转换) | `Copy.cu` |
| Fill, Range, Ones, Zeros 等 | `FillKernel.cu`, `RangeFactories.cu` |
| CUDAScalar | `CUDAScalar.cu` |
| AMP kernels | `AmpKernels.cu` |

---

## 三、Transformers 专用 CUDA 算子 (`aten/src/ATen/native/transformers/cuda/`) — 55 个 .cu 文件

### 3.1 Memory-Efficient Attention (cutlass-based)
路径: `mem_eff_attention/kernels/`

基于 NVIDIA cutlass 库的高效注意力实现，按 dtype × alignment × kBlockSize 组合编译：
- **前向**: `cutlassF_{f16,f32,bf16}_{aligned,notaligned}.cu` (5个)
- **反向**: `cutlassB_{f16,f32,bf16}_{aligned,notaligned}_k{32,64,128,65536}.cu` + dropout 变体 (约 46 个)

### 3.2 Flash Attention
路径: `flash_attn/`
- **前向**: `fmha_fwd_hdim{32,64,128}.cu` (3个)
- **反向**: `fmha_bwd_hdim{32,64,128}.cu` (3个)

### 3.3 通用 Attention
- `attention.cu`, `attention_backward.cu`

---

## 四、稀疏张量 CUDA 算子 (`aten/src/ATen/native/sparse/cuda/`) — 6 个 .cu 文件

| 算子 | 源文件 |
|------|--------|
| Sparse Tensor 基础 | `SparseCUDATensor.cu` |
| Sparse 数学运算 | `SparseCUDATensorMath.cu` |
| Sparse 矩阵乘法 | `SparseMatMul.cu` |
| CSR Sparse 运算 | `SparseCsrTensorMath.cu` |
| Semi-Structured Sparsity | `SparseSemiStructuredLinear.cu` |
| Sparse Softmax | `SoftMax.cu` |

---

## 五、量化 CUDA 算子 (`aten/src/ATen/native/quantized/cuda/`) — 7 个 .cu 文件

| 算子 | 源文件 |
|------|--------|
| 量化激活 | `Activation.cu` |
| 仿射量化 | `AffineQuantizer.cu` |
| 量化 EmbeddingBag | `EmbeddingBag.cu` |
| FakeQuantize | `FakeQuantizeCore.cu`, `FusedObsFakeQuant.cu` |
| Int 表示 | `IntReprQuant.cu` |
| PerTensor 量化构造 | `MakePerTensorQuantizedTensor.cu` |

---

## 六、Nested Tensor CUDA 算子 (`aten/src/ATen/native/nested/cuda/`) — 3 个 .cu 文件

| 算子 | 源文件 |
|------|--------|
| 二元运算 | `NestedTensorBinaryOps.cu` |
| 矩阵乘法 | `NestedTensorMatmul.cu` |
| Transformer 函数 | `NestedTensorTransformerFunctions.cu` |

---

## 七、ATen CUDA 基础设施 (`aten/src/ATen/cuda/`) — 6 个 .cu 文件

| 文件 | 用途 |
|------|------|
| `cub.cu` | CUB 库初始化 |
| `cub-RadixSortKeys.cu`, `cub-RadixSortPairs.cu` | 排序原语 |
| `IndexUtils.cu` | 索引工具 |
| `Sleep.cu` | CUDA sleep (调试用) |
| `jiterator.cu` | JIT kernel 编译 |
| `RecordStream.cu` | (在 detail/ 下) 流管理 |

**重要 .cuh 头文件**:
- `CUDAApplyUtils.cuh` — kernel launch 宏
- `Atomic.cuh` — 原子操作
- `TensorInfo.cuh` — tensor 索引
- `OffsetCalculator.cuh` — offset 计算
- `NumericLimits.cuh` — 数值极限
- `IntegerDivider.cuh` — 整数除法优化
- `ScanUtils.cuh` — scan/prefix sum
- `cub.cuh` — CUB 封装

---

## 八、Caffe2 CUDA 算子 (`caffe2/`) — 158 个 .cu 文件

Caffe2 是 PyTorch 的旧运行时，保留了大量算子的 CUDA 实现。

### 8.1 通用算子 (`caffe2/operators/`) — ~140 个
涵盖：激活(relu/sigmoid/tanh...)、归一化(batch_norm/layer_norm/group_norm/instance_norm)、池化、卷积(deform_conv/depthwise)、损失函数、RNN(LSTM/GRU)、ROI(roi_align/roi_pool)、稀疏操作、SGD优化器等。

### 8.2 SGD 优化器 (`caffe2/sgd/`) — 10 个
| 算子 | 源文件 |
|------|--------|
| AdaDelta, AdaGrad (fused+普通), Adam | `adadelta_op_gpu.cu`, `adagrad*_op_gpu.cu`, `adam_op_gpu.cu` |
| Momentum SGD (fp16/fp32) | `fp*_momentum_sgd_op.cu` |
| LARS, RMSProp, YellowFin | `lars_op_gpu.cu`, `rmsprop_op_gpu.cu`, `yellowfin_op_gpu.cu` |

### 8.3 数学工具 (`caffe2/utils/math/`) — 4 个
| 功能 | 源文件 |
|------|--------|
| Broadcast, Elementwise, Reduce, Transpose | `broadcast.cu`, `elementwise.cu`, `reduce.cu`, `transpose.cu` |

### 8.4 其他
- `core/context_gpu.cu` — CUDA context 管理
- `image/transform_gpu.cu` — 图像变换
- `utils/math_gpu.cu` — 数学工具

---

## 九、分布式 CUDA 算子 (`torch/csrc/`) — 1 个 .cu 文件

| 算子 | 源文件 |
|------|--------|
| 量化通信 | `distributed/c10d/quantization/quantization_gpu.cu` |

---

## 十、C10 CUDA 基础设施 (`c10/cuda/`) — 7 个 .cu 文件 (均为测试)

`c10/cuda/test/impl/CUDAAssertionsTest_*.cu` — CUDA 断言机制测试

---

## 附录：快速查找指南

```bash
# 查找特定算子的 CUDA kernel
find aten/src/ATen/native/cuda -name "*Keyword*.cu"

# 统计各目录的 .cu 文件数
find aten/src/ATen/native -name "*.cu" | sed 's|/[^/]*$||' | sort | uniq -c | sort -rn

# 查找特定功能的 kernel (如 softmax)
grep -rl "softmax" aten/src/ATen/native/cuda/*.cu
```
