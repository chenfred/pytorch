# PyTorch CUDA Kernel 算子详细报告 (v2)

> 基于 `release/2.1` 分支，逐文件扫描所有 `.cu` 文件，统计去重后的算子名及其实例数。
> 规则：相同 kernel 名但 scalar_t/模板参数不同 = 1 个算子，统计实例数。测试 kernel 不计入。

---

## 全局统计

| 模块 | .cu 文件 | 去重算子数 | 说明 |
|------|---------|-----------|------|
| ATen native/cuda | 202 | ~220 | 主力算子集 |
| ATen transformers/cuda | 55 | 17 | 注意力算子 (flash + mem_eff + 通用) |
| ATen sparse/cuda | 6 | 17 | 稀疏张量算子 |
| ATen quantized/cuda | 7 | 16 | 量化算子 |
| ATen nested/cuda | 3 | 4 | Nested tensor 算子 |
| ATen cuda (infra) | 5 | 0 | 工具函数，无注册算子 |
| Caffe2 operators | 141 | ~243 | Caffe2 算子 |
| Caffe2 sgd | 10 | ~24 | Caffe2 优化器算子 |
| Caffe2 utils/core/image | 6 | 0 | 数学工具/基础设施，无注册算子 |
| C10 cuda | 7 | 0 | 全部为测试 |
| Distributed | 1 | 2 | 分布式量化通信 |
| **总计** | **~443 (非测试)** | **~543** | |

---

## 一、ATen 核心算子 (`aten/src/ATen/native/cuda/`)

### 1.1 激活函数 — 26 个算子

| 文件 | 算子 | 实例数 |
|------|------|--------|
| AbsKernel.cu | abs | 3 |
| ActivationEluKernel.cu | elu | 2 |
| ActivationGeluKernel.cu | gelu | 4 |
| ActivationGluKernel.cu | glu, glu_backward | 3, 1 |
| ActivationHardshrinkKernel.cu | hardshrink | 2 |
| ActivationHardsigmoidKernel.cu | hardsigmoid | 2 |
| ActivationHardswishKernel.cu | hardswish, hardswish_backward | 1, 1 |
| ActivationHardtanhKernel.cu | hardtanh | 2 |
| ActivationLeakyReluKernel.cu | leaky_relu, leaky_relu_backward | 2, 1 |
| ActivationLogSigmoidKernel.cu | log_sigmoid, log_sigmoid_backward | 2, 1 |
| ActivationMishKernel.cu | mish, mish_backward | 2, 1 |
| ActivationPreluKernel.cu | prelu, prelu_backward | 1, 1 |
| ActivationSiluKernel.cu | silu, silu_backward | 1, 1 |
| ActivationSoftplusKernel.cu | softplus, softplus_backward | 2, 1 |
| ActivationSoftshrinkKernel.cu | softshrink, softshrink_backward | 2, 1 |
| ActivationThresholdKernel.cu | threshold | 1 |
| RreluWithNoise.cu | rrelu_with_noise | 1 |

### 1.2 池化 — 24 个算子

| 文件 | 算子 | 实例数 |
|------|------|--------|
| AdaptiveAveragePooling.cu | adaptive_avg_pool2d, adaptive_avg_pool2d_backward | 2, 2 |
| AdaptiveAveragePooling3d.cu | adaptive_avg_pool3d, adaptive_avg_pool3d_backward | 3, 2 |
| AdaptiveMaxPooling2d.cu | adaptive_max_pool2d, adaptive_max_pool2d_backward | 2, 2 |
| AdaptiveMaxPooling3d.cu | adaptive_max_pool3d, adaptive_max_pool3d_backward | 1, 2 |
| AveragePool2d.cu | avg_pool2d, avg_pool2d_backward | 1, 1 |
| AveragePool3d.cu | avg_pool3d, avg_pool3d_backward | 1, 2 |
| DilatedMaxPool2d.cu | max_pool2d_with_indices, max_pool2d_with_indices_backward | 1, 1 |
| DilatedMaxPool3d.cu | max_pool3d_with_indices, max_pool3d_with_indices_backward | 2, 1 |
| FractionalMaxPool2d.cu | fractional_max_pool2d, fractional_max_pool2d_backward | 1, 1 |
| FractionalMaxPool3d.cu | fractional_max_pool3d, fractional_max_pool3d_backward | 1, 1 |
| MaxUnpooling.cu | max_unpooling2d, max_unpooling3d, max_unpooling2d_backward, max_unpooling3d_backward | 各2 |

### 1.3 卷积 — 7 个算子

| 文件 | 算子 | 实例数 |
|------|------|--------|
| ConvolutionMM2d.cu | slow_conv2d | 3 |
| DepthwiseConv2d.cu | conv_depthwise2d | 3 |
| DepthwiseConv3d.cu | conv_depthwise3d | 3 |
| NaiveConvolutionTranspose2d.cu | slow_conv_transpose2d | 3 |
| NaiveConvolutionTranspose3d.cu | slow_conv_transpose3d | 3 |
| NaiveDilatedConvolution.cu | slow_conv_dilated2d, slow_conv_dilated3d | 各1 |

### 1.4 归一化 — 11 个算子

| 文件 | 算子 | 实例数 |
|------|------|--------|
| Normalization.cu | batch_norm, batch_norm_backward, batch_norm_backward_reduce, batch_norm_backward_elemt, batch_norm_update_stats, instance_norm, instance_norm_backward | 2, 3, 1, 1, 1, 2, 3 |
| layer_norm_kernel.cu | layer_norm, layer_norm_backward | 各2 |
| group_norm_kernel.cu | group_norm, group_norm_backward | 各1 |

### 1.5 线性代数 — 3 个算子

| 文件 | 算子 | 实例数 |
|------|------|--------|
| LinearAlgebra.cu | addmm/addmv/addr/baddbmm/bmm/mm/mv | 1 (共7个线性代数入口共享 DISPATCH) |
| SparseBinaryOpIntersectionKernel.cu | sparse_intersection | 1 |
| SparseMM.cu | _sspaddmm | 1 (stub) |

### 1.6 规约 (Reduction) — 14 个算子

| 文件 | 算子 | 实例数 |
|------|------|--------|
| ReduceAMinMaxKernel.cu | amin, amax | 各1 |
| ReduceArgMaxKernel.cu | argmax | 1 |
| ReduceArgMinKernel.cu | argmin | 1 |
| ReduceLogicKernel.cu | logical_reduce | 2 |
| ReduceMaxValuesKernel.cu | max | 3 |
| ReduceMinValuesKernel.cu | min | 3 |
| ReduceMomentKernel.cu | std/var, mean | 1, 1 |
| ReduceNormKernel.cu | norm | 1 |
| ReduceSumProdKernel.cu | sum, nansum, prod | 1, 2, 1 |
| SegmentReduce.cu | segment_reduce, segment_reduce_backward | 各2 |

### 1.7 排序/查找 — 10 个算子

| 文件 | 算子 | 实例数 |
|------|------|--------|
| Sort.cu | sort | 1 |
| SortStable.cu | sort_stable | 1 |
| Sorting.cu | kthvalue, median | 各2 |
| TensorTopK.cu | topk | 1 |
| Bucketization.cu | searchsorted | 2 |
| TensorModeKernel.cu | mode | 2 |
| Unique.cu | unique, unique_dim | 5 (共) |
| Nonzero.cu | nonzero | 1 |

### 1.8 逐元素运算 (Pointwise/Unary/Binary) — 119 个算子

**二元运算 (15)**

| 文件 | 算子 | 实例数 |
|------|------|--------|
| BinaryBitwiseOpsKernels.cu | bitwise_and, bitwise_or, bitwise_xor | 各1 |
| BinaryDivFloorKernel.cu | div_floor | 3 |
| BinaryDivTrueKernel.cu | div_true | 2 |
| BinaryDivTruncKernel.cu | div_trunc | 3 |
| BinaryGeometricKernels.cu | atan2 | 2 |
| BinaryLogicalOpsKernels.cu | logical_and, logical_or, logical_xor | 各3 |
| BinaryMiscBackwardOpsKernels.cu | sigmoid_backward, tanh_backward | 各3 |
| BinaryMiscOpsKernels.cu | smooth_l1, huber, mse, xlogy, xlog1py | 各1 |
| BinaryMulKernel.cu | mul | 1 |
| BinaryRemainderKernel.cu | remainder, fmod | 各2 |
| BinaryShiftOpsKernels.cu | lshift, rshift | 各1 |
| CopysignKernel.cu | copysign | 1 |
| FillKernel.cu | fill | 1 |
| Lerp.cu | lerp | 6 |
| LogAddExpKernel.cu | logaddexp, logaddexp2 | 各1 |
| MaxMinElementwiseKernel.cu | max_elementwise, minimum, fmax, fmin | 2, 2, 1, 1 |
| PowKernel.cu | pow | 3 |
| StepKernel.cu | nextafter, heaviside | 各1 |

**一元运算 — 三角函数 (12)**

| 文件 | 算子 | 实例数 |
|------|------|--------|
| UnaryGeometricAcosKernel.cu | acos | 3 |
| UnaryGeometricAcoshKernel.cu | acosh | 3 |
| UnaryGeometricAsinKernel.cu | asin | 3 |
| UnaryGeometricAsinhKernel.cu | asinh | 3 |
| UnaryGeometricAtanKernel.cu | atan | 3 |
| UnaryGeometricAtanhKernel.cu | atanh | 3 |
| UnaryGeometricCosKernel.cu | cos | 3 |
| UnaryGeometricCoshKernel.cu | cosh | 3 |
| UnaryGeometricSinKernel.cu | sin | 3 |
| UnaryGeometricSinhKernel.cu | sinh | 3 |
| UnaryGeometricTanKernel.cu | tan | 3 |
| UnaryGeometricTanhKernel.cu | tanh | 3 |

**一元运算 — 其他 (16)**

| 文件 | 算子 | 实例数 |
|------|------|--------|
| UnaryComplexKernels.cu | angle, conj | 3, 1 |
| UnaryFractionKernels.cu | frac, floor, floor_backward, ceil, ceil_backward, trunc | 1, 1, 1, 1, 1, 1 |
| UnaryGammaKernels.cu | digamma, trigamma, polygamma, lgamma | 2, 2, 2, 2 |
| UnaryLogKernels.cu | log, log10, log1p, log2 | 3, 3, 1, 3 |
| UnaryOpsKernel.cu | bitwise_not, exp, exp2, rsqrt, sqrt, clamp, clamp_min, clamp_max, nan_to_num, special_erf/erfc/erfinv/erfcx | 各1-3 |
| UnarySignKernels.cu | logical_not, neg, sign, signbit, sgn | 2, 3, 1, 2, 2 |
| UnarySpecialOpsKernel.cu | expit/sigmoid, logit, ndtri, log_ndtr, erf, erfc, erfinv, erfcx, i0, i0e, i1, i1e, kaiser_window, entr | 各2-3 |
| ComplexKernel.cu | complex, polar | 各1 |
| IGammaKernel.cu | igamma, igammac | 各1 |
| ZetaKernel.cu | zeta | 2 |
| GcdLcmKernel.cu | gcd, lcm | 各2 |

**特殊函数多项式 (24 个算子，每个 2 实例)**

airy_ai, bessel_j0, bessel_j1, bessel_y0, bessel_y1, chebyshev_polynomial_t/u/v/w, hermite_polynomial_h/he, laguerre_polynomial_l, legendre_polynomial_p, modified_bessel_i0/i1/k0/k1, scaled_modified_bessel_k0/k1, shifted_chebyshev_polynomial_t/u/v/w, spherical_bessel_j0

**其他逐元素 (7)**

| 文件 | 算子 | 实例数 |
|------|------|--------|
| CumminmaxKernel.cu | cummax, cummin | 各1 |
| CumprodKernel.cu | cumprod | 1 |
| CumsumKernel.cu | cumsum | 1 |
| RenormKernel.cu | renorm | 1 |
| LogcumsumexpKernel.cu | logcumsumexp | 2 |
| WeightNorm.cu | weight_norm | 4 |
| DistanceKernel.cu | cdist, pdist, pdist_backward, cdist_backward | 各1 |

**通用 Pointwise (1)**

| 文件 | 算子 | 实例数 |
|------|------|--------|
| PointwiseOpsKernel.cu | addcmul, addcdiv, smooth_l1_backward, huber_backward, mse_backward | 3, 3, 1, 1, 1 |

**比较运算 (2)**

| 文件 | 算子 | 实例数 |
|------|------|--------|
| CompareEQKernel.cu | eq/ne | 1 |
| CompareKernels.cu | lt/le/gt/ge | 1 |

### 1.9 Scatter/Gather/Indexing — 12 个算子

| 文件 | 算子 | 实例数 |
|------|------|--------|
| IndexKernel.cu | index, index_fill, index_copy, index_put, put, take, masked_scatter, flip | 1, 1, 1, 2, 1, 1, 1, 2 |
| Indexing.cu | index_put\_, index_add, index_reduce, index_select | 3, 2, 2, 多 |
| ScatterGatherKernel.cu | scatter, scatter\_, gather, scatter_add | 各2 |
| Nonzero.cu | nonzero | 1 |

### 1.10 形状/变换 — 14 个算子

| 文件 | 算子 | 实例数 |
|------|------|--------|
| Shape.cu | cat | 2 |
| Repeat.cu | repeat | 1 |
| Col2Im.cu | col2im | 1 |
| Im2Col.cu | im2col | 1 |
| TensorTransformations.cu | flip, roll | 各1 |
| TriangularOps.cu | tril, triu | 各1 |
| UnfoldBackwardKernel.cu | unfold_backward | 1 |
| Copy.cu | copy\_, neg_conj | 2, 1 |
| RangeFactories.cu | linspace, logspace, range, arange | 2, 2, 1, 1 |
| TensorFactories.cu | tril_indices, triu_indices | 各1 |
| Randperm.cu | randperm | 2 |
| CUDAScalar.cu | _local_scalar_dense | 1 |

### 1.11 上采样 — 16 个算子

| 文件 | 算子 | 实例数 |
|------|------|--------|
| UpSampleBicubic2d.cu | upsample_bicubic2d, upsample_bicubic2d_backward | 各1 |
| UpSampleBilinear2d.cu | upsample_bilinear2d, upsample_bilinear2d_backward, _upsample_bilinear2d_aa, _upsample_bilinear2d_aa_backward, _upsample_bicubic2d_aa, _upsample_bicubic2d_aa_backward | 各1 |
| UpSampleLinear1d.cu | upsample_linear1d, upsample_linear1d_backward | 各1 |
| UpSampleNearest1d.cu | upsample_nearest1d, _upsample_nearest_exact1d, upsample_nearest1d_backward, _upsample_nearest_exact1d_backward | 各1 |
| UpSampleNearest2d.cu | upsample_nearest2d, _upsample_nearest_exact2d, upsample_nearest2d_backward, _upsample_nearest_exact2d_backward | 2, 1, 2, 1 |
| UpSampleNearest3d.cu | upsample_nearest3d, _upsample_nearest_exact3d, upsample_nearest3d_backward, _upsample_nearest_exact3d_backward | 各1 |
| UpSampleTrilinear3d.cu | upsample_trilinear3d, upsample_trilinear3d_backward | 各1 |

### 1.12 Padding — 12 个算子

| 文件 | 算子 | 实例数 |
|------|------|--------|
| ReflectionPad.cu | reflection_pad1d, reflection_pad1d_backward, reflection_pad2d, reflection_pad2d_backward, reflection_pad3d, reflection_pad3d_backward | 各1 |
| ReplicationPadding.cu | replication_pad1d, replication_pad1d_backward, replication_pad2d, replication_pad2d_backward, replication_pad3d, replication_pad3d_backward | 各1 |

### 1.13 Embedding — 7 个算子

| 文件 | 算子 | 实例数 |
|------|------|--------|
| Embedding.cu | embedding, embedding_dense_backward, embedding_renorm | 1, 4, 2 |
| EmbeddingBackwardKernel.cu | embedding_backward | 4 |
| EmbeddingBag.cu | embedding_bag, embedding_bag_backward_sum_avg, embedding_bag_backward_max, _embedding_bag_per_sample_weights_backward | 2, 3, 2, 2 |

### 1.14 损失函数 — 10 个算子

| 文件 | 算子 | 实例数 |
|------|------|--------|
| Loss.cu | binary_cross_entropy, binary_cross_entropy_backward, nll_loss_forward, nll_loss_backward | 1, 1, 3, 3 |
| LossCTC.cu | ctc_loss, ctc_loss_backward | 各1 |
| MultiLabelMarginCriterion.cu | multilabel_margin_loss_forward, multilabel_margin_loss_backward | 各3 |
| MultiMarginLoss.cu | multi_margin_loss_forward, multi_margin_loss_backward | 各1 |
| NLLLoss2d.cu | nll_loss2d_forward, nll_loss2d_backward | 各2 |
| SummaryOps.cu | bincount, histc | 各1 |

### 1.15 分布采样 — 12 个算子

| 文件 | 算子 | 实例数 |
|------|------|--------|
| DistributionBernoulli.cu | bernoulli (tensor + scalar) | 2 |
| DistributionCauchyKernel.cu | cauchy | 1 |
| DistributionExponentialKernel.cu | exponential | 1 |
| DistributionGeometricKernel.cu | geometric | 1 |
| DistributionLogNormalKernel.cu | log_normal | 1 |
| DistributionNormal.cu | normal | 1 |
| DistributionRandomKernel.cu | random_from_to, random, random_full_64_bits_range | 各1 |
| DistributionUniform.cu | uniform | 1 |
| Distributions.cu | poisson, binomial, gamma, _standard_gamma_grad, _dirichlet_grad | 各1 |
| MultinomialKernel.cu | multinomial | 1 |

### 1.16 Dropout — 2 个算子

| 文件 | 算子 | 实例数 |
|------|------|--------|
| Dropout.cu | dropout, masked_scale | 1, 1 |

### 1.17 RNN — 4 个算子

| 文件 | 算子 | 实例数 |
|------|------|--------|
| RNN.cu | _thnn_fused_lstm_cell, _thnn_fused_lstm_cell_backward, _thnn_fused_gru_cell, _thnn_fused_gru_cell_backward | 各1 |

### 1.18 Fused 优化器 — 6 个算子

| 文件 | 算子 | 实例数 |
|------|------|--------|
| FusedAdamKernel.cu | _fused_adam | 2 |
| FusedAdamWKernel.cu | _fused_adamw | 2 |
| fused_adam_impl.cu | _fused_adam_impl | 2 |
| fused_adam_amsgrad_impl.cu | _fused_adam_amsgrad_impl | 2 |
| fused_adamw_impl.cu | _fused_adamw_impl | 2 |
| fused_adamw_amsgrad_impl.cu | _fused_adamw_amsgrad_impl | 2 |

### 1.19 Foreach (批量 tensor 运算) — 39 个算子

| 文件 | 算子 | 实例数 |
|------|------|--------|
| ForeachBinaryOpList.cu | _foreach_add/sub/mul/div/pow/clamp_max/clamp_min/copy (List版) | 8 |
| ForeachBinaryOpScalar.cu | _foreach_add/sub/mul/div/pow/clamp_max/clamp_min (Scalar版) | 7 |
| ForeachBinaryOpScalarList.cu | _foreach_add/sub/mul/div/pow (ScalarList版) | 5 |
| ForeachBinaryOpScalarTensor.cu | _foreach_add (ScalarTensor版) | 1 |
| ForeachPointwiseOp.cu | _foreach_addcmul, _foreach_addcdiv (各3变体) | 2 |
| ForeachReduceOp.cu | _foreach_norm | 1 |
| ForeachTernaryOp.cu | _foreach_lerp | 1 |
| ForeachUnaryOp.cu | _foreach_abs/acos/asin/atan/ceil/cos/cosh/erf/erfc/exp/expm1/floor/frac/lgamma/log/log10/log1p/log2/neg/reciprocal/round/sigmoid/sign/sin/sinh/sqrt/tan/tanh/trunc/zero/lerp | ~29 |

> 注：Foreach 算子中同名算子在不同文件中是同一算子的不同输入类型变体。去重后独立算子名约 **39 个**。

### 1.20 其他 — 8 个算子

| 文件 | 算子 | 实例数 |
|------|------|--------|
| SoftMax.cu | softmax, softmax_backward, log_softmax, log_softmax_backward | 各2 |
| GridSampler.cu | grid_sampler_2d, grid_sampler_3d, grid_sampler_2d_backward, grid_sampler_3d_backward | 各1 |
| SpectralOps.cu | _fft_fill_with_conjugate_symmetry | 1 |
| AmpKernels.cu | _amp_non_finite_check_and_unscale, _amp_update_scale | 1, 1 |
| TensorCompare.cu | where, isposinf, isneginf, clamp, _assert_async | 1, 1, 1, 2, 1 |

### 1.21 基础设施文件 (无注册算子)

Reduce.cu, SortImpl.cu, LegacyThrustHelpers.cu, RecordStream.cu, FlattenIndicesKernel.cu, ValidateCompressedIndicesKernel.cu, FunctionOfAMatrixUtilsKernel.cu

---

## 二、Transformer 注意力算子 (`aten/src/ATen/native/transformers/cuda/`)

### 2.1 通用注意力入口 (2 个文件, 13 个算子)

| 文件 | 算子 | 实例数 |
|------|------|--------|
| attention.cu | transform_bias_rescale_qkv | 2 (Half+BFloat16) |
| | native_multi_head_attention | 1 |
| | _scaled_dot_product_flash_attention | 1 |
| | _scaled_dot_product_efficient_attention | 1 |
| | _fused_sdp_choice | 1 |
| | _flash_attention_forward | 1 |
| | _efficient_attention_forward | 1 |
| | triton_scaled_dot_attention | 1 |
| | _fill_mem_eff_dropout_mask\_ | 1 |
| attention_backward.cu | _flash_attention_backward | 1 |
| | _efficient_attention_backward | 1 |
| | _scaled_dot_product_flash_attention_backward | 1 |
| | _scaled_dot_product_efficient_attention_backward | 1 |

### 2.2 Flash Attention (6 个文件, 2 个算子)

| 算子 | 文件 | 实例数 |
|------|------|--------|
| flash_attention_forward | fmha_fwd_hdim{32,64,128}.cu | 4+4+2 = 10 (FP16_SWITCH × seqlen_k 模板组合) |
| flash_attention_backward | fmha_bwd_hdim{32,64,128}.cu | 4+8+2 = 14 (FP16_SWITCH × seqlen_k × SM arch 组合) |

### 2.3 Memory-Efficient Attention (45 个文件, 2 个算子)

| 算子 | 文件 | 实例数 |
|------|------|--------|
| mem_eff_attention_forward | cutlassF_*.cu (5 个文件) | ~45 (dtype × alignment × SM arch × kernel config) |
| mem_eff_attention_backward | cutlassB_*.cu (40 个文件) | ~162 (dtype × alignment × k-dim × dropout × SM arch) |

---

## 三、稀疏张量算子 (`aten/src/ATen/native/sparse/cuda/`) — 17 个算子

| 文件 | 算子 | 实例数 |
|------|------|--------|
| SparseCUDATensor.cu | _coalesce_sparse | 1 |
| SparseCUDATensorMath.cu | s_addmm_out_sparse_dense (addmm) | 1 |
| | hspmm_sparse | 1 |
| | add_out_dense_sparse | 2 |
| | add_out_sparse | 1 |
| | mul_out_sparse | 1 |
| | _sparse_sum_backward | 1 |
| | bmm_sparse | 1 |
| SparseCsrTensorMath.cu | _convert_indices_from_coo_to_csr (int32/int64) | 2 |
| | _convert_indices_from_csr_to_coo (int32/int64) | 2 |
| | add_out_dense_sparse_csr | 1 |
| | add_out_sparse_csr | 1 |
| | _sparse_csr_sum | 1 |
| | _sparse_csr_prod | 1 |
| SoftMax.cu | softmax_sparse, log_softmax_sparse, softmax_backward_sparse, log_softmax_backward_sparse | 各1 |
| SparseMatMul.cu | sparse_sparse_matmul | 1 |
| SparseSemiStructuredLinear.cu | _sparse_semi_structured_linear, _to_sparse_semi_structured | 各1 |

---

## 四、量化算子 (`aten/src/ATen/native/quantized/cuda/`) — 16 个算子

| 文件 | 算子 | 实例数 |
|------|------|--------|
| Activation.cu | relu_quantized | 1 (qint8/quint8/qint32) |
| AffineQuantizer.cu | quantize_tensor_per_tensor_affine, dequantize_tensor_per_tensor_affine, quantize_tensor_per_channel_affine, dequantize_tensor_per_channel_affine, quantize_tensor_per_channel_float_qparams, dequantize_tensor_per_channel_float_qparams | 各1 |
| EmbeddingBag.cu | embedding_bag_byte_rowwise_offsets, embedding_bag_4bit_rowwise_offsets | 各1 |
| FakeQuantizeCore.cu | fake_quantize_per_tensor_affine_cachemask, fake_quantize_per_tensor_affine_cachemask_tensor_qparams, _fake_quantize_grad_learnable_per_tensor, fake_quantize_per_channel_affine_cachemask, _fake_quantize_grad_learnable_per_channel | 各1 |
| FusedObsFakeQuant.cu | fused_moving_avg_obs_fake_quant | 1 |
| IntReprQuant.cu | int_repr_quantized | 1 |
| MakePerTensorQuantizedTensor.cu | make_per_tensor_quantized_tensor, make_per_channel_quantized_tensor | 各1 |

---

## 五、Nested Tensor 算子 (`aten/src/ATen/native/nested/cuda/`) — 4 个算子

| 文件 | 算子 | 实例数 |
|------|------|--------|
| NestedTensorBinaryOps.cu | _nested_tensor_dense_op_esuhm (逐元素二元) | 1 (BFloat16+Half) |
| NestedTensorMatmul.cu | bmm_nested (批量矩阵乘) | 1 (float/half/bfloat16) |
| NestedTensorTransformerFunctions.cu | remove_padding, remove_padding_transform0213, add_padding | 2, 2, 3 |

---

## 六、ATen CUDA 基础设施 (`aten/src/ATen/cuda/`) — 0 个注册算子

| 文件 | 内容 | 性质 |
|------|------|------|
| cub.cu | CUB prefix scan (inclusive_sum/exclusive_sum) | 工具函数 |
| cub-RadixSortKeys.cu | CUB radix sort (keys) | 工具函数 |
| cub-RadixSortPairs.cu | CUB radix sort (key-value pairs) | 工具函数 |
| Sleep.cu | spin_kernel (调试用延迟) | 工具函数 |
| jiterator.cu | JIT kernel 编译/启动框架 | 基础设施 |
| detail/IndexUtils.cu | maybeOverlappingIndices | 工具函数 |

---

## 七、Caffe2 算子 (`caffe2/operators/`) — ~243 个算子

> Caffe2 使用 `REGISTER_CUDA_OPERATOR` 宏注册，一个文件通常包含 forward + backward 算子。

### 7.1 逐元素激活 (24 个算子)
abs, abs_gradient, acos/acosh/asin/asinh/atan/atanh (含gradient), cbrt(+grad), cos/cosh(+grad), cube(+grad), elu(+grad), erf(+grad), gelu(+grad), hard_sigmoid(+grad), leaky_relu(+grad), log1p(+grad), logit(+grad), prelu(+grad), relu/relu_gradient, relu_n(+grad), rsqrt(+grad), selu(+grad), sigmoid(+grad), sin/sinh(+grad), softplus(+grad), softsign(+grad), swish(+grad), tan/tanh(+grad), thresholded_relu(+grad)

### 7.2 池化 (18 个算子)
average_pool (+1d/2d/3d + 各gradient), max_pool (+1d/2d/3d + 各gradient), max_pool_with_index(+gradient), lp_pool(+gradient)

### 7.3 归一化 (10 个算子)
batch_norm(spatial_bn + spatial_bn_gradient), instance_norm(+gradient), layer_norm(+gradient), group_norm(+gradient), rms_norm(+gradient), lrn(+gradient)

### 7.4 卷积 (6 个算子)
conv (CHANNELWISE_3D + gradient), conv (DEPTHWISE_3x3 + gradient), deform_conv(+gradient)

### 7.5 线性/矩阵 (6 个算子)
batch_matmul (+tensorcore), transpose, dot_product(+gradient), cosine_similarity(+gradient), batch_permutation(+gradient)

### 7.6 损失函数 (14 个算子)
label_cross_entropy(+gradient), sigmoid_cross_entropy_with_logits(+gradient), weighted_sigmoid_cross_entropy_with_logits(+gradient), make_two_class(+gradient), cross_entropy(+gradient), averaged_loss(+gradient), cosine_embedding_criterion(+gradient), margin_ranking_criterion(+gradient), perplexity, squared_l2_distance(+gradient), l1_distance(+gradient)

### 7.7 规约 (26 个算子)
sum_elements(+gradient), sum_sqr_elements, rowwise_max(+gradient), colwise_max(+gradient), reduce_min/max/sum/mean (+各gradient), reduce_front/back_max/sum/mean (+各gradient)

### 7.8 Segment/Embedding (19 个算子)
lengths_sum, sparse_lengths_sum, lengths_mean, sparse_lengths_mean, lengths_max, sparse_lengths_max, sparse_lengths_weighted_sum, unsorted_segment_sum/mean, sorted_segment_range_mean/log_mean_exp (+各gradient), lengths_max_with_main_input_and_forward_output_gradient, sparse_lengths_indices_in_gradient_* (+各gradient)

### 7.9 逻辑/比较 (15 个算子)
not, sign, eq/ne/lt/le/gt/ge, and/or/xor, bitwise_and/or/xor, sum_reduce_like

### 7.10 形状/索引 (12 个算子)
gather(+gradient), batch_gather(+gradient), slice(+gradient), tile(+gradient), flatten/flatten_to_vec, transpose, boolean_mask, sequence_mask, boolean_unmask, pack_segments/unpack_segments, one_hot

### 7.11 RNN (6 个算子)
recurrent_network(+gradient), gru_unit(+gradient), lstm_unit(+gradient)

### 7.12 ROI (6 个算子)
roi_align(+gradient), roi_align_rotated(+gradient), roi_pool(+gradient)

### 7.13 其他 (87 个算子)
accumulate, accuracy, affine_channel(+gradient), alias_with_name, arg_max/min, assert, async_net_barrier, batch_sparse_to_dense(+dense_to_sparse), bucketize, cast, ceil, channel_backprop_stats, channel_shuffle(+gradient), channel_stats, clip(+gradient), copy\*, data_couple, distance(+gradient), dropout(+gradient), elementwise_div/linear/mul (+各gradient), enforce_finite, ensure_cpu_output, filler 系列 (uniform/int/constant/diagonal/gaussian/xavier/msra/range/lengths_range), find, floor, generate_proposals, given_tensor_fill 系列, glu, half_float 系列, integral_image(+gradient), lengths_pad/tile, local_response_normalization(+gradient), mean(+gradient), mem_query, min/max(+gradient), mod, moments(+gradient), multi_class_accuracy, normalize/normalize_l1(+gradient), pad_image(+gradient), piecewise_linear_transform, pow, reciprocal(+gradient), replace_nan, resize/resize_3d(+gradient), reverse_packed_segs, rmac_regions, scale_blobs, space_to_batch/batch_to_space, sparse_lp_regularizer, sparse_normalize, sparse_to_dense, spatial_batch_norm(+gradient), spatial_batch_norm_cudnn(+gradient), stump_func, summarize, top_k(+gradient), unique, unsafe_coalesce, upsample_bilinear(+gradient), utility 系列 (print/flatten/alias/resize_like/sum/weighted_sum/ensure_dense/nancheck), weighted_sample

---

## 八、Caffe2 优化器算子 (`caffe2/sgd/`) — ~24 个算子

| 文件 | 算子 |
|------|------|
| adadelta_op_gpu.cu | Adadelta, SparseAdadelta |
| adagrad_op_gpu.cu | Adagrad, SparseAdagrad, RowWiseSparseAdagrad |
| adagrad_fused_op_gpu.cu | SparseAdagradFused 系列 (12 个 fused 变体) |
| adam_op_gpu.cu | Adam, SparseAdam, RowWiseSparseAdam |
| fp16_momentum_sgd_op.cu | FP16MomentumSGDUpdate |
| fp32_momentum_sgd_op.cu | FP32MomentumSGDUpdate |
| lars_op_gpu.cu | Lars |
| momentum_sgd_op_gpu.cu | MomentumSGD, MomentumSGDUpdate, SparseMomentumSGDUpdate |
| rmsprop_op_gpu.cu | RmsProp |
| yellowfin_op_gpu.cu | YellowFin |

---

## 九、分布式量化算子 (`torch/csrc/distributed/`) — 2 个算子

| 文件 | 算子 | 实例数 |
|------|------|--------|
| quantization_gpu.cu | _FloatToBfloat16Quantized, _Bfloat16QuantizedToFloat | 各1 |

---

## 十、非算子文件汇总

| 目录 | 文件数 | 内容 |
|------|--------|------|
| `aten/src/ATen/cuda/*.cu` | 5 | CUB 排序/scan、sleep、jiterator (工具) |
| `aten/src/ATen/cuda/detail/*.cu` | 1 | 索引工具 |
| `aten/src/ATen/test/*.cu` | 11 | 测试 (不计入) |
| `c10/cuda/test/*.cu` | 7 | 测试 (不计入) |
| `caffe2/utils/math/*.cu` | 4 | 数学原语 (无注册算子) |
| `caffe2/utils/math_gpu.cu` | 1 | 数学库 |
| `caffe2/core/context_gpu.cu` | 1 | CUDA context 基础设施 |
| `caffe2/image/transform_gpu.cu` | 1 | 图像变换工具 |
| `caffe2/operators/generate_proposals_op_util_nms_gpu.cu` | 1 | NMS 工具函数 |

---

## 附录：ATen native/cuda 算子总数统计

| 类别 | 去重算子数 |
|------|-----------|
| 激活函数 | 26 |
| 池化 | 24 |
| 卷积 | 7 |
| 归一化 | 11 |
| 线性代数 | 3 |
| 规约 | 14 |
| 排序/查找 | 10 |
| 逐元素 (二元+一元+特殊函数+Pointwise+比较) | ~119 |
| Scatter/Gather/Indexing | 12 |
| 形状/变换 | 14 |
| 上采样 | 16 |
| Padding | 12 |
| Embedding | 7 |
| 损失函数 | 10 |
| 分布采样 | 12 |
| Dropout | 2 |
| RNN | 4 |
| Fused 优化器 | 6 |
| Foreach | ~39 |
| 其他 (Softmax/GridSampler/AMP/TensorCompare) | ~12 |
| **ATen native/cuda 小计** | **~358** |

> 注：Foreach 算子中同名不同输入类型的变体（如 `_foreach_add` 的 List/Scalar/ScalarList/ScalarTensor 版本）视为同一算子，去重后 Foreach 独立名称约 39 个。
