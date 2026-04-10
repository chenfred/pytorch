# Caffe2 CUDA 算子汇总报告

> 源码分支: release/2.1 | 生成日期: 2026-04-10

## 统计概览

| 指标 | 数量 |
|------|------|
| .cu 源文件 | 158 |
| REGISTER_CUDA_OPERATOR 注册算子 | 175 |
| 显式 `__global__` 核函数 | 330 |
| 涉及目录 | `caffe2/operators/`, `caffe2/sgd/`, `caffe2/utils/math/`, `caffe2/core/`, `caffe2/image/` |

> 注：部分文件无 `REGISTER_CUDA_OPERATOR` 宏（如 pool_op.cu, segment_reduction_op_gpu.cu），其核函数被其他文件调用；部分算子（如 abs, sin, tan, tanh）通过 C++ 模板泛化实现，无显式 CUDA kernel。

---

## 1. 逐元素激活函数

| 算子名 | 功能 | GPU 核函数 (文件:行 签名) |
|--------|------|--------------------------|
| Relu | ReLU 激活 | `relu_op.cu:18` ReluCUDAKernel(const int N, const T\* X, T\* Y) |
| ReluN | 带阈值 ReLU | `relu_n_op.cu:27` ReluNGradientCUDAKernel(const int N, const T threshold, const T\* dY, const T\* Y, T\* dX) |
| LeakyRelu | Leaky ReLU | `leaky_relu_op.cu:9` LeakyReluKernel(const int N, const T alpha, const T\* X, T\* Y); `:16` LeakyReluGradientKernel(const int N, const T alpha, const T\* Y, const T\* dY, T\* dX) |
| ThresholdedRelu | 阈值 ReLU | `thresholded_relu_op.cu:7` ThresholdedReluKernel(const int N, const T\* X, T\* Y, T alpha_) |
| PRelu; PReluGradient | 参数化 ReLU | `prelu_op.cu:10` PReluKernel(const int N, const T\* X, const T\* W, T\* Y); `:17` PReluKernelNCHW; `:48` PReluGradientKernelNCHW; `:63` PReluGradientKernelNHWC; `:77` PReluSharedWGradientKernelNCHW; `:96` PReluWGradientKernelNCHW; `:125` PReluWGradientKernelNHWC |
| Sigmoid | Sigmoid 激活 | `sigmoid_op.cu:13` SigmoidCUDAKernel(const int N, const T\* X, T\* Y) |
| Tanh | 双曲正切 (无显式 kernel) | `tanh_op.cu` — 通过模板泛化 |
| Elu | ELU 激活 | `elu_op.cu:13` EluCUDAKernel(const int N, const T alpha, const T\* X, T\* Y); `:29` EluGradientCUDAKernel(const int N, const T alpha, const T\* dY, const T\* Y, T\* dX) |
| Selu; SeluGradient | SELU 激活 | `selu_op.cu:8` SeluKernel(const int N, const T\* X, T\* Y, T alpha_, T lambda_); `:15` SeluGradientKernel |
| Gelu; GeluGradient | GELU 激活 | `gelu_op.cu:23` GeluCUDAKernel(const int N, const T\* X, T\* Y); `:38` FastGeluCUDAKernel(const int N, const T\* X, T\* Y) |
| Glu | GLU 门控线性 | `glu_op.cu:8` glu_kernel(const int M, const int split_dim_size, const int N, const float\* Xdata, float\* Ydata) |
| SwishGradient | Swish (SiLU) | `swish_op.cu:10` SwishCUDAKernel(const int N, const T\* X, T\* Y); `:21` SwishGradientCUDAKernel(const int N, const T\* X, const T\* Y, const T\* dY, T\* dX) |
| HardSigmoid | 硬 Sigmoid | `hard_sigmoid_op.cu:13` HardSigmoidCUDAKernel(const int N, const T alpha, const T beta, const T\* X, T\* Y); `:29` HardSigmoidGradientCUDAKernel |
| Softplus | Softplus | `softplus_op.cu:7` SoftplusKernel(const int N, const T\* X, T\* Y) |
| Softsign | Softsign | `softsign_op.cu:20` SoftsignCUDAKernel(const int N, const T\* X, T\* Y) |
| LogitGradient | Logit 变换 | `logit_op.cu:10` LogitKernel(const int N, const T\* X, const float eps, T\* Y); `:19` LogitGradientKernel(const int N, const T\* X, const T\* dY, const float eps, T\* dX) |
| Abs | 绝对值 (无显式 kernel) | `abs_op.cu` — 通过模板泛化 |
| Ceil | 向上取整 | `ceil_op.cu:8` CeilKernel(const int N, const T\* X, T\* Y) |
| Floor | 向下取整 | `floor_op.cu:8` FloorKernel(const int N, const T\* X, T\* Y) |
| Clip; ClipGradient | 截断到 [min, max] | `clip_op.cu:26` ClipKernel(const int N, const T minval, const T maxval, const T\* X, T\* Y); `:34` ClipGradientKernel |
| StumpFunc | 阈值分段函数 | `stump_func_op.cu:25` StumpFuncKernel |
| (三角函数: sin/cos/tan/asin/acos/atan/sinh/cosh/log1p/reciprocal/rsqrt/erf/cbrt/cube) | 各数学函数及梯度 | `acos_op.cu:12` AcosGradientCUDAKernel(const int N, const float\* dY, const float\* X, float\* dX); `asin_op.cu:12` AsinGradientCUDAKernel; `cosh_op.cu:13` CoshGradientCUDAKernel; `sinh_op.cu:12` SinhGradientCUDAKernel; `erf_op.cu:12` ErfGradientCUDAKernel; 其余(sin/tan/tanh/log1p/reciprocal/rsqrt/cbrt/cube)无显式 kernel |

---

## 2. 池化 (Pooling)

| 算子名 | 功能 | GPU 核函数 (文件:行 签名) |
|--------|------|--------------------------|
| (AveragePool 1D/2D/3D) | 平均池化 | `pool_op.cu` 14个核函数: `:17` AveragePool1DForwardNCHWCUDAKernel; `:47` AveragePool1DForwardNHWCCUDAKernel; `:79` AveragePool2DForwardNCHWCUDAKernel; `:124` AveragePool2DForwardNHWCCUDAKernel; `:172` AveragePool3DForwardNCHWCUDAKernel; `:229` AveragePool3DForwardNHWCCUDAKernel; `:289` GlobalAveragePoolingBackwardNCHWCUDAKernel(const int K, const int HxW, const T scale, const T\* dY, T\* dX); `:308` GlobalAveragePoolingBackwardNHWCCUDAKernel; + 6个 Backward 核函数 |
| (MaxPool 1D/2D/3D) | 最大池化 | `pool_op.cu` 14个核函数: `:1169` MaxPool1DForwardNCHWCUDAKernel; `:1197` MaxPool1DForwardNHWCCUDAKernel; `:1227` MaxPool2DForwardNCHWCUDAKernel; `:1268` MaxPool2DForwardNHWCCUDAKernel; `:1312` MaxPool3DForwardNCHWCUDAKernel; `:1365` MaxPool3DForwardNHWCCUDAKernel; + 6个 Backward 核函数 |
| MaxPoolWithIndex; MaxPoolWithIndexGradient | 带索引最大池化 | `max_pool_with_index.cu:14` MaxPoolForward; `:59` MaxPoolBackward |
| LpPool | Lp 范数池化 | `lp_pool_op.cu:20` LpPoolForwardNCHW; `:63` LpPoolForwardNHWC; `:103` LpPoolBackwardNCHW; `:155` LpPoolBackwardNHWC |

---

## 3. 归一化 (Normalization)

| 算子名 | 功能 | GPU 核函数 (文件:行 签名) |
|--------|------|--------------------------|
| SpatialBN; SpatialBNGradient | 批归一化 | `spatial_batch_norm_op.cu` / `spatial_batch_norm_op_cudnn.cu` — 调用 cuDNN, 无显式 kernel |
| InstanceNorm | 实例归一化 | `instance_norm_op.cu` 6个核函数: `:12` ComputeFusedParamsCUDAKernel; `:37` InstanceNormForwardCUDAKernel; `:59` ComputeInternalGradientsNCHWCUDAKernel(const int64_t HxW, const T\* dY, const T\* X, T\* ds, T\* db); `:89` ComputeFusedParams; `:124` InstanceNormBackwardCUDAKernel; `:149` GammaBetaBackwardCUDAKernel |
| GroupNorm | 组归一化 | `group_norm_op.cu` 7个核函数: `:20` ComputeFusedParamsCUDAKernel; `:60` GroupNormForwardCUDAKernel; `:110` ComputeInternalGradientsNCHWCUDAKernel(const int HxW, const T\* dY, const T\* X, T\* ds, T\* db); `:151` ComputeYGradientScaleCUDAKernel; `:172` ComputeXScaleAndBiasCUDAKernel; `:232` GroupNormBackwardCUDAKernel; `:303` GammaBetaBackwardCUDAKernel |
| LayerNorm; LayerNormGradient | 层归一化 | `layer_norm_op.cu` 5个核函数: `:14` ComputeSigmaAndFusedParamsCUDAKernel; `:46` LayerNormForwardCUDAKernel; `:79` ComputeInternalGradientsCUDAKernel(const int N, const T\* dYxX, const T\* dY, T\* ds, T\* db); `:140` ComputeFusedParamsCUDAKernel; `:167` LayerNormBackwardCUDAKernel |
| RMSNorm; RMSNormGradient | RMS 归一化 | `rms_norm_op.cu` 5个核函数: `:18` RowwiseRMSCUDAKernel(int64_t N, T eps, const T\* X, T\* rrms); `:34` RMSNormForwardCUDAKernel; `:49` ComputeInternalGradientsCUDAKernel; `:70` RMSNormBackwardCUDAKernel; `:88` GammaBetaBackwardCUDAKernel |
| LRN; LRNGradient | 局部响应归一化 | `local_response_normalization_op.cu` 5个核函数: `:8` LRNFillScaleNCHW(const int nthreads, const T\* in, const int channels, const int height, const int width, const int size, const T alpha_over_size, const T bias, T\* scale); `:57` LRNFillScaleNHWC; `:77` LRNComputeOutput; `:85` LRNComputeDiffNCHW; `:155` LRNComputeDiffNHWC |
| Normalize; NormalizeL1 | L2/L1 归一化 | `normalize_ops.cu:12` NormalizeKernel; `:45` NormalizeGradientKernel; `:132` NormalizeL1Kernel(const int m, const int n, const int sf, const float\* xData, float\* yData) |
| BatchMoments | 批统计量 | `batch_moments_op.cu:16` BatchMomentsCUDAKernel; `:53` BatchMomentsGradientCUDAKernel |
| Moments; MomentsGradient | 均值方差 | `moments_op.cu:14` ComputeMomentsGradientCUDAKernel |
| ChannelStats | 通道统计 | `channel_stats_op.cu:11` ChannelStatsNCHWCUDAKernel; `:46` ChannelStatsNHWCCUDAKernel |

---

## 4. 卷积 (Convolution)

| 算子名 | 功能 | GPU 核函数 (文件:行 签名) |
|--------|------|--------------------------|
| DeformConv | 可变形卷积 | `deform_conv_op.cu:228` deformable_im2col_gpu_kernel; `:349` deformable_col2im_gpu_kernel; `:483` deformable_col2im_coord_gpu_kernel |
| (DepthwiseConv2D) | 深度可分离 2D 卷积 | `depthwise_3x3_conv_op_cudnn.cu:36` DepthwiseConv2dGPUKernelNCHW(const DepthwiseArgs args, const T\* input, const T\* filter, T\* output, int num_outputs); `:117` DepthwiseConv2dBackpropFilterGPUKernelNCHW; `:212` DepthwiseConv2dBackpropInputGPUKernelNCHW |
| (DepthwiseConv3D) | 深度可分离 3D 卷积 | `channelwise_conv3d_op_cudnn.cu:42` DepthwiseConv3dGPUKernelNCHW(const DepthwiseArgs args, const T\* input, const T\* filter, T\* output, int num_outputs); `:145` DepthwiseConv3dBackpropFilterGPUKernelNCHW; `:265` DepthwiseConv3dBackpropInputGPUKernelNCHW |
| (Im2Col / Col2Im) | 卷积辅助 im2col | `utils/math_gpu.cu:1871` Im2ColNCHWCUDAKernel; `:1926` Im2ColNHWCCUDAKernel; `:1977` Col2ImNCHWCUDAKernel; `:2032` Col2ImNHWCCUDAKernel; `:2085` Im2ColNdNCHWCUDAKernel |

---

## 5. 线性/矩阵运算

| 算子名 | 功能 | GPU 核函数 (文件:行 签名) |
|--------|------|--------------------------|
| BatchMatMul | 批矩阵乘法 | `batch_matmul_op.cu` — 调用 cuBLAS, 无显式 kernel |
| Transpose | 矩阵转置 | `transpose_op.cu` — 使用工具函数 |
| (BatchTranspose2D) | 批 2D 转置 | `utils/math/transpose.cu:23` BatchTranspose2DCUDAKernel; `:119` TransposeCUDAKernel(const TIndex size, const SimpleArray\<TIndex, D\> X_strides, const SimpleArray\<TIndex, D\> Y_dims, const TData\* X, TData\* Y) |
| DotProduct | 点积 | `distance_op.cu:506` DotProductGradientKernel |
| ElementwiseLinear; ElementwiseLinearGradient | 仿射变换 y=a\*x+b | `elementwise_linear_op.cu:14` ElementwiseLinearKernel(const int N, const int D, const float\* X_data, const float\* a_data, const float\* b_data, float\* Y_data); `:23` ElementwiseLinearGradientKernel |
| ScaleBlobs | 批缩放 | `scale_blobs_op.cu:9` ScaleBlobsCUDAKernel(const float scale, const int numBlobs, const int\* sizeArr, T\*\* X, T\*\* Y); `:23` ScaleBlobsCUDAKernelManyTensors; `:157` ScaleBlobsCUDAKernelBalanced |
| AffineChannel | 通道仿射 | `affine_channel_op.cu:16` AffineChannelScaleBiasBackwardCUDAKernel |

---

## 6. 损失函数

| 算子名 | 功能 | GPU 核函数 (文件:行 签名) |
|--------|------|--------------------------|
| LabelCrossEntropy; LabelCrossEntropyGradient | 标签交叉熵 | `cross_entropy_op.cu:13` LabelCrossEntropyKernel(const int N, const int D, const float\* Xdata, const int\* labeldata, const float log_threshold, float\* Ydata); `:21` LabelCrossEntropyGradientKernel |
| CrossEntropy; CrossEntropyGradient | Sigmoid 交叉熵 | `cross_entropy_op.cu:191` SigmoidCrossEntropyWithLogitsKernel; `:223` SigmoidCrossEntropyGradientWithLogitsKernel; `:328` WeightedSigmoidCrossEntropyWithLogitsKernel(const int inner_size, const float\* logits_ptr, const float\* targets_ptr, const float\* weights_ptr, float\* out_ptr); `:351` WeightedSigmoidCrossEntropyGradientWithLogitsKernel |
| MakeTwoClass; MakeTwoClassGradient | 二分类辅助 | `cross_entropy_op.cu:104` MakeTwoClassKernel(const int N, const float\* Xdata, float\* Ydata); `:111` MakeTwoClassGradientKernel(const int N, const float\* dYdata, float\* dXdata) |
| SoftmaxWithLoss; Softmax; SoftmaxGradient | Softmax + 交叉熵损失 | `softmax_ops.cu` 11个核函数: `:15` LabelCrossEntropyKernel; `:30` LabelCrossEntropyGradientKernel(const int N, const int D, const float\* Pdata, const int\* labeldata, float\* dXdata); `:58` ProbCrossEntropyKernel; `:91` ProbCrossEntropyGradientKernel; `:109` SpatialSoftmaxKernel; `:147` SpatialCrossEntropyLossKernel; `:179` SpatialSoftmaxLossGradientKernel; `:220` SoftmaxNormalizeLogsKernel; `:234` SoftmaxNormalizeKernel(const int nthreads, const int D, const float\* probs, const float\* scales, float\* out); `:800` softmax_gradient_kernel(const int dim, const float\* Y, const float\* dY, float\* dX) |
| SquaredL2Distance; SquaredL2DistanceGradient | L2 距离 | `distance_op.cu:15` SquaredL2DistanceKernel(const int N, const int D, const T\* X, const T\* Y, T\* distance) |
| L1Distance; DotProduct | L1 距离 / 点积 | `distance_op.cu:133` L1DistanceKernel(const int N, const int D, const T\* X, const T\* Y, T\* distance); `:187` L1DistanceGradientKernel; `:285` Scale2AxpyScale(const int N, const T\* scale, const T\* XY, const T\* XN, T\* result) |
| MarginRankingCriterion | 边界排序损失 | `margin_ranking_criterion_op.cu:8` MRCKernel(const int N, const int\* Y, const float\* X1, const float\* X2, const float margin, float\* output); `:16` MRCGradientKernel |
| CosineEmbeddingCriterion | 余弦嵌入损失 | `cosine_embedding_criterion_op.cu:8` CECKernel(const int N, const float\* S, const int\* Y, const float margin, float\* output); `:16` CECGradientKernel |
| AveragedLoss | 平均损失 | `loss_op.cu` — 调用 reduce 工具 |
| Perplexity | 困惑度 | `perplexity_op.cu` — 调用 reduce 工具 |

---

## 7. 规约 (Reduction)

| 算子名 | 功能 | GPU 核函数 (文件:行 签名) |
|--------|------|--------------------------|
| SumElements; SumElementsInt; SumSqrElements | 求和 | `reduction_ops.cu` — 使用 math_gpu 工具 |
| RowwiseMax; ColwiseMax | 行/列最大值 | `reduction_ops.cu:34` rowwise_max_gradient_kernel; `:61` colwise_max_gradient_kernel |
| (Rowwise/Colwise Max) | 行/列最大值(带长度) | `reduce_front_back_max_ops.cu:18` columnwise_max_kernel(const int rows, const int cols, const float\* data, const int\* lengths, float\* out); `:41` rowwise_max_kernel; `:64` columnwise_max_grad_kernel; `:83` rowwise_max_grad_kernel |
| (Rowwise/Colwise Sum/Mean) | 行/列求和/均值 | `reduce_front_back_sum_mean_ops.cu:10` columnwise_fill_kernel(const int rows, const int cols, const T\* dY, const int\* lengths, T\* dX); `:30` rowwise_fill_kernel; `:50` rowwise_sum_kernel(const int rows, const int cols, const T\* data, const int\* lengths, T\* out); `:75` columnwise_sum_kernel |
| (Reduce MinMax Grad) | 规约极值梯度 | `reduce_ops.cu:16` ComputeReduceMinMaxGradientCUDAKernel |
| Min; MinGradient; Max; MaxGradient | 逐元素 Min/Max | `minmax_ops.cu:11` SelectGradientCUDAKernel(const int N, const T\* dY, const T\* X, const T\* Y, T\* dX) |
| Mean; MeanGradient | 均值 | `mean_op.cu` — 调用 reduce 工具 |
| LpNorm; LpNormGradient | Lp 范数 | `lpnorm_op.cu` — 调用 reduce 工具 |
| SumReduceLike | 广播求和 | `elementwise_ops.cu` — 调用工具函数 |
| (Reduce 工具 kernels) | 通用规约 | `utils/math/reduce.cu` 7个核函数: `:26` RowwiseReduceCUDAKernel; `:50` ColwiseReduceCUDAKernel; `:75` BothEndsReduceCUDAKernel; `:105` ReduceTensorCUDAKernel; `:272` ColwiseMomentsCUDAKernel(const int rows, const int cols, const T\* X, T\* mean, T\* var); `:304` BothEndsMomentsCUDAKernel; `:341` MomentsCUDAKernel |
| (math_gpu Reduce kernels) | 基础规约 | `utils/math_gpu.cu:1622` SumKernel(const int N, const T\* X, T\* Y, bool square); `:1665` SumConvertKernel(float\* sum, T\* dest); `:2624` RowwiseReduceKernel; `:2647` ColwiseReduceKernel |

---

## 8. Segment / Embedding 稀疏操作

| 算子名 | 功能 | GPU 核函数 (文件:行 签名) |
|--------|------|--------------------------|
| (LengthsSum) | 按长度段求和 | `segment_reduction_op_gpu.cu:47` length_sum_kernel(const T\* in, T\* out, const int\* prefix_sum_length_data, int N, int post); `:90` length_sum_gradient_kernel |
| (LengthsMax) | 按长度段最大值 | `segment_reduction_op_gpu.cu:130` length_max_kernel; `:253` sparse_length_max_kernel; `:1535` length_max_gradient_kernel |
| (LengthsWeightedSum) | 按长度段加权求和 | `segment_reduction_op_gpu.cu:175` length_weighted_sum_gradient_kernel; `:211` length_weighted_sum_with_main_input_gradient_kernel; `:312` sparse_length_weighted_sum_kernel |
| (UnsortedSegmentSum) | 无序段求和 | `segment_reduction_op_gpu.cu:886` UnsortedSegmentSumKernel |
| (SortedSegmentMean) | 有序段均值 | `segment_reduction_op_gpu.cu:1052` sorted_segment_mean_kernel; `:1159` sorted_segment_mean_gradient_kernel |
| (SegmentLengths) | 段长度计算 | `segment_reduction_op_gpu.cu:1045` segment_lengths_kernel(int N, const SIndex\* X, SIndex\* Y) |
| SparseToDense | 稀疏转稠密 | `sparse_to_dense_op.cu:10` SparseToDenseKernel(size_t N, int64_t block_nitems, const TInd\* indices, const TData\* vals, TData\* dst) |
| PackSegments; UnpackSegments | 打包/解包段 | `pack_segments.cu:11` PackSegmentsKernel; `:38` UnpackSegmentsKernel |
| LengthsTile | 按长度复制 | `lengths_tile_op.cu:7` lengthsTileKernel(int numElements, int rowSize, const T\* input, T\* output, const int32_t\* inputRowOffsets) |
| AddPadding; RemovePadding; GatherPadding | 序列填充/去填充 | `sequence_ops.cu:17` AddPaddingKernel; `:82` RemovePaddingKernel; `:305` gather_padding_kernel |
| ReversePackedSegs | 反转打包段 | `reverse_packed_segs_op.cu` — 无显式 kernel |
| LengthsPad | 段填充 | `lengths_pad_op.cu` — 无显式 kernel |
| BatchPermutation | 批置换 | `batch_permutation_op.cu:10` BatchPermutationKernel |

---

## 9. 逻辑/比较/逐元素二元运算

| 算子名 | 功能 | GPU 核函数 (文件:行 签名) |
|--------|------|--------------------------|
| Mod | 取模 | `mod_op.cu:10` ModOpSimpleKernel(const int N, const int64_t divisor_, const T\* data_ptr, T\* output_ptr); `:19` ModOpKernel |
| Pow | 幂运算 | `pow_op.cu:19` PowOpKernel(const T1\* a, const T2\* b, T2 e, R\* out, int n); `:32` PowBroadcast2Kernel |
| (Elementwise Mul) | 逐元素乘法 | `elementwise_mul_op.cu:21` ComputeMulGradientCUDAKernel; `:67` ComputeMulGradientOuterCUDAKernel |
| (Elementwise Div) | 逐元素除法 | `elementwise_div_op.cu:21` ComputeDivAGradientCUDAKernel; `:67` ComputeSimpleDivBGradientCUDAKernel(const int size, const TGrad\* dC, const TIn\* B, const TOut\* C, TGrad\* dB); `:83` ComputeDivBGradientCUDAKernel |
| (BinaryOp 工具) | 通用二元运算 | `utils/math_gpu.cu:88` SimpleBinaryOpCUDAKernel(const int N, const BinaryOperator op, const TIn\* A, const TIn\* B, TOut\* C); `:100` RowwiseBinaryOpCUDAKenel; `:116` ColwiseBinaryOpCUDAKenel; `:132` BroadcastBinaryOpCUDAKernel |
| (Elementwise 工具) | 元素级运算 | `utils/math/elementwise.cu:21` SinCosCUDAKernel(const int N, const T\* X, T\* S, T\* C); `:35` AxpyCUDAKernel(const std::int64_t N, const TAlpha alpha, const TData\* X, TData\* Y); `:111` AxpbyCUDAKernel; `:215` ScaleCUDAKernel(const std::int64_t N, const TAlpha alpha, const TData\* X, TData\* Y) |

---

## 10. 形状/索引

| 算子名 | 功能 | GPU 核函数 (文件:行 签名) |
|--------|------|--------------------------|
| Gather | Gather 索引 | `gather_op.cu` — 调用 THCSTensor |
| BatchGather; BatchGatherGradient | 批 Gather | `batch_gather_ops.cu:26` BatchGatherGradientKernel |
| Slice; SliceGradient | 切片 | `slice_op.cu:7` SliceCopyKernel |
| Tile; TileGradient | 复制拼贴 | `tile_op.cu:13` TileCopyCUDAKernel(const int total_size, const int inner_size, const int tiles, const T\* X, T\* Y) |
| BooleanMask; SequenceMask | 布尔掩码 | `boolean_mask_ops.cu:11` BooleanMaskCopyKernel(const int64_t numOfOutput, const int64_t numBytes, const int64_t\* indices, const uint8_t\* src, uint8_t\* dest); `:127` sequenceMaskKernel; `:155` repeatedSequenceMaskKernel; `:172` windowMaskKernel |
| BooleanUnmask | 布尔反掩码 | `boolean_unmask_ops.cu:12` ComputeIndicesKernel(const int numMasks, const int maskSize, int\* indices, bool\* const masks[], TORCH_DSA_KERNEL_ARGS); `:29` FillValuesKernel |
| OneHot | One-hot 编码 | `one_hot_ops.cu:9` OneHotOpKernel(const int64_t batch_size, const int64_t index_size, const int64_t\* indices, float\* output) |
| ArgMax; ArgMin | 最值索引 | `arg_ops.cu:24` ComputeArgCUDAKernel |
| TopK; TopKGradient | Top-K | `top_k.cu:105` FlattenIndicesCUDAKernel; `:127` SetTopKGradientCUDAKernel |
| Unique | 唯一化 | `unique_ops.cu:31` remap_kernel(thrust::device_ptr\<int\> second_order, thrust::device_ptr\<int\> order, int\* output, int N, int K) |
| Find | 查找 | `find_op.cu:9` FindKernel |
| ScatterAssign | 散射赋值 | `utility_ops.cu:292` scatter_assign_kernel |
| Cast | 类型转换 | `cast_op.cu:8` CastKernel(const int N, const SrcType\* X, DstType\* Y) |
| (Flatten/FlattenToVec/Size/Range) | 形状工具 | `utility_ops.cu:334` RangeKernel(const int n, T\* Y, T offset, T step) |
| ChannelShuffle | 通道混洗 | `channel_shuffle_op.cu:11` ChannelShuffleNCHWKernel(const int G, const int K, const int HxW, const T\* X, T\* Y) |
| SpaceToBatch; BatchToSpace | 空间到批 | `space_batch_op_gpu.cu:7` SpaceToBatch; `:92` BatchToSpace |
| PadImage; PadImageGradient | 图像填充 | `pad_op_gpu.cu` 12个核函数: `:11` PadImageConstNCHW(const int nthreads, const T\* bottom_data, ...T value, T\* top_data); + Reflect/Edge 变体, NCHW/NHWC 变体, 及对应梯度核函数 |

---

## 11. RNN

| 算子名 | 功能 | GPU 核函数 (文件:行 签名) |
|--------|------|--------------------------|
| GRUUnit; GRUUnitGradient | GRU 单元 | `gru_unit_op_gpu.cu:17` GRUUnitKernel; `:45` GRUUnitGradientKernel |
| LSTMUnit | LSTM 单元 | `lstm_unit_op_gpu.cu:17` LSTMUnitKernel; `:52` LSTMUnitGradientKernel |
| (RecurrentNetwork) | 循环网络执行 | `rnn/recurrent_network_op_gpu.cu` — 调用子算子, 无显式 kernel |

---

## 12. ROI (Region of Interest)

| 算子名 | 功能 | GPU 核函数 (文件:行 签名) |
|--------|------|--------------------------|
| RoIAlign | ROI 对齐(正向) | `roi_align_op.cu:67` RoIAlignForward |
| (RoIAlign Backward) | ROI 对齐(反向) | `roi_align_gradient_op.cu:76` RoIAlignBackwardFeature |
| RoIAlignRotated | 旋转 ROI 对齐(正向) | `roi_align_rotated_op.cu:72` RoIAlignRotatedForward |
| (RoIAlignRotated Backward) | 旋转 ROI 对齐(反向) | `roi_align_rotated_gradient_op.cu:74` RoIAlignRotatedBackward |
| RoIPool; RoIPoolGradient | ROI 池化 | `roi_pool_op.cu:12` ROIPoolForward; `:79` ROIPoolBackward |
| GenerateProposals | 候选框生成 | `generate_proposals_op.cu:18` GeneratePreNMSUprightBoxesKernel; `:136` GeneratePreNMSRotatedBoxesKernel; `:278` WriteUprightBoxesOutput; `:302` WriteRotatedBoxesOutput; `:327` InitializeDataKernel(const int num_images, const int KA, int\* d_image_offsets, int\* d_boxes_keys_iota) |
| RMACRegions | RMAC 区域 | `rmac_regions_op.cu:37` NumRMACRegionsKernel; `:104` RMACRegionsKernel(const int W, const int H, const int N, const int\* num_rois_data, float\* output) |

---

## 13. 其他算子

| 算子名 | 功能 | GPU 核函数 (文件:行 签名) |
|--------|------|--------------------------|
| Dropout; DropoutGrad | 随机失活 | `dropout_op.cu:7` DropoutKernel(const int N, const float ratio, const float\* Xdata, float\* Ydata, bool\* maskdata); `:57` DropoutGradientKernel(const int N, const float\* dYdata, const bool\* maskdata, const float scale, float\* dXdata) |
| FloatToHalf; HalfToFloat; Float16UniformFill | FP16 转换 | `half_float_ops.cu:9` FloatToHalfKernel(const int N, const float\* X, half\* Y); `:15` HalfToFloatKernel(const int N, const half\* X, float\* Y) |
| ResizeNearest | 最近邻缩放 | `resize_op.cu:10` NearestNeighborKernel; `:38` NearestNeighborGradientKernel |
| ResizeNearest3D | 3D 最近邻缩放 | `resize_3d_op.cu:10` NearestNeighbor3DKernel; `:45` NearestNeighbor3DGradientKernel |
| UpsampleBilinear | 双线性上采样 | `upsample_op.cu:24` UpsampleBilinearKernel; `:79` UpsampleBilinearGradientKernel |
| IntegralImage | 积分图 | `integral_image_op.cu:7` RowPassKernel; `:45` RowPassGradientKernel; `:88` ColPassGradientKernel |
| Accuracy | 准确率 | `accuracy_op.cu:12` AccuracyKernel; `:43` AccuracyDivideKernel(const int N, float\* accuracy) |
| (MultiClassAccuracy) | 多类准确率 | `multi_class_accuracy_op.cu:9` MultiClassAccuracyKernel(const int N, const int D, const float\* Xdata, const int\* labeldata, float\* accuracies, int\* amounts); `:27` MultiClassAccuracyDivideKernel(const int D, float\* accuracies, const int\* amounts) |
| Bucketize | 分桶 | `bucketize_op.cu:9` BucketizeOpKernel(const int N, const int M, const float\* bounds, const float\* X, int32_t\* out) |
| PieceWiseLinearTransform | 分段线性变换 | `piecewise_linear_transform_op.cu:9` PieceWiseLinearTransformGeneralKernel; `:43` PieceWiseLinearTransformBinaryKernel1; `:68` PieceWiseLinearTransformBinaryKernel2 |
| WeightedSample | 加权采样 | `weighted_sample_op.cu:8` WeightedSampleKernel |
| Fill 系列 | 填充初始化 | `filler_op.cu:9` FillRangeKernel(const int n, float\* data); `:16` FillDiagonalKernel(const int num_diagonal_elements, const int64_t step_size, const T value, T\* data) |
| GivenTensorFill; GivenTensorIntFill | 给定张量填充 | `given_tensor_fill_op.cu` — 内存拷贝, 无显式 kernel |
| Summarize | 统计摘要 | `summarize_op.cu` — 调用 reduce 工具 |
| ReplaceNaN | NaN 替换 | `replace_nan_op.cu` — 无显式 kernel |
| EnforceFinite | 有限值检查 | `enforce_finite_op.cu` — CPU 检查 |
| Accumulate | 累加 | `accumulate_op.cu` — 调用 Axpy 工具 |
| Copy | 张量复制 | `copy_op.cu` — THCudaCheck |
| AliasWithName | 别名 | `alias_with_name.cu` — 元数据操作 |
| Assert; AsyncNetBarrier; EnsureCPUOutput; EnsureDense; UnsafeCoalesce; DataCouple; GetGPUMemoryUsage | 控制流/工具 | 无显式 CUDA kernel |

---

## 14. 优化器算子 (caffe2/sgd/)

| 算子名 | 功能 | GPU 核函数 (文件:行 签名) |
|--------|------|--------------------------|
| Adadelta; SparseAdadelta | Adadelta 优化器 | `adadelta_op_gpu.cu:9` AdadeltaUpdateKernel; `:56` SparseAdadeltaKernel |
| Adagrad; SparseAdagrad | Adagrad 优化器 | `adagrad_op_gpu.cu:11` AdagradUpdate; `:52` SparseAdagradKernel; `:86` RowWiseSparseAdagradKernel |
| (FusedAdagrad) | 融合 Adagrad | `adagrad_fused_op_gpu.cu` 5个核函数: `:93` gradient_mean_kernel(const T\* grad_in, const int\* lengths, T\* grad_out, int block_size); `:111` sparse_adagrad_fused_length_sum_gradient_kernel; `:177` sparse_adagrad_fused_length_weighted_sum_gradient_kernel; `:257` linear_index_weight_offsets_dedup_kernel; `:283` rowwise_sparse_adagrad_fused_length_sum_gradient_dedup_kernel |
| Adam; SparseAdam | Adam 优化器 | `adam_op_gpu.cu` 7个核函数: `:9` AdamUpdate; `:54` AdamCompute; `:102` AdamComputeOutputGrad; `:153` SparseAdamKernel; `:181` SparseAdamOutputGradKernel; `:212` RowWiseSparseAdamKernel; `:259` RowWiseSparseAdamOutputGradKernel |
| MomentumSGD; MomentumSGDUpdate; SparseMomentumSGDUpdate | 动量 SGD | `momentum_sgd_op_gpu.cu:14` MomentumSGDKernel; `:98` SparseMomentumSGDKernel |
| (FP16MomentumSGD) | FP16 混合精度 SGD | `fp16_momentum_sgd_op.cu:14` FP16MomentumSGDKernel; `:101` FP16MomentumSGDFP32Kernel |
| (FP32MomentumSGD) | FP32 动量 SGD | `fp32_momentum_sgd_op.cu:9` FP32MomentumSGDKernel |
| RmsProp | RMSProp 优化器 | `rmsprop_op_gpu.cu:7` RmsPropUpdate |
| Lars | LARS 学习率 | `lars_op_gpu.cu:5` ComputeLearningRateKernel |
| YellowFin | YellowFin 优化器 | `yellowfin_op_gpu.cu:10` GetLrMuKernel; `:40` MomentumSgdKernel |

---

## 15. 工具/基础设施 (caffe2/utils/)

| 文件 | 功能 | GPU 核函数 (文件:行 签名) |
|------|------|--------------------------|
| `utils/math/broadcast.cu` | 通道仿射广播 | `:12` AffineChannelNCHWCUDAKernel; `:44` AffineChannelNHWCCUDAKernel(const int C, const T\* X, const T\* scale, const T\* bias, T\* Y) |
| `utils/math/elementwise.cu` | 元素级数学运算 | `:21` SinCosCUDAKernel(const int N, const T\* X, T\* S, T\* C); `:35` AxpyCUDAKernel(const std::int64_t N, const TAlpha alpha, const TData\* X, TData\* Y); `:111` AxpbyCUDAKernel; `:215` ScaleCUDAKernel(const std::int64_t N, const TAlpha alpha, const TData\* X, TData\* Y) |
| `utils/math/reduce.cu` | 通用规约 | `:26` RowwiseReduceCUDAKernel; `:50` ColwiseReduceCUDAKernel; `:75` BothEndsReduceCUDAKernel; `:105` ReduceTensorCUDAKernel; `:272` ColwiseMomentsCUDAKernel(const int rows, const int cols, const T\* X, T\* mean, T\* var); `:304` BothEndsMomentsCUDAKernel; `:341` MomentsCUDAKernel |
| `utils/math/transpose.cu` | 转置 | `:23` BatchTranspose2DCUDAKernel; `:119` TransposeCUDAKernel(const TIndex size, const SimpleArray\<TIndex, D\> X_strides, const SimpleArray\<TIndex, D\> Y_dims, const TData\* X, TData\* Y) |
| `utils/math_gpu.cu` | 底层数学 GPU 工具 | `:88` SimpleBinaryOpCUDAKernel(const int N, const BinaryOperator op, const TIn\* A, const TIn\* B, TOut\* C); `:1425` AddStripedBatchKernel(const int N, const T\* first, T\* Y, const int stripe, const int batch); `:1622` SumKernel(const int N, const T\* X, T\* Y, bool square); `:1665` SumConvertKernel(float\* sum, T\* dest); `:1871`~`:2085` Im2Col/Col2Im 系列; `:2624`~`:2728` 规约/广播核函数 |
| `image/transform_gpu.cu` | 图像变换 | `:18` transform_kernel |
| `core/context_gpu.cu` | CUDA 上下文管理 | 无 GPU kernel (设备管理/内存分配) |
