# PyTorch CUDA Kernel 算子详细报告 (v4 — 汇总版)

> 基于 `release/2.1` 分支，逐算子类别汇总。每行含：算子名、功能(中文)、数学公式(LaTeX)、torch API、GPU 核函数列表。
> 数据来源：`kernel_scan_data.json` 自动扫描 + 源码验证。总计 740 个显式 `__global__` + 278 个 `gpu_kernel()` 框架调用。

---

## 全局统计

| 类别 | 算子数 | 显式 `__global__` | 框架 `gpu_kernel()` |
|------|--------|-------------------|---------------------|
| 激活函数+Dropout+RNN | ~30 | 6 | 30 |
| 逐元素(一元+二元+特殊函数) | ~123 | 1 | ~180 |
| 池化+上采样 | ~40 | 70 | 0 |
| 卷积+归一化+Padding | ~30 | 48 | 22 |
| 规约+排序+比较 | ~38 | 30 | 10 |
| Scatter/Gather/Index+形状 | ~30 | 20 | 10 |
| Embedding+损失+分布采样 | ~40 | 28 | 14 |
| Softmax+GridSampler+AMP | ~10 | 8 | 1 |
| FusedAdam+Foreach | ~45 | 1 | 6 |
| Transformer 注意力 | 17 | 210 | 0 |
| 稀疏+量化+Nested+分布式 | ~40 | 16 | 10 |
| Caffe2 算子+优化器 | ~267 | 330 | 3 |
| **总计** | **~543** | **740** | **278** |

---

## 一、激活函数 + Dropout + RNN

> 大部分激活函数使用 `gpu_kernel()` 框架生成，实际入口为 `CUDALoops.cuh` 中的 `vectorized_elementwise_kernel` 或 `unrolled_elementwise_kernel`。

| 算子名 | 功能 | 公式 | torch API | GPU 核函数 |
|--------|------|------|-----------|-----------|
| abs | 绝对值 | $y=\|x\|$ | `torch.abs` | `AbsKernel.cu` (框架生成, 2次 gpu_kernel) |
| elu | ELU 激活 | $y=\max(0,x)+\min(0,\alpha(e^x-1))$ | `torch.nn.functional.elu` | `ActivationEluKernel.cu` (框架生成, 2次) |
| elu_backward | ELU 反传 | — | autograd | 同上 |
| gelu | GELU 激活 | $y=x\Phi(x)$ | `torch.nn.functional.gelu` | `ActivationGeluKernel.cu` (框架生成, 4次: tanh近似/精确+fwd/bwd) |
| glu | GLU 门控线性 | $y=x_1\otimes\sigma(x_2)$ | `torch.nn.functional.glu` | `ActivationGluKernel.cu` (框架生成, 2次 fwd) + `glu_backward_kernel`(L76, 显式) |
| hardshrink | 硬收缩 | $y=\begin{cases}x & \|x\|>\lambda \\ 0 & \text{else}\end{cases}$ | `torch.nn.functional.hardshrink` | `ActivationHardshrinkKernel.cu` (框架生成) |
| hardsigmoid | 硬 Sigmoid | $y=\text{clip}(\frac{x}{6}+\frac{1}{2})$ | `torch.nn.functional.hardsigmoid` | `ActivationHardsigmoidKernel.cu` (框架生成, 2次) |
| hardswish | 硬 Swish | $y=x\cdot\text{hardsigmoid}(x)$ | `torch.nn.functional.hardswish` | `ActivationHardswishKernel.cu` (框架生成, 2次) |
| hardtanh | 硬 Tanh | $y=\text{clip}(x,\text{min},\text{max})$ | `torch.nn.functional.hardtanh` | `ActivationHardtanhKernel.cu` (框架生成, bwd) |
| leaky_relu | Leaky ReLU | $y=\begin{cases}x & x>0 \\ \alpha x & \text{else}\end{cases}$ | `torch.nn.functional.leaky_relu` | `ActivationLeakyReluKernel.cu` (框架生成, 2次) |
| log_sigmoid | Log Sigmoid | $y=\log\sigma(x)= -\max(-x,0)-\log(1+e^{-\|x\|})$ | `torch.nn.functional.logsigmoid` | `ActivationLogSigmoidKernel.cu` (框架生成, 2次) |
| mish | Mish 激活 | $y=x\tanh(\text{softplus}(x))$ | `torch.nn.functional.mish` | `ActivationMishKernel.cu` (框架生成, 2次) |
| prelu | PReLU | $y=\max(0,x)+\alpha\min(0,x)$ | `torch.nn.PReLU` | `ActivationPreluKernel.cu` (框架生成, 2次) |
| silu | SiLU (Swish) | $y=x\sigma(x)$ | `torch.nn.functional.silu` | `ActivationSiluKernel.cu` (框架生成, 2次) |
| softplus | Softplus | $y=\frac{1}{\beta}\log(1+e^{\beta x})$ | `torch.nn.functional.softplus` | `ActivationSoftplusKernel.cu` (框架生成, 2次) |
| softshrink | 软收缩 | $y=\begin{cases}x-\lambda & x>\lambda \\ 0 & \|x\|\le\lambda \\ x+\lambda & x<-\lambda\end{cases}$ | `torch.nn.functional.softshrink` | `ActivationSoftshrinkKernel.cu` (框架生成, 2次) |
| threshold | 阈值激活 | $y=\begin{cases}x & x>\theta \\ v & \text{else}\end{cases}$ | `torch.nn.functional.threshold` | `ActivationThresholdKernel.cu` (框架生成) |
| rrelu_with_noise | 随机泄漏ReLU | $y=\begin{cases}x & x\ge0 \\ U(\ell,u)\cdot x & x<0\end{cases}$ | `torch.nn.functional.rrelu` | `RreluWithNoise.cu:L23` `rrelu_with_noise_cuda_kernel` (显式) |
| dropout | 随机失活 | $y=\frac{x\cdot\text{mask}}{1-p}$ | `torch.nn.functional.dropout` | `Dropout.cu` (框架生成) |
| _thnn_fused_lstm_cell | LSTM 前向 | 门控: $i,f,o,g$ | `torch._thnn_fused_lstm_cell` | `RNN.cu:L100` `lstm_cell_forward` (显式) |
| _thnn_fused_lstm_cell_backward | LSTM 反传 | — | autograd | `RNN.cu:L187` `lstm_cell_backward` (显式) |
| _thnn_fused_gru_cell | GRU 前向 | 门控: $r,z,n$ | `torch._thnn_fused_gru_cell` | `RNN.cu:L252` `gru_cell_forward` (显式) |
| _thnn_fused_gru_cell_backward | GRU 反传 | — | autograd | `RNN.cu:L322` `gru_cell_backward` (显式) |

---

## 二、逐元素运算 (一元 + 二元 + 特殊函数)

> 详见独立报告：[pointwise_unary_binary_cuda_ops.md](../pointwise_unary_binary_cuda_ops.md)
>
> **总计 ~123 个算子**，几乎全部使用 `gpu_kernel()` 框架生成。仅 `cross_kernel`(CrossKernel.cu:L11) 为显式 `__global__`。
> 最终入口：`CUDALoops.cuh` → `vectorized_elementwise_kernel<4>` / `unrolled_elementwise_kernel`。
>
> 子类别：
> - **二元算术** (~30): add, sub, mul, div_true/floor/trunc, pow, remainder, fmod, atan2, lerp, addcmul, addcdiv 等
> - **二元逻辑/位运算** (~9): bitwise_and/or/xor, logical_and/or/xor, heaviside, gcd, lcm
> - **一元三角** (12): acos, acosh, asin, asinh, atan, atanh, cos, cosh, sin, sinh, tan, tanh
> - **一元数学** (~30): abs, neg, sign, floor, ceil, trunc, frac, log, log10, log1p, log2, exp, sqrt, rsqrt, sigmoid, logit, erf, erfc, erfinv, erfcx 等
> - **特殊数学函数** (12): airy_ai, bessel_j0/j1/y0/y1, modified_bessel_i0/i1/k0/k1, scaled_modified_bessel_k0/k1, spherical_bessel_j0
> - **特殊多项式** (12): chebyshev_t/u/v/w, shifted_chebyshev_t/u/v/w, hermite_h/he, laguerre_l, legendre_p
> - **其他** (~10): igamma, igammac, zeta, sinc, nan_to_num, complex, polar, cross

---

## 三、池化 + 上采样

### 3.1 池化 (~24 个算子，全部显式 `__global__`)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| adaptive_avg_pool2d | 自适应平均池化2D | `torch.nn.functional.adaptive_avg_pool2d` | `AdaptiveAveragePooling.cu:L53` adaptive_average_pool, :L113 adaptive_average_gradinput, :L169 atomic_adaptive_average_gradinput, :L230 adaptive_average_pool_nhwc, :L328 adaptive_average_gradinput_nhwc |
| adaptive_avg_pool3d | 自适应平均池化3D | `torch.nn.functional.adaptive_avg_pool3d` | `AdaptiveAveragePooling3d.cu:L52` adaptiveaveragepool, :L153 adaptiveaveragegradinput, :L251 atomicadaptiveaveragegradinput |
| adaptive_max_pool2d | 自适应最大池化2D | `torch.nn.functional.adaptive_max_pool2d` | `AdaptiveMaxPooling2d.cu:L46` adaptivemaxpool, :L112 adaptivemaxgradinput, :L159 atomicadaptivemaxgradinput |
| adaptive_max_pool3d | 自适应最大池化3D | `torch.nn.functional.adaptive_max_pool3d` | `AdaptiveMaxPooling3d.cu:L46` adaptivemaxpool, :L160 adaptivemaxgradinput, :L236 atomicadaptivemaxgradinput |
| avg_pool2d | 平均池化2D | `torch.nn.functional.avg_pool2d` | `AveragePool2d.cu:L33` avg_pool2d_out_cuda_frame, :L82 ..._nhwc, :L131 ..._backward, :L187 ..._backward_nhwc |
| avg_pool3d | 平均池化3D | `torch.nn.functional.avg_pool3d` | `AveragePool3d.cu:L36` avg_pool3d_cuda_update_output, :L171 ..._stride1, :L216 ..._atomic, :L275 ..._grad_input |
| max_pool2d_with_indices | 最大池化2D(带索引) | `torch.nn.functional.max_pool2d` | `DilatedMaxPool2d.cu:L45` max_pool_forward_nchw, :L84 max_pool_forward_nhwc, :L177 max_pool_backward_nchw, :L210 max_pool_backward_nhwc |
| max_pool3d_with_indices | 最大池化3D(带索引) | `torch.nn.functional.max_pool3d` | `DilatedMaxPool3d.cu:L34` max_pool3d_with_indices_single_out_frame, :L186 ..._backward |
| fractional_max_pool2d | 分数最大池化2D | `torch.nn.functional.fractional_max_pool2d` | `FractionalMaxPool2d.cu:L47` fractional_max_pool2d_out_cuda_frame, :L104 ..._backward |
| fractional_max_pool3d | 分数最大池化3D | `torch.nn.functional.fractional_max_pool3d` | `FractionalMaxPool3d.cu:L54` fractional_max_pool3d_out_frame, :L120 ..._backward |
| max_unpool2d | 最大反池化2D | `torch.nn.functional.max_unpool2d` | `MaxUnpooling.cu:L31` max_unpooling2d_forward_kernel, :L75 max_unpooling2d_backward_kernel |
| max_unpool3d | 最大反池化3D | `torch.nn.functional.max_unpool3d` | `MaxUnpooling.cu:L53` max_unpooling3d_forward_kernel, :L95 max_unpooling3d_backward_kernel |

### 3.2 上采样 (~16 个算子，全部显式 `__global__`)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| upsample_bicubic2d | 双三次上采样2D | `torch.nn.functional.upsample_bicubic2d` | `UpSampleBicubic2d.cu:L24` upsample_bicubic2d_out_frame, :L99 ..._backward |
| upsample_bilinear2d | 双线性上采样2D | `torch.nn.functional.upsample_bilinear2d` | `UpSampleBilinear2d.cu:L35` upsample_bilinear2d_out_frame, :L84 ..._nhwc, :L133 ..._backward, :L198 ..._backward_nhwc |
| _upsample_bilinear2d_aa | 双线性AA上采样 | `torch.nn.functional.upsample_bilinear2d(antialias)` | `UpSampleBilinear2d.cu:L474` upsample_gen2d_aa_out_frame, :L567 ..._backward |
| _upsample_bicubic2d_aa | 双三次AA上采样 | `torch.nn.functional.upsample_bicubic2d(antialias)` | 同上文件 |
| upsample_linear1d | 线性上采样1D | `torch.nn.functional.upsample_linear1d` | `UpSampleLinear1d.cu:L27` upsample_linear1d_out_frame, :L74 ..._backward |
| upsample_nearest1d | 最近邻上采样1D | `torch.nn.functional.upsample_nearest1d` | `UpSampleNearest1d.cu:L38` upsample_nearest1d_out_frame, :L70 ..._backward |
| _upsample_nearest_exact1d | 精确最近邻1D | `torch._upsample_nearest_exact1d` | 同上文件 |
| upsample_nearest2d | 最近邻上采样2D | `torch.nn.functional.upsample_nearest2d` | `UpSampleNearest2d.cu:L41` upsample_nearest2d_out_frame, :L84 ..._nhwc, :L114 ..._backward, :L166 ..._backward_nhwc |
| _upsample_nearest_exact2d | 精确最近邻2D | `torch._upsample_nearest_exact2d` | 同上文件 |
| upsample_nearest3d | 最近邻上采样3D | `torch.nn.functional.upsample_nearest3d` | `UpSampleNearest3d.cu:L43` upsample_nearest3d_out_frame, :L88 ..._backward |
| _upsample_nearest_exact3d | 精确最近邻3D | `torch._upsample_nearest_exact3d` | 同上文件 |
| upsample_trilinear3d | 三线性上采样3D | `torch.nn.functional.upsample_trilinear3d` | `UpSampleTrilinear3d.cu:L40` upsample_trilinear3d_out_frame, :L124 ..._backward |

---

## 四、卷积 + 归一化 + Padding

### 4.1 卷积 (7 个算子)

| 算子名 | 功能 | 公式 | torch API | GPU 核函数 |
|--------|------|------|-----------|-----------|
| slow_conv2d | 2D卷积(im2col+GEMM) | $Y=W\cdot\text{im2col}(X)+b$ | `torch.nn.functional.conv2d`(slow回退) | `ConvolutionMM2d.cu` — 无显式kernel，使用im2col.cuh + cuBLAS |
| conv_depthwise2d | 深度可分离2D卷积 | $Y[n,c]=\sum_{kH,kW}X[n,c,h',w']\cdot W[c,0,kH,kW]$ | `torch.nn.functional.conv2d(groups=C_in)` | `DepthwiseConv2d.cu:L34` conv_depthwise2d_forward_kernel, :L105 conv_depthwise2d_backward_kernel, :L176 conv_depthwise2d_grad_weight_kernel |
| conv_depthwise3d | 深度可分离3D卷积 | 同上3D版 | `torch.nn.functional.conv3d(groups=C_in)` | `DepthwiseConv3d.cu:L28` conv_depthwise3d_cuda_kernel, :L101 ..._backward_input, :L182 ..._backward_weight |
| slow_conv_transpose2d | 2D转置卷积 | $Y=\text{col2im}(W^T X)+b$ | `torch.nn.functional.conv_transpose2d`(slow) | `NaiveConvolutionTranspose2d.cu` — 无显式kernel，使用im2col/col2im + cuBLAS |
| slow_conv_transpose3d | 3D转置卷积 | $Y=\text{col2vol}(W^T X)+b$ | `torch.nn.functional.conv_transpose3d`(slow) | `NaiveConvolutionTranspose3d.cu` — 无显式kernel，使用vol2col/col2vol + cuBLAS |
| slow_conv_dilated2d | 膨胀2D卷积 | $Y=W\cdot\text{im2col}_{dilated}(X)+b$ | `torch.nn.functional.conv2d`(dilation>1) | `NaiveDilatedConvolution.cu` — 无显式kernel，im2col+GEMM (dim=2) |
| slow_conv_dilated3d | 膨胀3D卷积 | $Y=W\cdot\text{vol2col}_{dilated}(X)+b$ | `torch.nn.functional.conv3d`(dilation>1) | 同上文件 (dim=3) |

### 4.2 归一化 (11 个算子)

| 算子名 | 功能 | 公式 | torch API | GPU 核函数 |
|--------|------|------|-----------|-----------|
| batch_norm | 批归一化 | $y=\gamma\frac{x-\mu_B}{\sqrt{\sigma_B^2+\epsilon}}+\beta$ | `torch.nn.BatchNorm*d` | `Normalization.cuh:L269` batch_norm_collect_statistics_kernel, :L212 batch_norm_transform_input_kernel, :L1088 ..._channels_last + 框架gpu_kernel(7次) |
| batch_norm_backward | BN反传 | — | autograd | `Normalization.cuh:L356` batch_norm_backward_kernel + 框架gpu_kernel |
| batch_norm_backward_reduce | BN约减反传 | $d\gamma,d\beta,\text{sum\_dy}$ | 内部 | `Normalization.cuh:L473` batch_norm_backward_reduce_kernel, :L1167 ..._channels_last |
| batch_norm_backward_elemt | BN逐元素反传 | $dX=\text{reduce结果}\cdot\gamma\cdot\text{invstd}$ | 内部 | `Normalization.cuh:L546` batch_norm_backward_elemt_kernel, :L1378 ..._channels_last |
| batch_norm_update_stats | BN更新running stats | $\text{running}=m\cdot\text{batch}+(1-m)\cdot\text{running}$ | 内部 | `Normalization.cu` 框架gpu_kernel_multiple_outputs(2次) |
| instance_norm | 实例归一化 | 同BN，每$(n,c)$独立 | `torch.nn.InstanceNorm*d` | **无独立kernel** — reshape为$(1,N\cdot C,H,W)$后调用batch_norm |
| layer_norm | 层归一化 | $y=\gamma\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta$ | `torch.nn.LayerNorm` | `layer_norm_kernel.cu:L293` vectorized_layer_norm_kernel(快速), :L47 RowwiseMomentsCUDAKernel, :L86 LayerNormForwardCUDAKernel |
| layer_norm_backward | LN反传 | — | autograd | `layer_norm_kernel.cu:L372` layer_norm_grad_input_kernel, :L387 GammaBetaBackwardSimpleCUDAKernel, :L418 ..._32x32, :L521 GammaBetaBackwardCUDAKernel |
| group_norm | 组归一化 | 同LN，每组独立 | `torch.nn.GroupNorm` | `group_norm_kernel.cu:L32` RowwiseMomentsCUDAKernel, :L75 ComputeFusedParamsCUDAKernel + 框架gpu_kernel(11次) |
| group_norm_backward | GN反传 | — | autograd | `group_norm_kernel.cu:L278` ComputeInternalGradientsCUDAKernel, :L309 ComputeBackwardFusedParamsCUDAKernel, :L357/393 GammaBetaBackwardCUDAKernel1/2 + 框架gpu_kernel |

### 4.3 Padding (12 个算子，全部显式 `__global__`)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| reflection_pad1d | 反射填充1D | `torch.nn.ReflectionPad1d` | `ReflectionPad.cu:L96` reflection_pad1d_out_kernel |
| reflection_pad1d_backward | 反射填充1D反传 | autograd | `ReflectionPad.cu:L110` reflection_pad1d_backward_out_kernel |
| reflection_pad2d | 反射填充2D | `torch.nn.ReflectionPad2d` | `ReflectionPad.cu:L125` reflection_pad2d_out_kernel |
| reflection_pad2d_backward | 反射填充2D反传 | autograd | `ReflectionPad.cu:L145` reflection_pad2d_backward_out_kernel |
| reflection_pad3d | 反射填充3D | `torch.nn.ReflectionPad3d` | `ReflectionPad.cu:L213` reflection_pad3d_out_kernel |
| reflection_pad3d_backward | 反射填充3D反传 | autograd | `ReflectionPad.cu:L242` reflection_pad3d_backward_out_kernel |
| replication_pad1d | 复制填充1D | `torch.nn.ReplicationPad1d` | `ReplicationPadding.cu:L41` replication_pad_forward_kernel1d |
| replication_pad1d_backward | 复制填充1D反传 | autograd | `ReplicationPadding.cu:L65` replication_pad_backward_kernel |
| replication_pad2d | 复制填充2D | `torch.nn.ReplicationPad2d` | `ReplicationPadding.cu:L89` replication_pad_forward_kernel2d |
| replication_pad2d_backward | 复制填充2D反传 | autograd | `ReplicationPadding.cu:L118` replication_pad_backward_kernel |
| replication_pad3d | 复制填充3D | `torch.nn.ReplicationPad3d` | `ReplicationPadding.cu:L147` replication_pad_forward_kernel3d |
| replication_pad3d_backward | 复制填充3D反传 | autograd | `ReplicationPadding.cu:L186` replication_pad_backward_kernel |

---

## 五、规约 + 排序 + 比较

### 5.1 规约 (~15 个算子)

> 大部分规约算子使用 CUB 库 (cub::DeviceReduce::Reduce) 或 thrust，无显式 `__global__` kernel。

| 算子名 | 功能 | 公式 | torch API | GPU 核函数 |
|--------|------|------|-----------|-----------|
| amin | 最小值(沿维度) | $\min(x_i)$ | `torch.amin` | `ReduceAMinMaxKernel.cu` — CUB/thrust 框架 |
| amax | 最大值(沿维度) | $\max(x_i)$ | `torch.amax` | 同上 |
| argmax | 最大值索引 | $\arg\max(x_i)$ | `torch.argmax` | `ReduceArgMaxKernel.cu` — CUB/thrust 框架 |
| argmin | 最小值索引 | $\arg\min(x_i)$ | `torch.argmin` | `ReduceArgMinKernel.cu` — CUB/thrust 框架 |
| sum | 求和 | $\sum x_i$ | `torch.sum` | `ReduceSumProdKernel.cu` — CUB/thrust 框架 |
| nansum | 忽略NaN求和 | $\sum_{x_i\ne\text{NaN}} x_i$ | `torch.nansum` | 同上 |
| prod | 连乘 | $\prod x_i$ | `torch.prod` | 同上 |
| max | 最大值+索引 | $\max, \arg\max$ | `torch.max` | `ReduceMaxValuesKernel.cu` — CUB/thrust 框架 |
| min | 最小值+索引 | $\min, \arg\min$ | `torch.min` | `ReduceMinValuesKernel.cu` — CUB/thrust 框架 |
| mean | 均值 | $\bar{x}$ | `torch.mean` | `ReduceMomentKernel.cu` — CUB/thrust 框架 |
| std/var | 标准差/方差 | $\sigma^2=\frac{1}{N}\sum(x_i-\bar{x})^2$ | `torch.std` / `torch.var` | 同上 |
| norm | 范数 | $\|x\|_p$ | `torch.norm` | `ReduceNormKernel.cu` — CUB/thrust 框架 |
| segment_reduce | 分段规约 | 各段独立规约 | `torch.segment_reduce` | `SegmentReduce.cu:L87` segment_reduce_forward_kernel, :L157 segment_reduce_backward_kernel, :L66 post_sum_div_kernel |
| logical_and/or | 逻辑规约 | $\forall/\exists$ | `torch.all` / `torch.any` | `ReduceLogicKernel.cu` — CUB/thrust 框架 |

### 5.2 排序/查找 (~10 个算子)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| sort | 排序 | `torch.sort` | `Sort.cu` — CUB DeviceRadixSort |
| sort_stable | 稳定排序 | `torch.sort(stable=True)` | `SortStable.cu:L56` sort_postprocess_kernel, :L80 fill_index_and_segment_kernel, :L93 fill_reverse_indices_kernel + CUB |
| kthvalue | 第k小值 | `torch.kthvalue` | `Sorting.cu:L24` gatherKthValue |
| median | 中位数 | `torch.median` | `Sorting.cu:L92` gatherMedian |
| topk | 前k个最大值 | `torch.topk` | `TensorTopK.cu:L40` gatherTopK, :L238 fill, :L249 radixFindKthValues, :L400 computeBlockwiseWithinKCounts, :L478 computeBlockwiseKthCounts |
| searchsorted | 二分搜索 | `torch.searchsorted` | `Bucketization.cu:L62` searchsorted_cuda_kernel |
| mode | 众数 | `torch.mode` | `TensorModeKernel.cu` — CUB/thrust 框架 |
| unique | 去重 | `torch.unique` | `UniqueCub.cu:L24` adjacent_difference_kernel, :L33 scatter_kernel, :L194 unique_bool_write_inverse_indices, :L211 unique_bool_write_output + CUB |
| nonzero | 非零元素索引 | `torch.nonzero` | `Nonzero.cu:L37` write_indices |

### 5.3 比较运算 (~13 个算子)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| eq | 等于 | `torch.eq` | `CompareEQKernel.cu` — 框架gpu_kernel |
| ne | 不等于 | `torch.ne` | 同上 |
| lt | 小于 | `torch.lt` | `CompareKernels.cu` — 框架gpu_kernel(2次) |
| le | 小于等于 | `torch.le` | 同上 |
| gt | 大于 | `torch.gt` | 同上 |
| ge | 大于等于 | `torch.ge` | 同上 |
| where | 条件选择 | `torch.where` | `TensorCompare.cu` — 框架gpu_kernel |
| isposinf | 正无穷判断 | `torch.isposinf` | 同上 |
| isneginf | 负无穷判断 | `torch.isneginf` | 同上 |
| clamp | 截断 | $y=\text{clip}(x,\text{min},\text{max})$ | `TensorCompare.cu` — 框架gpu_kernel |
| clamp_min | 下界截断 | $y=\max(x,\text{min})$ | 同上 |
| clamp_max | 上界截断 | $y=\min(x,\text{max})$ | 同上 |
| _assert_async | 异步断言 | 内部 | `TensorCompare.cu:L105` _assert_async_cuda_kernel (显式) |

---

## 六、Scatter/Gather/Index + 形状变换 + Embedding + 损失 + 分布采样

### 6.1 Scatter/Gather/Indexing (~12 个算子)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| scatter | 散射写入 | `torch.scatter` | `ScatterGatherKernel.cu:L88` _scatter_gather_elementwise_kernel + 框架分发 |
| scatter_ | 原位散射 | `Tensor.scatter_` | 同上 |
| scatter_add | 散射累加 | `torch.scatter_add` | 同上 |
| gather | 聚合读取 | `torch.gather` | 同上 |
| index | 索引取值 | `torch.index` | `IndexKernel.cu:L27` index_elementwise_kernel + 框架gpu_kernel |
| index_fill | 索引填充 | `torch.index_fill` | 同上 |
| index_copy | 索引复制 | `torch.index_copy` | 同上 |
| index_put | 索引赋值 | `torch.index_put` | 同上 |
| index_add | 索引累加 | `torch.index_add` | `Indexing.cu:L730` indexFuncSmallIndex, :L779 indexFuncLargeIndex, :L1224 indexSelectSmallIndex, :L1267 indexSelectLargeIndex + 框架gpu_kernel(5次) |
| index_reduce | 索引规约 | `torch.index_reduce` | 同上 |
| index_select | 索引选择 | `torch.index_select` | 同上 |
| put | 元素赋值 | `torch.put` | `IndexKernel.cu` |
| take | 元素取值 | `torch.take` | 同上 |
| masked_scatter | 掩码散射 | `torch.masked_scatter` | `IndexKernel.cu:L347` masked_scatter_size_check |
| flip | 翻转 | `torch.flip` | `IndexKernel.cu` + `TensorTransformations.cu:L27` kernel_pointwise_flip_apply2, :L50 flip_cuda_kernel |
| roll | 滚动 | `torch.roll` | `TensorTransformations.cu:L84` roll_cuda_kernel |

### 6.2 形状/变换 (~14 个算子)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| cat | 拼接 | `torch.cat` | `Shape.cu:L143` CatArrayBatchedCopy, :L184 CatArrayBatchedCopy_aligned16_contig |
| repeat | 重复 | `torch.repeat` | `Repeat.cu:L14` compute_cuda_kernel |
| col2im | 列转图像 | `torch.nn.functional.fold` | `Col2Im.cu` — 框架gpu_kernel |
| im2col | 图像转列 | `torch.nn.functional.unfold` | `Im2Col.cu` — 框架gpu_kernel |
| tril | 下三角 | `torch.tril` | `TriangularOps.cu:L28` triu_tril_kernel |
| triu | 上三角 | `torch.triu` | 同上 |
| unfold_backward | unfold反传 | autograd | `UnfoldBackwardKernel.cu:L24` _unfold_backward_elementwise_kernel |
| copy_ | 张量复制 | `Tensor.copy_` | `Copy.cu` — 框架gpu_kernel(3次) |
| linspace | 等间距序列 | `torch.linspace` | `RangeFactories.cu:L40` elementwise_kernel_with_index |
| logspace | 对数间距序列 | `torch.logspace` | 同上 |
| arange | 范围序列 | `torch.arange` | 同上 |
| randperm | 随机排列 | `torch.randperm` | `Randperm.cu` — CUB排序 |
| tril_indices | 下三角索引 | `torch.tril_indices` | `TensorFactories.cu` — CPU计算 |
| _local_scalar_dense | 标量提取 | 内部 | `CUDAScalar.cu` — 框架gpu_kernel |

### 6.3 Embedding (~7 个算子)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| embedding | 嵌入查找 | `torch.nn.functional.embedding` | `Embedding.cu` — 框架gpu_kernel |
| embedding_dense_backward | 嵌入反传(稠密) | autograd | `Embedding.cu:L135` embedding_backward_kernel |
| embedding_renorm | 嵌入重归一化 | 内部 | `Embedding.cu:L197` renorm_kernel |
| embedding_backward | 嵌入反传(稀疏) | autograd | `EmbeddingBackwardKernel.cu:L81` compute_grad_weight_bags, :L124 compute_grad_weight, :L160 sum_and_scatter, :L193 compute_num_of_partial_segments |
| embedding_bag | 嵌入袋 | `torch.nn.functional.embedding_bag` | `EmbeddingBag.cu:L65` EmbeddingBag_updateOutputKernel_max, :L115 ..._sum_mean, :L243 ..._accGradParametersKernel_max, :L474 ..._per_sample_weights_backward |
| embedding_bag_backward | 嵌入袋反传 | autograd | 同上 |

### 6.4 损失函数 (~10 个算子)

| 算子名 | 功能 | 公式 | torch API | GPU 核函数 |
|--------|------|------|-----------|-----------|
| binary_cross_entropy | 二元交叉熵 | $-\frac{1}{N}\sum[y\log\hat{y}+(1-y)\log(1-\hat{y})]$ | `torch.nn.BCELoss` | `Loss.cu` — 框架gpu_kernel |
| nll_loss | 负对数似然 | $-\frac{1}{N}\sum x_{y_i}$ | `torch.nn.NLLLoss` | `Loss.cu:L172` nll_loss_forward_no_reduce_cuda_kernel, :L194 ..._reduce_1d, :L230 ..._reduce_2d, :L408 ..._backward_no_reduce, :L429 ..._backward_reduce_1d, :L452 ..._backward_reduce_2d |
| ctc_loss | CTC损失 | — | `torch.nn.CTCLoss` | `LossCTC.cu` — 框架gpu_kernel(4次) |
| multilabel_margin_loss | 多标签间隔 | — | `torch.nn.MultiLabelMarginLoss` | `MultiLabelMarginCriterion.cu:L57` multilabel_margin_loss_forward_kernel, :L129 ..._backward_kernel |
| multi_margin_loss | 多间隔 | $\sum\max(0,\delta+x_j-x_{y_i})^p$ | `torch.nn.MultiMarginLoss` | `MultiMarginLoss.cu:L24` MultiMarginLoss_forward_kernel, :L69 ..._backward_kernel |
| nll_loss2d | 2D NLL损失 | 同nll_loss, 2D版 | `torch.nn.NLLLoss2d` | `NLLLoss2d.cu:L49` nll_loss2d_forward_no_reduce_kernel, :L79 ..._forward_kernel, :L135 ..._backward |
| bincount | 计数统计 | — | `torch.bincount` | `SummaryOps.cu` — CUB/thrust |
| histc | 直方图 | — | `torch.histc` | `SummaryOps.cu:L65` kernelHistogram1D |

### 6.5 分布采样 (~16 个算子)

> 分布采样算子均通过 `DistributionTemplates.h` 中的 `distribution_elementwise_grid_stride_kernel` 框架生成。

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| bernoulli | 伯努利采样 | `torch.bernoulli` | `DistributionBernoulli.cu` — 框架生成 |
| cauchy | 柯西采样 | `torch.cauchy_` | `DistributionCauchyKernel.cu` — 框架生成 |
| exponential | 指数采样 | `torch.exponential_` | `DistributionExponentialKernel.cu` — 框架生成 |
| geometric | 几何采样 | `torch.geometric_` | `DistributionGeometricKernel.cu` — 框架生成 |
| log_normal | 对数正态采样 | `torch.log_normal_` | `DistributionLogNormalKernel.cu` — 框架生成 |
| normal | 正态采样 | `torch.normal` | `DistributionNormal.cu` — 框架生成 |
| random | 随机整数 | `torch.randint` | `DistributionRandomKernel.cu` — 框架生成 |
| uniform | 均匀采样 | `torch.uniform_` | `DistributionUniform.cu` — 框架生成 |
| poisson | 泊松采样 | `torch.poisson` | `Distributions.cu` — 框架gpu_kernel(3次) |
| gamma | Gamma采样 | `torch._standard_gamma` | 同上 |
| binomial | 二项采样 | `torch.binomial` | 同上 |
| multinomial | 多项采样 | `torch.multinomial` | `MultinomialKernel.cu:L51` renormRowsL1, :L190 sampleMultinomialOnce |

---

## 七、Softmax + GridSampler + AMP + 其他

| 算子名 | 功能 | 公式 | torch API | GPU 核函数 |
|--------|------|------|-----------|-----------|
| softmax | Softmax | $\text{softmax}(x_i)=\frac{e^{x_i}}{\sum e^{x_j}}$ | `torch.nn.functional.softmax` | `SoftMax.cu:L215` cunn_SpatialSoftMaxForward, :L273 cunn_SpatialSoftMaxBackward, :L627 cunn_SoftMaxForward, :L670 cunn_SoftMaxBackward |
| log_softmax | Log-Softmax | $\log\text{softmax}(x_i)$ | `torch.nn.functional.log_softmax` | 同上 |
| grid_sampler_2d | 2D网格采样 | — | `torch.nn.functional.grid_sample` | `GridSampler.cu:L26` grid_sampler_2d_kernel, :L312 grid_sampler_2d_backward_kernel |
| grid_sampler_3d | 3D网格采样 | — | `torch.nn.functional.grid_sample(3d)` | `GridSampler.cu:L156` grid_sampler_3d_kernel, :L518 grid_sampler_3d_backward_kernel |
| _amp_update_scale | AMP缩放更新 | — | 内部 | `AmpKernels.cu:L181` amp_update_scale_cuda_kernel + 框架gpu_kernel |
| _amp_non_finite_check | AMP非有限检查 | — | 内部 | `AmpKernels.cu` — 框架gpu_kernel |
| pdist | 成对距离 | $\|x_i-x_j\|_p$ | `torch.pdist` | `DistanceKernel.cu:L96` pdist_kernel_cuda_impl, :L155 pdist_backward_kernel_cuda_impl |
| cdist | 成批距离 | — | `torch.cdist` | `DistanceKernel.cu:L188` cdist_kernel_cuda_impl, :L123 cdist_backward_kernel_cuda_impl |
| _fft_fill_with_conjugate_symmetry | FFT共轭对称填充 | — | 内部 | `SpectralOps.cu:L75` _fft_conjugate_copy_kernel |

---

## 八、FusedAdam + Foreach (批量tensor运算)

### 8.1 FusedAdam 优化器 (6 个算子)

> FusedAdam 文件使用模板和宏注册，自动扫描未检测到显式 `__global__` 或注册宏。
> 实际使用 `gpu_kernel()` 生成 `vectorized_elementwise_kernel`。

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| _fused_adam | 融合Adam | `torch._fused_adam` | `FusedAdamKernel.cu` — 框架gpu_kernel |
| _fused_adamw | 融合AdamW | `torch._fused_adamw` | `FusedAdamWKernel.cu` — 框架gpu_kernel |
| _fused_adam_impl | Adam实现(amsgrad=false) | 内部 | `fused_adam_impl.cu` — 框架gpu_kernel |
| _fused_adam_amsgrad_impl | Adam实现(amsgrad=true) | 内部 | `fused_adam_amsgrad_impl.cu` — 框架gpu_kernel |
| _fused_adamw_impl | AdamW实现(amsgrad=false) | 内部 | `fused_adamw_impl.cu` — 框架gpu_kernel |
| _fused_adamw_amsgrad_impl | AdamW实现(amsgrad=true) | 内部 | `fused_adamw_amsgrad_impl.cu` — 框架gpu_kernel |

### 8.2 Foreach 批量运算 (~39 个算子，宏生成)

> Foreach 算子使用 `FOREACH_BINARY_OP` / `FOREACH_UNARY_OP` 等宏批量生成，对 tensor list 的每个元素执行相同操作。
> 每个同名算子在不同文件中是不同输入类型变体(List/Scalar/ScalarList/ScalarTensor)。

**去重后独立算子名** (~39 个):
`_foreach_abs, _foreach_acos, _foreach_asin, _foreach_atan, _foreach_add, _foreach_addcdiv, _foreach_addcmul, _foreach_ceil, _foreach_clamp_max, _foreach_clamp_min, _foreach_copy, _foreach_cos, _foreach_cosh, _foreach_div, _foreach_erf, _foreach_erfc, _foreach_exp, _foreach_expm1, _foreach_floor, _foreach_frac, _foreach_lerp, _foreach_lgamma, _foreach_log, _foreach_log10, _foreach_log1p, _foreach_log2, _foreach_mul, _foreach_neg, _foreach_norm, _foreach_pow, _foreach_reciprocal, _foreach_round, _foreach_sigmoid, _foreach_sign, _foreach_sin, _foreach_sinh, _foreach_sqrt, _foreach_sub, _foreach_tan, _foreach_tanh, _foreach_trunc, _foreach_zero`

| 文件 | 宏模式 | 覆盖算子 |
|------|--------|---------|
| ForeachBinaryOpList.cu | FOREACH_BINARY_OP (List版, 7个宏) | add/sub/mul/div/pow/clamp_max/clamp_min |
| ForeachBinaryOpScalar.cu | FOREACH_BINARY_OP_SCALAR (6个宏) | add/sub/mul/div/pow/clamp_max |
| ForeachBinaryOpScalarList.cu | FOREACH_BINARY_OP_SCALARLIST (6个宏) | add/sub/mul/div/pow/clamp_min |
| ForeachBinaryOpScalarTensor.cu | FOREACH_BINARY_OP_SCALARTENSOR (1个宏) | add |
| ForeachPointwiseOp.cu | — | addcmul, addcdiv |
| ForeachReduceOp.cu | 显式kernel | norm (`L96 lpnorm_cleanup`) |
| ForeachTernaryOp.cu | — | lerp |
| ForeachUnaryOp.cu | — | abs/acos/asin/.../trunc/zero (~29个) |

---

## 九、Transformer 注意力算子 (17 个算子)

> 注意力算子分为 3 层：通用入口 + Flash Attention + Memory-Efficient Attention。
> Flash/Mem-Eff 的 .cu 文件是同一算子的模板实例化（按 dtype、alignment、SM arch 特化）。

### 9.1 通用入口 (attention.cu)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| transform_bias_rescale_qkv | QKV变换+缩放 | 内部 | `attention.cu:L57` transform_bias_rescale_qkv_kernel, :L158 transform_bias_rescale_qkv_add_padding_kernel |
| _fused_sdp_choice | SDP后端选择 | 内部 | — (逻辑判断) |
| _flash_attention_forward | Flash前向入口 | `torch._flash_attention_forward` | 调用flash_attn模板 |
| _flash_attention_backward | Flash反向入口 | `torch._flash_attention_backward` | 调用flash_attn模板 |
| _efficient_attention_forward | MemEff前向入口 | `torch._efficient_attention_forward` | 调用cutlass模板 |
| _efficient_attention_backward | MemEff反向入口 | `torch._efficient_attention_backward` | 调用cutlass模板 |
| triton_scaled_dot_attention | Triton SDP | 内部 | — (Triton后端) |
| _fill_mem_eff_dropout_mask | 填充dropout掩码 | 内部 | `attention.cu:L1123` rand_uniform_kernel |
| native_multi_head_attention | 传统MHA | `torch.nn.MultiheadAttention` | — (调用cuBLAS+softmax) |

### 9.2 Flash Attention (fmha_*.cu)

> `__global__` kernel 在头文件 `fmha_*_launch_template.h` 中定义，.cu 文件是模板显式实例化。

| 算子 | 文件 | 特化维度 | 实例化数 |
|------|------|---------|---------|
| flash_attention_forward | fmha_fwd_hdim{32,64,128}.cu | dtype × seqlen_k | ~10 |
| flash_attention_backward | fmha_bwd_hdim{32,64,128}.cu | dtype × seqlen_k × SM arch | ~14 |

### 9.3 Memory-Efficient Attention (cutlass*.cu)

> 由 `generate_kernels.py` 自动生成的 cutlass 模板实例化，命名规则：
> `fmha_cutlass{F|B}_{dtype}_{aligned|notaligned}_{tile}_{k}_{seqaligned|dropout}_{smXX}`

| 算子 | 文件组 | 实例化数 | 特化维度 |
|------|--------|---------|---------|
| mem_eff_attention_forward | cutlassF_*.cu (5文件) | ~39 | dtype×alignment×tile×SM |
| mem_eff_attention_backward | cutlassB_*.cu (40文件) | ~171 | dtype×alignment×k×dropout×tile×SM |

> 总计 210 个显式 `__global__` cutlass 核函数实例。

---

## 十、稀疏 + 量化 + Nested + 分布式

### 10.1 稀疏张量 (6 文件, ~17 算子)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| _coalesce_sparse | 稀疏张量合并 | `torch._coalesce` | `SparseCUDATensor.cu` — CUB/thrust |
| s_addmm_out_sparse_dense | 稀疏矩阵乘 | `torch.addmm` | `SparseCUDATensorMath.cu` — cuBLAS |
| hspmm_sparse | 混合稀疏矩阵乘 | 内部 | 同上 |
| add_out_dense_sparse | 稀疏+稠密 | `torch.add` | 同上 |
| _sparse_sum_backward | 稀疏求和反传 | autograd | `SparseCUDATensorMath.cu:L509` _sparse_sum_backward_cuda_kernel |
| sparse_sparse_matmul | 稀疏×稀疏 | `torch.sparse.mm` | `SparseMatMul.cu` — cuSPARSE/thrust |
| _convert_indices_coo_to_csr | COO→CSR转换 | 内部 | `SparseCsrTensorMath.cu:L54` convert_indices_from_coo_to_csr_cuda_kernel |
| _convert_indices_csr_to_coo | CSR→COO转换 | 内部 | `SparseCsrTensorMath.cu:L88` convert_indices_from_csr_to_coo_cuda_kernel |
| softmax_sparse | 稀疏Softmax | `torch.sparse.softmax` | `SoftMax.cu:L92` cuda_sparse_coo_softmax_kernel |
| log_softmax_sparse | 稀疏LogSoftmax | `torch.sparse.log_softmax` | `SoftMax.cu:L150` cuda_sparse_coo_softmax_backward_kernel |
| _sparse_semi_structured_linear | 半结构化稀疏线性 | 内部 | `SparseSemiStructuredLinear.cu` — cuSPARSELt |

### 10.2 量化 (7 文件, ~16 算子)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| relu_quantized | 量化ReLU | `torch.relu(quantized)` | `Activation.cu` — 框架gpu_kernel |
| quantize_per_tensor | 逐张量量化 | `torch.quantize_per_tensor` | `AffineQuantizer.cu` — 框架gpu_kernel(3次) |
| dequantize_per_tensor | 逐张量反量化 | `torch.dequantize` | 同上 |
| quantize_per_channel | 逐通道量化 | `torch.quantize_per_channel` | 同上 |
| dequantize_per_channel | 逐通道反量化 | `torch.dequantize` | 同上 |
| embedding_bag_byte_rowwise_offsets | 字节行向量化嵌入 | 内部 | `EmbeddingBag.cu:L87` embedding_bag_nbits_rowwise_offsets_kernel |
| fake_quantize_per_tensor | 假量化(训练) | `torch.fake_quantize_per_tensor_affine` | `FakeQuantizeCore.cu` — 框架gpu_kernel(8次) |
| fake_quantize_per_channel | 假量化(逐通道) | `torch.fake_quantize_per_channel_affine` | 同上 |
| fused_moving_avg_obs_fake_quant | 融合观测假量化 | 内部 | `FusedObsFakeQuant.cu:L25` ChooseQuantizationParamsKernelImpl, :L103 MovingAverageMinMax |
| int_repr_quantized | 量化整数表示 | `torch.int_repr` | `IntReprQuant.cu` — 框架gpu_kernel |
| make_per_tensor_quantized | 构造量化张量 | 内部 | `MakePerTensorQuantizedTensor.cu` — 框架gpu_kernel |

### 10.3 Nested Tensor (3 文件, ~4 算子)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| _nested_tensor_dense_op_esuhm | 嵌套张量逐元素 | 内部 | `NestedTensorBinaryOps.cu:L28` op_dense_esuhm |
| bmm_nested | 嵌套张量批量矩阵乘 | `torch.bmm(nested)` | `NestedTensorMatmul.cu` — cuBLAS |
| remove_padding | 去除填充 | 内部 | `NestedTensorTransformerFunctions.cu:L37` remove_padding_transform0213_2, :L78 remove_padding_2, :L111 remove_padding |
| add_padding | 添加填充 | 内部 | `NestedTensorTransformerFunctions.cu:L246` add_padding_1, :L284 add_padding_2, :L328 add_padding_3 |

### 10.4 分布式 (1 文件, 2 算子)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| _FloatToBfloat16Quantized | FP32→BF16量化 | 内部 | `quantization_gpu.cu:L10` _float_to_bfloat16_cuda_kernel |
| _Bfloat16QuantizedToFloat | BF16→FP32反量化 | 内部 | `quantization_gpu.cu:L32` _bfloat16_to_float_cuda_kernel |

---

## 十一、Caffe2 算子 + 优化器

> 详见独立报告：[caffe2_cuda_operators_report.md](caffe2_cuda_operators_report.md)
>
> **统计**: 158 个 .cu 文件, ~175 个 REGISTER_CUDA_OPERATOR 注册算子, ~330 个显式 `__global__` 核函数。

### 汇总

| 子类别 | 算子数 | 关键文件 |
|--------|--------|---------|
| 逐元素激活 | ~22 | relu_op.cu, sigmoid_op.cu, elu_op.cu, gelu_op.cu 等 |
| 池化 | ~18 | pool_op.cu (含28个核函数覆盖AvgPool/MaxPool 1D~3D) |
| 归一化 | ~10 | spatial_batch_norm_op.cu, instance_norm_op.cu, layer_norm_op.cu |
| 卷积 | ~6 | deform_conv_op.cu, channelwise_conv_op.cu |
| 线性/矩阵 | ~6 | batch_matmul_op.cu, transpose_op.cu |
| 损失函数 | ~14 | cross_entropy_op.cu, softmax_with_loss_op.cu |
| 规约 | ~26 | sum_elements_op.cu, reduce_op.cu |
| Segment/Embedding | ~19 | segment_reduction_op.cu, sparse_lengths_sum_op.cu |
| 逻辑/比较 | ~15 | elementwise_logical_op.cu |
| 形状/索引 | ~12 | gather_op.cu, slice_op.cu, boolean_mask_op.cu |
| RNN | ~6 | gru_unit_op.cu, lstm_unit_op.cu |
| ROI | ~6 | roi_align_op.cu, roi_pool_op.cu |
| 其他 | ~45 | dropout_op.cu, cast_op.cu, filler系列, accuracy_op.cu 等 |
| 优化器 | ~24 | adagrad_op_gpu.cu, adam_op_gpu.cu, momentum_sgd_op_gpu.cu 等 |

---

## 附录 A：核函数生成模式总结

| 模式 | 描述 | 文件数 | 典型入口 |
|------|------|--------|---------|
| 显式 `__global__` | 手写CUDA核函数 | ~280 | 直接定义 |
| `gpu_kernel()` | PyTorch框架生成 | ~92 | `CUDALoops.cuh` → `vectorized_elementwise_kernel<4>` |
| `gpu_kernel_with_scalars()` | 二元框架生成 | ~30 | 同上 |
| CUB/thrust | 使用CUB库规约/排序 | ~40 | `cub::DeviceReduce::Reduce` |
| cutlass模板 | 注意力kernel实例化 | ~45 | `fmha_cutlass*` |
| Foreach宏 | 批量tensor运算 | ~8 | `FOREACH_BINARY_OP` 等宏 |
| cuBLAS/cuSPARSE | 委托BLAS库 | ~10 | `cublasGemmEx` |
| DispatchStub | 注册分发(无kernel) | ~15 | `.cpp`中注册，`.cu`中实现 |

## 附录 B：关键基础设施文件

| 文件 | 作用 |
|------|------|
| `CUDALoops.cuh` | `gpu_kernel()` → `vectorized_elementwise_kernel` / `unrolled_elementwise_kernel` |
| `DistributionTemplates.h` | `distribution_elementless_grid_stride_kernel` |
| `im2col.cuh` / `vol2col.cuh` | im2col/vol2col CUDA kernel |
| `Normalization.cuh` | batch_norm 全部显式 `__global__` kernel |
| `fmha_*_launch_template.h` | Flash Attention `__global__` kernel 定义 |
| `CUB` 库 (`cub.cu`, `cub-RadixSort*.cu`) | 排序/scan/规约工具 |
