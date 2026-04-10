# PyTorch CUDA Kernel 算子详细报告 (v4 — 汇总版)

> 基于 `release/2.1` 分支，逐算子类别汇总。每行含：算子名、功能(中文)、数学公式(LaTeX)、torch API、GPU 核函数列表。
> 核函数登记格式：`L{行号} 入口名`（显式 `__global__`）或 `L{行号} lambda`（框架 `gpu_kernel()` 生成）。
> 同一文件多个入口用换行分隔，不同文件用 `；` 分隔。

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

> 大部分使用 `gpu_kernel()` 框架生成，最终入口为 `CUDALoops.cuh` 中的 `vectorized_elementwise_kernel`。

| 算子名 | 功能 | 公式 | torch API | GPU 核函数 |
|--------|------|------|-----------|-----------|
| abs | 绝对值 | $y=\|x\|$ | `torch.abs` | **AbsKernel.cu:**<br>　L35 lambda (fwd)<br>　L45 lambda (bwd) |
| elu | ELU激活 | $y=\max(0,x)+\min(0,\alpha(e^x-1))$ | `torch.nn.functional.elu` | **ActivationEluKernel.cu:**<br>　L37 lambda (fwd)<br>　L63 lambda (bwd) |
| gelu | GELU激活 | $y=x\Phi(x)$ | `torch.nn.functional.gelu` | **ActivationGeluKernel.cu:**<br>　L24 lambda (tanh近似fwd)<br>　L35 lambda (tanh近似bwd)<br>　L48 lambda (精确fwd)<br>　L72 lambda (精确bwd) |
| glu | GLU门控线性 | $y=x_1\otimes\sigma(x_2)$ | `torch.nn.functional.glu` | **ActivationGluKernel.cu:**<br>　L28 lambda (fwd)<br>　L45 lambda (jvp)<br>　L76 `glu_backward_kernel` (显式) |
| hardshrink | 硬收缩 | $y=\begin{cases}x & \|x\|>\lambda \\ 0\end{cases}$ | `torch.nn.functional.hardshrink` | **ActivationHardshrinkKernel.cu:**<br>　L30 lambda |
| hardsigmoid | 硬Sigmoid | $y=\text{clip}(\frac{x}{6}+\frac{1}{2})$ | `torch.nn.functional.hardsigmoid` | **ActivationHardsigmoidKernel.cu:**<br>　L34 lambda (fwd)<br>　L56 lambda (bwd) |
| hardswish | 硬Swish | $y=x\cdot\text{hardsigmoid}(x)$ | `torch.nn.functional.hardswish` | **ActivationHardswishKernel.cu:**<br>　L29 lambda (fwd)<br>　L43 lambda (bwd) |
| hardtanh | 硬Tanh | $y=\text{clip}(x,\text{min},\text{max})$ | `torch.nn.functional.hardtanh` | **ActivationHardtanhKernel.cu:**<br>　L32 lambda (bwd) |
| leaky_relu | LeakyReLU | $y=\begin{cases}x & x>0 \\ \alpha x\end{cases}$ | `torch.nn.functional.leaky_relu` | **ActivationLeakyReluKernel.cu:**<br>　L31 lambda (fwd)<br>　L49 lambda (bwd) |
| log_sigmoid | LogSigmoid | $y=\log\sigma(x)$ | `torch.nn.functional.logsigmoid` | **ActivationLogSigmoidKernel.cu:**<br>　L30 lambda (fwd)<br>　L47 lambda (bwd) |
| mish | Mish | $y=x\tanh(\text{softplus}(x))$ | `torch.nn.functional.mish` | **ActivationMishKernel.cu:**<br>　L29 lambda (fwd)<br>　L46 lambda (bwd) |
| prelu | PReLU | $y=\max(0,x)+\alpha\min(0,x)$ | `torch.nn.PReLU` | **ActivationPreluKernel.cu:**<br>　L26 lambda (fwd)<br>　L35 `gpu_kernel_multiple_outputs` (bwd) |
| silu | SiLU(Swish) | $y=x\sigma(x)$ | `torch.nn.functional.silu` | **ActivationSiluKernel.cu:**<br>　L30 lambda (fwd)<br>　L45 lambda (bwd) |
| softplus | Softplus | $y=\frac{1}{\beta}\log(1+e^{\beta x})$ | `torch.nn.functional.softplus` | **ActivationSoftplusKernel.cu:**<br>　L35 lambda (fwd)<br>　L57 lambda (bwd) |
| softshrink | 软收缩 | $y=\begin{cases}x-\lambda & x>\lambda \\ 0 & \|x\|\le\lambda \\ x+\lambda & x<-\lambda\end{cases}$ | `torch.nn.functional.softshrink` | **ActivationSoftshrinkKernel.cu:**<br>　L30 lambda (fwd)<br>　L44 lambda (bwd) |
| threshold | 阈值激活 | $y=\begin{cases}x & x>\theta \\ v\end{cases}$ | `torch.nn.functional.threshold` | **ActivationThresholdKernel.cu:**<br>　L27 lambda |
| rrelu_with_noise | 随机泄漏ReLU | $y=\begin{cases}x & x\ge0 \\ U(\ell,u)x\end{cases}$ | `torch.nn.functional.rrelu` | **RreluWithNoise.cu:**<br>　L23 `rrelu_with_noise_cuda_kernel` |
| dropout | 随机失活 | $y=\frac{x\cdot\text{mask}}{1-p}$ | `torch.nn.functional.dropout` | **Dropout.cu:**<br>　L194 lambda |
| lstm_cell | LSTM单元 | 门控$i,f,o,g$ | `torch._thnn_fused_lstm_cell` | **RNN.cu:**<br>　L100 `lstm_cell_forward`<br>　L187 `lstm_cell_backward` |
| gru_cell | GRU单元 | 门控$r,z,n$ | `torch._thnn_fused_gru_cell` | **RNN.cu:**<br>　L252 `gru_cell_forward`<br>　L322 `gru_cell_backward` |

---

## 二、逐元素运算 (一元 + 二元 + 特殊函数)

> **总计 ~123 个算子**，几乎全部使用 `gpu_kernel()` 框架生成。仅 `cross_kernel`(CrossKernel.cu:L11) 为显式 `__global__`。
> `add`/`sub` 通过 ufunc_inner_loop 自动生成或通过 `add_stub` 机制分发，无独立 .cu 源文件。

### 2.1 二元算术 (Binary Arithmetic)

| 算子名 | 功能 | 公式 | torch API | GPU 核函数 |
|--------|------|------|-----------|-----------|
| add | 加法 | $a + b$ | `torch.add` | **(ufunc自动生成)** ufunc_inner_loop机制 |
| sub | 减法 | $a - b$ | `torch.sub` | **(ufunc自动生成)** 内部调用 add_stub(-alpha) |
| mul | 乘法 | $a \times b$ | `torch.mul` | **BinaryMulKernel.cu:**<br>　L29 lambda<br>　L33 lambda (opmath_jitted)<br>　L40 lambda |
| div_true | 真除 | $a / b$ | `torch.div` | **BinaryDivTrueKernel.cu:**<br>　L44 lambda<br>　L53 lambda |
| div_floor | 地板除 | $\lfloor a/b \rfloor$ | `torch.div(..., rounding_mode="floor")` | **BinaryDivFloorKernel.cu:**<br>　L30 lambda<br>　L49 lambda<br>　L71 lambda |
| div_trunc | 截断除 | $\mathrm{trunc}(a/b)$ | `torch.div(..., rounding_mode="trunc")` | **BinaryDivTruncKernel.cu:**<br>　L22 lambda<br>　L35 lambda<br>　L42 lambda |
| pow | 幂 | $a^b$ | `torch.pow` | **PowKernel.cu:**<br>　L25 lambda (scalar_tensor)<br>　L61 lambda (scalar_tensor)<br>　L91 lambda (chalf)<br>　L118 lambda (tensor_tensor)<br>　L152~L164 lambda (tensor_scalar, 4变体)<br>　L189 lambda |
| remainder | 余数(Python) | $a - b\lfloor a/b\rfloor$ | `torch.remainder` | **BinaryRemainderKernel.cu:**<br>　L19 lambda<br>　L29 lambda |
| fmod | C余数 | $\mathrm{fmod}(a,b)$ | `torch.fmod` | **BinaryRemainderKernel.cu:**<br>　L44 lambda<br>　L50 lambda |
| atan2 | 反正切2 | $\mathrm{atan2}(a,b)$ | `torch.atan2` | **BinaryGeometricKernels.cu:**<br>　L18 lambda |
| hypot | 弦长 | $\sqrt{a^2+b^2}$ | `torch.hypot` | **BinaryGeometricKernels.cu:**<br>　L29 lambda (opmath) |
| copysign | 复制符号 | $|a|\cdot\mathrm{sgn}(b)$ | `torch.copysign` | **CopysignKernel.cu:**<br>　L25 lambda |
| lshift | 左移 | $a \ll b$ | `torch.bitwise_left_shift` | **BinaryShiftOpsKernels.cu:**<br>　L16 lambda |
| rshift | 右移 | $a \gg b$ | `torch.bitwise_right_shift` | **BinaryShiftOpsKernels.cu:**<br>　L29 lambda |
| nextafter | 浮点邻值 | $\mathrm{nextafter}(a,b)$ | `torch.nextafter` | **StepKernel.cu:**<br>　L16 lambda |
| heaviside | 阶跃函数 | $\begin{cases}0 & a<0 \\ b & a=0 \\ 1 & a>0\end{cases}$ | `torch.heaviside` | **StepKernel.cu:**<br>　L24 lambda |
| lerp | 线性插值 | $a + w(b-a)$ | `torch.lerp` | **Lerp.cu:**<br>　L36 lambda (tensor_weight)<br>　L54 lambda (tensor_weight)<br>　L98 lambda (scalar_weight)<br>　L114 lambda (scalar_weight) |
| addcmul | 加乘积 | $a + \alpha(bc)$ | `torch.addcmul` | **PointwiseOpsKernel.cu:**<br>　L26 lambda<br>　L40 lambda<br>　L51 lambda |
| addcdiv | 加除商 | $a + \alpha(b/c)$ | `torch.addcdiv` | **PointwiseOpsKernel.cu:**<br>　L72 lambda<br>　L86 lambda<br>　L97 lambda |
| smooth_l1 | Smooth L1 | $\begin{cases}0.5z^2/\beta & z<\beta \\ z-0.5\beta & \text{else}\end{cases}$ | `torch.nn.SmoothL1Loss` | **BinaryMiscOpsKernels.cu:**<br>　L18 lambda |
| huber | Huber损失 | $\begin{cases}0.5z^2 & z<\delta \\ \delta(z-0.5\delta) & \text{else}\end{cases}$ | `torch.nn.HuberLoss` | **BinaryMiscOpsKernels.cu:**<br>　L28 lambda |
| mse | 均方误差 | $(a-b)^2$ | `torch.nn.MSELoss` | **BinaryMiscOpsKernels.cu:**<br>　L37 lambda |
| xlogy | x乘log(y) | $x\log y$ | `torch.special.xlogy` | **BinaryMiscOpsKernels.cu:**<br>　L46 lambda |
| xlog1py | x乘log1p(y) | $x\log(1+y)$ | `torch.special.xlog1py` | **BinaryMiscOpsKernels.cu:**<br>　L60 lambda |
| logaddexp | 对数加和 | $\log(e^a+e^b)$ | `torch.logaddexp` | **LogAddExpKernel.cu:**<br>　L21 lambda |
| logaddexp2 | 2底对数加和 | $\log_2(2^a+2^b)$ | `torch.logaddexp2` | **LogAddExpKernel.cu:**<br>　L41 lambda |
| maximum | 逐元素最大 | $\max(a,b)$ (传播NaN) | `torch.maximum` | **MaxMinElementwiseKernel.cu:**<br>　L16 lambda (bool)<br>　L22 lambda (integral)<br>　L29 lambda (float) |
| minimum | 逐元素最小 | $\min(a,b)$ (传播NaN) | `torch.minimum` | **MaxMinElementwiseKernel.cu:**<br>　L45 lambda (bool)<br>　L50 lambda (integral)<br>　L56 lambda (float) |
| fmax | 数值最大 | $\mathrm{fmax}(a,b)$ | `torch.fmax` | **MaxMinElementwiseKernel.cu:**<br>　L72 lambda |
| fmin | 数值最小 | $\mathrm{fmin}(a,b)$ | `torch.fmin` | **MaxMinElementwiseKernel.cu:**<br>　L84 lambda |
| sigmoid_backward | sigmoid反传 | $a \cdot b(1-b)$ | 内部autograd | **BinaryMiscBackwardOpsKernels.cu:**<br>　L38 lambda<br>　L49 lambda |
| tanh_backward | tanh反传 | $a(1-b^2)$ | 内部autograd | **BinaryMiscBackwardOpsKernels.cu:**<br>　L109 lambda (complex)<br>　L120 lambda |
| logit_backward | logit反传 | $\frac{a}{b(1-b)}$ | 内部autograd | **BinaryMiscBackwardOpsKernels.cu:**<br>　L66 lambda<br>　L77 lambda |
| cross | 叉积 | $\vec{a}\times\vec{b}$ | `torch.cross` | **CrossKernel.cu:**<br>　L11 `cross_kernel` (显式`__global__`) |
| smooth_l1_backward | Smooth L1反传 | autograd | 内部 | **PointwiseOpsKernel.cu:**<br>　L108 lambda |
| huber_backward | Huber反传 | autograd | 内部 | **PointwiseOpsKernel.cu:**<br>　L124 lambda |
| mse_backward | MSE反传 | autograd | 内部 | **PointwiseOpsKernel.cu:**<br>　L140 lambda |

### 2.2 二元逻辑/位运算 (Binary Logical & Bitwise)

| 算子名 | 功能 | 公式 | torch API | GPU 核函数 |
|--------|------|------|-----------|-----------|
| bitwise_and | 按位与 | $a \mathbin{\&} b$ | `torch.bitwise_and` | **BinaryBitwiseOpsKernels.cu:** lambda |
| bitwise_or | 按位或 | $a \mathbin{|} b$ | `torch.bitwise_or` | **BinaryBitwiseOpsKernels.cu:** lambda |
| bitwise_xor | 按位异或 | $a \oplus b$ | `torch.bitwise_xor` | **BinaryBitwiseOpsKernels.cu:** lambda |
| logical_and | 逻辑与 | $a \mathbin{\&\&} b$ | `torch.logical_and` | **BinaryLogicalOpsKernels.cu:** lambda |
| logical_or | 逻辑或 | $a \mathbin{\|} b$ | `torch.logical_or` | **BinaryLogicalOpsKernels.cu:**<br>　L71 lambda |
| logical_xor | 逻辑异或 | $\mathrm{bool}(a) \neq \mathrm{bool}(b)$ | `torch.logical_xor` | **BinaryLogicalOpsKernels.cu:**<br>　L107 lambda |
| gcd | 最大公约数 | $\gcd(a,b)$ | `torch.gcd` | **GcdLcmKernel.cu:**<br>　L28 lambda |
| lcm | 最小公倍数 | $\mathrm{lcm}(a,b)$ | `torch.lcm` | **GcdLcmKernel.cu:**<br>　L47 lambda |

### 2.3 一元三角函数 (Unary Trigonometric)

> 全部位于 `UnaryGeometric*.cu`，全部通过 `gpu_kernel()` 生成。每个算子含 fwd+bwd 两个 lambda。

| 算子名 | 功能 | 公式 | torch API | GPU 核函数 |
|--------|------|------|-----------|-----------|
| acos | 反余弦 | $\cos^{-1}(a)$ | `torch.acos` | **UnaryGeometricAcosKernel.cu:**<br>　L36 lambda (fwd)<br>　L49 lambda (bwd) |
| acosh | 反双曲余弦 | $\cosh^{-1}(a)$ | `torch.acosh` | **UnaryGeometricAcoshKernel.cu:**<br>　L39 lambda (fwd)<br>　L50 lambda (bwd) |
| asin | 反正弦 | $\sin^{-1}(a)$ | `torch.asin` | **UnaryGeometricAsinKernel.cu:**<br>　L37 lambda (fwd)<br>　L46 lambda (bwd) |
| asinh | 反双曲正弦 | $\sinh^{-1}(a)$ | `torch.asinh` | **UnaryGeometricAsinhKernel.cu:**<br>　L37 lambda (fwd)<br>　L50 lambda (bwd) |
| atan | 反正切 | $\tan^{-1}(a)$ | `torch.atan` | **UnaryGeometricAtanKernel.cu:**<br>　L38 lambda (fwd)<br>　L49 lambda (bwd) |
| atanh | 反双曲正切 | $\tanh^{-1}(a)$ | `torch.atanh` | **UnaryGeometricAtanhKernel.cu:**<br>　L36 lambda (fwd)<br>　L49 lambda (bwd) |
| cos | 余弦 | $\cos(a)$ | `torch.cos` | **UnaryGeometricCosKernel.cu:**<br>　L36 lambda (fwd)<br>　L49 lambda (bwd) |
| cosh | 双曲余弦 | $\cosh(a)$ | `torch.cosh` | **UnaryGeometricCoshKernel.cu:**<br>　L36 lambda (fwd)<br>　L49 lambda (bwd) |
| sin | 正弦 | $\sin(a)$ | `torch.sin` | **UnaryGeometricSinKernel.cu:**<br>　L36 lambda (fwd)<br>　L49 lambda (bwd) |
| sinh | 双曲正弦 | $\sinh(a)$ | `torch.sinh` | **UnaryGeometricSinhKernel.cu:**<br>　L36 lambda (fwd)<br>　L49 lambda (bwd) |
| tan | 正切 | $\tan(a)$ | `torch.tan` | **UnaryGeometricTanKernel.cu:**<br>　L37 lambda (fwd)<br>　L50 lambda (bwd) |
| tanh | 双曲正切 | $\tanh(a)$ | `torch.tanh` | **UnaryGeometricTanhKernel.cu:**<br>　L37 lambda (fwd)<br>　L50 lambda (bwd) |

### 2.4 一元数学 (Unary Math)

| 算子名 | 功能 | 公式 | torch API | GPU 核函数 |
|--------|------|------|-----------|-----------|
| abs | 绝对值 | $|a|$ | `torch.abs` | **UnarySignKernels.cu:**<br>　L23 lambda |
| neg | 取反 | $-a$ | `torch.neg` | **UnarySignKernels.cu:**<br>　L48 lambda<br>　L55 lambda |
| sign | 符号函数 | $\mathrm{sgn}(a)$ | `torch.sign` | **UnarySignKernels.cu:**<br>　L64 lambda<br>　L69 lambda |
| signbit | 符号位 | $\mathrm{signbit}(a)$ | `torch.signbit` | **UnarySignKernels.cu:**<br>　L80 lambda<br>　L85 lambda |
| sgn | 复数符号 | $a/|a|$ | `torch.sgn` | **UnarySignKernels.cu:**<br>　L124 lambda |
| logical_not | 逻辑非 | $\lnot a$ | `torch.logical_not` | **UnarySignKernels.cu:**<br>　L23 lambda |
| bitwise_not | 按位取反 | $\sim a$ | `torch.bitwise_not` | **UnaryOpsKernel.cu:**<br>　L25 lambda<br>　L30 lambda |
| floor | 下取整 | $\lfloor a \rfloor$ | `torch.floor` | **UnaryFractionKernels.cu:**<br>　L62 lambda |
| ceil | 上取整 | $\lceil a \rceil$ | `torch.ceil` | **UnaryFractionKernels.cu:**<br>　L29 lambda |
| trunc | 截断 | $\mathrm{trunc}(a)$ | `torch.trunc` | **UnaryFractionKernels.cu:**<br>　L185 lambda |
| frac | 小数部分 | $a - \lfloor a \rfloor$ | `torch.frac` | **UnaryFractionKernels.cu:**<br>　L40 lambda |
| round | 四舍五入 | $\mathrm{round}(a)$ | `torch.round` | **UnaryFractionKernels.cu:**<br>　L136 lambda<br>　L155 lambda (decimals) |
| reciprocal | 倒数 | $1/a$ | `torch.reciprocal` | **UnaryFractionKernels.cu:**<br>　L104 lambda |
| log | 自然对数 | $\ln(a)$ | `torch.log` | **UnaryLogKernels.cu:**<br>　L34 lambda<br>　L43 lambda |
| log10 | 常用对数 | $\log_{10}(a)$ | `torch.log10` | **UnaryLogKernels.cu:**<br>　L66 lambda<br>　L72 lambda |
| log1p | log1p | $\ln(1+a)$ | `torch.log1p` | **UnaryLogKernels.cu:**<br>　L81 lambda |
| log2 | 二进制对数 | $\log_2(a)$ | `torch.log2` | **UnaryLogKernels.cu:**<br>　L103 lambda<br>　L109 lambda |
| exp | 指数 | $e^a$ | `torch.exp` | **UnaryOpsKernel.cu:**<br>　L56 lambda<br>　L64 lambda |
| exp2 | 2的幂 | $2^a$ | `torch.exp2` | **UnarySpecialOpsKernel.cu:**<br>　L37 lambda |
| expm1 | expm1 | $e^a - 1$ | `torch.expm1` | **UnaryOpsKernel.cu:**<br>　L76 lambda |
| sqrt | 平方根 | $\sqrt{a}$ | `torch.sqrt` | **UnaryOpsKernel.cu:**<br>　L153 lambda<br>　L161 lambda |
| rsqrt | 平方根倒数 | $1/\sqrt{a}$ | `torch.rsqrt` | **UnaryOpsKernel.cu:**<br>　L115 lambda<br>　L126 lambda |
| sigmoid | Sigmoid | $\sigma(a)=\frac{1}{1+e^{-a}}$ | `torch.sigmoid` | **UnarySpecialOpsKernel.cu:**<br>　L144 lambda<br>　L153 lambda |
| logit | Logit | $\ln\frac{a}{1-a}$ | `torch.logit` | **UnarySpecialOpsKernel.cu:**<br>　L203 lambda<br>　L210 lambda |
| erf | 误差函数 | $\mathrm{erf}(a)$ | `torch.erf` | **UnarySpecialOpsKernel.cu:**<br>　L256 lambda |
| erfc | 补误差函数 | $1-\mathrm{erf}(a)$ | `torch.erfc` | **UnarySpecialOpsKernel.cu:**<br>　L274 lambda |
| erfinv | 误差函数逆 | $\mathrm{erf}^{-1}(a)$ | `torch.erfinv` | **UnarySpecialOpsKernel.cu:**<br>　L292 lambda |
| erfcx | 缩放补误差 | $e^{a^2}\mathrm{erfc}(a)$ | `torch.special.erfcx` | **UnarySpecialOpsKernel.cu:**<br>　L310 lambda |
| angle | 复数幅角 | $\arg(a)$ | `torch.angle` | **UnaryComplexKernels.cu:**<br>　L51 lambda<br>　L58 lambda |
| conj | 共轭 | $\bar{a}$ | `torch.conj` | **UnaryComplexKernels.cu:**<br>　L79 lambda<br>　L91 lambda |
| digamma | Digamma | $\psi(a)$ | `torch.digamma` | **UnaryGammaKernels.cu:**<br>　L29 lambda |
| polygamma | Polygamma | $\psi^{(n)}(a)$ | `torch.polygamma` | **UnaryGammaKernels.cu:**<br>　L80 lambda |
| lgamma | Lgamma | $\ln\Gamma(a)$ | `torch.lgamma` | **UnaryGammaKernels.cu:**<br>　L99 lambda |
| ndtri | 正态逆CDF | $\Phi^{-1}(a)$ | `torch.special.ndtri` | **UnarySpecialOpsKernel.cu:**<br>　L231 lambda |
| log_ndtr | log正态CDF | $\ln\Phi(a)$ | `torch.special.log_ndtr` | **UnarySpecialOpsKernel.cu:**<br>　L248 lambda |
| i0 | 零阶I-Bessel | $I_0(a)$ | `torch.special.i0` | **UnarySpecialOpsKernel.cu:**<br>　L55 lambda |
| i0e | 指数缩放I0 | $e^{-|a|}I_0(a)$ | `torch.special.i0e` | **UnarySpecialOpsKernel.cu:**<br>　L77 lambda |
| i1 | 一阶I-Bessel | $I_1(a)$ | `torch.special.i1` | **UnarySpecialOpsKernel.cu:**<br>　L98 lambda |
| i1e | 指数缩放I1 | $e^{-|a|}I_1(a)$ | `torch.special.i1e` | **UnarySpecialOpsKernel.cu:**<br>　L116 lambda |
| entr | 信息熵 | $\begin{cases}-a\ln a & a>0 \\ 0 & a=0 \\ -\infty & \text{else}\end{cases}$ | `torch.special.entr` | **UnarySpecialOpsKernel.cu:**<br>　L366 lambda |
| kaiser_window | Kaiser窗 | $I_0(\beta\sqrt{1-x^2})/I_0(\beta)$ | `torch.kaiser_window` | **UnarySpecialOpsKernel.cu:**<br>　L341 lambda |
| nan_to_num | NaN替换 | 替换NaN/Inf | `torch.nan_to_num` | **UnaryOpsKernel.cu:**<br>　L238 lambda<br>　L256 lambda |
| igamma | 正则下不完全Gamma | $P(a,x)$ | `torch.special.gammainc` | **IGammaKernel.cu:**<br>　L538 lambda |
| igammac | 正则上不完全Gamma | $Q(a,x)$ | `torch.special.gammaincc` | **IGammaKernel.cu:**<br>　L544 lambda |
| zeta | Hurwitz Zeta | $\zeta(x,q)$ | `torch.special.zeta` | **ZetaKernel.cu:**<br>　L28 lambda |
| sinc | Sinc函数 | $\frac{\sin(\pi a)}{\pi a}$ | `torch.sinc` | **UnarySpecialOpsKernel.cu:**<br>　L179 lambda |

### 2.5 特殊数学函数 (Bessel & Airy)

> 全部位于 `aten/src/ATen/native/cuda/`，全部通过 `gpu_kernel()` 生成。

| 算子名 | 功能 | 公式 | torch API | GPU 核函数 |
|--------|------|------|-----------|-----------|
| airy_ai | Airy函数Ai | $\mathrm{Ai}(a)$ | `torch.special.airy_ai` | **airy_ai.cu:**<br>　L32 lambda |
| bessel_j0 | Bessel J0 | $J_0(a)$ | `torch.special.bessel_j0` | **bessel_j0.cu:**<br>　L32 lambda |
| bessel_j1 | Bessel J1 | $J_1(a)$ | `torch.special.bessel_j1` | **bessel_j1.cu:**<br>　L32 lambda |
| bessel_y0 | Bessel Y0 | $Y_0(a)$ | `torch.special.bessel_y0` | **bessel_y0.cu:**<br>　L32 lambda |
| bessel_y1 | Bessel Y1 | $Y_1(a)$ | `torch.special.bessel_y1` | **bessel_y1.cu:**<br>　L32 lambda |
| modified_bessel_i0 | 修正Bessel I0 | $I_0(a)$ | `torch.special.i0` | **modified_bessel_i0.cu:**<br>　L32 lambda |
| modified_bessel_i1 | 修正Bessel I1 | $I_1(a)$ | `torch.special.i1` | **modified_bessel_i1.cu:**<br>　L32 lambda |
| modified_bessel_k0 | 修正Bessel K0 | $K_0(a)$ | `torch.special.modified_bessel_k0` | **modified_bessel_k0.cu:**<br>　L32 lambda |
| modified_bessel_k1 | 修正Bessel K1 | $K_1(a)$ | `torch.special.modified_bessel_k1` | **modified_bessel_k1.cu:**<br>　L32 lambda |
| scaled_modified_bessel_k0 | 缩放Bessel K0 | $e^{a}K_0(a)$ | `torch.special.scaled_modified_bessel_k0` | **scaled_modified_bessel_k0.cu:**<br>　L32 lambda |
| scaled_modified_bessel_k1 | 缩放Bessel K1 | $e^{a}K_1(a)$ | `torch.special.scaled_modified_bessel_k1` | **scaled_modified_bessel_k1.cu:**<br>　L32 lambda |
| spherical_bessel_j0 | 球Bessel j0 | $j_0(a)=\frac{\sin a}{a}$ | `torch.special.spherical_bessel_j0` | **spherical_bessel_j0.cu:**<br>　L32 lambda |

### 2.6 正交多项式 (Orthogonal Polynomials)

> 全部通过 `gpu_kernel_with_scalars()` (二元: x和阶数n) 生成，位于 `aten/src/ATen/native/cuda/`。

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| chebyshev_polynomial_t | Chebyshev $T_n(x)$ | `torch.special.chebyshev_polynomial_t` | **chebyshev_polynomial_t.cu:**<br>　L22 lambda |
| chebyshev_polynomial_u | Chebyshev $U_n(x)$ | `torch.special.chebyshev_polynomial_u` | **chebyshev_polynomial_u.cu:**<br>　L22 lambda |
| chebyshev_polynomial_v | Chebyshev $V_n(x)$ | `torch.special.chebyshev_polynomial_v` | **chebyshev_polynomial_v.cu:**<br>　L22 lambda |
| chebyshev_polynomial_w | Chebyshev $W_n(x)$ | `torch.special.chebyshev_polynomial_w` | **chebyshev_polynomial_w.cu:**<br>　L22 lambda |
| shifted_chebyshev_polynomial_t | 移位Chebyshev $T^*_n(x)$ | `torch.special.shifted_chebyshev_polynomial_t` | **shifted_chebyshev_polynomial_t.cu:**<br>　L22 lambda |
| shifted_chebyshev_polynomial_u | 移位Chebyshev $U^*_n(x)$ | `torch.special.shifted_chebyshev_polynomial_u` | **shifted_chebyshev_polynomial_u.cu:**<br>　L22 lambda |
| shifted_chebyshev_polynomial_v | 移位Chebyshev $V^*_n(x)$ | `torch.special.shifted_chebyshev_polynomial_v` | **shifted_chebyshev_polynomial_v.cu:**<br>　L22 lambda |
| shifted_chebyshev_polynomial_w | 移位Chebyshev $W^*_n(x)$ | `torch.special.shifted_chebyshev_polynomial_w` | **shifted_chebyshev_polynomial_w.cu:**<br>　L22 lambda |
| hermite_polynomial_h | Hermite $H_n(x)$ | `torch.special.hermite_polynomial_h` | **hermite_polynomial_h.cu:**<br>　L22 lambda |
| hermite_polynomial_he | 概率Hermite $He_n(x)$ | `torch.special.hermite_polynomial_he` | **hermite_polynomial_he.cu:**<br>　L22 lambda |
| laguerre_polynomial_l | Laguerre $L_n(x)$ | `torch.special.laguerre_polynomial_l` | **laguerre_polynomial_l.cu:**<br>　L22 lambda |
| legendre_polynomial_p | Legendre $P_n(x)$ | `torch.special.legendre_polynomial_p` | **legendre_polynomial_p.cu:**<br>　L22 lambda |

---

## 三、池化 + 上采样 (全部显式 `__global__`)

### 3.1 池化 (~24 个算子)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| adaptive_avg_pool2d | 自适应平均池化2D | `torch.nn.functional.adaptive_avg_pool2d` | **AdaptiveAveragePooling.cu:**<br>　L53 `adaptive_average_pool`<br>　L113 `adaptive_average_gradinput`<br>　L169 `atomic_adaptive_average_gradinput`<br>　L230 `adaptive_average_pool_nhwc`<br>　L328 `adaptive_average_gradinput_nhwc` |
| adaptive_avg_pool3d | 自适应平均池化3D | `torch.nn.functional.adaptive_avg_pool3d` | **AdaptiveAveragePooling3d.cu:**<br>　L52 `adaptiveaveragepool`<br>　L153 `adaptiveaveragegradinput`<br>　L251 `atomicadaptiveaveragegradinput` |
| adaptive_max_pool2d | 自适应最大池化2D | `torch.nn.functional.adaptive_max_pool2d` | **AdaptiveMaxPooling2d.cu:**<br>　L46 `adaptivemaxpool`<br>　L112 `adaptivemaxgradinput`<br>　L159 `atomicadaptivemaxgradinput` |
| adaptive_max_pool3d | 自适应最大池化3D | `torch.nn.functional.adaptive_max_pool3d` | **AdaptiveMaxPooling3d.cu:**<br>　L46 `adaptivemaxpool`<br>　L160 `adaptivemaxgradinput`<br>　L236 `atomicadaptivemaxgradinput` |
| avg_pool2d | 平均池化2D | `torch.nn.functional.avg_pool2d` | **AveragePool2d.cu:**<br>　L33 `avg_pool2d_out_cuda_frame`<br>　L82 `avg_pool2d_out_cuda_frame_nhwc`<br>　L131 `avg_pool2d_backward_out_cuda_frame`<br>　L187 `avg_pool2d_backward_out_cuda_frame_nhwc` |
| avg_pool3d | 平均池化3D | `torch.nn.functional.avg_pool3d` | **AveragePool3d.cu:**<br>　L36 `avg_pool3d_cuda_update_output`<br>　L171 `avg_pool3d_single_backward_out_frame_stride1`<br>　L216 `avg_pool3d_cuda_update_grad_input_atomic`<br>　L275 `avg_pool3d_cuda_update_grad_input` |
| max_pool2d_with_indices | 最大池化2D | `torch.nn.functional.max_pool2d` | **DilatedMaxPool2d.cu:**<br>　L45 `max_pool_forward_nchw`<br>　L84 `max_pool_forward_nhwc`<br>　L177 `max_pool_backward_nchw`<br>　L210 `max_pool_backward_nhwc` |
| max_pool3d_with_indices | 最大池化3D | `torch.nn.functional.max_pool3d` | **DilatedMaxPool3d.cu:**<br>　L34 `max_pool3d_with_indices_single_out_frame`<br>　L186 `max_pool3d_with_indices_backward_single_out_frame` |
| fractional_max_pool2d | 分数最大池化2D | `torch.nn.functional.fractional_max_pool2d` | **FractionalMaxPool2d.cu:**<br>　L47 `fractional_max_pool2d_out_cuda_frame`<br>　L104 `fractional_max_pool2d_backward_out_cuda_frame` |
| fractional_max_pool3d | 分数最大池化3D | `torch.nn.functional.fractional_max_pool3d` | **FractionalMaxPool3d.cu:**<br>　L54 `fractional_max_pool3d_out_frame`<br>　L120 `fractional_max_pool3d_backward_out_frame` |
| max_unpool2d | 最大反池化2D | `torch.nn.functional.max_unpool2d` | **MaxUnpooling.cu:**<br>　L31 `max_unpooling2d_forward_kernel`<br>　L75 `max_unpooling2d_backward_kernel` |
| max_unpool3d | 最大反池化3D | `torch.nn.functional.max_unpool3d` | **MaxUnpooling.cu:**<br>　L53 `max_unpooling3d_forward_kernel`<br>　L95 `max_unpooling3d_backward_kernel` |

### 3.2 上采样 (~16 个算子)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| upsample_bicubic2d | 双三次上采样2D | `torch.nn.functional.upsample_bicubic2d` | **UpSampleBicubic2d.cu:**<br>　L24 `upsample_bicubic2d_out_frame`<br>　L99 `upsample_bicubic2d_backward_out_frame` |
| upsample_bilinear2d | 双线性上采样2D | `torch.nn.functional.upsample_bilinear2d` | **UpSampleBilinear2d.cu:**<br>　L35 `upsample_bilinear2d_out_frame`<br>　L84 `upsample_bilinear2d_nhwc_out_frame`<br>　L133 `upsample_bilinear2d_backward_out_frame`<br>　L198 `upsample_bilinear2d_backward_nhwc_out_frame` |
| _upsample_bilinear2d_aa | 双线性AA上采样 | `torch.nn.functional.upsample_bilinear2d(antialias)` | **UpSampleBilinear2d.cu:**<br>　L474 `upsample_gen2d_aa_out_frame`<br>　L567 `upsample_gen2d_aa_backward_out_frame` |
| upsample_linear1d | 线性上采样1D | `torch.nn.functional.upsample_linear1d` | **UpSampleLinear1d.cu:**<br>　L27 `upsample_linear1d_out_frame`<br>　L74 `upsample_linear1d_out_frame_backward` |
| upsample_nearest1d | 最近邻上采样1D | `torch.nn.functional.upsample_nearest1d` | **UpSampleNearest1d.cu:**<br>　L38 `upsample_nearest1d_out_frame`<br>　L70 `upsample_nearest1d_backward_out_frame` |
| upsample_nearest2d | 最近邻上采样2D | `torch.nn.functional.upsample_nearest2d` | **UpSampleNearest2d.cu:**<br>　L41 `upsample_nearest2d_out_frame`<br>　L84 `upsample_nearest2d_nhwc_out_frame`<br>　L114 `upsample_nearest2d_backward_out_frame`<br>　L166 `upsample_nearest2d_backward_nhwc_out_frame` |
| upsample_nearest3d | 最近邻上采样3D | `torch.nn.functional.upsample_nearest3d` | **UpSampleNearest3d.cu:**<br>　L43 `upsample_nearest3d_out_frame`<br>　L88 `upsample_nearest3d_backward_out_frame` |
| upsample_trilinear3d | 三线性上采样3D | `torch.nn.functional.upsample_trilinear3d` | **UpSampleTrilinear3d.cu:**<br>　L40 `upsample_trilinear3d_out_frame`<br>　L124 `upsample_trilinear3d_backward_out_frame` |

---

## 四、卷积 + 归一化 + Padding

### 4.1 卷积 (7 个算子)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| slow_conv2d | 2D卷积(im2col+GEMM) | `torch.nn.functional.conv2d`(slow回退) | **ConvolutionMM2d.cu:** 无显式kernel，使用 im2col.cuh + cuBLAS |
| conv_depthwise2d | 深度可分离2D卷积 | `torch.nn.functional.conv2d(groups=C_in)` | **DepthwiseConv2d.cu:**<br>　L34 `conv_depthwise2d_forward_kernel`<br>　L105 `conv_depthwise2d_backward_kernel`<br>　L176 `conv_depthwise2d_grad_weight_kernel` |
| conv_depthwise3d | 深度可分离3D卷积 | `torch.nn.functional.conv3d(groups=C_in)` | **DepthwiseConv3d.cu:**<br>　L28 `conv_depthwise3d_cuda_kernel` |
| slow_conv_transpose2d | 2D转置卷积 | `torch.nn.functional.conv_transpose2d`(slow) | **NaiveConvolutionTranspose2d.cu:** 无显式kernel，im2col+col2im+cuBLAS |
| slow_conv_transpose3d | 3D转置卷积 | `torch.nn.functional.conv_transpose3d`(slow) | **NaiveConvolutionTranspose3d.cu:** 无显式kernel，vol2col+col2vol+cuBLAS |
| slow_conv_dilated2d | 膨胀2D卷积 | `torch.nn.functional.conv2d`(dilation>1) | **NaiveDilatedConvolution.cu:** 无显式kernel，im2col+GEMM (dim=2) |
| slow_conv_dilated3d | 膨胀3D卷积 | `torch.nn.functional.conv3d`(dilation>1) | 同上文件 (dim=3) |

### 4.2 归一化 (11 个算子)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| batch_norm | 批归一化 | `torch.nn.BatchNorm*d` | **Normalization.cuh:** `batch_norm_collect_statistics_kernel`/`batch_norm_transform_input_kernel`等显式kernel (约12个) ；**Normalization.cu:**<br>　L162 lambda (eval/fwd)<br>　L232 lambda (bwd训练)<br>　L272 lambda (bwd eval)<br>　L289 lambda (bwd elemt)<br>　L360 `gpu_kernel_multiple_outputs` (update stats)<br>　L396 `gpu_kernel_multiple_outputs` (update stats+invstd)<br>　L420 lambda (weight fwd) |
| instance_norm | 实例归一化 | `torch.nn.InstanceNorm*d` | **无独立kernel** — reshape后复用batch_norm |
| layer_norm | 层归一化 | `torch.nn.LayerNorm` | **layer_norm_kernel.cu:**<br>　L47 `RowwiseMomentsCUDAKernel`<br>　L86 `LayerNormForwardCUDAKernel`<br>　L293 `vectorized_layer_norm_kernel` |
| layer_norm_backward | LN反传 | autograd | **layer_norm_kernel.cu:**<br>　L372 `layer_norm_grad_input_kernel`<br>　L387 `GammaBetaBackwardSimpleCUDAKernel`<br>　L418 `GammaBetaBackwardCUDAKernel_32x32`<br>　L521 `GammaBetaBackwardCUDAKernel` |
| group_norm | 组归一化 | `torch.nn.GroupNorm` | **group_norm_kernel.cu:**<br>　L32 `RowwiseMomentsCUDAKernel`<br>　L75 `ComputeFusedParamsCUDAKernel`<br>　L505 lambda (fwd: Y=aX+b)<br>　L519 lambda (fwd另一路径) |
| group_norm_backward | GN反传 | autograd | **group_norm_kernel.cu:**<br>　L100 `Compute1dBackwardFusedParamsCUDAKernel`<br>　L147 `GammaBeta1dBackwardCUDAKernel1`<br>　L185 `GammaBeta1dBackwardCUDAKernel2`<br>　L278 `ComputeInternalGradientsCUDAKernel`<br>　L309 `ComputeBackwardFusedParamsCUDAKernel`<br>　L357 `GammaBetaBackwardCUDAKernel1`<br>　L393 `GammaBetaBackwardCUDAKernel2`<br>　L729 lambda (dX) |

### 4.3 Padding (12 个算子，全部显式 `__global__`)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| reflection_pad1d | 反射填充1D | `torch.nn.ReflectionPad1d` | **ReflectionPad.cu:** L96 `reflection_pad1d_out_kernel` |
| reflection_pad1d_backward | 反射填充1D反传 | autograd | **ReflectionPad.cu:** L110 `reflection_pad1d_backward_out_kernel` |
| reflection_pad2d | 反射填充2D | `torch.nn.ReflectionPad2d` | **ReflectionPad.cu:** L125 `reflection_pad2d_out_kernel` |
| reflection_pad2d_backward | 反射填充2D反传 | autograd | **ReflectionPad.cu:** L145 `reflection_pad2d_backward_out_kernel` |
| reflection_pad3d | 反射填充3D | `torch.nn.ReflectionPad3d` | **ReflectionPad.cu:** L213 `reflection_pad3d_out_kernel` |
| reflection_pad3d_backward | 反射填充3D反传 | autograd | **ReflectionPad.cu:** L242 `reflection_pad3d_backward_out_kernel` |
| replication_pad1d | 复制填充1D | `torch.nn.ReplicationPad1d` | **ReplicationPadding.cu:** L41 `replication_pad_forward_kernel1d` |
| replication_pad1d_backward | 复制填充1D反传 | autograd | **ReplicationPadding.cu:** L65 `replication_pad_backward_kernel` |
| replication_pad2d | 复制填充2D | `torch.nn.ReplicationPad2d` | **ReplicationPadding.cu:** L89 `replication_pad_forward_kernel2d` |
| replication_pad2d_backward | 复制填充2D反传 | autograd | **ReplicationPadding.cu:** L118 `replication_pad_backward_kernel` |
| replication_pad3d | 复制填充3D | `torch.nn.ReplicationPad3d` | **ReplicationPadding.cu:** L147 `replication_pad_forward_kernel3d` |
| replication_pad3d_backward | 复制填充3D反传 | autograd | **ReplicationPadding.cu:** L186 `replication_pad_backward_kernel` |

---

## 五、规约 + 排序 + 比较

### 5.1 规约 (~15 个算子)

> 大部分使用 CUB 库 (cub::DeviceReduce::Reduce)，无显式 `__global__`。

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| amin/amax | 最小/最大值(沿维度) | `torch.amin` / `torch.amax` | **ReduceAMinMaxKernel.cu:** CUB框架 |
| argmax | 最大值索引 | `torch.argmax` | **ReduceArgMaxKernel.cu:** CUB框架 |
| argmin | 最小值索引 | `torch.argmin` | **ReduceArgMinKernel.cu:** CUB框架 |
| sum/nansum/prod | 求和/积 | `torch.sum` | **ReduceSumProdKernel.cu:** CUB框架 |
| max/min | 最大/最小值+索引 | `torch.max` / `torch.min` | **ReduceMaxValuesKernel.cu** / **ReduceMinValuesKernel.cu:** CUB框架 |
| mean | 均值 | `torch.mean` | **ReduceMomentKernel.cu:** CUB框架 |
| std/var | 标准差/方差 | `torch.std` / `torch.var` | **ReduceMomentKernel.cu:** CUB框架 |
| norm | 范数 | `torch.norm` | **ReduceNormKernel.cu:** CUB框架 |
| segment_reduce | 分段规约 | `torch.segment_reduce` | **SegmentReduce.cu:**<br>　L66 `post_sum_div_kernel`<br>　L87 `segment_reduce_forward_kernel`<br>　L157 `segment_reduce_backward_kernel` |
| logical_and/or | 逻辑规约 | `torch.all` / `torch.any` | **ReduceLogicKernel.cu:** CUB框架 |

### 5.2 排序/查找 (~10 个算子)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| sort | 排序 | `torch.sort` | **Sort.cu:** CUB DeviceRadixSort |
| sort_stable | 稳定排序 | `torch.sort(stable=True)` | **SortStable.cu:**<br>　L56 `sort_postprocess_kernel`<br>　L80 `fill_index_and_segment_kernel`<br>　L93 `fill_reverse_indices_kernel` + CUB |
| kthvalue | 第k小值 | `torch.kthvalue` | **Sorting.cu:** L24 `gatherKthValue` |
| median | 中位数 | `torch.median` | **Sorting.cu:** L92 `gatherMedian` |
| topk | 前k个最大值 | `torch.topk` | **TensorTopK.cu:**<br>　L40 `gatherTopK`<br>　L238 `fill`<br>　L249 `radixFindKthValues`<br>　L400 `computeBlockwiseWithinKCounts`<br>　L478 `computeBlockwiseKthCounts` |
| searchsorted | 二分搜索 | `torch.searchsorted` | **Bucketization.cu:** L62 `searchsorted_cuda_kernel` |
| mode | 众数 | `torch.mode` | **TensorModeKernel.cu:** CUB框架 |
| unique | 去重 | `torch.unique` | **UniqueCub.cu:**<br>　L24 `adjacent_difference_kernel`<br>　L33 `scatter_kernel`<br>　L194 `unique_bool_write_inverse_indices`<br>　L211 `unique_bool_write_output` + CUB |
| nonzero | 非零索引 | `torch.nonzero` | **Nonzero.cu:** L37 `write_indices` |

### 5.3 比较运算 (~13 个算子)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| eq/ne | 等于/不等于 | `torch.eq` / `torch.ne` | **CompareEQKernel.cu:** CUB框架 |
| lt/le/gt/ge | 比较 | `torch.lt` 等 | **CompareKernels.cu:**<br>　L49 lambda (lt/le)<br>　L71 lambda (gt/ge) |
| where | 条件选择 | `torch.where` | **TensorCompare.cu:** L16 lambda |
| isposinf/isneginf | 无穷判断 | `torch.isposinf` | **TensorCompare.cu:** L26/L35 lambda |
| clamp/clamp_min/clamp_max | 截断 | `torch.clamp` | **TensorCompare.cu:**<br>　L44 lambda (clamp)<br>　L65 lambda (clamp_min/max) |
| _assert_async | 异步断言 | 内部 | **TensorCompare.cu:** L105 `_assert_async_cuda_kernel` |

---

## 六、Scatter/Gather/Index + 形状 + Embedding + 损失 + 分布采样

### 6.1 Scatter/Gather/Indexing (~12 个算子)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| scatter/scatter_/scatter_add | 散射 | `torch.scatter` | **ScatterGatherKernel.cu:** L88 `_scatter_gather_elementwise_kernel` |
| gather | 聚合 | `torch.gather` | 同上 |
| index/index_fill/index_copy/index_put | 索引操作 | `torch.index` | **IndexKernel.cu:**<br>　L27 `index_elementwise_kernel`<br>　L347 `masked_scatter_size_check`<br>　L400 lambda |
| index_add/index_reduce | 索引累加/规约 | `torch.index_add` | **Indexing.cu:**<br>　L48 `indexing_backward_kernel`<br>　L126 `indexing_backward_kernel_stride_1`<br>　L182 `indexing_backward_kernel_small_stride`<br>　L226 `indexing_backward_kernel_quantized`<br>　L730 `indexFuncSmallIndex`<br>　L779 `indexFuncLargeIndex`<br>　L1224 `indexSelectSmallIndex`<br>　L1267 `indexSelectLargeIndex`<br>　L1520 lambda<br>　L1532 lambda<br>　L1676 lambda<br>　L1714 lambda<br>　L1772 lambda |
| put/take | 元素赋值/取值 | `torch.put` | **IndexKernel.cu:** 同上 |
| flip | 翻转 | `torch.flip` | **TensorTransformations.cu:**<br>　L27 `kernel_pointwise_flip_apply2`<br>　L50 `flip_cuda_kernel` |
| roll | 滚动 | `torch.roll` | **TensorTransformations.cu:** L84 `roll_cuda_kernel` |

### 6.2 形状/变换 (~14 个算子)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| cat | 拼接 | `torch.cat` | **Shape.cu:**<br>　L143 `CatArrayBatchedCopy`<br>　L184 `CatArrayBatchedCopy_aligned16_contig` |
| repeat | 重复 | `torch.repeat` | **Repeat.cu:** L14 `compute_cuda_kernel` |
| tril/triu | 三角矩阵 | `torch.tril` / `torch.triu` | **TriangularOps.cu:** L28 `triu_tril_kernel` |
| unfold_backward | unfold反传 | autograd | **UnfoldBackwardKernel.cu:** L24 `_unfold_backward_elementwise_kernel` |
| copy_ | 张量复制 | `Tensor.copy_` | **Copy.cu:**<br>　L31 lambda<br>　L36 lambda<br>　L43 lambda |
| linspace/logspace/arange | 序列生成 | `torch.linspace` | **RangeFactories.cu:** L40 `elementwise_kernel_with_index` |
| randperm | 随机排列 | `torch.randperm` | **Randperm.cu:** CUB排序 |
| col2im/im2col | 列转图像/图像转列 | `torch.nn.functional.fold` | **Col2Im.cu** / **Im2Col.cu:** lambda |

### 6.3 Embedding (~7 个算子)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| embedding | 嵌入查找 | `torch.nn.functional.embedding` | **Embedding.cu:** lambda (fwd) |
| embedding_dense_backward | 嵌入反传(稠密) | autograd | **Embedding.cu:** L135 `embedding_backward_kernel` |
| embedding_renorm | 嵌入重归一化 | 内部 | **Embedding.cu:** L197 `renorm_kernel` |
| embedding_backward | 嵌入反传(稀疏) | autograd | **EmbeddingBackwardKernel.cu:**<br>　L81 `compute_grad_weight_bags`<br>　L124 `compute_grad_weight`<br>　L160 `sum_and_scatter`<br>　L193 `compute_num_of_partial_segments`<br>　L200 `write_num_of_segments_for_legacy_thrust_path` |
| embedding_bag | 嵌入袋 | `torch.nn.functional.embedding_bag` | **EmbeddingBag.cu:**<br>　L65 `EmbeddingBag_updateOutputKernel_max`<br>　L115 `EmbeddingBag_updateOutputKernel_sum_mean`<br>　L243 `EmbeddingBag_accGradParametersKernel_max`<br>　L474 `_embedding_bag_per_sample_weights_backward_kernel` |

### 6.4 损失函数 (~10 个算子)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| binary_cross_entropy | 二元交叉熵 | `torch.nn.BCELoss` | **Loss.cu:** L42 lambda (fwd) |
| nll_loss | 负对数似然 | `torch.nn.NLLLoss` | **Loss.cu:**<br>　L88 lambda (reduce)<br>　L172 `nll_loss_forward_no_reduce_cuda_kernel`<br>　L194 `nll_loss_forward_reduce_cuda_kernel_1d`<br>　L230 `nll_loss_forward_reduce_cuda_kernel_2d`<br>　L408 `nll_loss_backward_no_reduce_cuda_kernel`<br>　L429 `nll_loss_backward_reduce_cuda_kernel_1d`<br>　L452 `nll_loss_backward_reduce_cuda_kernel_2d` |
| ctc_loss | CTC损失 | `torch.nn.CTCLoss` | **LossCTC.cu:**<br>　L78 lambda<br>　L305 lambda<br>　L432 lambda<br>　L484 lambda |
| multilabel_margin_loss | 多标签间隔 | `torch.nn.MultiLabelMarginLoss` | **MultiLabelMarginCriterion.cu:**<br>　L57 `multilabel_margin_loss_forward_kernel`<br>　L129 `multilabel_margin_loss_backward_kernel` |
| multi_margin_loss | 多间隔 | `torch.nn.MultiMarginLoss` | **MultiMarginLoss.cu:**<br>　L24 `MultiMarginLoss_forward_kernel`<br>　L69 `MultiMarginLoss_backward_kernel` |
| nll_loss2d | 2D NLL | `torch.nn.NLLLoss2d` | **NLLLoss2d.cu:**<br>　L49 `nll_loss2d_forward_no_reduce_kernel`<br>　L79 `nll_loss2d_forward_kernel`<br>　L126 `nll_loss2d_forward_size_average_kernel`<br>　L135 `nll_loss2d_backward_no_reduce_kernel`<br>　L163 `nll_loss2d_backward_kernel` |
| bincount | 计数 | `torch.bincount` | **SummaryOps.cu:** CUB框架 |
| histc | 直方图 | `torch.histc` | **SummaryOps.cu:** L65 `kernelHistogram1D` |

### 6.5 分布采样 (~16 个算子)

> 均通过 `DistributionTemplates.h` 中的 `distribution_elementwise_grid_stride_kernel` 框架生成。

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| bernoulli/cauchy/exponential/geometric/log_normal/normal/random/uniform | 采样系列 | `torch.bernoulli` 等 | **Distribution*.cu:** 框架生成lambda (无显式kernel) |
| poisson/gamma/binomial | 采样 | `torch.poisson` | **Distributions.cu:**<br>　L136 lambda<br>　L191 lambda<br>　L201 lambda |
| multinomial | 多项采样 | `torch.multinomial` | **MultinomialKernel.cu:**<br>　L51 `renormRowsL1`<br>　L190 `sampleMultinomialOnce` |

---

## 七、Softmax + GridSampler + AMP + 其他

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| softmax/log_softmax | Softmax系列 | `torch.nn.functional.softmax` | **SoftMax.cu:**<br>　L215 `cunn_SpatialSoftMaxForward`<br>　L273 `cunn_SpatialSoftMaxBackward`<br>　L627 `cunn_SoftMaxForward`<br>　L670 `cunn_SoftMaxBackward` |
| grid_sampler_2d/3d | 网格采样 | `torch.nn.functional.grid_sample` | **GridSampler.cu:**<br>　L26 `grid_sampler_2d_kernel`<br>　L156 `grid_sampler_3d_kernel`<br>　L312 `grid_sampler_2d_backward_kernel`<br>　L518 `grid_sampler_3d_backward_kernel` |
| _amp_update_scale/_amp_non_finite_check | AMP缩放 | 内部 | **AmpKernels.cu:**<br>　L64 lambda (check)<br>　L181 `amp_update_scale_cuda_kernel` |
| pdist/cdist | 成对距离 | `torch.pdist` / `torch.cdist` | **DistanceKernel.cu:**<br>　L96 `pdist_kernel_cuda_impl`<br>　L123 `cdist_backward_kernel_cuda_impl`<br>　L155 `pdist_backward_kernel_cuda_impl`<br>　L188 `cdist_kernel_cuda_impl` |
| _fft_fill_with_conjugate_symmetry | FFT共轭填充 | 内部 | **SpectralOps.cu:** L75 `_fft_conjugate_copy_kernel` |

---

## 八、FusedAdam + Foreach

### 8.1 FusedAdam (~6 个算子)

> 使用模板注册，实际通过 `gpu_kernel()` 生成。扫描未检测到显式 kernel 或注册宏。

| 算子名 | torch API | 文件 |
|--------|-----------|------|
| _fused_adam | `torch._fused_adam` | `FusedAdamKernel.cu` (模板生成lambda) |
| _fused_adamw | `torch._fused_adamw` | `FusedAdamWKernel.cu` (模板生成lambda) |
| _fused_adam_impl | 内部 | `fused_adam_impl.cu` (模板生成lambda) |
| _fused_adam_amsgrad_impl | 内部 | `fused_adam_amsgrad_impl.cu` (模板生成lambda) |
| _fused_adamw_impl | 内部 | `fused_adamw_impl.cu` (模板生成lambda) |
| _fused_adamw_amsgrad_impl | 内部 | `fused_adamw_amsgrad_impl.cu` (模板生成lambda) |

### 8.2 Foreach (~39 个算子)

> 使用 `FOREACH_BINARY_OP` 等宏批量生成。同名算子在不同文件中为不同输入类型变体。

去重后独立名：`_foreach_abs, _foreach_acos, _foreach_add, _foreach_addcdiv, _foreach_addcmul, _foreach_ceil, _foreach_clamp_max, _foreach_clamp_min, _foreach_copy, _foreach_cos, _foreach_div, _foreach_exp, _foreach_floor, _foreach_lerp, _foreach_log, _foreach_mul, _foreach_neg, _foreach_norm, _foreach_pow, _foreach_round, _foreach_sigmoid, _foreach_sin, _foreach_sqrt, _foreach_sub, _foreach_tan, _foreach_trunc, _foreach_zero` 等

---

## 九、Transformer 注意力 (17 个算子)

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| transform_bias_rescale_qkv | QKV变换 | 内部 | **attention.cu:**<br>　L57 `transform_bias_rescale_qkv_kernel`<br>　L158 `transform_bias_rescale_qkv_add_padding_kernel` |
| _fill_mem_eff_dropout_mask | 填充dropout掩码 | 内部 | **attention.cu:** L1123 `rand_uniform_kernel` |
| flash_attention_forward | Flash前向 | `torch._flash_attention_forward` | **fmha_fwd_hdim{32,64,128}.cu:** `__global__`在`fmha_*_launch_template.h`中定义，.cu为模板实例化 (~10实例) |
| flash_attention_backward | Flash反向 | `torch._flash_attention_backward` | **fmha_bwd_hdim{32,64,128}.cu:** 同上 (~14实例) |
| mem_eff_attention_forward | MemEff前向 | `torch._efficient_attention_forward` | **cutlassF_*.cu (5文件):** cutlass自动生成 `fmha_cutlassF_*` (~39实例) |
| mem_eff_attention_backward | MemEff反向 | `torch._efficient_attention_backward` | **cutlassB_*.cu (40文件):** cutlass自动生成 `fmha_cutlassB_*` (~171实例) |
| native_multi_head_attention | 传统MHA | `torch.nn.MultiheadAttention` | **attention.cu:** cuBLAS + softmax |

---

## 十、稀疏 + 量化 + Nested + 分布式

| 算子名 | 功能 | torch API | GPU 核函数 |
|--------|------|-----------|-----------|
| _coalesce_sparse | 稀疏合并 | `torch._coalesce` | **SparseCUDATensor.cu:** CUB/thrust |
| _sparse_sum_backward | 稀疏求和反传 | autograd | **SparseCUDATensorMath.cu:** L509 `_sparse_sum_backward_cuda_kernel` |
| sparse_softmax/log_softmax | 稀疏softmax | `torch.sparse.softmax` | **SoftMax.cu:**<br>　L92 `cuda_sparse_coo_softmax_kernel`<br>　L150 `cuda_sparse_coo_softmax_backward_kernel` |
| coo_to_csr/csr_to_coo | 索引格式转换 | 内部 | **SparseCsrTensorMath.cu:**<br>　L54 `convert_indices_from_coo_to_csr_cuda_kernel`<br>　L88 `convert_indices_from_csr_to_coo_cuda_kernel` |
| relu_quantized | 量化ReLU | `torch.relu(quantized)` | **Activation.cu:** lambda |
| quantize/dequantize | 量化/反量化 | `torch.quantize_per_tensor` | **AffineQuantizer.cu:** lambda ×6 |
| fake_quantize | 假量化 | `torch.fake_quantize_per_tensor_affine` | **FakeQuantizeCore.cu:** lambda ×8 |
| fused_moving_avg_obs_fake_quant | 融合假量化 | 内部 | **FusedObsFakeQuant.cu:**<br>　L25 `ChooseQuantizationParamsKernelImpl`<br>　L103 `MovingAverageMinMax` |
| embedding_bag_nbits | 行向量化嵌入 | 内部 | **EmbeddingBag.cu:** L87 `embedding_bag_nbits_rowwise_offsets_kernel` |
| _nested_tensor_dense_op | 嵌套张量逐元素 | 内部 | **NestedTensorBinaryOps.cu:** L28 `op_dense_esuhm` |
| remove_padding/add_padding | 嵌套张量padding | 内部 | **NestedTensorTransformerFunctions.cu:**<br>　L37 `remove_padding_transform0213_2`<br>　L78 `remove_padding_2`<br>　L111 `remove_padding`<br>　L246 `add_padding_1`<br>　L284 `add_padding_2`<br>　L328 `add_padding_3` |
| bfloat16_quantize/dequantize | BF16量化 | 内部 | **quantization_gpu.cu:**<br>　L10 `_float_to_bfloat16_cuda_kernel`<br>　L32 `_bfloat16_to_float_cuda_kernel` |

---

## 十一、Caffe2 算子 + 优化器

> **统计**: 158文件, ~175注册算子, ~330个显式`__global__`核函数。使用 `REGISTER_CUDA_OPERATOR` 宏注册。
> 路径前缀: `caffe2/operators/`, `caffe2/sgd/`, `caffe2/utils/math/`, `caffe2/core/`, `caffe2/image/`

### 11.1 逐元素激活函数

| 算子名 | 功能 | GPU 核函数 (文件:行 入口名) |
|--------|------|---------------------------|
| Relu | ReLU 激活 | `relu_op.cu:18` ReluCUDAKernel |
| ReluN | 带阈值 ReLU | `relu_n_op.cu:27` ReluNGradientCUDAKernel |
| LeakyRelu | Leaky ReLU | `leaky_relu_op.cu:9` LeakyReluKernel; `:16` LeakyReluGradientKernel |
| ThresholdedRelu | 阈值 ReLU | `thresholded_relu_op.cu:7` ThresholdedReluKernel |
| PRelu / PReluGradient | 参数化 ReLU | `prelu_op.cu:10` PReluKernel; `:17` PReluKernelNCHW; `:48` PReluGradientKernelNCHW; `:63` PReluGradientKernelNHWC; `:77` PReluSharedWGradientKernelNCHW; `:96` PReluWGradientKernelNCHW; `:125` PReluWGradientKernelNHWC |
| Sigmoid | Sigmoid | `sigmoid_op.cu:13` SigmoidCUDAKernel |
| Tanh | 双曲正切 | `tanh_op.cu` — 模板泛化，无显式 kernel |
| Elu | ELU 激活 | `elu_op.cu:13` EluCUDAKernel; `:29` EluGradientCUDAKernel |
| Selu / SeluGradient | SELU 激活 | `selu_op.cu:8` SeluKernel; `:15` SeluGradientKernel |
| Gelu / GeluGradient | GELU 激活 | `gelu_op.cu:23` GeluCUDAKernel; `:38` FastGeluCUDAKernel |
| Glu | GLU 门控线性 | `glu_op.cu:8` glu_kernel |
| SwishGradient | Swish (SiLU) | `swish_op.cu:10` SwishCUDAKernel; `:21` SwishGradientCUDAKernel |
| HardSigmoid | 硬 Sigmoid | `hard_sigmoid_op.cu:13` HardSigmoidCUDAKernel; `:29` HardSigmoidGradientCUDAKernel |
| Softplus | Softplus | `softplus_op.cu:7` SoftplusKernel |
| Softsign | Softsign | `softsign_op.cu:20` SoftsignCUDAKernel |
| LogitGradient | Logit 变换 | `logit_op.cu:10` LogitKernel; `:19` LogitGradientKernel |
| Abs | 绝对值 | `abs_op.cu` — 模板泛化，无显式 kernel |
| Ceil | 向上取整 | `ceil_op.cu:8` CeilKernel |
| Floor | 向下取整 | `floor_op.cu:8` FloorKernel |
| Clip / ClipGradient | 截断 [min, max] | `clip_op.cu:26` ClipKernel; `:34` ClipGradientKernel |
| StumpFunc | 阈值分段 | `stump_func_op.cu:25` StumpFuncKernel |
| 三角函数系列 (sin/cos/tan/asin/acos/atan/sinh/cosh/log1p/reciprocal/rsqrt/erf/cbrt/cube) | 各数学函数及梯度 | `acos_op.cu:12` AcosGradientCUDAKernel; `asin_op.cu:12` AsinGradientCUDAKernel; `cosh_op.cu:13` CoshGradientCUDAKernel; `sinh_op.cu:12` SinhGradientCUDAKernel; `erf_op.cu:12` ErfGradientCUDAKernel; 其余无显式 kernel |

### 11.2 池化 (Pooling)

| 算子名 | 功能 | GPU 核函数 (文件:行 入口名) |
|--------|------|---------------------------|
| AveragePool 1D/2D/3D | 平均池化 | `pool_op.cu` 14个核函数: `:17` AveragePool1DForwardNCHW; `:47` AveragePool1DForwardNHWC; `:79` AveragePool2DForwardNCHW; `:124` AveragePool2DForwardNHWC; `:172` AveragePool3DForwardNCHW; `:229` AveragePool3DForwardNHWC; `:289` GlobalAveragePoolingBackwardNCHW; `:308` GlobalAveragePoolingBackwardNHWC + 6个Backward核函数 |
| MaxPool 1D/2D/3D | 最大池化 | `pool_op.cu` 14个核函数: `:1169` MaxPool1DForwardNCHW; `:1197` MaxPool1DForwardNHWC; `:1227` MaxPool2DForwardNCHW; `:1268` MaxPool2DForwardNHWC; `:1312` MaxPool3DForwardNCHW; `:1365` MaxPool3DForwardNHWC + 6个Backward核函数 |
| MaxPoolWithIndex / Gradient | 带索引最大池化 | `max_pool_with_index.cu:14` MaxPoolForward; `:59` MaxPoolBackward |
| LpPool | Lp 范数池化 | `lp_pool_op.cu:20` LpPoolForwardNCHW; `:63` LpPoolForwardNHWC; `:103` LpPoolBackwardNCHW; `:155` LpPoolBackwardNHWC |

### 11.3 归一化 (Normalization)

| 算子名 | 功能 | GPU 核函数 (文件:行 入口名) |
|--------|------|---------------------------|
| SpatialBN / SpatialBNGradient | 批归一化 | `spatial_batch_norm_op.cu` / `spatial_batch_norm_op_cudnn.cu` — 调用 cuDNN |
| InstanceNorm | 实例归一化 | `instance_norm_op.cu` 6个: `:12` ComputeFusedParamsCUDAKernel; `:37` InstanceNormForwardCUDAKernel; `:59` ComputeInternalGradientsNCHW; `:89` ComputeFusedParams; `:124` InstanceNormBackwardCUDAKernel; `:149` GammaBetaBackwardCUDAKernel |
| GroupNorm | 组归一化 | `group_norm_op.cu` 7个: `:20` ComputeFusedParamsCUDAKernel; `:60` GroupNormForwardCUDAKernel; `:110` ComputeInternalGradientsNCHW; `:151` ComputeYGradientScaleCUDAKernel; `:172` ComputeXScaleAndBiasCUDAKernel; `:232` GroupNormBackwardCUDAKernel; `:303` GammaBetaBackwardCUDAKernel |
| LayerNorm / LayerNormGradient | 层归一化 | `layer_norm_op.cu` 5个: `:14` ComputeSigmaAndFusedParamsCUDAKernel; `:46` LayerNormForwardCUDAKernel; `:79` ComputeInternalGradientsCUDAKernel; `:140` ComputeFusedParamsCUDAKernel; `:167` LayerNormBackwardCUDAKernel |
| RMSNorm / RMSNormGradient | RMS 归一化 | `rms_norm_op.cu` 5个: `:18` RowwiseRMSCUDAKernel; `:34` RMSNormForwardCUDAKernel; `:49` ComputeInternalGradientsCUDAKernel; `:70` RMSNormBackwardCUDAKernel; `:88` GammaBetaBackwardCUDAKernel |
| LRN / LRNGradient | 局部响应归一化 | `local_response_normalization_op.cu` 5个: `:8` LRNFillScaleNCHW; `:57` LRNFillScaleNHWC; `:77` LRNComputeOutput; `:85` LRNComputeDiffNCHW; `:155` LRNComputeDiffNHWC |
| Normalize / NormalizeL1 | L2/L1 归一化 | `normalize_ops.cu:12` NormalizeKernel; `:45` NormalizeGradientKernel; `:132` NormalizeL1Kernel |
| BatchMoments | 批统计量 | `batch_moments_op.cu:16` BatchMomentsCUDAKernel; `:53` BatchMomentsGradientCUDAKernel |
| Moments / MomentsGradient | 均值方差 | `moments_op.cu:14` ComputeMomentsGradientCUDAKernel |
| ChannelStats | 通道统计 | `channel_stats_op.cu:11` ChannelStatsNCHWCUDAKernel; `:46` ChannelStatsNHWCCUDAKernel |

### 11.4 卷积 (Convolution)

| 算子名 | 功能 | GPU 核函数 (文件:行 入口名) |
|--------|------|---------------------------|
| DeformConv | 可变形卷积 | `deform_conv_op.cu:228` deformable_im2col_gpu_kernel; `:349` deformable_col2im_gpu_kernel; `:483` deformable_col2im_coord_gpu_kernel |
| DepthwiseConv2D | 深度可分离2D卷积 | `depthwise_3x3_conv_op_cudnn.cu:36` DepthwiseConv2dGPUKernelNCHW; `:117` DepthwiseConv2dBackpropFilterGPUKernelNCHW; `:212` DepthwiseConv2dBackpropInputGPUKernelNCHW |
| DepthwiseConv3D | 深度可分离3D卷积 | `channelwise_conv3d_op_cudnn.cu:42` DepthwiseConv3dGPUKernelNCHW; `:145` DepthwiseConv3dBackpropFilterGPUKernelNCHW; `:265` DepthwiseConv3dBackpropInputGPUKernelNCHW |
| Im2Col / Col2Im | 卷积辅助 | `utils/math_gpu.cu:1871` Im2ColNCHWCUDAKernel; `:1926` Im2ColNHWCCUDAKernel; `:1977` Col2ImNCHWCUDAKernel; `:2032` Col2ImNHWCCUDAKernel; `:2085` Im2ColNdNCHWCUDAKernel |

### 11.5 线性/矩阵运算

| 算子名 | 功能 | GPU 核函数 (文件:行 入口名) |
|--------|------|---------------------------|
| BatchMatMul | 批矩阵乘法 | `batch_matmul_op.cu` — 调用 cuBLAS |
| Transpose | 矩阵转置 | `transpose_op.cu` — 使用工具函数 |
| BatchTranspose2D | 批2D转置 | `utils/math/transpose.cu:23` BatchTranspose2DCUDAKernel; `:119` TransposeCUDAKernel |
| DotProduct | 点积 | `distance_op.cu:506` DotProductGradientKernel |
| ElementwiseLinear / Gradient | 仿射变换 y=a\*x+b | `elementwise_linear_op.cu:14` ElementwiseLinearKernel; `:23` ElementwiseLinearGradientKernel |
| ScaleBlobs | 批缩放 | `scale_blobs_op.cu:9` ScaleBlobsCUDAKernel; `:23` ScaleBlobsCUDAKernelManyTensors; `:157` ScaleBlobsCUDAKernelBalanced |
| AffineChannel | 通道仿射 | `affine_channel_op.cu:16` AffineChannelScaleBiasBackwardCUDAKernel |

### 11.6 损失函数

| 算子名 | 功能 | GPU 核函数 (文件:行 入口名) |
|--------|------|---------------------------|
| LabelCrossEntropy / Gradient | 标签交叉熵 | `cross_entropy_op.cu:13` LabelCrossEntropyKernel; `:21` LabelCrossEntropyGradientKernel |
| CrossEntropy (Sigmoid) / Gradient | Sigmoid 交叉熵 | `cross_entropy_op.cu:191` SigmoidCrossEntropyWithLogitsKernel; `:223` SigmoidCrossEntropyGradientWithLogitsKernel; `:328` WeightedSigmoidCrossEntropyWithLogitsKernel; `:351` WeightedSigmoidCrossEntropyGradientWithLogitsKernel |
| MakeTwoClass / Gradient | 二分类辅助 | `cross_entropy_op.cu:104` MakeTwoClassKernel; `:111` MakeTwoClassGradientKernel |
| SoftmaxWithLoss / Softmax / Gradient | Softmax + 交叉熵 | `softmax_ops.cu` 11个: `:15` LabelCrossEntropyKernel; `:30` LabelCrossEntropyGradientKernel; `:58` ProbCrossEntropyKernel; `:91` ProbCrossEntropyGradientKernel; `:109` SpatialSoftmaxKernel; `:147` SpatialCrossEntropyLossKernel; `:179` SpatialSoftmaxLossGradientKernel; `:220` SoftmaxNormalizeLogsKernel; `:234` SoftmaxNormalizeKernel; `:800` softmax_gradient_kernel |
| SquaredL2Distance / Gradient | L2 距离 | `distance_op.cu:15` SquaredL2DistanceKernel |
| L1Distance / DotProduct | L1 距离/点积 | `distance_op.cu:133` L1DistanceKernel; `:187` L1DistanceGradientKernel; `:285` Scale2AxpyScale |
| MarginRankingCriterion | 边界排序损失 | `margin_ranking_criterion_op.cu:8` MRCKernel; `:16` MRCGradientKernel |
| CosineEmbeddingCriterion | 余弦嵌入损失 | `cosine_embedding_criterion_op.cu:8` CECKernel; `:16` CECGradientKernel |
| AveragedLoss | 平均损失 | `loss_op.cu` — 调用 reduce 工具 |
| Perplexity | 困惑度 | `perplexity_op.cu` — 调用 reduce 工具 |

### 11.7 规约 (Reduction)

| 算子名 | 功能 | GPU 核函数 (文件:行 入口名) |
|--------|------|---------------------------|
| SumElements / SumSqrElements | 求和 | `reduction_ops.cu` — 使用 math_gpu 工具 |
| RowwiseMax / ColwiseMax | 行/列最大值 | `reduction_ops.cu:34` rowwise_max_gradient_kernel; `:61` colwise_max_gradient_kernel |
| Rowwise/Colwise Max (带长度) | 行/列最大值 | `reduce_front_back_max_ops.cu:18` columnwise_max_kernel; `:41` rowwise_max_kernel; `:64` columnwise_max_grad_kernel; `:83` rowwise_max_grad_kernel |
| Rowwise/Colwise Sum/Mean | 行/列求和/均值 | `reduce_front_back_sum_mean_ops.cu:10` columnwise_fill_kernel; `:30` rowwise_fill_kernel; `:50` rowwise_sum_kernel; `:75` columnwise_sum_kernel |
| Reduce MinMax Grad | 规约极值梯度 | `reduce_ops.cu:16` ComputeReduceMinMaxGradientCUDAKernel |
| Min / Max / Gradients | 逐元素 Min/Max | `minmax_ops.cu:11` SelectGradientCUDAKernel |
| Mean / MeanGradient | 均值 | `mean_op.cu` — 调用 reduce 工具 |
| LpNorm / LpNormGradient | Lp 范数 | `lpnorm_op.cu` — 调用 reduce 工具 |
| Reduce 工具 kernels | 通用规约 | `utils/math/reduce.cu` 7个: `:26` RowwiseReduceCUDAKernel; `:50` ColwiseReduceCUDAKernel; `:75` BothEndsReduceCUDAKernel; `:105` ReduceTensorCUDAKernel; `:272` ColwiseMomentsCUDAKernel; `:304` BothEndsMomentsCUDAKernel; `:341` MomentsCUDAKernel |
| math_gpu Reduce kernels | 基础规约 | `utils/math_gpu.cu:1622` SumKernel; `:1665` SumConvertKernel; `:2624` RowwiseReduceKernel; `:2647` ColwiseReduceKernel |

### 11.8 Segment / Embedding 稀疏操作

| 算子名 | 功能 | GPU 核函数 (文件:行 入口名) |
|--------|------|---------------------------|
| LengthsSum | 按长度段求和 | `segment_reduction_op_gpu.cu:47` length_sum_kernel; `:90` length_sum_gradient_kernel |
| LengthsMax | 按长度段最大值 | `segment_reduction_op_gpu.cu:130` length_max_kernel; `:253` sparse_length_max_kernel; `:1535` length_max_gradient_kernel |
| LengthsWeightedSum | 按长度段加权求和 | `segment_reduction_op_gpu.cu:175` length_weighted_sum_gradient_kernel; `:211` length_weighted_sum_with_main_input_gradient_kernel; `:312` sparse_length_weighted_sum_kernel |
| UnsortedSegmentSum | 无序段求和 | `segment_reduction_op_gpu.cu:886` UnsortedSegmentSumKernel |
| SortedSegmentMean | 有序段均值 | `segment_reduction_op_gpu.cu:1052` sorted_segment_mean_kernel; `:1159` sorted_segment_mean_gradient_kernel |
| SegmentLengths | 段长度计算 | `segment_reduction_op_gpu.cu:1045` segment_lengths_kernel |
| SparseToDense | 稀疏转稠密 | `sparse_to_dense_op.cu:10` SparseToDenseKernel |
| PackSegments / UnpackSegments | 打包/解包段 | `pack_segments.cu:11` PackSegmentsKernel; `:38` UnpackSegmentsKernel |
| LengthsTile | 按长度复制 | `lengths_tile_op.cu:7` lengthsTileKernel |
| AddPadding / RemovePadding / GatherPadding | 序列填充/去填充 | `sequence_ops.cu:17` AddPaddingKernel; `:82` RemovePaddingKernel; `:305` gather_padding_kernel |
| BatchPermutation | 批置换 | `batch_permutation_op.cu:10` BatchPermutationKernel |

### 11.9 逻辑/比较/逐元素二元运算

| 算子名 | 功能 | GPU 核函数 (文件:行 入口名) |
|--------|------|---------------------------|
| Mod | 取模 | `mod_op.cu:10` ModOpSimpleKernel; `:19` ModOpKernel |
| Pow | 幂运算 | `pow_op.cu:19` PowOpKernel; `:32` PowBroadcast2Kernel |
| Elementwise Mul | 逐元素乘法 | `elementwise_mul_op.cu:21` ComputeMulGradientCUDAKernel; `:67` ComputeMulGradientOuterCUDAKernel |
| Elementwise Div | 逐元素除法 | `elementwise_div_op.cu:21` ComputeDivAGradientCUDAKernel; `:67` ComputeSimpleDivBGradientCUDAKernel; `:83` ComputeDivBGradientCUDAKernel |
| BinaryOp 工具 | 通用二元运算 | `utils/math_gpu.cu:88` SimpleBinaryOpCUDAKernel; `:100` RowwiseBinaryOpCUDAKenel; `:116` ColwiseBinaryOpCUDAKenel; `:132` BroadcastBinaryOpCUDAKernel |
| Elementwise 工具 | 元素级运算 | `utils/math/elementwise.cu:21` SinCosCUDAKernel; `:35` AxpyCUDAKernel; `:111` AxpbyCUDAKernel; `:215` ScaleCUDAKernel |

### 11.10 形状/索引

| 算子名 | 功能 | GPU 核函数 (文件:行 入口名) |
|--------|------|---------------------------|
| BatchGather / Gradient | 批 Gather | `batch_gather_ops.cu:26` BatchGatherGradientKernel |
| Slice / SliceGradient | 切片 | `slice_op.cu:7` SliceCopyKernel |
| Tile / TileGradient | 复制拼贴 | `tile_op.cu:13` TileCopyCUDAKernel |
| BooleanMask / SequenceMask | 布尔掩码 | `boolean_mask_ops.cu:11` BooleanMaskCopyKernel; `:127` sequenceMaskKernel; `:155` repeatedSequenceMaskKernel; `:172` windowMaskKernel |
| BooleanUnmask | 布尔反掩码 | `boolean_unmask_ops.cu:12` ComputeIndicesKernel; `:29` FillValuesKernel |
| OneHot | One-hot 编码 | `one_hot_ops.cu:9` OneHotOpKernel |
| ArgMax / ArgMin | 最值索引 | `arg_ops.cu:24` ComputeArgCUDAKernel |
| TopK / TopKGradient | Top-K | `top_k.cu:105` FlattenIndicesCUDAKernel; `:127` SetTopKGradientCUDAKernel |
| Unique | 唯一化 | `unique_ops.cu:31` remap_kernel |
| Find | 查找 | `find_op.cu:9` FindKernel |
| ScatterAssign | 散射赋值 | `utility_ops.cu:292` scatter_assign_kernel |
| Cast | 类型转换 | `cast_op.cu:8` CastKernel |
| Range/Flatten/Size | 形状工具 | `utility_ops.cu:334` RangeKernel |
| ChannelShuffle | 通道混洗 | `channel_shuffle_op.cu:11` ChannelShuffleNCHWKernel |
| SpaceToBatch / BatchToSpace | 空间到批 | `space_batch_op_gpu.cu:7` SpaceToBatch; `:92` BatchToSpace |
| PadImage / PadImageGradient | 图像填充 | `pad_op_gpu.cu` 12个核函数: `:11` PadImageConstNCHW + Reflect/Edge变体, NCHW/NHWC变体, 及梯度核函数 |

### 11.11 RNN

| 算子名 | 功能 | GPU 核函数 (文件:行 入口名) |
|--------|------|---------------------------|
| GRUUnit / GRUUnitGradient | GRU 单元 | `gru_unit_op_gpu.cu:17` GRUUnitKernel; `:45` GRUUnitGradientKernel |
| LSTMUnit / LSTMUnitGradient | LSTM 单元 | `lstm_unit_op_gpu.cu:17` LSTMUnitKernel; `:52` LSTMUnitGradientKernel |
| RecurrentNetwork | 循环网络执行 | `rnn/recurrent_network_op_gpu.cu` — 调用子算子 |

### 11.12 ROI (Region of Interest)

| 算子名 | 功能 | GPU 核函数 (文件:行 入口名) |
|--------|------|---------------------------|
| RoIAlign | ROI 对齐(正向) | `roi_align_op.cu:67` RoIAlignForward |
| RoIAlign Backward | ROI 对齐(反向) | `roi_align_gradient_op.cu:76` RoIAlignBackwardFeature |
| RoIAlignRotated | 旋转 ROI 对齐(正向) | `roi_align_rotated_op.cu:72` RoIAlignRotatedForward |
| RoIAlignRotated Backward | 旋转 ROI 对齐(反向) | `roi_align_rotated_gradient_op.cu:74` RoIAlignRotatedBackward |
| RoIPool / RoIPoolGradient | ROI 池化 | `roi_pool_op.cu:12` ROIPoolForward; `:79` ROIPoolBackward |
| GenerateProposals | 候选框生成 | `generate_proposals_op.cu:18` GeneratePreNMSUprightBoxesKernel; `:136` GeneratePreNMSRotatedBoxesKernel; `:278` WriteUprightBoxesOutput; `:302` WriteRotatedBoxesOutput; `:327` InitializeDataKernel |
| RMACRegions | RMAC 区域 | `rmac_regions_op.cu:37` NumRMACRegionsKernel; `:104` RMACRegionsKernel |

### 11.13 其他算子

| 算子名 | 功能 | GPU 核函数 (文件:行 入口名) |
|--------|------|---------------------------|
| Dropout / DropoutGrad | 随机失活 | `dropout_op.cu:7` DropoutKernel; `:57` DropoutGradientKernel |
| FloatToHalf / HalfToFloat / Float16UniformFill | FP16 转换 | `half_float_ops.cu:9` FloatToHalfKernel; `:15` HalfToFloatKernel |
| ResizeNearest | 最近邻缩放 | `resize_op.cu:10` NearestNeighborKernel; `:38` NearestNeighborGradientKernel |
| ResizeNearest3D | 3D 最近邻缩放 | `resize_3d_op.cu:10` NearestNeighbor3DKernel; `:45` NearestNeighbor3DGradientKernel |
| UpsampleBilinear | 双线性上采样 | `upsample_op.cu:24` UpsampleBilinearKernel; `:79` UpsampleBilinearGradientKernel |
| IntegralImage | 积分图 | `integral_image_op.cu:7` RowPassKernel; `:45` RowPassGradientKernel; `:88` ColPassGradientKernel |
| Accuracy | 准确率 | `accuracy_op.cu:12` AccuracyKernel; `:43` AccuracyDivideKernel |
| MultiClassAccuracy | 多类准确率 | `multi_class_accuracy_op.cu:9` MultiClassAccuracyKernel; `:27` MultiClassAccuracyDivideKernel |
| Bucketize | 分桶 | `bucketize_op.cu:9` BucketizeOpKernel |
| PieceWiseLinearTransform | 分段线性变换 | `piecewise_linear_transform_op.cu:9` PieceWiseLinearTransformGeneralKernel; `:43` PieceWiseLinearTransformBinaryKernel1; `:68` PieceWiseLinearTransformBinaryKernel2 |
| WeightedSample | 加权采样 | `weighted_sample_op.cu:8` WeightedSampleKernel |
| Fill 系列 | 填充初始化 | `filler_op.cu:9` FillRangeKernel; `:16` FillDiagonalKernel |
| Summarize | 统计摘要 | `summarize_op.cu` — 调用 reduce 工具 |
| ReplaceNaN | NaN 替换 | `replace_nan_op.cu` — 无显式 kernel |
| Accumulate | 累加 | `accumulate_op.cu` — 调用 Axpy 工具 |

### 11.14 优化器算子 (caffe2/sgd/)

| 算子名 | 功能 | GPU 核函数 (文件:行 入口名) |
|--------|------|---------------------------|
| Adadelta / SparseAdadelta | Adadelta 优化器 | `adadelta_op_gpu.cu:9` AdadeltaUpdateKernel; `:56` SparseAdadeltaKernel |
| Adagrad / SparseAdagrad | Adagrad 优化器 | `adagrad_op_gpu.cu:11` AdagradUpdate; `:52` SparseAdagradKernel; `:86` RowWiseSparseAdagradKernel |
| FusedAdagrad | 融合 Adagrad | `adagrad_fused_op_gpu.cu` 5个: `:93` gradient_mean_kernel; `:111` sparse_adagrad_fused_length_sum_gradient_kernel; `:177` sparse_adagrad_fused_length_weighted_sum_gradient_kernel; `:257` linear_index_weight_offsets_dedup_kernel; `:283` rowwise_sparse_adagrad_fused_length_sum_gradient_dedup_kernel |
| Adam / SparseAdam | Adam 优化器 | `adam_op_gpu.cu` 7个: `:9` AdamUpdate; `:54` AdamCompute; `:102` AdamComputeOutputGrad; `:153` SparseAdamKernel; `:181` SparseAdamOutputGradKernel; `:212` RowWiseSparseAdamKernel; `:259` RowWiseSparseAdamOutputGradKernel |
| MomentumSGD / SparseMomentumSGD | 动量 SGD | `momentum_sgd_op_gpu.cu:14` MomentumSGDKernel; `:98` SparseMomentumSGDKernel |
| FP16MomentumSGD | FP16 混合精度 SGD | `fp16_momentum_sgd_op.cu:14` FP16MomentumSGDKernel; `:101` FP16MomentumSGDFP32Kernel |
| FP32MomentumSGD | FP32 动量 SGD | `fp32_momentum_sgd_op.cu:9` FP32MomentumSGDKernel |
| RmsProp | RMSProp 优化器 | `rmsprop_op_gpu.cu:7` RmsPropUpdate |
| Lars | LARS 学习率 | `lars_op_gpu.cu:5` ComputeLearningRateKernel |
| YellowFin | YellowFin 优化器 | `yellowfin_op_gpu.cu:10` GetLrMuKernel; `:40` MomentumSgdKernel |

### 11.15 工具/基础设施 (caffe2/utils/)

| 文件 | 功能 | GPU 核函数 (文件:行 入口名) |
|------|------|---------------------------|
| `utils/math/broadcast.cu` | 通道仿射广播 | `:12` AffineChannelNCHWCUDAKernel; `:44` AffineChannelNHWCCUDAKernel |
| `utils/math/elementwise.cu` | 元素级数学运算 | `:21` SinCosCUDAKernel; `:35` AxpyCUDAKernel; `:111` AxpbyCUDAKernel; `:215` ScaleCUDAKernel |
| `utils/math/reduce.cu` | 通用规约 | `:26` RowwiseReduceCUDAKernel; `:50` ColwiseReduceCUDAKernel; `:75` BothEndsReduceCUDAKernel; `:105` ReduceTensorCUDAKernel; `:272` ColwiseMomentsCUDAKernel; `:304` BothEndsMomentsCUDAKernel; `:341` MomentsCUDAKernel |
| `utils/math/transpose.cu` | 转置 | `:23` BatchTranspose2DCUDAKernel; `:119` TransposeCUDAKernel |
| `utils/math_gpu.cu` | 底层数学 GPU 工具 | `:88` SimpleBinaryOpCUDAKernel; `:1425` AddStripedBatchKernel; `:1622` SumKernel; `:1665` SumConvertKernel; `:1871`~`:2085` Im2Col/Col2Im系列; `:2624`~`:2728` 规约/广播核函数 |
| `image/transform_gpu.cu` | 图像变换 | `:18` transform_kernel |

---

## 附录：核函数生成模式

| 模式 | 描述 | 最终入口 |
|------|------|---------|
| 显式 `__global__` | 手写CUDA核函数 | 直接定义，报告标注入口名+行号 |
| `gpu_kernel()` lambda | 框架生成逐元素kernel | `CUDALoops.cuh` → `vectorized_elementwise_kernel<4>` |
| CUB/thrust | 库调用规约/排序 | `cub::DeviceReduce::Reduce` 等 |
| cutlass模板 | 注意力kernel实例化 | `fmha_cutlass*` 命名规则自动生成 |
| Foreach宏 | 批量tensor运算 | `FOREACH_BINARY_OP` 等宏展开 |
| cuBLAS/cuSPARSE | 委托BLAS库 | `cublasGemmEx` 等 |
