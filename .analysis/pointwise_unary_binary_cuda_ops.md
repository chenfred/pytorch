# ATen Pointwise Unary & Binary CUDA Operators

> All operators below use `gpu_kernel()` (or its variants) which dispatch to
> `vectorized_elementwise_kernel` / `unrolled_elementwise_kernel` in
> `aten/src/ATen/native/cuda/CUDALoops.cuh`, unless otherwise noted.
>
> Source path prefix: `aten/src/ATen/native/cuda/`

---

## 1. 二元算术 (Binary Arithmetic)

| 算子名 | 功能 | 公式 | torch 接口 | GPU 核函数 | 源文件 |
|--------|------|------|-----------|-----------|--------|
| add | 加法 | $a + b$ | `torch.add` | `add_kernel_cuda` | `PointwiseOpsKernel.cu` |
| sub | 减法 | $a - b$ | `torch.sub` | `sub_kernel_cuda` | (via BinaryInternal) |
| mul | 乘法 | $a \times b$ | `torch.mul` | `mul_kernel_cuda` | `BinaryMulKernel.cu` |
| div_true | 真除 | $a / b$ | `torch.div` | `div_true_kernel_cuda` | `BinaryDivTrueKernel.cu` |
| div_floor | 地板除 | $\lfloor a/b \rfloor$ | `torch.div(..., rounding_mode="floor")` | `div_floor_kernel_cuda` | `BinaryDivFloorKernel.cu` |
| div_trunc | 截断除 | $\mathrm{trunc}(a/b)$ | `torch.div(..., rounding_mode="trunc")` | `div_trunc_kernel_cuda` | `BinaryDivTruncKernel.cu` |
| pow | 幂 | $a^b$ | `torch.pow` | `pow_tensor_tensor_kernel` / `pow_tensor_scalar_kernel` | `PowKernel.cu` |
| remainder | 余数(Python) | $a - b\lfloor a/b\rfloor$ | `torch.remainder` | `remainder_kernel_cuda` | `BinaryRemainderKernel.cu` |
| fmod | C余数 | $\mathrm{fmod}(a,b)$ | `torch.fmod` | `fmod_kernel_cuda` | `BinaryRemainderKernel.cu` |
| atan2 | 反正切2 | $\mathrm{atan2}(a,b)$ | `torch.atan2` | `atan2_kernel_cuda` | `BinaryGeometricKernels.cu` |
| hypot | 弦长 | $\sqrt{a^2+b^2}$ | `torch.hypot` | `hypot_kernel_cuda` | `BinaryGeometricKernels.cu` |
| copysign | 复制符号 | $|a|\cdot\mathrm{sgn}(b)$ | `torch.copysign` | `copysign_kernel_cuda` | `CopysignKernel.cu` |
| lshift | 左移 | $a \ll b$ | `torch.bitwise_left_shift` | `lshift_kernel_cuda` | `BinaryShiftOpsKernels.cu` |
| rshift | 右移 | $a \gg b$ | `torch.bitwise_right_shift` | `rshift_kernel_cuda` | `BinaryShiftOpsKernels.cu` |
| nextafter | 浮点邻值 | $\mathrm{nextafter}(a,b)$ | `torch.nextafter` | `nextafter_kernel_cuda` | `StepKernel.cu` |
| lerp | 线性插值 | $a + w(b-a)$ | `torch.lerp` | `lerp_tensor_kernel` / `lerp_scalar_kernel` | `Lerp.cu` |
| addcmul | 加乘积 | $a + \alpha(bc)$ | `torch.addcmul` | `addcmul_cuda_kernel` | `PointwiseOpsKernel.cu` |
| addcdiv | 加除商 | $a + \alpha(b/c)$ | `torch.addcdiv` | `addcdiv_cuda_kernel` | `PointwiseOpsKernel.cu` |
| smooth_l1 | Smooth L1 | $\begin{cases}0.5z^2/\beta & z<\beta \\ z-0.5\beta & \text{else}\end{cases}$ | `torch.nn.SmoothL1Loss` | `smooth_l1_kernel_cuda` | `BinaryMiscOpsKernels.cu` |
| huber | Huber损失 | $\begin{cases}0.5z^2 & z<\delta \\ \delta(z-0.5\delta) & \text{else}\end{cases}$ | `torch.nn.HuberLoss` | `huber_kernel_cuda` | `BinaryMiscOpsKernels.cu` |
| mse | 均方误差 | $(a-b)^2$ | `torch.nn.MSELoss` | `mse_kernel_cuda` | `BinaryMiscOpsKernels.cu` |
| xlogy | x乘log(y) | $x\log y$ | `torch.special.xlogy` | `xlogy_kernel_cuda` | `BinaryMiscOpsKernels.cu` |
| xlog1py | x乘log1p(y) | $x\log(1+y)$ | `torch.special.xlog1py` | `xlog1py_kernel_cuda` | `BinaryMiscOpsKernels.cu` |
| logaddexp | 对数加和 | $\log(e^a+e^b)$ | `torch.logaddexp` | `logaddexp_kernel_cuda` | `LogAddExpKernel.cu` |
| logaddexp2 | 2底对数加和 | $\log_2(2^a+2^b)$ | `torch.logaddexp2` | `logaddexp2_kernel_cuda` | `LogAddExpKernel.cu` |
| maximum | 逐元素最大 | $\max(a,b)$ (传播NaN) | `torch.maximum` | `maximum_kernel_cuda` | `MaxMinElementwiseKernel.cu` |
| minimum | 逐元素最小 | $\min(a,b)$ (传播NaN) | `torch.minimum` | `minimum_kernel_cuda` | `MaxMinElementwiseKernel.cu` |
| fmax | 数值最大 | $\mathrm{fmax}(a,b)$ | `torch.fmax` | `fmax_kernel_cuda` | `MaxMinElementwiseKernel.cu` |
| fmin | 数值最小 | $\mathrm{fmin}(a,b)$ | `torch.fmin` | `fmin_kernel_cuda` | `MaxMinElementwiseKernel.cu` |
| sigmoid_backward | sigmoid反传 | $a \cdot b(1-b)$ | 内部autograd | `sigmoid_backward_kernel_cuda` | `BinaryMiscBackwardOpsKernels.cu` |
| tanh_backward | tanh反传 | $a(1-b^2)$ | 内部autograd | `tanh_backward_kernel_cuda` | `BinaryMiscBackwardOpsKernels.cu` |
| logit_backward | logit反传 | $\frac{a}{b(1-b)}$ | 内部autograd | `logit_backward_kernel_cuda` | `BinaryMiscBackwardOpsKernels.cu` |
| cross | 叉积 | $\vec{a}\times\vec{b}$ | `torch.cross` | `cross_kernel` (显式`__global__`) | `CrossKernel.cu` |

---

## 2. 二元逻辑/位运算 (Binary Logical & Bitwise)

| 算子名 | 功能 | 公式 | torch 接口 | GPU 核函数 | 源文件 |
|--------|------|------|-----------|-----------|--------|
| bitwise_and | 按位与 | $a \mathbin{\&} b$ | `torch.bitwise_and` | `bitwise_and_kernel_cuda` | `BinaryBitwiseOpsKernels.cu` |
| bitwise_or | 按位或 | $a \mathbin{|} b$ | `torch.bitwise_or` | `bitwise_or_kernel_cuda` | `BinaryBitwiseOpsKernels.cu` |
| bitwise_xor | 按位异或 | $a \oplus b$ | `torch.bitwise_xor` | `bitwise_xor_kernel_cuda` | `BinaryBitwiseOpsKernels.cu` |
| logical_and | 逻辑与 | $a \mathbin{\&\&} b$ | `torch.logical_and` | `logical_and_kernel_cuda` | `BinaryLogicalOpsKernels.cu` |
| logical_or | 逻辑或 | $a \mathbin{\|} b$ | `torch.logical_or` | `logical_or_kernel_cuda` | `BinaryLogicalOpsKernels.cu` |
| logical_xor | 逻辑异或 | $\mathrm{bool}(a) \neq \mathrm{bool}(b)$ | `torch.logical_xor` | `logical_xor_kernel_cuda` | `BinaryLogicalOpsKernels.cu` |
| heaviside | 阶跃函数 | $\begin{cases}0 & a<0 \\ b & a=0 \\ 1 & a>0\end{cases}$ | `torch.heaviside` | `heaviside_kernel_cuda` | `StepKernel.cu` |
| gcd | 最大公约数 | $\gcd(a,b)$ | `torch.gcd` | `gcd_kernel_cuda` | `GcdLcmKernel.cu` |
| lcm | 最小公倍数 | $\mathrm{lcm}(a,b)$ | `torch.lcm` | `lcm_kernel_cuda` | `GcdLcmKernel.cu` |

---

## 3. 一元三角函数 (Unary Trigonometric)

All in `aten/src/ATen/native/cuda/UnaryGeometric*.cu`, all via `gpu_kernel()`.

| 算子名 | 功能 | 公式 | torch 接口 | GPU 核函数 | 源文件 |
|--------|------|------|-----------|-----------|--------|
| acos | 反余弦 | $\cos^{-1}(a)$ | `torch.acos` | `acos_kernel_cuda` | `UnaryGeometricAcosKernel.cu` |
| acosh | 反双曲余弦 | $\cosh^{-1}(a)$ | `torch.acosh` | `acosh_kernel_cuda` | `UnaryGeometricAcoshKernel.cu` |
| asin | 反正弦 | $\sin^{-1}(a)$ | `torch.asin` | `asin_kernel_cuda` | `UnaryGeometricAsinKernel.cu` |
| asinh | 反双曲正弦 | $\sinh^{-1}(a)$ | `torch.asinh` | `asinh_kernel_cuda` | `UnaryGeometricAsinhKernel.cu` |
| atan | 反正切 | $\tan^{-1}(a)$ | `torch.atan` | `atan_kernel_cuda` | `UnaryGeometricAtanKernel.cu` |
| atanh | 反双曲正切 | $\tanh^{-1}(a)$ | `torch.atanh` | `atanh_kernel_cuda` | `UnaryGeometricAtanhKernel.cu` |
| cos | 余弦 | $\cos(a)$ | `torch.cos` | `cos_kernel_cuda` | `UnaryGeometricCosKernel.cu` |
| cosh | 双曲余弦 | $\cosh(a)$ | `torch.cosh` | `cosh_kernel_cuda` | `UnaryGeometricCoshKernel.cu` |
| sin | 正弦 | $\sin(a)$ | `torch.sin` | `sin_kernel_cuda` | `UnaryGeometricSinKernel.cu` |
| sinh | 双曲正弦 | $\sinh(a)$ | `torch.sinh` | `sinh_kernel_cuda` | `UnaryGeometricSinhKernel.cu` |
| tan | 正切 | $\tan(a)$ | `torch.tan` | `tan_kernel_cuda` | `UnaryGeometricTanKernel.cu` |
| tanh | 双曲正切 | $\tanh(a)$ | `torch.tanh` | `tanh_kernel_cuda` | `UnaryGeometricTanhKernel.cu` |

---

## 4. 一元数学 (Unary Math)

All via `gpu_kernel()`. Source files vary.

| 算子名 | 功能 | 公式 | torch 接口 | GPU 核函数 | 源文件 |
|--------|------|------|-----------|-----------|--------|
| abs | 绝对值 | $|a|$ | `torch.abs` | `abs_kernel_cuda` | `UnarySignKernels.cu` |
| neg | 取反 | $-a$ | `torch.neg` | `neg_kernel_cuda` | `UnarySignKernels.cu` |
| sign | 符号函数 | $\mathrm{sgn}(a)$ | `torch.sign` | `sign_kernel_cuda` | `UnarySignKernels.cu` |
| signbit | 符号位 | $\mathrm{signbit}(a)$ | `torch.signbit` | `signbit_kernel_cuda` | `UnarySignKernels.cu` |
| sgn | 复数符号 | $a/|a|$ | `torch.sgn` | `sgn_kernel_cuda` | `UnarySignKernels.cu` |
| logical_not | 逻辑非 | $\lnot a$ | `torch.logical_not` | `logical_not_kernel_cuda` | `UnarySignKernels.cu` |
| bitwise_not | 按位取反 | $\sim a$ | `torch.bitwise_not` | `bitwise_not_kernel_cuda` | `UnaryOpsKernel.cu` |
| floor | 下取整 | $\lfloor a \rfloor$ | `torch.floor` | `floor_kernel_cuda` | `UnaryFractionKernels.cu` |
| ceil | 上取整 | $\lceil a \rceil$ | `torch.ceil` | `ceil_kernel_cuda` | `UnaryFractionKernels.cu` |
| trunc | 截断 | $\mathrm{trunc}(a)$ | `torch.trunc` | `trunc_kernel_cuda` | `UnaryFractionKernels.cu` |
| frac | 小数部分 | $a - \lfloor a \rfloor$ | `torch.frac` | `frac_kernel_cuda` | `UnaryFractionKernels.cu` |
| round | 四舍五入 | $\mathrm{round}(a)$ | `torch.round` | `round_kernel_cuda` | `UnaryFractionKernels.cu` |
| reciprocal | 倒数 | $1/a$ | `torch.reciprocal` | `reciprocal_kernel_cuda` | `UnaryFractionKernels.cu` |
| log | 自然对数 | $\ln(a)$ | `torch.log` | `log_kernel_cuda` | `UnaryLogKernels.cu` |
| log10 | 常用对数 | $\log_{10}(a)$ | `torch.log10` | `log10_kernel_cuda` | `UnaryLogKernels.cu` |
| log1p | log1p | $\ln(1+a)$ | `torch.log1p` | `log1p_kernel_cuda` | `UnaryLogKernels.cu` |
| log2 | 二进制对数 | $\log_2(a)$ | `torch.log2` | `log2_kernel_cuda` | `UnaryLogKernels.cu` |
| exp | 指数 | $e^a$ | `torch.exp` | `exp_kernel_cuda` | `UnaryOpsKernel.cu` |
| exp2 | 2的幂 | $2^a$ | `torch.exp2` | `exp2_kernel_cuda` | `UnarySpecialOpsKernel.cu` |
| expm1 | expm1 | $e^a - 1$ | `torch.expm1` | `expm1_kernel_cuda` | `UnaryOpsKernel.cu` |
| sqrt | 平方根 | $\sqrt{a}$ | `torch.sqrt` | `sqrt_kernel_cuda` | `UnaryOpsKernel.cu` |
| rsqrt | 平方根倒数 | $1/\sqrt{a}$ | `torch.rsqrt` | `rsqrt_kernel_cuda` | `UnaryOpsKernel.cu` |
| sigmoid | Sigmoid | $\sigma(a)=\frac{1}{1+e^{-a}}$ | `torch.sigmoid` | `sigmoid_kernel_cuda` | `UnarySpecialOpsKernel.cu` |
| logit | Logit | $\ln\frac{a}{1-a}$ | `torch.logit` | `logit_kernel_cuda` | `UnarySpecialOpsKernel.cu` |
| erf | 误差函数 | $\mathrm{erf}(a)$ | `torch.erf` | `erf_kernel_cuda` | `UnarySpecialOpsKernel.cu` |
| erfc | 补误差函数 | $1-\mathrm{erf}(a)$ | `torch.erfc` | `erfc_kernel_cuda` | `UnarySpecialOpsKernel.cu` |
| erfinv | 误差函数逆 | $\mathrm{erf}^{-1}(a)$ | `torch.erfinv` | `erfinv_kernel_cuda` | `UnarySpecialOpsKernel.cu` |
| erfcx | 缩放补误差 | $e^{a^2}\mathrm{erfc}(a)$ | `torch.special.erfcx` | `erfcx_kernel_cuda` | `UnarySpecialOpsKernel.cu` |
| angle | 复数幅角 | $\arg(a)$ | `torch.angle` | `angle_kernel_cuda` | `UnaryComplexKernels.cu` |
| conj | 共轭 | $\bar{a}$ | `torch.conj` | `conj_kernel_cuda` | `UnaryComplexKernels.cu` |
| digamma | Digamma | $\psi(a)$ | `torch.digamma` | `digamma_kernel_cuda` | `UnaryGammaKernels.cu` |
| polygamma | Polygamma | $\psi^{(n)}(a)$ | `torch.polygamma` | `polygamma_kernel_cuda` | `UnaryGammaKernels.cu` |
| lgamma | Lgamma | $\ln\Gamma(a)$ | `torch.lgamma` | `lgamma_kernel_cuda` | `UnaryGammaKernels.cu` |
| ndtri | 正态逆CDF | $\Phi^{-1}(a)$ | `torch.special.ndtri` | `ndtri_kernel_cuda` | `UnarySpecialOpsKernel.cu` |
| log_ndtr | log正态CDF | $\ln\Phi(a)$ | `torch.special.log_ndtr` | `log_ndtr_kernel_cuda` | `UnarySpecialOpsKernel.cu` |
| i0 | 零阶I-Bessel | $I_0(a)$ | `torch.special.i0` | `i0_kernel_cuda` | `UnarySpecialOpsKernel.cu` |
| i0e | 指数缩放I0 | $e^{-|a|}I_0(a)$ | `torch.special.i0e` | `i0e_kernel_cuda` | `UnarySpecialOpsKernel.cu` |
| i1 | 一阶I-Bessel | $I_1(a)$ | `torch.special.i1` | `i1_kernel_cuda` | `UnarySpecialOpsKernel.cu` |
| i1e | 指数缩放I1 | $e^{-|a|}I_1(a)$ | `torch.special.i1e` | `i1e_kernel_cuda` | `UnarySpecialOpsKernel.cu` |
| entr | 信息熵 | $\begin{cases}-a\ln a & a>0 \\ 0 & a=0 \\ -\infty & \text{else}\end{cases}$ | `torch.special.entr` | `entr_kernel_cuda` | `UnarySpecialOpsKernel.cu` |
| kaiser_window | Kaiser窗 | $I_0(\beta\sqrt{1-x^2})/I_0(\beta)$ | `torch.kaiser_window` | `kaiser_window_kernel_cuda` | `UnarySpecialOpsKernel.cu` |
| nan_to_num | NaN替换 | 替换NaN/Inf | `torch.nan_to_num` | `nan_to_num_kernel_cuda` | `UnaryOpsKernel.cu` |
| igamma | 正则下不完全Gamma | $P(a,x)$ | `torch.special.gammainc` | `igamma_kernel_cuda` | `IGammaKernel.cu` |
| igammac | 正则上不完全Gamma | $Q(a,x)$ | `torch.special.gammaincc` | `igammac_kernel_cuda` | `IGammaKernel.cu` |
| zeta | Hurwitz Zeta | $\zeta(x,q)$ | `torch.special.zeta` | `zeta_kernel_cuda` | `ZetaKernel.cu` |
| sinc | Sinc函数 | $\frac{\sin(\pi a)}{\pi a}$ | `torch.sinc` | `sinc_kernel_cuda` | `UnarySpecialOpsKernel.cu` |

---

## 5. 特殊数学函数 (Special Math -- Bessel & Airy)

All in `aten/src/ATen/native/cuda/`, all via `gpu_kernel()`. These are **unary** operators.

| 算子名 | 功能 | 公式 | torch 接口 | GPU 核函数 | 源文件 |
|--------|------|------|-----------|-----------|--------|
| airy_ai | Airy函数Ai | $\mathrm{Ai}(a)$ | `torch.special.airy_ai` | `airy_ai_kernel_cuda` | `airy_ai.cu` |
| bessel_j0 | Bessel J0 | $J_0(a)$ | `torch.special.bessel_j0` | `bessel_j0_kernel_cuda` | `bessel_j0.cu` |
| bessel_j1 | Bessel J1 | $J_1(a)$ | `torch.special.bessel_j1` | `bessel_j1_kernel_cuda` | `bessel_j1.cu` |
| bessel_y0 | Bessel Y0 | $Y_0(a)$ | `torch.special.bessel_y0` | `bessel_y0_kernel_cuda` | `bessel_y0.cu` |
| bessel_y1 | Bessel Y1 | $Y_1(a)$ | `torch.special.bessel_y1` | `bessel_y1_kernel_cuda` | `bessel_y1.cu` |
| modified_bessel_i0 | 修正Bessel I0 | $I_0(a)$ | `torch.special.i0` | `modified_bessel_i0_kernel_cuda` | `modified_bessel_i0.cu` |
| modified_bessel_i1 | 修正Bessel I1 | $I_1(a)$ | `torch.special.i1` | `modified_bessel_i1_kernel_cuda` | `modified_bessel_i1.cu` |
| modified_bessel_k0 | 修正Bessel K0 | $K_0(a)$ | `torch.special.modified_bessel_k0` | `modified_bessel_k0_kernel_cuda` | `modified_bessel_k0.cu` |
| modified_bessel_k1 | 修正Bessel K1 | $K_1(a)$ | `torch.special.modified_bessel_k1` | `modified_bessel_k1_kernel_cuda` | `modified_bessel_k1.cu` |
| scaled_modified_bessel_k0 | 缩放Bessel K0 | $e^{a}K_0(a)$ | `torch.special.scaled_modified_bessel_k0` | `scaled_modified_bessel_k0_kernel_cuda` | `scaled_modified_bessel_k0.cu` |
| scaled_modified_bessel_k1 | 缩放Bessel K1 | $e^{a}K_1(a)$ | `torch.special.scaled_modified_bessel_k1` | `scaled_modified_bessel_k1_kernel_cuda` | `scaled_modified_bessel_k1.cu` |
| spherical_bessel_j0 | 球Bessel j0 | $j_0(a)=\frac{\sin a}{a}$ | `torch.special.spherical_bessel_j0` | `spherical_bessel_j0_kernel_cuda` | `spherical_bessel_j0.cu` |

---

## 6. 特殊多项式 / 正交多项式 (Special Polynomials)

All in `aten/src/ATen/native/cuda/`, all via `gpu_kernel_with_scalars()` (binary: input `x` and degree `n`). Dispatched through `opmath_jitted_gpu_kernel_with_scalars` or fallback `gpu_kernel_with_scalars`.

| 算子名 | 功能 | torch 接口 | GPU 核函数 | 源文件 |
|--------|------|-----------|-----------|--------|
| chebyshev_polynomial_t | Chebyshev T_n(x) | `torch.special.chebyshev_polynomial_t` | `chebyshev_polynomial_t_kernel_cuda` | `chebyshev_polynomial_t.cu` |
| chebyshev_polynomial_u | Chebyshev U_n(x) | `torch.special.chebyshev_polynomial_u` | `chebyshev_polynomial_u_kernel_cuda` | `chebyshev_polynomial_u.cu` |
| chebyshev_polynomial_v | Chebyshev V_n(x) | `torch.special.chebyshev_polynomial_v` | `chebyshev_polynomial_v_kernel_cuda` | `chebyshev_polynomial_v.cu` |
| chebyshev_polynomial_w | Chebyshev W_n(x) | `torch.special.chebyshev_polynomial_w` | `chebyshev_polynomial_w_kernel_cuda` | `chebyshev_polynomial_w.cu` |
| shifted_chebyshev_polynomial_t | 移位Chebyshev T*_n(x) | `torch.special.shifted_chebyshev_polynomial_t` | `shifted_chebyshev_polynomial_t_kernel_cuda` | `shifted_chebyshev_polynomial_t.cu` |
| shifted_chebyshev_polynomial_u | 移位Chebyshev U*_n(x) | `torch.special.shifted_chebyshev_polynomial_u` | `shifted_chebyshev_polynomial_u_kernel_cuda` | `shifted_chebyshev_polynomial_u.cu` |
| shifted_chebyshev_polynomial_v | 移位Chebyshev V*_n(x) | `torch.special.shifted_chebyshev_polynomial_v` | `shifted_chebyshev_polynomial_v_kernel_cuda` | `shifted_chebyshev_polynomial_v.cu` |
| shifted_chebyshev_polynomial_w | 移位Chebyshev W*_n(x) | `torch.special.shifted_chebyshev_polynomial_w` | `shifted_chebyshev_polynomial_w_kernel_cuda` | `shifted_chebyshev_polynomial_w.cu` |
| hermite_polynomial_h | Hermite H_n(x) | `torch.special.hermite_polynomial_h` | `hermite_polynomial_h_kernel_cuda` | `hermite_polynomial_h.cu` |
| hermite_polynomial_he | 概率Hermite He_n(x) | `torch.special.hermite_polynomial_he` | `hermite_polynomial_he_kernel_cuda` | `hermite_polynomial_he.cu` |
| laguerre_polynomial_l | Laguerre L_n(x) | `torch.special.laguerre_polynomial_l` | `laguerre_polynomial_l_kernel_cuda` | `laguerre_polynomial_l.cu` |
| legendre_polynomial_p | Legendre P_n(x) | `torch.special.legendre_polynomial_p` | `legendre_polynomial_p_kernel_cuda` | `legendre_polynomial_p.cu` |

---

## 生成模式总结

| 模式 | 描述 |
|------|------|
| `gpu_kernel(iter, lambda)` | 最常见：一元逐元素 |
| `gpu_kernel_with_scalars(iter, lambda)` | 二元，支持广播标量 |
| `opmath_symmetric_gpu_kernel_with_scalars<scalar_t>(iter, lambda)` | 二元对称，使用opmath精度 |
| `jitted_gpu_kernel<...>(iter, code_string)` | JIT编译内核（用于complex/半精度优化） |
| `opmath_jitted_gpu_kernel_with_scalars<...>(iter, code_string)` | JIT + opmath精度（多项式系列） |
| 显式 `__global__` | 仅 `cross_kernel` |

所有 `gpu_kernel` 变体最终通过 `CUDALoops.cuh` 中的 `vectorized_elementwise_kernel<4>()` 或 `unrolled_elementwise_kernel()` 启动 CUDA kernel。
