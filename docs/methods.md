# Methods and reproduction details

This document specifies the normalized-bounded OU experiment implemented by
`configs/normalized_bounded.json`. It follows the numerical section of the
manuscript, including the independent validation stage and the permutation
rejection rule.

## 1. Process laws and path representation

Let

$$
dX_t=(-2I_2+\omega R)X_t\,dt+2\,dW_t,
\qquad
R=\begin{pmatrix}0&-1\\1&0\end{pmatrix},
\qquad X_0\sim N(0,I_2).
$$

The Brownian motion and initial value are independent. The law P uses
ω = 0.2 and Q uses ω = −0.2. Both processes have standard normal marginals at
every fixed time. Their temporal dependence differs through the sign of the
rotational drift.

For N = 32 and Δ = 1/N, `environments/ou.py` uses the exact grid transition

$$
X_{t_{j+1}}=e^{-2\Delta}e^{\omega\Delta R}X_{t_j}
 +\sqrt{1-e^{-4\Delta}}\,\xi_j,
\qquad t_j=j/N,
$$

with independent standard normal innovations. Paths are stored in float32;
the transition is evaluated with the coefficients computed in float64.
“Exact” refers to the transition law, subject to floating-point arithmetic.

The model uses polygonal vertices

$$
Z_0=0,\qquad
Z_{j+1}=\left(\frac{j+1}{N+1},X_{t_j}^1,X_{t_j}^2\right),
\quad j=0,\ldots,N.
$$

The environment returns the N+1 nonzero-time vertices. Each model prepends
the origin internally. The artificial time coordinate records observation
order, whereas t_j is the physical OU sampling time. The initial segment
retains the random initial value. Changing either convention changes the
feature representation.

## 2. Heads, maps, and features

A head has a linear map

$$
M(v)=\sum_{i=1}^3 v_iM_i.
$$

For projected path increments A_j = M(Z_j − Z_{j−1}), its development is

$$
U_0=I_k,\qquad U_j=U_{j-1}\exp(\lambda A_j),
\qquad U(\lambda)=U_{N+1}.
$$

The reference experiment uses k = 5 and K = 8 separately parameterized heads
per model. All heads receive the same path. A feature block is one k × k
matrix, and a model returns B blocks for each head.

### Direct baselines

PCFD, OPCFD, and RPCFD learn M directly and use λ = 1. PCFD allows complex
skew-Hermitian coefficient matrices. OPCFD uses real skew-symmetric
matrices, and RPCFD restricts nonzero entries to the first upper and lower
off-diagonals. All three return only U. Their coefficient stacks are not
normalized, and their scale is absorbed into the learned coefficients.

### Normalized maps and bounded scales

Jet-1, Jet-2, FD-Jet-1, MS-1, MS-2, and MS-3 use

$$
S_i=(C_i-C_i^*)/2,\qquad
M_i=\frac{S_i}{\sqrt{\sum_{\ell=1}^3\|S_\ell\|_{\mathrm{HS}}^2}},
\qquad
\lambda=0.1+0.8\operatorname{sigmoid}(\rho).
$$

Thus the coefficient stack of each head has unit Hilbert–Schmidt norm.
This normalization concerns the map, not each path's output feature vector.
The scale is initialized at 0.5. The mathematical interval is (0.1, 0.9);
finite-precision sigmoid saturation can produce an endpoint numerically.

### Radial derivatives

For fixed path and map, define

$$
J_r=\frac1{r!}\partial_\lambda^r U(\lambda).
$$

Jet-1 returns (J₀, J₁), and Jet-2 returns (J₀, J₁, J₂). In particular, J₂
includes the factor 1/2. The product-rule recurrence is

$$
J_{r,j}=\sum_{\ell=0}^r
J_{r-\ell,j-1}\frac{A_j^\ell}{\ell!}\exp(\lambda A_j),
$$

initialized with J₀,₀ = I and Jᵣ,₀ = 0 for r ≥ 1. This computes all retained
orders using one matrix exponential per segment. FD-Jet-1 replaces J₁ by

$$
\widetilde J_1=
\frac{U(\lambda+0.1)-U(\lambda-0.1)}{0.2}.
$$

The scale constraint applies to λ. The shifted evaluations need not lie
inside (0.1, 0.9).

### Moving-frame matrix signatures

The MS models return

$$
D_r=J_rU(\lambda)^*,\qquad r=1,\ldots,L,
$$

where L = 1, 2, or 3. The implementation evaluates this identity using the
jet recurrence. It agrees with the matrix-signature recurrence along the
moving-frame path, whose segment increments are Uⱼ₋₁ Aⱼ Uⱼ₋₁*.

The terminal factor U* is path-dependent. Therefore E[D_r] generally differs
from E[J_r]. MS models return D₁ through D_L and do not append J₀.

All models return tensors of shape `(paths, B, K, k, k)`. PCFD and the six
normalized models use complex features; OPCFD and RPCFD use real features.

## 3. One complete repetition

Generate independent training, validation, and test samples from each law.
The sample sizes per law are 10,000, 1,024, and 10,000. The third sample is a
test pool. All models share these samples within a repetition.

### Training

For a batch of m = 1,024 paths from each law, let the empirical block means
be F̄ᴾ_b,h and F̄ᑫ_b,h. Adam maximizes

$$
S(\theta)=\frac1{BK}\sum_{b=1}^B\sum_{h=1}^K
\|\overline F^P_{b,h}-\overline F^Q_{b,h}\|_{\mathrm{HS}}^2.
$$

The code minimizes −S. There is no variance denominator or bias correction
in this objective. It performs 500 updates with Adam coefficients (0, 0.9),
learning rate 0.5 for RPCFD and 0.05 for the other models. Each update takes
the first batch from a fresh shuffle of the training sample. Paths are
distinct within a batch and may be reused across updates.

The training distance logged at an update is evaluated before that update.
The validation metrics describe the model after the update.

### Validation and selection

After every update, compute features for all v = 1,024 independent
validation paths per law. To express the calculation as real vectors,
concatenate all blocks and heads, split complex entries into real and
imaginary parts, and divide the result by √(BK). Denote these vectors by x_i
and y_i, their empirical means by x̄ and ȳ, and δ = x̄ − ȳ.

The validation numerator is the unbiased squared mean-distance estimator

$$
\widehat d_{\mathrm u}^{\,2}=\|\delta\|_2^2
-\frac1{v(v-1)}\sum_{i=1}^v
\left(\|x_i-\bar x\|_2^2+\|y_i-\bar y\|_2^2\right).
$$

Unbiasedness refers to a fixed feature map independent of the validation
samples. It does not apply to the ratio below or to the maximum obtained
after selecting an iterate on those samples.

For the first-order alternative standard error, set

$$
s_P^2=\frac1{v-1}\sum_i\langle x_i-\bar x,\delta\rangle^2,
\qquad
s_Q^2=\frac1{v-1}\sum_i\langle y_i-\bar y,\delta\rangle^2,
\qquad
\widehat{\mathrm{se}}^{\,2}=\frac4v(s_P^2+s_Q^2).
$$

With the pooled center and energy

$$
c=\frac{\bar x+\bar y}{2},\qquad
e=\frac1{2v}\sum_i
\left(\|x_i-c\|_2^2+\|y_i-c\|_2^2\right),
$$

the selection score is

$$
V(\theta)=\frac{\widehat d_{\mathrm u}^{\,2}}
{\sqrt{\widehat{\mathrm{se}}^{\,2}+(2\times10^{-8}/v)e^2}}.
$$

The score is zero when e = 0. This is a regularized, first-order power proxy
under a nondegenerate alternative, not an exact finite-sample standard error
or a calibrated test. Correlations between blocks and heads are included by
the projections of the complete concatenated vectors.

`validation_statistics` carries out the equivalent complex-inner-product
calculation in double precision. It also centers and applies a common
rescaling for numerical stability. These operations preserve the score;
the reported unbiased distance is transformed back to the original scale.
The regularization preserves invariance to a common nonzero feature
rescaling.

The iterate with the largest V is retained, and a strict improvement rule
resolves ties in favor of the earlier iterate. Validation does not supply
training gradients. The selected parameters are frozen before testing.

### Held-out permutation tests

Each fitted critic is evaluated in 20 trials. Each trial selects 200 paths
from the P pool and two disjoint groups of 200 paths from the Q pool.
P versus the first Q group estimates power; the two Q groups estimate type I
error. Paths may be reused across trials.

For each comparison, compute the same squared empirical mean distance S,
now on the selected test groups. Draw 500 random balanced relabelings of the
pooled 400 observations. The rejection rule is

$$
T_{\mathrm{obs}}>
\operatorname{quantile}_{0.95}(T_1,\ldots,T_{500}).
$$

The quantile uses NumPy's default linear interpolation, and the inequality
is strict. This is the recorded experiment's quantile rule; the code does
not replace it with a plus-one Monte Carlo p-value rule. The same
relabelings are used for the P/Q and Q/Q comparisons and across models.
When the two pools have equal size, the same sampled index order is applied
to both pools; their path values come from independently generated laws.

Each trial uses only frozen features. The test statistics do not refit the
critic or recompute the validation score after permuting the labels.

### Repetitions and reported variability

The procedure above is repeated five times, generating new data pools and
refitting every model. This gives 45 fitted critics and 100 P/Q plus 100 Q/Q
comparisons per model. The reported mean and sample standard deviation are
computed from the five per-fit rejection frequencies.

The 100 comparisons are not presented as 100 independent trials from one
fixed critic: each group of 20 shares a fitted critic and a finite test pool.
The reported variability includes changes in data, initialization, fitting,
and evaluation across the five complete repetitions.

`summarize_results.py` computes these summaries from either the archived
per-run table or a new output table. With the optional plotting dependency
installed, `plot_results.py` displays the per-repetition frequencies with
their means and sample standard deviations. It also plots the nominal
significance level on the type I error figure. Neither the table nor the
figures interpret the standard deviations as confidence intervals.

## 4. Random streams and computational reproducibility

For each repetition, the runner derives six streams: training data,
validation data, test data, model initialization, optimization batches, and
testing. They are generated from the master seed, repetition index, a stable
fingerprint of the OU environment configuration, and a stream index. Data
generation splits each data stream again into independent P and Q streams.

All models in a repetition use the same six stream seeds. Before each model,
initialization is reseeded, and the optimizer resets its training stream.
Validation preserves the random-number generator state. Running a subset of
models therefore does not change the seeds used for the remaining models.
The corresponding recorded seeds are included with the reference results.

`run_experiments.py` writes the effective process and model configuration,
the complete protocol settings, seeds, software versions, device, CPU thread
count, and Python source hashes for each fitted run. `model.pt` saves the
selected state and constructor arguments. `trials.csv` records each observed
statistic, permutation critical value, and binary decision.

The provided results were obtained with Python 3.12.3, NumPy 1.26.4, and
PyTorch 2.6.0+cu124. A fixed seed alone does not ensure identical results
across PyTorch releases or CPU/GPU backends. Small floating-point differences
can affect optimization and which checkpoint is selected. The CPU smoke run
checks execution of the protocol, not equality with the archived CUDA
rejection frequencies.

The source in this repository is organized around the recorded protocol and
the manuscript's model definitions. The supplied 45-run reference table is
archived data. The current distribution has numerical and small-workflow
validation, rather than a fresh execution of all 45 fits. Historical source
hashes are retained as provenance for the archived results and are distinct
from the hashes recorded when this source is run.

## 5. Relation to the theoretical bounds

For a head whose map and scale are fixed independently of the sampled paths,
averaging J_r estimates the normalized radial derivative of the PCF of the
polygonal path law. The manuscript's Monte Carlo bounds control the error
of this empirical estimate under the stated moment assumptions.

The experiment uses these derivative blocks as features for testing. It
does not reconstruct the PCF with a truncated Taylor series, and the
Monte Carlo bounds alone do not imply a power improvement. The empirical
power comparison is reported separately from the approximation theory.

## References

- Li, Lyu, Ni, and Tao, [*Restricted Path Characteristic Function Determines
  the Law of Stochastic Processes*](https://arxiv.org/abs/2404.18661).
- Gretton et al., [*A Kernel Two-Sample Test*](https://www.jmlr.org/papers/v13/gretton12a.html),
  Section 6, for the first-order asymptotic variance under the alternative.
- Kingma and Ba, [*Adam: A Method for Stochastic Optimization*](https://arxiv.org/abs/1412.6980).
