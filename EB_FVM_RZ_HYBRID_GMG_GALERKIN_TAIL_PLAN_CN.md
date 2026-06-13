# EB-FVM / RZ Hybrid GMG + Galerkin Tail 数学方案与 Codex 任务说明

> 目标读者：Codex  
> 目标项目：GPU AMReX `NodeEB_HallRZ` / `MLEBNodeFVLaplacian`  
> 当前目标：在不继续强行使用 inadmissible rediscretized EB coarse geometry 的前提下，恢复更深的 multigrid coarse correction 能力，降低外层 V-cycle 迭代数与总 wall time。  
> 本文只定义数学原理、推荐阅读文件、阶段路线和验收标准；具体代码结构、类设计、缓存策略、接口设计由 Codex 决定。

---

## 0. 当前结论摘要

已有诊断表明：当前 `mglev7` 的 rediscretized geometric EB-FVM coarse operator 不能安全进入 V-cycle。

已知现象：

```text
2048^2 CUDA single-card np=2

forced mglev7 full-space correction:
    global residual: 13.4521 -> 15.6688, ratio 1.1648
    sliver-neighborhood: 0 -> 0.7078
    dot identity rel diff: 7.43e-2

forced aggregated mglev7:
    global residual: 13.4198 -> 15.3057, ratio 1.1405
    sliver-neighborhood: 0 -> 0.8485
    dot identity rel diff: 1.14e-16
    P1 preservation worsens to 0.321
```

解释：

1. `mglev7` full-space 失败，说明普通 geometric coarse level 不可用。
2. `mglev7` aggregated 也失败，且 `orphan=0`、`illegal_master=0`、`E1=1` 对 aggregation map 成立，说明 failure 不是简单的 master search 问题。
3. Aggregation 修复了局部 `E^T A E` / dot identity，但仍通过 coarse correction 向 sliver-neighborhood 注入 residual，说明当前 `A_geom(mglev7)` 不是安全的 coarse representation。
4. 当前安全路径是：

```text
mglev0..mglev6: geometric EB-FVM MG + all-level aggregation
mglev7: guard reject
```

该路径能收敛，但 MG 层数偏少，bottom/coarse correction 仍不够强，速度未达到目标。

因此，下一阶段不要继续修补

\[
A^{\rm geom}_{7}
\]

而应从最后一个 admissible geometric level 构造 Galerkin / agglomerated tail：

\[
\boxed{
A_{\rm tail}=R A_L^{\rm eff} P
}
\]

其中 \(L\) 是最后一个安全 geometric level。对当前 2048 case，预期为 \(L=6\)。

---

## 1. 必须阅读的文件

### 1.1 当前诊断和设计文档

优先阅读当前合并进展与计划：

```text
EB_FVM_RZ_HARMONIC_TAIL_CODE_PLAN_CN.md
EB_FVM_RZ_HARMONIC_TAIL_PROGRESS_CN.md
EB_FVM_RZ_MG_ALL_LEVEL_AGGREGATION_V1_PLAN_CN.md
EB_FVM_RZ_MG_SMALL_CELL_AGGREGATION_CODE_PLAN_CN.md
EB_FVM_RZ_MG_SMALL_CELL_AGGREGATION_THEORY_CN.md
```

这些文件回答：

```text
1. 为什么 mglev7 full-space 会 blow-up；
2. 为什么 all-level aggregation 能修 mglev6 但不能修 mglev7；
3. 当前 aggregation 的数学合同是什么；
4. 当前 failure chain 中哪些假设已经被排除；
5. 当前 harmonic / Schur tail 的最新可验证状态。
```

### 1.2 EB boundary condition 理论文档

阅读：

```text
EB_FVM_EB_BC_UNIFIED_THEORY_CN.md
```

目的：确认 tail 不改变 fine/coarse EB boundary flux closure。EB Neumann / Dirichlet / Robin 已经被写入 level operator \(A_L^{\rm eff}\)，tail 只做 coarse correction space 的 Galerkin projection，不重新定义 EB BC。

### 1.3 Chombo-discharge 分析报告

阅读：

```text
CHOMBO_DISCHARGE_EB_GMG_ANALYSIS_CN.md
```

目的：确认 Chombo-discharge 主要仍是 geometric rediscretized MG，而不是现成 Galerkin tail。可以借鉴其 EB stencil fallback、least-squares interpolation、valid VOF neighborhood 思想，但不要照搬为 tail operator。

### 1.4 关键源码

重点阅读：

```text
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLaplacian.H
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLaplacian.cpp
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLap_2D_K.H
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLap_K.H
Src/LinearSolvers/MLMG/AMReX_MLNodeLinOp.H
Src/LinearSolvers/MLMG/AMReX_MLNodeLinOp.cpp
Src/LinearSolvers/MLMG/AMReX_MLLinOp.H
Tests/LinearSolvers/NodeEB_HallRZ/MyTest.H
Tests/LinearSolvers/NodeEB_HallRZ/MyTest.cpp
```

对照参考：

```text
Src/LinearSolvers/MLMG/AMReX_MLEBABecLap.H
Src/LinearSolvers/MLMG/AMReX_MLEBABecLap.cpp
Src/LinearSolvers/MLMG/AMReX_MLEBABecLap_2D_K.H
Src/LinearSolvers/MLMG/AMReX_MLEBABecLap_K.H
```

目的：理解官方 cell-centered EB solver 的 bottom path / Hypre path / mask semantics，但不要直接移植。当前 nodal EB-FVM 的 `fillIJMatrix`、`fillRHS`、`fixUpResidualMask` 若仍是 TODO / Abort，则 v1 tail 不应依赖 IJ matrix bottom solver。

---

## 2. 数学背景：为什么 geometric mglev7 不能继续强开

当前 geometric MG 的 coarse hierarchy 是：

\[
A_0^{\rm geom}, A_1^{\rm geom}, \ldots, A_6^{\rm geom}, A_7^{\rm geom}, \ldots
\]

每个 level 都重新生成或粗化 EB nodal geometry：

\[
V_i,\quad A_{r-},A_{r+},A_{z-},A_{z+},A_{EB}.
\]

当 coarse grid 变粗时，EB geometry 可能变得 inadmissible，例如：

```text
tiny positive nodal control volume
very weak open-face conductance
underresolved wall / corner / channel
wrong or fragile coarse connectivity
large diagonal / conductance dynamic range
coarse correction injecting residual into sliver neighborhoods
```

MG 的核心要求不是 “coarse grid 存在”，而是 coarse operator 与 fine operator 在 coarse space 上具有良好的 spectral equivalence。理想关系是：

\[
A_H \approx R A_h P.
\]

当前 `mglev7` 的 rediscretized operator 满足不了这个要求。强行使用

\[
A_7^{\rm geom}
\]

会产生 bad coarse correction，即使 sliver DOF 被 aggregation 消掉，仍然会把 residual 注入 sliver-neighborhood。

因此，必须停止使用 bad rediscretized geometric coarse operator，改用 inherited / Galerkin operator：

\[
\boxed{
A_{\rm tail}=R A_L^{\rm eff}P.
}
\]

---

## 3. 新 solver 的总结构

推荐 solver 名称：

```text
EB-FVM/RZ Hybrid GMG + Galerkin Tail
```

结构：

```text
Fine / middle levels:
    existing geometric EB-FVM MG
    plus current all-level aggregation where admissible

Tail level(s):
    no rediscretized EB geometry
    no A_geom from rejected level
    operator inherited from last admissible level via R A P
```

数学上：

\[
A_0^{\rm geom}, A_1^{\rm geom}, \ldots, A_L^{\rm eff}
\]

其中 \(A_L^{\rm eff}\) 是最后一个 admissible geometric level 的 effective operator。

如果 level \(L\) 没有 aggregation，则：

\[
A_L^{\rm eff}=A_L^{\rm geom}.
\]

如果 level \(L\) 已有 all-level aggregation，则：

\[
A_L^{\rm eff}=E_L^T A_L^{\rm geom}E_L.
\]

然后构造 tail：

\[
\boxed{
A_{T}=R_{L\to T} A_L^{\rm eff} P_{T\to L}.
}
\]

matrix-free apply：

\[
\boxed{
y_T = R_{L\to T}\left(A_L^{\rm eff}\left(P_{T\to L}x_T\right)\right).
}
\]

---

## 4. Tail coarse space 的数学定义

### 4.1 Tail aggregates

在最后一个 admissible level \(L\) 上构造 aggregates：

\[
\mathcal A_I\subset \{i:\ i\text{ is an active/effective correction node on level }L\}.
\]

每个 aggregate 对应一个 tail coarse unknown。

基本要求：

1. aggregate 内部必须通过 positive open-face conductance 连通；
2. 不能跨 covered / inactive nodes；
3. 不能跨 zero-aperture face；
4. 不能跨 EB wall；
5. 不能跨 physical Dirichlet correction boundary；
6. 如果 structured coarse tile 被 EB 切成多个 disconnected components，必须拆成多个 aggregates；
7. aggregate construction 使用 level \(L\) 的 geometry / conductance graph，不使用 rejected `mglev7` 的 EB geometry 作为 operator 物理来源。

v1 推荐 aggregate：

```text
logical 2x2 tile on level L
split by positive-open-conductance connected components
each connected component -> one tail aggregate
```

该选择用于 proof-of-concept。后续可改为更 aggressive 的 graph aggregation。

---

### 4.2 Prolongation \(P\)

v1 使用 piecewise-constant prolongation：

\[
(Px_T)_i=x_I,\qquad i\in\mathcal A_I.
\]

即：

\[
P_{iI}=\begin{cases}
1, & i\in\mathcal A_I,\\
0, & \text{otherwise}.
\end{cases}
\]

硬性要求：

\[
\boxed{
P\mathbf 1_T=\mathbf 1_L.
}
\]

这称为 constant preservation。任何 tail \(P\) 若不能保持常数，都不能进入 solve。

注意：已有 diagnostic 中 aggregated `mglev7` 的 `P1` preservation 变差到约 `0.321`。这说明当前 `interpolation + aggregation` 不能直接当作 Galerkin tail 的 \(P\)。必须为 tail 重新定义满足 \(P1=1\) 的 prolongation。

---

### 4.3 Restriction \(R\)

Restriction 必须是 prolongation 在当前 inner product 下的 adjoint。

若 level \(L\) 的 inner product 是：

\[
\langle u,v\rangle_L = u^T M_L v,
\]

而 tail inner product 是：

\[
\langle a,b\rangle_T = a^T M_T b,
\]

则必须满足：

\[
\boxed{
\langle Rr,x\rangle_T=\langle r,Px\rangle_L.
}
\]

等价于：

\[
\boxed{
R=M_T^{-1}P^T M_L.
}
\]

如果 v1 使用 owner-mask unweighted dot，并让 \(M_T=I\)，则：

\[
R=P^T M_L.
\]

具体 \(M_L\) 与 \(M_T\) 如何存储由 Codex 决定，但 adjoint identity 是硬验收。

---

### 4.4 Tail operator

Tail operator 定义为：

\[
\boxed{
A_T=R A_L^{\rm eff}P.
}
\]

不要使用：

\[
A_T=A_{L+1}^{\rm geom}.
\]

尤其在当前 2048 case 中，不要使用：

\[
A_T=A_7^{\rm geom}.
\]

`mglev7` 可以作为 logical indexing / aggregate layout 的参考，但不能作为 operator physics 的来源。

---

## 5. RZ-specific 规则

1. small geometry 判断仍使用 planar volume ratio：

\[
\theta_i=\frac{V_i^{planar}}{V_i^{reg,planar}}.
\]

2. 不要用 RZ-weighted volume ratio 判断 small cell。near-axis 的 RZ 体积本来就小，不是 cut-cell pathology。

3. Tail aggregate connectivity 使用 level \(L\) 的 positive open conductance graph；operator energy 由 \(A_L^{\rm eff}\) 自动包含 RZ metric。

4. 不要在 tail 里重新乘或重定义 RZ \(r\) metric。

5. Axis regularity Neumann 已包含在 level \(L\) operator 中，tail 只继承它。

---

## 6. 与 EB Neumann / Dirichlet / Robin 的关系

Tail 不重新定义 EB BC。

EB boundary closure 已经进入 level \(L\) 的 operator：

\[
A_L^{\rm eff}.
\]

因此 tail operator 通过：

\[
A_T=R A_L^{\rm eff}P
\]

继承 EB Neumann / Dirichlet / Robin 的作用。

不要在 tail level 上重新生成：

```text
EB Neumann RHS injection
EB Dirichlet/Robin flux record
EB boundary mass matrix
A_EB / bndryArea / bndryCentroid based operator
```

否则会重新引入 rejected coarse geometry 的问题。

---

## 7. v1 阶段路线

### Stage 0：保持当前 safe baseline

保留当前最佳路径作为 fallback：

```text
all-level aggregation = on
geom guard / tau = 1e-3
mglev6 aggregated
mglev7 rejected
```

目标：任何 tail 试验都不能破坏这个路径。

验收：

```text
2048^2 CUDA np=2 safe baseline 仍能收敛
q_EB_diff_RZ = roundoff
NaN/Inf = 0
iteration and wall time 不明显退化
```

---

### Stage 1：Tail aggregate metadata only

只构造 aggregates，不求解。

输入：最后一个 admissible level \(L\)，当前 2048 case 预期为 `mglev6`。

输出：

```text
tail aggregate count
level-L active/effective DOF count
max aggregate size
min aggregate size
number of split 2x2 components
number of aggregates touching EB
number of aggregates touching physical boundary
number of illegal aggregate attempts
```

硬验收：

\[
\boxed{
P\mathbf 1_T=\mathbf 1_L
}
\]

数值验收：

```text
max_abs(P1 - 1) <= 1e-12 on CPU
max_abs(P1 - 1) <= 1e-10 on GPU initially acceptable
```

若失败，不进入下一阶段。

---

### Stage 2：Adjoint restriction identity

实现 \(P\) 与 \(R\)，但不接 operator。

测试随机 \(r_L\) 和 \(x_T\)：

\[
\langle Rr_L,x_T\rangle_T
\stackrel{?}{=}
\langle r_L,Px_T\rangle_L.
\]

验收：

```text
relative diff <= 1e-12 CPU
relative diff <= 1e-10 GPU initially acceptable
```

若失败，不进入下一阶段。

---

### Stage 3：Matrix-free RAP apply

实现 matrix-free tail apply：

\[
y_T=R A_L^{\rm eff}P x_T.
\]

不求解，只测试 apply。

必须测试 Galerkin energy identity：

\[
x_T^T M_T y_T
=
(Px_T)^T M_L A_L^{\rm eff}(Px_T).
\]

如果当前 operator 符号是 \(\nabla\cdot\)，需要统一符号后解释能量正负。关键是左右一致，而不是某个固定正号。

验收：

```text
constant vector behavior matches expected nullspace / boundary semantics
energy identity relative error small
no NaN/Inf
no use of rejected A_geom(mglev7) physics
```

建议测试向量：

```text
constant
smooth low-frequency sine/cosine
random low-frequency
random support near EB
random support near previous mglev7 worst sliver region after prolong to L
```

---

### Stage 4：Standalone tail Krylov correction

仍不接 MLMG V-cycle。

取一个真实 level \(L\) residual \(r_L\)，构造：

\[
r_T=R r_L.
\]

用 matrix-free tail operator 解：

\[
A_T e_T=r_T.
\]

然后：

\[
e_L=P e_T.
\]

检查 correction quality：

\[
r_L^{new}=r_L-A_L^{\rm eff}e_L.
\]

验收：

```text
||r_L_new|| / ||r_L|| < 1 for representative residuals
EB-neighborhood residual 不应明显放大
sliver-neighborhood residual 不应从 0 注入成大值
regular-interior residual 不应明显恶化
```

如果 standalone tail correction 仍放大 residual，不要接入 V-cycle。需要回到 aggregate construction / P/R 设计。

---

### Stage 5：Tail as bottom replacement

接入 V-cycle，但只作为 bottom replacement。

结构：

```text
mglev0..L:
    existing geometric EB-FVM MG + existing all-level aggregation

tail bottom:
    A_T = R A_L^eff P
    matrix-free Krylov bottom solve
```

严禁：

```text
using A_geom(mglev7) as bottom operator
using tail Fsmooth
using full-space smoother fallback
using Hypre/PETSc IJ path for tail v1
```

v1 bottom solver：

```text
matrix-free BiCGStab preferred
CG only diagnostic if symmetry/sign is confirmed
```

推荐初始参数：

```text
tail_bicgstab_rel_tol = 1e-2 or 1e-3
tail_bicgstab_max_iter = 20 initially
```

这是 V-cycle coarse correction，不是最终 exact solve。不要一开始把 tail bottom solve 做得过精确。

验收：

```text
2048^2 CUDA np=2 pass
512^2 pass
q_EB_diff_RZ = roundoff
NaN/Inf = 0
no residual blow-up
outer iter <= current safe path or close
wall time not worse than current safe path by more than ~20% in v1 correctness mode
```

如果 iteration 下降但 wall time 上升，需要进入 Stage 6 优化；不要判定数学失败。

---

### Stage 6：Performance cleanup

只在 Stage 5 correctness 通过后进行。

目标：降低 matrix-free wrapper overhead。

必须检查并优化：

```text
scratch MultiFab allocation count
per-tail-apply temporary allocation
unnecessary FillBoundary
fold / expand overhead
owner-mask dot overhead
GPU kernel launch count
per-mglev Fapply timing
bottom Krylov apply count
```

验收：

```text
wall time lower than current safe baseline
outer iteration no regression
no increase in q_EB_diff_RZ
no NaN/Inf
```

---

### Stage 7：Assembled tail matrix

如果 matrix-free RAP 稳定但太慢，则组装 tail matrix：

\[
A_T=R A_L^{\rm eff}P.
\]

该阶段仍不需要 true compressed global MLMG vector，但 tail operator 内部可以使用 assembled sparse representation。具体代码设计由 Codex 决定。

验收：

```text
assembled tail apply matches matrix-free tail apply
relative apply difference small
bottom Krylov iterations comparable
wall time lower than matrix-free v1
```

---

### Stage 8：Multi-level Galerkin tail

如果 single tail bottom 仍太大，则递归构造 tail hierarchy：

\[
A_{T_{k+1}}=R_k A_{T_k}P_k.
\]

注意：所有 tail levels 都来自 Galerkin inheritance，不重新生成 EB geometry。

验收：

```text
smaller bottom system
outer iterations not worse
wall time improves
Galerkin identities hold at every tail level
constant preservation holds at every tail level
```

---

### Stage 9：Smoothed aggregation / non-Galerkin optimization

若 piecewise-constant \(P\) 收敛率不足，可考虑 smoothed aggregation：

\[
P_s=(I-\omega D^{-1}A)P_0.
\]

若 assembled \(RAP\) 太 dense，可考虑 non-Galerkin sparsification：

\[
A_T^{NG}\approx R A_L^{\rm eff}P.
\]

这属于后续性能优化，不是 v1 correctness。

---

## 8. 硬性失败条件

以下任一情况出现，必须停止当前阶段，不得继续接入 solve：

```text
P1 != 1 beyond tolerance
R is not adjoint to P under the chosen dot / mask
RAP energy identity fails badly
tail apply reads rejected A_geom(mglev7) physics
standalone tail correction amplifies residual strongly
tail bottom solve falls back to Fsmooth
tail bottom uses full-space smoother on aggregated/reduced space
NaN/Inf appears
q_EB_diff_RZ no longer roundoff
```

---

## 9. 关键区分：当前 diagnostic RAP probe vs 真正 tail RAP

已有 diagnostic 中所谓 RAP probe 不是最终 tail operator。它主要复用当前：

```text
restriction -> coarse smooth -> interpolation -> apply
```

来测试 coarse correction quality。

真正 tail RAP 必须是：

\[
\boxed{
y_T=R A_L^{\rm eff}P x_T.
}
\]

区别：

```text
Diagnostic probe:
    still involves current geometric coarse correction dynamics
    useful for proving mglev7 correction bad

New Galerkin tail:
    no A_geom(mglev7)
    no geometric mglev7 EB operator
    physics inherited from A_L^eff
```

Codex 不要把已有 diagnostic probe 当成已经实现的 Galerkin tail。

---

## 10. 最终验收矩阵

### 10.1 Correctness tests

必须通过：

```text
512^2 safe and forced cases
2048^2 CUDA single-card np=2
2048^2 CPU np=2 and np=4 sanity
RZ MMS
EB Neumann q_EB_diff_RZ
EB Dirichlet constant solution
EB Robin constant cancellation
HallRZ PIC-like repeat smoke
```

### 10.2 Algebraic tests

必须通过：

\[
P\mathbf 1=\mathbf 1,
\]

\[
\langle Rr,x\rangle_T=\langle r,Px\rangle_L,
\]

\[
x^T A_T x=(Px)^T A_L^{\rm eff}(Px).
\]

### 10.3 Performance tests

记录并比较：

```text
current safe baseline:
    aggregation on, guard=1e-3, mglev7 rejected

tail v1:
    mglev0..6 geometric, tail bottom from RAP
```

输出：

```text
outer iterations
solve wall time
bottom iterations
number of tail applies
Fapply time
restriction / interpolation time
scratch allocation time if available
GPU memory peak
```

目标：

```text
v1 correctness: no blow-up, no correctness regression
v2 performance: wall time lower than current safe baseline
```

v1 不要求立即更快，但不应慢到不可用。若 v1 稳定但略慢，进入 performance cleanup / assembled matrix 阶段。

---

## 11. 当前推荐路线总结

不要继续尝试：

\[
A_7^{\rm geom},\qquad E_7^T A_7^{\rm geom}E_7.
\]

它们已经在 full-space 和 aggregated tests 中失败。

下一步应实现并验证：

\[
\boxed{
A_{\rm tail}=R A_6^{\rm eff}P.
}
\]

其中：

```text
A_6^eff = current safe effective operator on mglev6
P       = connected aggregate prolongation from tail to mglev6
R       = adjoint restriction under current dot/mask semantics
```

这才是释放更深 MG coarse correction 能力的数学路径。

---

## 12. Codex 输出要求

每个阶段完成后，只更新合并进展报告，不再新增逐阶段报告：

```text
EB_FVM_RZ_HARMONIC_TAIL_PROGRESS_CN.md
```

报告至少包含：

```text
1. 当前阶段
2. 改动范围
3. 数学合同是否满足
4. 关键 algebraic test 结果
5. 512^2 / 2048^2 RED/GREEN 结果
6. q_EB_diff_RZ / NaN / Inf
7. residual split
8. performance timing
9. 是否进入下一阶段
10. 仍存在的 diagnostic tags
```

所有临时 diagnostic 代码请使用 tag：

```text
[SHULIU-CODEX-DIAG:eb-fvm-galerkin-tail:20260611]
```

production candidate 不应保留未说明的临时代码。
