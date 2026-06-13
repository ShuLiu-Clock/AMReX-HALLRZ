# EB-FVM/RZ small-cell-aware multigrid coarse-space aggregation 理论方案

版本：2026-06-09  
目标读者：Codex / AMReX EB-FVM solver implementer  
范围：本文只给数学原理、方案流程和验收标准；不规定具体代码结构、类名、kernel 组织、AMReX API 接入方式。

---

## 0. Executive summary

当前 EB-FVM/RZ Poisson solver 的 small `Vratio` 问题不应继续主要依赖

```text
eb_fvm_rz_cut_coarsen_stop_tau
```

截断整个 MG level 来规避。`tau` 只能作为 safety guard。根本问题是：在某些 coarse MG level 上，EB 切割产生的 small/sliver active nodal control volumes 仍然被当成普通 coarse correction unknown 和 transfer anchor。这样会产生病态 coarse correction space，导致 V-cycle coarse correction 不可靠，表现为 residual blow-up、bottom solve failed、iteration stagnation。

推荐根方案是：

$$
\boxed{
\text{fine-level EB-FVM operator 保持不变；每个 MG coarse level 构造 small-cell-aware aggregated correction space。}
}
$$

核心数学合同为：

$$
\boxed{
e_H = E\widehat e_H,
\qquad
\widehat A_H = E^T A_H E,
\qquad
\widehat r_H = E^T r_H,
\qquad
P_{\rm eff}=P E,
\qquad
R_{\rm eff}=E^T R.
}
$$

其中：

- $e_H$：原始 full coarse nodal correction vector；
- $\widehat e_H$：reduced / aggregated coarse correction vector；
- $E$：把 aggregated correction space 嵌入 full coarse nodal space 的 embedding operator；
- $A_H$：原始 coarse EB-FVM operator；
- $\widehat A_H$：aggregated coarse operator；
- $r_H$：原始 coarse integrated residual；
- $\widehat r_H$：aggregated coarse residual；
- $P$、$R$：原始 MG prolongation / restriction；
- $P_{\rm eff}$、$R_{\rm eff}$：aggregation 后的 effective prolongation / restriction。

核心思想：

$$
\boxed{
\text{不要删除整个 coarse level；只移除不健康的 sliver coarse basis functions。}
}
$$

---

## 1. 当前问题的数学定位

当前 solver 的 fine-level EB-FVM/RZ discretization 采用 integrated finite-volume form。RZ 下方程是：

$$
\frac{1}{r}\partial_r(r\sigma\partial_r\phi)
+
\partial_z(\sigma\partial_z\phi)
=
\mathrm{rhs}.
$$

乘以 $r$ 后可写成 conservative form：

$$
\nabla_{r,z}\cdot(r\sigma\nabla_{r,z}\phi)
=
r\,\mathrm{rhs}.
$$

所以 RZ finite-volume 方程自然使用 integrated residual：

$$
\int_{K_i}
\nabla_{r,z}\cdot(r\sigma\nabla\phi)\,dA
=
\int_{K_i}r\,\mathrm{rhs}\,dA.
$$

这里 $K_i$ 是节点 $i$ 的真实流体 nodal control volume：

$$
K_i = C_i\cap\Omega.
$$

当前 failure chain 说明：

```text
coarse nodal geometry
  -> Vratio = V_planar / V_regular_planar
  -> transfer_valid: V>0 and dmask>=0
  -> unknown row: V>0 and dmask==0
  -> RZ open-face conductance
  -> EB flux-record MG contribution
  -> smoother diagonal gamma
```

关键事实：

1. RZ integral restriction 已经避免了直接除以 tiny volume：

   $$
   r_H \sim \sum P^T r_h,
   $$

   而不是

   $$
   r_H \sim \frac{1}{V_H}\sum V_h P^T r_h.
   $$

2. RZ apply/smooth 使用 integrated open-face conductance，不是 per-node $1/V$ normalized operator。

3. tiny positive-volume coarse nodes 仍然满足：

   $$
   V_H>0,
   \qquad
   dmask_H\ge0,
   $$

   因而仍然作为 coarse correction anchors。

所以问题不是 fine-level operator 多除了一个 $V$；问题是：

$$
\boxed{
\text{coarse MG correction space 中包含了不健康的 sliver active DOFs。}
}
$$

这些 DOFs 对应极小 fluid support 或极弱 open connectivity。它们作为独立 coarse basis functions 时，会让 coarse correction 表示出非物理局部高频模式，破坏 V-cycle。

---

## 2. 为什么 `tau` 不是根方案

`eb_fvm_rz_cut_coarsen_stop_tau` 的数学作用是：

$$
\min_{i:V_i>0}
\theta_i
<
tau
\quad\Rightarrow\quad
\text{停止使用整个候选 coarse level},
$$

其中：

$$
\theta_i
=
\frac{V_i}{V_i^{reg}}.
$$

这个策略能排除最坏的 sliver level，但代价是直接减少 MG 层数。如果 stop 过早，coarse correction 不够深，求解速度会明显下降；在某些 case 中还会导致 bottom problem 过大或收敛性变差。

更重要的是，small-cell pathology 不一定只由最小 volume ratio 决定。即便

$$
\min_i\theta_i
\sim 10^{-2}\text{--}10^{-1},
$$

coarse operator 仍可能因为 open conductance 太弱、diagonal dynamic range 太大、bottom solver 不完整或 coarse graph connectivity 不健康而失败。

因此：

$$
\boxed{
\tau\text{ 只能作为 aggregation 失败时的 last-resort stop rule，不能作为主要算法。}
}
$$

---

## 3. 不应采用的 shortcut

### 3.1 不要只做 transfer pruning

错误 shortcut：

```text
valid_coarse_node = (V/Vreg > tau_transfer) && dmask >= 0
```

这会让 transfer 不再使用 sliver node，但 coarse operator、restriction、smoother、bottom solve 可能仍然把该 node 当成 active unknown。这样会产生 inconsistent multigrid hierarchy：

$$
P,
\quad R,
\quad A_H,
\quad \text{smoother},
\quad \text{bottom solver}
$$

看到的 coarse space 不一致。

结果可能是：

- sliver residual 被丢弃；
- full coarse row 仍然存在，但无法被有效 correction；
- interpolation graph 和 operator graph 不一致；
- pure Neumann compatibility / conservation 被破坏；
- residual 看似被过滤，实际方程被改变。

### 3.2 不要直接对 Poisson solution/residual 调用 hyperbolic SRD

AMReX 的 State Redistribution / Weighted State Redistribution 是为显式 finite-volume time update 的 small-cell problem 设计的。它通过 temporary merging / redistribution 稳定 conserved state update。

我们当前求解的是线性系统：

$$
A\phi=b.
$$

如果直接对 $\phi$ 或 $A\phi-b$ 做 SRD postprocess，就会改变离散方程本身。

正确迁移方式是：

$$
\boxed{
\text{借鉴 SRD 的 neighborhood / conservation / overlap idea，但作用对象是 MG correction space。}
}
$$

---

## 4. 数学对象：full coarse space 与 aggregated coarse space

在某个 MG coarse level $H$ 上，原始 coarse correction vector 是：

$$
e_H\in\mathbb R^{N_H}.
$$

其中每个 active coarse node 都是一个 independent correction DOF。

现在把 coarse nodes 分成两类：

1. healthy active correction nodes：保留为 independent reduced DOFs；
2. sliver active correction nodes：不再保留 independent DOF，而由附近 healthy master nodes 表示。

定义 reduced correction vector：

$$
\widehat e_H\in\mathbb R^{\widehat N_H},
\qquad
\widehat N_H\le N_H.
$$

定义 embedding operator：

$$
E:\mathbb R^{\widehat N_H}\to\mathbb R^{N_H}.
$$

full coarse correction 由 reduced correction 给出：

$$
\boxed{
e_H=E\widehat e_H.
}
$$

healthy node $i$ 的 full correction 等于自身 reduced correction：

$$
e_i = \widehat e_i.
$$

sliver node $s$ 的 full correction 由附近 master nodes 插值得到：

$$
\boxed{
e_s
=
\sum_{m\in\mathcal M(s)}w_{sm}\widehat e_m.
}
$$

其中：

$$
w_{sm}\ge0,
\qquad
\sum_{m\in\mathcal M(s)}w_{sm}=1.
$$

这保证 constant correction exact：

$$
\widehat e_m=C\quad\forall m
\quad\Rightarrow\quad
 e_s=C.
$$

矩阵形式为：

$$
\boxed{
E\mathbf 1_{\widehat H}=\mathbf 1_H.
}
$$

这是最重要的 algebraic invariant 之一。

---

## 5. coarse node 分类标准

### 5.1 planar volume ratio

对每个 coarse node $i$，定义 planar volume ratio：

$$
\boxed{
\theta_i
=
\frac{V_i^{planar}}{V_i^{reg,planar}}.
}
$$

RZ 中不要使用 RZ-weighted volume ratio 判断 small/sliver，因为 near-axis 的 RZ volume 本来就随 $r$ 变小。这是物理 metric，不是 cut-cell pathology。

### 5.2 normalized open conductance ratio

对每个 coarse active node $i$，定义 open conductance sum：

$$
C_i^{open}
=
\sum_{j\in N(i)} c_{ij}^{open},
$$

其中 $c_{ij}^{open}$ 是 $i$ 与 open-aperture neighbor $j$ 之间的 integrated face conductance。

定义 normalized ratio：

$$
\boxed{
\chi_i
=
\frac{C_i^{open}}{C_i^{reg,open}}.
}
$$

$C_i^{reg,open}$ 必须是同一网格尺度、同一局部 RZ metric 位置下 regular node 的 open conductance scale。这样 near-axis 的物理 $r$ factor 会在分子分母中抵消。

### 5.3 diagonal / graph health

还应记录 coarse operator diagonal health，例如：

$$
D_i=|A_{ii}|,
$$

以及 global dynamic range：

$$
\mathcal R_D
=
\frac{\max_i D_i}{\min_{i:D_i>0}D_i}.
$$

或者使用 normalized diagonal ratio：

$$
\delta_i=rac{D_i}{D_i^{reg}}.
$$

注意：$D_i$ 的具体符号依赖 operator convention。这里只关心 magnitude / health，不改变 operator sign convention。

### 5.4 classification

推荐 classification：

```text
covered / inactive:
    V <= 0 or dmask < 0

homogeneous Dirichlet correction boundary:
    dmask == 1

healthy active correction node:
    dmask == 0
    theta_i >= theta_target
    chi_i   >= chi_target
    diagonal / graph health acceptable

sliver active correction node:
    dmask == 0
    and at least one of:
        theta_i < theta_target
        chi_i   < chi_target
        diagonal / graph health unacceptable
```

推荐 first production target：

$$
\boxed{
\theta_{target}=0.5.
}
$$

这里的 $0.5$ 不是 stop threshold，而是 aggregation activation target。它表示：如果一个 active coarse node 的 support 明显小于 regular node 的一半，则它不应作为完全独立 coarse basis function。

可选地，$\chi_{target}$ 也可取 $0.5$ 作为初始诊断目标，之后根据测试调节。但必须注意：$\chi_i$ 应是 normalized conductance ratio，不是 absolute conductance。

---

## 6. aggregation neighborhood 的数学要求

对每个 sliver node $s$，需要构造一个 aggregation neighborhood：

$$
\mathcal A(s).
$$

### 6.1 connectivity rule

neighborhood 只能沿 fluid-open connectivity 扩展。允许连接的边必须满足：

$$
c_{ij}^{open}>0.
$$

禁止跨越：

```text
covered node
inactive node
zero aperture face
EB wall
不同 disconnected fluid component
```

判断标准不是几何距离最近，而是 finite-volume operator graph 中真实存在 open conductance。

### 6.2 master rule

sliver node $s$ 必须至少找到一个 healthy active master node：

$$
\mathcal M(s)\subset \mathcal A(s),
\qquad
\mathcal M(s)\neq\emptyset.
$$

master node 必须是 active correction unknown：

```text
dmask == 0
healthy active correction node
```

homogeneous Dirichlet correction boundary node：

```text
dmask == 1
```

不是 reduced unknown，不应作为 ordinary master。它可以贡献 operator boundary anchoring，但不应接收 sliver residual 作为 independent correction DOF。

如果某个 sliver node 无法通过 open connectivity 找到 healthy active master，则该 sliver 是 orphan sliver。该 coarse level 应触发 fallback stop，而不是强行聚合。

### 6.3 target support rule

aggregation neighborhood 应达到足够 support：

$$
\sum_{i\in\mathcal A(s)}V_i^{planar}
\ge
V_{target}(s),
$$

推荐：

$$
\boxed{
V_{target}(s)=0.5V_s^{reg,planar}.
}
$$

也可以同时要求 conductance support：

$$
\sum_{i\in\mathcal A(s)}C_i^{open}
\ge
C_{target}(s),
$$

其中 $C_{target}$ 应使用 local regular conductance scale。

### 6.4 search priority

数学上推荐的 neighborhood search priority：

1. 沿最大 open conductance neighbor 方向找 healthy master；
2. 若 support 不足，加入 next strongest open-conductance neighbor；
3. 若仍不足，扩展到局部 nodal tile；
4. 若仍无 healthy active master 或无法达到 minimum support，则标记 orphan，停止该 coarse level。

这只是数学流程，不规定具体代码实现。

---

## 7. weights 的数学要求

### 7.1 minimal single-master version

第一版可采用 single-master aggregation：

$$
\boxed{
e_s=e_{m(s)}.
}
$$

也就是：

$$
w_{s,m(s)}=1.
$$

推荐选择 master：

$$
m(s)=\arg\max_{m\in \mathcal M(s)} c_{sm}^{open}.
$$

如果是多跳 connection，可用 path conductance 或 aggregate conductance strength 代替 direct $c_{sm}^{open}$。

single-master version 的优点：

- 容易验证；
- 保证 $E\mathbf 1=\mathbf 1$；
- 不需要 negative weights；
- 能直接验证“sliver independent DOF 是否是 blow-up 主因”。

### 7.2 multi-master weighted version

更平滑的版本：

$$
\boxed{
e_s
=
\sum_{m\in\mathcal M(s)}w_{sm}e_m.
}
$$

推荐权重满足：

$$
w_{sm}\ge0,
\qquad
\sum_m w_{sm}=1.
$$

可以使用 conductance weights：

$$
\boxed{
w_{sm}
=
\frac{c_{sm}^{open}}{\sum_{\ell\in\mathcal M(s)}c_{s\ell}^{open}}.
}
$$

也可以使用 volume-conductance mixed weights，但必须保持 partition of unity 和 non-negativity。

Stage-2B 不建议使用 unconstrained least-squares weights，因为 negative weights 可能破坏 monotonicity、constant-preserving diagnostics 和 coarse correction robustness。

---

## 8. aggregated coarse operator

原始 coarse correction equation 是：

$$
A_H e_H = r_H.
$$

因为我们限制：

$$
e_H=E\widehat e_H,
$$

所以要求 residual 对所有 admissible test correction 都正交：

$$
E^T(A_HE\widehat e_H-r_H)=0.
$$

因此 reduced equation 是：

$$
\boxed{
\widehat A_H\widehat e_H=\widehat r_H,
}
$$

其中：

$$
\boxed{
\widehat A_H=E^TA_HE,
\qquad
\widehat r_H=E^Tr_H.
}
$$

这不是 optional。任何只改 $P$ 或只改 $R$ 的方案都不是完整的 aggregated coarse-space method。

---

## 9. effective prolongation and restriction

原始 MG coarse correction update 是：

$$
e_h\leftarrow e_h + P e_H.
$$

由于：

$$
e_H=E\widehat e_H,
$$

所以：

$$
e_h\leftarrow e_h + P E\widehat e_H.
$$

因此：

$$
\boxed{
P_{eff}=P E.
}
$$

restriction 必须采用 adjoint-consistent form：

$$
\boxed{
R_{eff}=E^T R.
}
$$

如果原始 MG 满足某种 weighted adjointness，则 aggregation 后也必须用相同 inner-product convention 验证 adjointness。

必须避免：

```text
P changed, R unchanged
R changed, P unchanged
A changed, P/R unchanged
transfer skips sliver but residual not redistributed
```

---

## 10. conservation proof

假设 residual 使用 integrated finite-volume form。对 pure Neumann / conservative components，global residual sum 是重要 compatibility quantity。

由：

$$
\widehat r=E^T r,
$$

有：

$$
\mathbf 1_{\widehat H}^T\widehat r
=
\mathbf 1_{\widehat H}^T E^T r
=
(E\mathbf 1_{\widehat H})^T r.
$$

如果：

$$
E\mathbf 1_{\widehat H}=\mathbf 1_H,
$$

则：

$$
\boxed{
\mathbf 1_{\widehat H}^T\widehat r
=
\mathbf 1_H^T r.
}
$$

也就是说，aggregation 不丢弃 sliver residual，而是把它 conservative 地加回 aggregate equation。

对 single-master case，若 sliver $s$ 聚合到 master $m$，则：

$$
\widehat r_m=r_m+r_s.
$$

这等价于把两个 finite-volume 控制体方程相加。二者之间的 internal open-face flux 在求和时正负抵消，所以 aggregate equation 仍然是 finite-volume conservative equation。

---

## 11. constant correction preservation

要求：

$$
E\mathbf 1_{\widehat H}=\mathbf 1_H.
$$

这保证常数 correction 不被破坏。

如果：

$$
\widehat e_m=C
\quad\forall m,
$$

则对 sliver：

$$
e_s
=
\sum_m w_{sm}C
=
C\sum_m w_{sm}
=C.
$$

因此 aggregation 不会在 coarse correction 中引入人工 jump。

这对 Neumann-like nullspace、RZ axis regularity、以及 multigrid smooth error representation 都非常重要。

---

## 12. SPD / semidefinite stability proof

考虑 SPD sign convention 下的 operator，例如：

$$
-\nabla\cdot(\sigma\nabla\phi).
$$

如果原始 coarse operator $A_H$ 是 symmetric positive semidefinite，那么：

$$
\widehat A_H=E^TA_HE
$$

也是 symmetric positive semidefinite。

证明：任意 reduced vector $\widehat v$，

$$
\widehat v^T\widehat A_H\widehat v
=
\widehat v^TE^TA_HE\widehat v
=
(E\widehat v)^T A_H (E\widehat v)
\ge0.
$$

因此 aggregation 不会凭空制造 negative energy mode。它只是限制 coarse correction space，把 pathological sliver basis functions 移除。

若当前 solver 使用的是 $\nabla\cdot(\sigma\nabla)$ sign convention，则对应符号整体相反。上述结论仍然可用，只需按 solver 内部 sign convention 解释 definiteness。

---

## 13. RZ-specific rules

### 13.1 small/sliver classification 使用 planar volume ratio

RZ 下 small/sliver 判断使用：

$$
\theta_i
=
\frac{V_i^{planar}}{V_i^{reg,planar}}.
$$

不要使用：

$$
\frac{V_i^{RZ}}{V_i^{reg,RZ}}
$$

作为 primary small-cell criterion。原因是 $r\to0$ 时 RZ volume 物理上自然变小，不应被误判为 cut-cell sliver。

### 13.2 conductance health 使用 normalized RZ conductance

RZ open conductance 可包含 $r$ metric，但判断时必须 normalize：

$$
\chi_i
=
\frac{C_i^{open,RZ}}{C_i^{reg,open,RZ}}.
$$

这样 near-axis 的 regular small conductance 不会被误判。

### 13.3 residual aggregation 使用 integrated residual

RZ residual aggregation 应保持 integrated residual 口径：

$$
\widehat r=E^Tr.
$$

不要在 aggregation 中除以 small planar volume 或 RZ volume。

### 13.4 axis regularity 不参与 EB small-cell aggregation

$r=0$ axis 是 physical regularity boundary，不是 EB wall。axis 的 Neumann regularity 处理应保持现有逻辑。aggregation 不应把 axis-near regular nodes 仅因 absolute RZ measure 小而标记为 sliver。

---

## 14. 与 EB Neumann / Dirichlet / Robin 的关系

本方案不改变 EB boundary flux closure。

当前统一 EB boundary flux 形式可以写成：

$$
J_\Gamma
=
\sigma_\Gamma
\frac{f_\Gamma-a_\Gamma\phi_I}{b_\Gamma+a_\Gamma d_\Gamma}.
$$

其中：

$$
\phi_I=\sum_j\tau_j\phi_j,
\qquad
 d_\Gamma=O(h).
$$

Neumann、Dirichlet、Robin 都只是 $A_H$ 和 $r_H$ 中的 local EB flux terms。

aggregation 只作用于 coarse correction space：

$$
A_H\mapsto E^TA_HE,
\qquad
r_H\mapsto E^Tr_H.
$$

所以它与 EB Neumann、EB Dirichlet、EB Robin 兼容。

重要原则：

$$
\boxed{
\text{不要为了 small Vratio 修改 fine-level EB flux conservation。}
}
$$

fine-level conservation diagnostics，例如 EB Neumann flux balance，必须保持不变。

---

## 15. 与 bottom solver 的关系

aggregation 解决的是 coarse correction space 中 sliver independent DOF 的问题。但 bottom solver 还必须真正求解与 EB-FVM operator 一致的 bottom problem。

数学要求：

1. 如果 bottom solver 使用 matrix-free apply，则 bottom apply 必须等价于：

   $$
   \widehat y
   =
   E^T A_H E\widehat x.
   $$

2. 如果 bottom solver 使用 assembled matrix，则 assembled matrix 必须是：

   $$
   \widehat A_H=E^TA_HE.
   $$

3. bottom RHS 必须是：

   $$
   \widehat r_H=E^Tr_H.
   $$

4. bottom nullspace / homogeneous Dirichlet / covered masks 必须和 aggregated reduced space 一致。

如果 bottom solver 仍使用与 EB-FVM apply 不一致的 operator，即使 aggregation 正确，也可能出现 slow bottom convergence 或 bottom failure。

---

## 16. `tau` 的新角色

`tau` 不再作为主策略。新的逻辑应是：

```text
for each candidate coarse MG level:
    build small-cell / weak-conductance diagnostics
    attempt local aggregation
    if every sliver has a legal aggregate:
        keep the level
    else:
        stop before this level
```

即：

$$
\boxed{
\text{local aggregation first; whole-level stop only for orphan / invalid aggregate cases.}
}
$$

可保留一个 emergency stop threshold 用于 debug 或保护不可处理几何，但 production performance 不应依赖它砍掉大量 MG levels。

---

## 17. 推荐任务流程

### Stage 0：diagnostic-only baseline

目标：不改变 solver 行为，只确认每个 MG level 的 small-cell / graph health。

需要记录的数学量：

$$
\theta_{min},
\quad
\#\{\theta<0.5\},
\quad
\#\{\theta<0.1\},
\quad
\#\{\theta<10^{-2}\},
\quad
\#\{\theta<10^{-3}\}.
$$

$$
\chi_{min},
\quad
\#\{\chi<0.5\},
\quad
\#\{\chi<0.1\},
\quad
\#\{\chi<10^{-2}\}.
$$

$$
\mathcal R_D
=
\frac{\max_i |A_{ii}|}{\min_{i:|A_{ii}|>0}|A_{ii}|}.
$$

还需要记录：

```text
sliver_active_count
healthy_active_count
orphan_sliver_count
max_aggregate_size
min_aggregate_volume_ratio
min_aggregate_conductance_ratio
```

验收：

```text
Diagnostic mode 不改变任何 numerical result。
所有 baseline regression 结果逐位或 roundoff-level 相同。
能够在 failure case 中定位 sliver/coarse graph unhealthy level。
```

---

### Stage 1：构造 aggregation relation E，但暂不进入 solve

目标：为每个候选 MG level 构造数学上的 $E$ relation。

必须满足：

$$
E\mathbf 1_{\widehat H}=\mathbf 1_H.
$$

每个 sliver node 满足：

$$
e_s=\sum_mw_{sm}e_m,
\qquad
w_{sm}\ge0,
\qquad
\sum_mw_{sm}=1.
$$

每个 sliver 的 masters 必须通过 open conductance connectivity 可达。

验收：

```text
max_abs(E*1 - 1) <= roundoff
所有 sliver weights sum to 1
所有 weights nonnegative
所有 masters 是 healthy active correction nodes
orphan_sliver_count 被正确报告
不跨 covered / inactive / zero aperture / EB wall
```

---

### Stage 2：algebraic consistency tests

目标：不跑完整 solver，先验证 algebraic contract。

#### 2.1 Residual conservation

对任意 test residual $r$，验证：

$$
\mathbf 1_{\widehat H}^T E^T r
=
\mathbf 1_H^T r.
$$

验收：

```text
relative conservation error <= 1e-13 for double precision single-box
MPI/multibox 下接近 roundoff；允许 parallel reduction order 误差
```

#### 2.2 Energy identity

对任意 reduced vector $\widehat v$，验证：

$$
\widehat v^T(E^TA_HE)\widehat v
=
(E\widehat v)^TA_H(E\widehat v).
$$

验收：

```text
relative energy identity error <= 1e-12
```

#### 2.3 Transfer adjointness

验证 effective restriction / prolongation：

$$
P_{eff}=PE,
\qquad
R_{eff}=E^TR.
$$

检查 inner-product identity：

$$
\langle R_{eff}r,\widehat e\rangle
=
\langle r,P_{eff}\widehat e\rangle.
$$

验收：

```text
relative adjointness error <= tolerance expected by existing MLMG transfer convention
constant correction preserved
pure Neumann compatibility 不被破坏
```

---

### Stage 3：single-master aggregation solve test

目标：使用最简单的

$$
e_s=e_{m(s)}
$$

验证 root hypothesis。

必须跑的 RED/GREEN：

```text
512² case with deep MG level that previously blew up
1024² equivalent sliver-level case
2048² case with MCL=3/4/5 or equivalent deep coarsening
```

验收：

```text
512² deep MG: residual 不再几何级 blow-up
Final Iter 优于 tau 截层方案或至少不差
q_EB_diff_RZ 仍为 roundoff
NaN/Inf count = 0
phi/E range 无非物理跳变
```

2048²：

```text
bottom solve failed 次数显著减少或消失
residual 不再先降后增到 O(1)
Final Iter 和 wall time 优于过早 tau stop
```

如果 Stage 3 失败，需要根据 diagnostics 判断：

```text
orphan sliver?
bottom solver inconsistent?
chi criterion missing?
diagonal dynamic range too large?
aggregation crosses wrong component?
```

---

### Stage 4：multi-master weighted aggregation

目标：从 single-master 改进为 smoother correction representation。

使用：

$$
e_s=\sum_mw_{sm}e_m,
\qquad
w_{sm}\ge0,
\qquad
\sum_mw_{sm}=1.
$$

推荐 conductance-based weights：

$$
w_{sm}
=
\frac{c_{sm}^{open}}{\sum_\ell c_{s\ell}^{open}}.
$$

验收：

```text
Stage 1/2 algebraic tests 全部仍通过
iteration count 不高于 single-master
MMS error 不退化
coarse correction smoother，residual history 无 spikes
```

---

### Stage 5：bottom operator consistency

目标：bottom solve 使用与 EB-FVM aggregation 一致的 operator。

数学验收：

$$
\widehat A_H = E^T A_H E,
\qquad
\widehat r_H=E^Tr_H.
$$

如果 bottom uses matrix-free apply：

$$
\widehat y=E^T A_H E\widehat x.
$$

如果 bottom uses assembled matrix：

$$
\widehat A_{assembled}=E^TA_HE.
$$

验收：

```text
bottom residual decreases monotonically or according to expected solver tolerance
bottom failed count = 0 for target cases
matrix-free apply and assembled apply agree on random vectors
pure Neumann nullspace treatment unchanged
```

---

## 18. Required correctness regression

aggregation 不能改变 fine-level physics。必须跑以下 correctness tests。

### 18.1 EB Neumann flux conservation

对 EB Neumann：

$$
\partial_n\phi=g_N.
$$

要求：

$$
q_{EB,total}^{RZ}
=
-\int_\Gamma \sigma g_N r\,dS,
$$

和 RHS 注入总量一致。

验收：

```text
q_EB_diff_RZ = roundoff
aggregation on/off 不改变 fine-level q_EB_diff_RZ
```

### 18.2 constant Dirichlet solution

取：

$$
\phi=C.
$$

EB Dirichlet：

$$
\phi_\Gamma=C.
$$

要求 numerical flux：

$$
J_\Gamma=0.
$$

验收：

```text
constant solution residual = roundoff
aggregation on/off 后仍然成立
```

### 18.3 constant Robin cancellation

Robin：

$$
a\phi+b\partial_n\phi=f.
$$

取：

$$
\phi=C,
\qquad
f=aC.
$$

要求：

$$
J_\Gamma=0.
$$

验收：

```text
Robin constant cancellation residual = roundoff
```

### 18.4 RZ MMS

要求：

```text
relL2_Vr(phi) 收敛阶不退化
E_r / E_z error 不退化
Final Iter 不明显增加
```

### 18.5 PIC-like repeat solve

要求：

```text
NaN = 0
Inf = 0
phi_min/phi_max/E_max 无非物理跳变
repeat solve 无 monotonic drift
slowly varying source 下 rel_delta_phi/E 平滑
```

---

## 19. Performance acceptance

root fix 的目标不是只让 solver 不炸，而是保留深 MG 层数并提升速度。

验收指标：

```text
允许使用此前被 tau 截掉的 coarse levels，只要 aggregation legal
Final Iter <= tau-stop 方案
wall time <= tau-stop 方案
bottom solve failures = 0 or clearly reduced
residual history 无 early V-cycle blow-up
```

推荐比较：

```text
baseline A: old tau conservative stop
baseline B: old tau relaxed, known blow-up
new: aggregation enabled, tau only fallback
```

新方案应满足：

```text
new 不 blow-up
new 比 baseline A 更快或迭代数更少
new 保持 baseline correctness
```

---

## 20. Failure handling rules

### 20.1 orphan sliver

如果 sliver node 无法通过 open-fluid graph 找到 healthy active master：

```text
mark level inadmissible
stop before this level
```

不要把 orphan sliver 强行连接到：

```text
covered node
inactive node
homogeneous Dirichlet correction boundary
zero-aperture neighbor
geometrically nearby but operator-disconnected node
```

### 20.2 invalid weights

如果 weights 出现：

$$
w_{sm}<0
$$

或

$$
\left|\sum_m w_{sm}-1\right|>
\epsilon,
$$

则该 aggregation invalid。可 fallback 到 single-master positive weight；若仍失败，则 stop level。

### 20.3 algebraic invariant failure

如果：

$$
\|E\mathbf 1-\mathbf 1\|_
\infty
$$

不在 roundoff 范围内，禁止使用该 aggregation。

如果 residual conservation 或 adjointness identity fail，禁止使用该 aggregation。

### 20.4 bottom inconsistency

如果 coarse-space aggregation algebraic tests 通过，但 bottom solver 仍失败，应优先检查 bottom operator 是否真正使用：

$$
E^TAE,
\qquad
E^Tr.
$$

不要通过重新调大 `tau` 掩盖 bottom operator inconsistency。

---

## 21. Non-goals

本任务不要求：

```text
修改 fine-level EB-FVM open-face flux formula
修改 EB Neumann / Dirichlet / Robin boundary flux closure
把 AMReX hyperbolic StateRedistribute 直接套到 Poisson solution
把 sliver node 当 covered node 简单删除
用 tau 作为主修复策略
实现高阶 EB geometry
实现新的 physics boundary condition
```

本任务只要求：

$$
\boxed{
\text{构造 consistent small-cell-aware MG correction space。}
}
$$

---

## 22. Final mathematical contract for Codex

Codex 的实现必须满足以下 contract。

### 22.1 Space transform

每个 aggregated MG coarse level 有：

$$
e_H=E\widehat e_H.
$$

### 22.2 Constant preservation

$$
E\mathbf 1=\mathbf 1.
$$

### 22.3 Reduced operator and residual

$$
\widehat A_H=E^TA_HE,
\qquad
\widehat r_H=E^Tr_H.
$$

### 22.4 Effective transfer

$$
P_{eff}=PE,
\qquad
R_{eff}=E^TR.
$$

### 22.5 Connectivity

Aggregation neighborhoods use only positive open conductance / open aperture graph connectivity.

### 22.6 No residual loss

Sliver equations are not discarded. Their residual contribution is redistributed through $E^T$.

### 22.7 RZ metric

Small-cell classification uses planar volume ratio:

$$
\theta=V^{planar}/V^{reg,planar}.
$$

Open-conductance health uses normalized RZ conductance:

$$
\chi=C^{open,RZ}/C^{reg,open,RZ}.
$$

Residual aggregation remains integrated:

$$
\widehat r=E^Tr.
$$

### 22.8 Fallback

If legal aggregation cannot be constructed, stop before that coarse level. Do not silently produce inconsistent transfer/operator masks.

---

## 23. One-sentence design principle

$$
\boxed{
\textbf{Do not throw away the coarse level; throw away only the pathological independent sliver basis functions, conservatively.}
}
$$

