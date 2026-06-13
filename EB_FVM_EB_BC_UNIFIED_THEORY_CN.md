# AMReX Nodal EB-FVM：EB Dirichlet / Neumann / Robin 统一边界通量理论设计

本文档给 Codex 使用，目标是让后续实现严格遵守同一个数学框架，而不是继续针对 EB Neumann、EB Dirichlet、EB Robin 分别打补丁。

核心结论：

\[
\boxed{
\text{EB 上永远是 boundary flux，不是 covered-side neighbor flux。}
}
\]

\[
\boxed{
\text{所有 EB 边界条件都应先转化为一个局部 affine 法向通量 }
J_\Gamma(\phi)=J_{\Gamma,0}+\sum_jJ_{\Gamma j}\phi_j,
\text{ 再以守恒 FVM 边界通量形式进入方程。}
}
\]

推荐的 Stage-2A 主方案是一个低阶、对称、守恒、高效的 normal-conductance Schur closure：

\[
\boxed{
J_\Gamma
=
\sigma_\Gamma
\frac{f_\Gamma-a_\Gamma\phi_I}{b_\Gamma+a_\Gamma d_\Gamma},
\qquad
\phi_I=\sum_{j\in S_\Gamma}\tau_{\Gamma j}\phi_j .
}
\]

该公式同时包含 EB Neumann、EB Dirichlet 和 EB Robin：

\[
\text{Neumann: } a=0,
\qquad
\text{Dirichlet: } b=0,
\qquad
\text{Robin: } a,b \text{ general}.
\]

---

## 1. 参考材料和使用定位

本设计吸收以下资料中的数学思想：

1. **Chombo-discharge Linear solvers 文档**：该文档明确说明 finite-volume discretization 需要 EB / domain faces 上的 flux；Neumann 简单是因为 flux 被直接指定；Dirichlet 更复杂，因为只给边界值但 FVM 需要 flux，因此要在 EB 上重构 normal gradient；Robin 可写为

   \[
   A\partial_n\Phi+B\Phi=C
   \]

   并通过 EB 上的插值 / least-squares 得到边界处的未知量或法向导数。

2. **Bochkov & Gibou, JCP 2019**：该论文研究 irregular domains with piecewise smooth interfaces 上 Robin Poisson-type equations 的 finite-volume schemes。它给出 symmetric scheme 和 nonsymmetric / superconvergent scheme。symmetric scheme 产生对称线性系统，数值解二阶、梯度一阶；nonsymmetric scheme 数值解和梯度均二阶。该论文的 symmetric Robin 处理本质上是 normal Taylor expansion + Robin 条件局部消元。

3. **当前 AMReX nodal EB-FVM / RZ 约定**：当前代码已经验证 EB inhomogeneous Neumann、physical D/N/R、RZ metric，并约定 EB 法向为 fluid-to-covered，EB Neumann RHS 注入采用守恒通量口径

   \[
   q_{EB,total}=-\int_\Gamma \sigma g_{EB}\,dS,
   \qquad
   q_{EB,total}^{RZ}=-\int_\Gamma \sigma g_{EB}\,r\,dS.
   \]

本文档首先是数学 contract。当前 AMReX Stage-2A 实现已经选择了一个具体代码框架：2D EB flux record 保存 `tau[4], MJ0, MG, active_count`，并同时进入 RHS、apply 和 smooth。后续优化可以调整实现细节，但不能破坏本文中的数学不变量。

### 1.1 当前 Stage-2A 实现边界（2026-06-05）

当前 `MLEBNodeFVLaplacian` 的 EB-FVM 实现范围是：

- 2D Cartesian nodal EB-FVM。
- 2D RZ nodal EB-FVM。
- EB Neumann / Dirichlet / Robin 统一写为

  \[
  a_\Gamma\phi_\Gamma+b_\Gamma\partial_n\phi_\Gamma=f_\Gamma .
  \]

- EB boundary 永远通过 boundary flux 进入方程，不作为 covered-side neighbor flux。
- EB flux closure 使用 Stage-2A symmetric normal-conductance formula：

  \[
  J_\Gamma
  =
  \sigma_\Gamma
  \frac{f_\Gamma-a_\Gamma\sum_j\tau_{\Gamma j}\phi_j}
       {b_\Gamma+a_\Gamma d_\Gamma}.
  \]

- `d_Gamma` 固定为

  \[
  d_\Gamma
  =
  \frac{1}{2}
  \left(
  \frac{n_x^2}{\Delta x^2}
  +
  \frac{n_y^2}{\Delta y^2}
  \right)^{-1/2}.
  \]

- RZ 中只把 `r` 放入 measure：

  \[
  M_q^{RZ}=M_q^{planar} r_q .
  \]

  Robin / Dirichlet / Neumann closure 本身不加入额外 `1/r`。

当前实现的 EB-FVM public API 是：

```cpp
void setEBInhomogNeumann(int amrlev, MultiFab const& eb_gn_cc);
void setEBFVMDirichlet(int amrlev, MultiFab const& phi_eb_cc);
void setEBFVMRobin(int amrlev, MultiFab const& a_cc,
                   MultiFab const& b_cc, MultiFab const& f_cc);
void clearEBFVMBC(int amrlev);
bool hasEBFVMBC() const noexcept;
```

API 对应数学：

```text
setEBInhomogNeumann: a=0, b=1, f=gn
setEBFVMDirichlet : a=1, b=0, f=phi_eb
setEBFVMRobin     : a,b,f from user data
```

### 1.2 与 physical domain face Robin 的方向区别

本文的 `n`、`\partial_n` 和 `a\phi+b\partial_n\phi=f` 在当前 AMReX 实现中只描述
**EB-FVM cut-cell boundary**。这里

```text
n_EB = fluid/computational region -> covered region
```

因此 `setEBInhomogNeumann` 需要 `dphi/dn_EB`，`setEBFVMRobin` 需要
`a*phi + b*dphi/dn_EB = f`。

不要把这个 EB 法向口径套到 physical domain face Robin。当前 `MLNodeLinOp` /
`MLEBNodeFVLaplacian` 的 physical domain face `setLevelBC` 路径使用 **positive
coordinate derivative**，不是 outward-normal derivative：

```text
xlo/xhi: dphi/dx
ylo/yhi: dphi/dy
zlo/zhi: dphi/dz
```

所以 physical face Robin 输入满足：

```text
a*phi + b*dphi/dx_i = f
```

低边界也仍然用 `+x_i` 方向导数。若外部物理公式写成 outward-normal form
`a_out*phi + b_out*dphi/dn_out = f_out`，传给 nodal `setLevelBC` 时要转换：

```text
lo face: a = a_out, b = -b_out, f = f_out
hi face: a = a_out, b =  b_out, f = f_out
```

当前实现明确不覆盖：

- 3D EB-FVM Dirichlet / Robin production path。
- high-order WLS / nonsymmetric Robin closure。
- periodic FV production path。
- cell-centered sigma `MultiFab` on EB-FVM path。
- AMR multi-level EB-FVM solve。
- AMReX 通用 nodal control-volume geometry generator。

这些限制不是数学限制，而是当前工程实现和验证边界。

---

## 2. 连续问题、符号和法向约定

### 2.1 计算区域

令流体计算区域为

\[
\Omega\subset\mathbb{R}^d.
\]

EB 边界为

\[
\Gamma_{EB}\subset\partial\Omega.
\]

在 RZ 中，二维计算平面是 \((r,z)\)，但物理问题是轴对称三维问题的 reduced form。

### 2.2 未知量和系数

未知量：

\[
\phi(x).
\]

扩散 / 介质系数：

\[
\sigma(x)>0.
\]

右端项：

\[
s(x).
\]

代码中常称为 `rhs`。

### 2.3 PDE 符号

当前 AMReX nodal EB-FVM 主线采用

\[
\boxed{
\nabla\cdot(\sigma\nabla\phi)=s.
}
\]

RZ 下采用

\[
\boxed{
\frac1r\partial_r\left(r\sigma\partial_r\phi\right)
+
\partial_z\left(\sigma\partial_z\phi\right)
=s.
}
\]

注意，很多论文使用 SPD 形式

\[
-\nabla\cdot(\mu\nabla u)+ku=f.
\]

本文推导以当前代码口径

\[
\nabla\cdot(\sigma\nabla\phi)=s
\]

为主；需要讨论正定性时，会临时切换到

\[
-\nabla\cdot(\sigma\nabla\phi)=s.
\]

二者只差整体符号。

### 2.4 EB 法向

EB 法向固定为

\[
\boxed{
 n_\Gamma=n_{\text{fluid}\rightarrow\text{covered}}.
}
\]

也就是从流体区域指向 covered / solid / exterior 区域。

法向导数定义为

\[
\partial_n\phi_\Gamma
=
\nabla\phi(x_\Gamma)\cdot n_\Gamma.
\]

### 2.5 EB 边界条件

统一写成

\[
\boxed{
 a_\Gamma\phi_\Gamma+b_\Gamma\partial_n\phi_\Gamma=f_\Gamma.
}
\]

其中

\[
\phi_\Gamma=\phi(x_\Gamma).
\]

特殊情况：

\[
\text{Neumann:}\qquad a_\Gamma=0,
\quad b_\Gamma=1,
\quad f_\Gamma=g_N.
\]

\[
\text{Dirichlet:}\qquad a_\Gamma=1,
\quad b_\Gamma=0,
\quad f_\Gamma=g_D.
\]

\[
\text{Robin:}\qquad a_\Gamma,b_\Gamma \text{ general}.
\]

---

## 3. 控制域拓扑：neighbor flux 只存在于 open aperture

### 3.1 Nodal control volume

令节点 \(i\) 的完整 nodal dual control volume 为

\[
C_i.
\]

EB 存在时，真实参与积分的控制域不是完整 \(C_i\)，而是流体部分

\[
\boxed{
K_i=C_i\cap\Omega.
}
\]

\(K_i\) 可能是多边形，也可能有斜边、坐标平行切边、多个 EB segment。

### 3.2 真实控制域边界分解

\[
\boxed{
\partial K_i
=
\left(\bigcup_j F_{ij}^{open}\right)
\cup
\Gamma_i^{EB}
\cup
\Gamma_i^{phys}.
}
\]

其中

\[
F_{ij}^{open}
=
\partial K_i\cap\partial K_j\cap\Omega
\]

是 **fluid--fluid open aperture**。

\[
\Gamma_i^{EB}
=
\partial K_i\cap\Gamma_{EB}
\]

是 EB boundary。

\[
\Gamma_i^{phys}
\]

是矩形物理边界部分。

### 3.3 有限体积积分

Cartesian 下对 \(K_i\) 积分：

\[
\int_{K_i}\nabla\cdot(\sigma\nabla\phi)\,dV
=
\int_{K_i}s\,dV.
\]

散度定理给出

\[
\int_{\partial K_i}\sigma\nabla\phi\cdot n_i\,dS
=
\int_{K_i}s\,dV.
\]

分解边界：

\[
\sum_j
\int_{F_{ij}^{open}}
\sigma\nabla\phi\cdot n_{ij}\,dS
+
\int_{\Gamma_i^{EB}}
\sigma\nabla\phi\cdot n_\Gamma\,dS
+
\int_{\Gamma_i^{phys}}
\sigma\nabla\phi\cdot n\,dS
=
\int_{K_i}s\,dV.
\]

### 3.4 定理：EB 上没有 covered-side neighbor flux

**定理**：neighbor flux 只存在于 \(F_{ij}^{open}\)。EB boundary \(\Gamma_i^{EB}\) 上不存在 covered-side neighbor flux。

**证明**：

对任意 internal open aperture \(F_{ij}^{open}\)，它同时属于 \(K_i\) 和 \(K_j\) 的边界，并且两边法向相反：

\[
n_{ji}=-n_{ij}.
\]

若定义

\[
F_{ij}(\phi)
=
\int_{F_{ij}^{open}}\sigma\nabla\phi\cdot n_{ij}\,dS,
\]

则在邻居方程中

\[
F_{ji}(\phi)
=
\int_{F_{ij}^{open}}\sigma\nabla\phi\cdot n_{ji}\,dS
=-F_{ij}(\phi).
\]

因此 internal neighbor flux 在全局求和时两两抵消，这是守恒有限体积的核心。

而 EB boundary \(\Gamma_i^{EB}\) 的另一侧不是另一个流体控制域，而是 covered / exterior。不存在 \(K_j\)，也不存在对应的 \(-F_{ij}\)。因此 EB 不能生成 neighbor flux，只能生成 boundary flux。

\[
\boxed{
\text{EB 边界的几何形状不决定 flux 类型；拓扑类型决定 flux 类型。}
}
\]

判断标准只有一个：

\[
\boxed{
\text{这段边界两侧是否都是 fluid control volume？}
}
\]

- 是：internal open aperture，计算 neighbor flux。
- 否，另一侧是 covered / exterior：EB boundary，计算 boundary flux。

因此：

\[
\boxed{
\text{斜 EB 边不计算 covered-side neighbor flux。}
}
\]

\[
\boxed{
\text{坐标平行 EB 穿过不完整控制域时，也不计算 covered-side neighbor flux。}
}
\]

---

## 4. EB 上 FVM 真正需要的量：法向通量

定义 EB 物理法向通量

\[
\boxed{
J_\Gamma=\sigma_\Gamma\partial_n\phi_\Gamma.
}
\]

其中

\[
\sigma_\Gamma=\sigma(x_\Gamma).
\]

于是 EB 积分项是

\[
\int_{\Gamma_i^{EB}}J_\Gamma\,dS.
\]

Neumann 简单，是因为

\[
\partial_n\phi_\Gamma=g_N
\]

直接给出

\[
J_\Gamma=\sigma_\Gamma g_N.
\]

Dirichlet 不简单，是因为

\[
\phi_\Gamma=g_D
\]

只给边界值，而 FVM 需要

\[
J_\Gamma=\sigma_\Gamma\partial_n\phi_\Gamma.
\]

所以 EB Dirichlet 必须构造一个 Dirichlet-to-Neumann map：

\[
\phi_\Gamma=g_D
\quad\Longrightarrow\quad
J_\Gamma(\phi).
\]

---

## 5. Robin 写成 flux form

原始边界条件：

\[
a_\Gamma\phi_\Gamma+b_\Gamma\partial_n\phi_\Gamma=f_\Gamma.
\]

利用

\[
\partial_n\phi_\Gamma=\frac{J_\Gamma}{\sigma_\Gamma},
\]

得到

\[
a_\Gamma\phi_\Gamma+b_\Gamma\frac{J_\Gamma}{\sigma_\Gamma}=f_\Gamma.
\]

写成 flux-form Robin：

\[
\boxed{
A_\Gamma J_\Gamma+B_\Gamma\phi_\Gamma=C_\Gamma,
}
\]

其中

\[
\boxed{
A_\Gamma=\frac{b_\Gamma}{\sigma_\Gamma},
\qquad
B_\Gamma=a_\Gamma,
\qquad
C_\Gamma=f_\Gamma.
}
\]

这个形式下 Dirichlet 不是奇异极限，而是普通特例：

\[
\text{Dirichlet:}\qquad A_\Gamma=0,
\quad B_\Gamma=1,
\quad C_\Gamma=g_D.
\]

Neumann 是：

\[
\text{Neumann flux:}\qquad A_\Gamma=1,
\quad B_\Gamma=0,
\quad C_\Gamma=J_N.
\]

---

## 6. 一般 EB trace Schur complement

本节推导最一般的理论。后续推荐方案是它的低阶高效特例。

### 6.1 引入概念性 boundary trace

在 EB 点 \(x_\Gamma\) 上，概念性引入

\[
\phi_\Gamma=\phi(x_\Gamma).
\]

注意：\(\phi_\Gamma\) 不需要成为全局未知量。它只用于局部推导，随后局部消元。

### 6.2 一侧通量重构

用流体侧 active nodes 和边界 trace 构造

\[
\boxed{
J_\Gamma
=
\lambda_\Gamma\phi_\Gamma
+
\sum_{j\in S_\Gamma}\lambda_{\Gamma j}\phi_j.
}
\]

其中：

- \(S_\Gamma\)：EB 点附近可用的流体侧 active stencil。
- \(\phi_j\)：流体侧 nodal unknown。
- \(\lambda_\Gamma\)：boundary trace 对通量的系数。
- \(\lambda_{\Gamma j}\)：流体节点值对通量的系数。

Chombo-style weighted least squares gradient reconstruction 可以产生这种形式。低阶 normal conductance closure 也可以产生这种形式。

### 6.3 与 flux-form Robin 联立

flux-form Robin 是

\[
A_\Gamma J_\Gamma+B_\Gamma\phi_\Gamma=C_\Gamma.
\]

代入通量重构：

\[
A_\Gamma
\left(
\lambda_\Gamma\phi_\Gamma
+
\sum_j\lambda_{\Gamma j}\phi_j
\right)
+B_\Gamma\phi_\Gamma
=C_\Gamma.
\]

展开：

\[
A_\Gamma\lambda_\Gamma\phi_\Gamma
+
A_\Gamma\sum_j\lambda_{\Gamma j}\phi_j
+
B_\Gamma\phi_\Gamma
=C_\Gamma.
\]

合并 \(\phi_\Gamma\) 项：

\[
(A_\Gamma\lambda_\Gamma+B_\Gamma)\phi_\Gamma
+A_\Gamma\sum_j\lambda_{\Gamma j}\phi_j
=C_\Gamma.
\]

把流体未知量项移到右边：

\[
(A_\Gamma\lambda_\Gamma+B_\Gamma)\phi_\Gamma
=
C_\Gamma
-
A_\Gamma\sum_j\lambda_{\Gamma j}\phi_j.
\]

定义

\[
D_\Gamma=A_\Gamma\lambda_\Gamma+B_\Gamma.
\]

若

\[
D_\Gamma\neq0,
\]

则

\[
\boxed{
\phi_\Gamma
=
\frac{C_\Gamma-A_\Gamma\sum_j\lambda_{\Gamma j}\phi_j}{D_\Gamma}.
}
\]

### 6.4 代回通量公式

\[
J_\Gamma
=
\lambda_\Gamma\phi_\Gamma
+
\sum_j\lambda_{\Gamma j}\phi_j.
\]

代入上式：

\[
J_\Gamma
=
\lambda_\Gamma
\frac{C_\Gamma-A_\Gamma\sum_j\lambda_{\Gamma j}\phi_j}{D_\Gamma}
+
\sum_j\lambda_{\Gamma j}\phi_j.
\]

拆开：

\[
J_\Gamma
=
\frac{\lambda_\Gamma C_\Gamma}{D_\Gamma}
-
\frac{A_\Gamma\lambda_\Gamma}{D_\Gamma}
\sum_j\lambda_{\Gamma j}\phi_j
+
\sum_j\lambda_{\Gamma j}\phi_j.
\]

合并后两项：

\[
J_\Gamma
=
\frac{\lambda_\Gamma C_\Gamma}{D_\Gamma}
+
\left(1-\frac{A_\Gamma\lambda_\Gamma}{D_\Gamma}\right)
\sum_j\lambda_{\Gamma j}\phi_j.
\]

因为

\[
D_\Gamma=A_\Gamma\lambda_\Gamma+B_\Gamma,
\]

所以

\[
1-\frac{A_\Gamma\lambda_\Gamma}{D_\Gamma}
=
\frac{D_\Gamma-A_\Gamma\lambda_\Gamma}{D_\Gamma}
=
\frac{B_\Gamma}{D_\Gamma}.
\]

最终得到

\[
\boxed{
J_\Gamma
=
\frac{\lambda_\Gamma C_\Gamma}{A_\Gamma\lambda_\Gamma+B_\Gamma}
+
\frac{B_\Gamma}{A_\Gamma\lambda_\Gamma+B_\Gamma}
\sum_j\lambda_{\Gamma j}\phi_j.
}
\]

也就是

\[
\boxed{
J_\Gamma
=J_{\Gamma,0}+\sum_jJ_{\Gamma j}\phi_j.
}
\]

### 6.5 三种边界条件的特例

#### Neumann

给定 flux：

\[
J_\Gamma=J_N.
\]

取

\[
A_\Gamma=1,
\quad B_\Gamma=0,
\quad C_\Gamma=J_N.
\]

则

\[
J_\Gamma
=
\frac{\lambda_\Gamma J_N}{\lambda_\Gamma}
=J_N.
\]

#### Dirichlet

给定

\[
\phi_\Gamma=g_D.
\]

取

\[
A_\Gamma=0,
\quad B_\Gamma=1,
\quad C_\Gamma=g_D.
\]

则

\[
J_\Gamma
=\lambda_\Gamma g_D+
\sum_j\lambda_{\Gamma j}\phi_j.
\]

这就是 Dirichlet-to-Neumann map。

#### Robin

一般 Robin 直接使用 Schur complement：

\[
J_\Gamma
=
\frac{\lambda_\Gamma C_\Gamma}{A_\Gamma\lambda_\Gamma+B_\Gamma}
+
\frac{B_\Gamma}{A_\Gamma\lambda_\Gamma+B_\Gamma}
\sum_j\lambda_{\Gamma j}\phi_j.
\]

---

## 7. 推荐 Stage-2A 方案：normal-conductance closure

一般 Schur complement 可以配合高阶 WLS，但 Stage-2A 推荐先采用低阶、高效、对称、鲁棒的 normal-conductance closure。

### 7.1 选取流体侧 trace 点

在 EB 点 \(x_\Gamma\) 沿流体侧取一点

\[
\boxed{
 x_I=x_\Gamma-d_\Gamma n_\Gamma.
}
\]

其中

\[
d_\Gamma>0,
\qquad
 d_\Gamma=O(h).
\]

因为 \(n_\Gamma\) 指向 covered，所以进入流体侧要沿 \(-n_\Gamma\)。

重要原则：\(d_\Gamma\) 应是 \(O(h)\) 的稳定距离，不应取成极小 cut fraction 距离 \(\epsilon h\)，否则 Dirichlet / Robin 会产生 \(\sigma/(\epsilon h)\) 级别的强刚性，恶化 smoother 和 near-axis 性能。

### 7.2 流体侧 trace 插值

用 active fluid nodes 插值得到

\[
\boxed{
\phi_I=\sum_{j\in S_\Gamma}\tau_{\Gamma j}\phi_j.
}
\]

权重至少满足 partition of unity：

\[
\boxed{
\sum_{j\in S_\Gamma}\tau_{\Gamma j}=1.
}
\]

如果希望线性函数也准确，应满足 affine consistency：

\[
\boxed{
\sum_{j\in S_\Gamma}\tau_{\Gamma j}x_j=x_I.
}
\]

如果几何或 coarse level stencil 不足，则至少保证常数一致性；否则常数解会产生假通量。

### 7.3 法向 Taylor 展开

因为

\[
x_I=x_\Gamma-d_\Gamma n_\Gamma,
\]

所以

\[
\phi(x_I)
=
\phi(x_\Gamma)
-d_\Gamma\partial_n\phi(x_\Gamma)
+
\frac12d_\Gamma^2\partial_{nn}\phi(x_\Gamma)
+O(d_\Gamma^3).
\]

忽略高阶项：

\[
\phi_I
\approx
\phi_\Gamma-d_\Gamma\partial_n\phi_\Gamma.
\]

移项：

\[
d_\Gamma\partial_n\phi_\Gamma
\approx
\phi_\Gamma-\phi_I.
\]

因此

\[
\boxed{
\partial_n\phi_\Gamma
\approx
\frac{\phi_\Gamma-\phi_I}{d_\Gamma}.
}
\]

通量为

\[
\boxed{
J_\Gamma
=\sigma_\Gamma\frac{\phi_\Gamma-\phi_I}{d_\Gamma}.
}
\]

这对应一般 Schur 重构中的

\[
\lambda_\Gamma=\frac{\sigma_\Gamma}{d_\Gamma},
\qquad
\lambda_{\Gamma j}=-\frac{\sigma_\Gamma}{d_\Gamma}\tau_{\Gamma j}.
\]

### 7.4 直接代入原始 Robin 并消元

原始 Robin：

\[
a_\Gamma\phi_\Gamma+b_\Gamma\partial_n\phi_\Gamma=f_\Gamma.
\]

用

\[
\partial_n\phi_\Gamma\approx\frac{\phi_\Gamma-\phi_I}{d_\Gamma}
\]

代入：

\[
a_\Gamma\phi_\Gamma
+b_\Gamma\frac{\phi_\Gamma-\phi_I}{d_\Gamma}
=f_\Gamma.
\]

乘以 \(d_\Gamma\)：

\[
a_\Gamma d_\Gamma\phi_\Gamma
+b_\Gamma\phi_\Gamma
-b_\Gamma\phi_I
=f_\Gamma d_\Gamma.
\]

合并 \(\phi_\Gamma\)：

\[
(b_\Gamma+a_\Gamma d_\Gamma)\phi_\Gamma
-b_\Gamma\phi_I
=f_\Gamma d_\Gamma.
\]

移项：

\[
(b_\Gamma+a_\Gamma d_\Gamma)\phi_\Gamma
=f_\Gamma d_\Gamma+b_\Gamma\phi_I.
\]

因此

\[
\phi_\Gamma
=
\frac{f_\Gamma d_\Gamma+b_\Gamma\phi_I}{b_\Gamma+a_\Gamma d_\Gamma}.
\]

再求法向导数：

\[
\partial_n\phi_\Gamma
=
\frac{\phi_\Gamma-\phi_I}{d_\Gamma}.
\]

代入：

\[
\partial_n\phi_\Gamma
=
\frac{
\frac{f_\Gamma d_\Gamma+b_\Gamma\phi_I}{b_\Gamma+a_\Gamma d_\Gamma}
-
\phi_I
}{d_\Gamma}.
\]

通分：

\[
\partial_n\phi_\Gamma
=
\frac{
f_\Gamma d_\Gamma+b_\Gamma\phi_I
-(b_\Gamma+a_\Gamma d_\Gamma)\phi_I
}{
d_\Gamma(b_\Gamma+a_\Gamma d_\Gamma)
}.
\]

分子中 \(b_\Gamma\phi_I\) 抵消：

\[
\partial_n\phi_\Gamma
=
\frac{
f_\Gamma d_\Gamma-a_\Gamma d_\Gamma\phi_I
}{
d_\Gamma(b_\Gamma+a_\Gamma d_\Gamma)
}.
\]

约去 \(d_\Gamma\)：

\[
\boxed{
\partial_n\phi_\Gamma
=
\frac{f_\Gamma-a_\Gamma\phi_I}{b_\Gamma+a_\Gamma d_\Gamma}.
}
\]

乘以 \(\sigma_\Gamma\)：

\[
\boxed{
J_\Gamma
=
\sigma_\Gamma
\frac{f_\Gamma-a_\Gamma\phi_I}{b_\Gamma+a_\Gamma d_\Gamma}.
}
\]

代入

\[
\phi_I=\sum_j\tau_{\Gamma j}\phi_j
\]

得到

\[
\boxed{
J_\Gamma
=
\sigma_\Gamma\frac{f_\Gamma}{b_\Gamma+a_\Gamma d_\Gamma}
-
\sigma_\Gamma\frac{a_\Gamma}{b_\Gamma+a_\Gamma d_\Gamma}
\sum_j\tau_{\Gamma j}\phi_j.
}
\]

定义

\[
\boxed{
J_{\Gamma,0}
=
\sigma_\Gamma\frac{f_\Gamma}{b_\Gamma+a_\Gamma d_\Gamma},
}
\]

\[
\boxed{
G_\Gamma
=
\sigma_\Gamma\frac{a_\Gamma}{b_\Gamma+a_\Gamma d_\Gamma}.
}
\]

则

\[
\boxed{
J_\Gamma
=
J_{\Gamma,0}
-G_\Gamma\sum_j\tau_{\Gamma j}\phi_j.
}
\]

---

## 8. 三种边界条件在推荐公式中的退化

### 8.1 Neumann

Neumann：

\[
a=0,
\quad b=1,
\quad f=g_N.
\]

则

\[
J_\Gamma
=
\sigma_\Gamma\frac{g_N}{1}
=\sigma_\Gamma g_N.
\]

并且

\[
G_\Gamma=0.
\]

因此 Neumann 只有已知通量项，没有 operator 项。它应严格退化为当前 EB inhomogeneous Neumann RHS injection。

### 8.2 Dirichlet

Dirichlet：

\[
a=1,
\quad b=0,
\quad f=g_D.
\]

则

\[
\boxed{
J_\Gamma
=\sigma_\Gamma\frac{g_D-\phi_I}{d_\Gamma}.
}
\]

这是边界值 \(g_D\) 与流体侧 trace \(\phi_I\) 之间的 normal conductance flux。

它不需要、也不允许寻找 covered-side neighbor。

### 8.3 Robin

一般 Robin：

\[
a\phi+b\partial_n\phi=f.
\]

则

\[
\boxed{
J_\Gamma
=\sigma_\Gamma
\frac{f_\Gamma-a_\Gamma\phi_I}{b_\Gamma+a_\Gamma d_\Gamma}.
}
\]

当 \(b\to0\) 时自然变成 Dirichlet，不发散。

当 \(a=0\) 时自然变成 Neumann。

### 8.4 分母条件

推荐物理条件：

\[
\sigma_\Gamma>0,
\qquad
 d_\Gamma>0,
\qquad
 a_\Gamma\ge0,
\qquad
 b_\Gamma\ge0,
\qquad
(a_\Gamma,b_\Gamma)\neq(0,0).
\]

则

\[
b_\Gamma+a_\Gamma d_\Gamma>0.
\]

如果输入允许负 Robin 系数，则该闭合可能产生不定边界 operator。数学上可以处理，但 solver 稳定性和唯一性不再由本文的 SPD 论证保证。

---

## 9. 放回有限体积方程

### 9.1 EB quadrature record

令 \(q\) 表示 EB 上一个 quadrature 面元 / 线元。

Cartesian measure：

\[
\boxed{
M_q=w_q|\Gamma_q|.
}
\]

其中 \(w_q\) 是 quadrature 权重，\(|\Gamma_q|\) 是 EB segment 长度或面元面积。

RZ measure：

\[
\boxed{
M_q^{RZ}=w_q|\Gamma_q|r_q.
}
\]

其中 \(r_q\) 是 quadrature 点的半径。

### 9.2 EB flux

每个 EB quadrature record 的通量为

\[
J_q=J_{q,0}-G_q\sum_j\tau_{qj}\phi_j.
\]

### 9.3 分配到 nodal equation

令 \(W_{qi}\) 表示该 EB 面元通量分配到 nodal equation \(i\) 的权重。

守恒要求：

\[
\boxed{
\sum_iW_{qi}=1.
}
\]

为了得到对称 rank-one 边界 operator，推荐数学上采用

\[
\boxed{
W_{qi}=\tau_{qi}.
}
\]

如果 \(W\neq\tau\)，则矩阵项一般为 \(W_i\tau_j\)，通常不对称。它可以守恒，但不再是 symmetric closure。

### 9.4 EB contribution

EB record \(q\) 对 equation \(i\) 的 integrated contribution：

\[
B_{iq}^{EB}=M_qW_{qi}J_q.
\]

取 \(W=\tau\)：

\[
B_{iq}^{EB}
=
M_q\tau_{qi}
\left(
J_{q,0}-G_q\sum_j\tau_{qj}\phi_j
\right).
\]

展开：

\[
B_{iq}^{EB}
=
M_q\tau_{qi}J_{q,0}
-
M_qG_q\tau_{qi}\sum_j\tau_{qj}\phi_j.
\]

### 9.5 当前 \(\nabla\cdot(\sigma\nabla\phi)=rhs\) 口径下的装配符号

积分方程是

\[
\text{open flux}+	ext{EB flux}=\int_{K_i}s\,dV.
\]

已知边界通量项移到 RHS：

\[
\boxed{
rhs_i
\leftarrow
rhs_i
-
M_q\tau_{qi}J_{q,0}.
}
\]

未知量项留在 operator：

\[
\boxed{
A_{ij}^{EB}
\leftarrow
A_{ij}^{EB}
-
M_qG_q\tau_{qi}\tau_{qj}.
}
\]

这是当前 AMReX EB-FVM 的 \(\nabla\cdot\) 符号。

若某模块使用 SPD 形式

\[
-\nabla\cdot(\sigma\nabla\phi)=rhs,
\]

则 EB operator 项整体换号：

\[
A_{ij}^{EB}
\leftarrow
A_{ij}^{EB}
+
M_qG_q\tau_{qi}\tau_{qj}.
\]

最安全的数学原则是：

\[
\boxed{
\text{先定义物理 flux }J_q，
\text{再按当前 operator 符号移动已知项和未知项。}
}
\]

---

## 10. Neumann 符号回归

Neumann 下

\[
J_q=\sigma_qg_q,
\qquad
G_q=0.
\]

RHS 更新为

\[
\Delta rhs_i=-M_q\tau_{qi}\sigma_qg_q.
\]

对所有目标节点求和：

\[
\sum_i\Delta rhs_i
=-M_q\sigma_qg_q\sum_i\tau_{qi}.
\]

由 partition of unity：

\[
\sum_i\tau_{qi}=1.
\]

所以

\[
\sum_i\Delta rhs_i=-M_q\sigma_qg_q.
\]

对所有 EB quadrature records 求和：

\[
\sum_i\Delta rhs_i
=-\sum_qM_q\sigma_qg_q.
\]

Cartesian 下：

\[
\sum_qM_q\sigma_qg_q
\approx
\int_\Gamma\sigma g\,dS.
\]

因此

\[
\boxed{
\sum_i\Delta rhs_i
=-\int_\Gamma\sigma g\,dS.
}
\]

RZ 下：

\[
M_q^{RZ}=w_q|\Gamma_q|r_q,
\]

所以

\[
\boxed{
\sum_i\Delta rhs_i
=-\int_\Gamma\sigma g\,r\,dS.
}
\]

这必须回归到当前 EB Neumann 的通量对账口径。

---

## 11. 守恒性证明

对任意 EB record \(q\)，分配后 contribution 为

\[
B_{iq}^{EB}=M_qW_{qi}J_q.
\]

对所有 nodal equations 求和：

\[
\sum_iB_{iq}^{EB}
=
\sum_iM_qW_{qi}J_q.
\]

因为 \(M_q,J_q\) 与 \(i\) 无关：

\[
\sum_iB_{iq}^{EB}
=M_qJ_q\sum_iW_{qi}.
\]

若

\[
\sum_iW_{qi}=1,
\]

则

\[
\boxed{
\sum_iB_{iq}^{EB}=M_qJ_q.
}
\]

对所有 EB records：

\[
\boxed{
\sum_i\sum_qB_{iq}^{EB}=\sum_qM_qJ_q.
}
\]

这证明 EB boundary flux 的离散分配是守恒的。

---

## 12. 对称性和正定性证明

本节讨论 SPD 口径：

\[
-\nabla\cdot(\sigma\nabla\phi)=rhs.
\]

此时 homogeneous EB operator contribution 是

\[
K_{ij,q}^{EB}
=M_qG_q\tau_{qi}\tau_{qj}.
\]

矩阵形式：

\[
K_q^{EB}=M_qG_q\tau_q\tau_q^T.
\]

对任意向量 \(v\)：

\[
v^TK_q^{EB}v
=v^T(M_qG_q\tau_q\tau_q^T)v.
\]

因为 \(M_qG_q\) 是标量：

\[
v^TK_q^{EB}v
=M_qG_q(v^T\tau_q)(\tau_q^Tv).
\]

而

\[
v^T\tau_q=\tau_q^Tv,
\]

所以

\[
\boxed{
v^TK_q^{EB}v
=M_qG_q(\tau_q^Tv)^2.
}
\]

如果

\[
M_q>0,
\qquad
G_q\ge0,
\]

则

\[
\boxed{
v^TK_q^{EB}v\ge0.
}
\]

再看

\[
G_q=
\sigma_q\frac{a_q}{b_q+a_qd_q}.
\]

若

\[
\sigma_q>0,
\quad a_q\ge0,
\quad b_q\ge0,
\quad d_q>0,
\quad (a_q,b_q)\neq(0,0),
\]

则

\[
G_q\ge0.
\]

因此，对 \(-\nabla\cdot\) 形式，EB Dirichlet / Robin 边界项是 symmetric positive semidefinite。

对当前 \(\nabla\cdot\) 形式，该项是 symmetric negative semidefinite，这是同一个物理 operator 的符号差异。

---

## 13. 一致性证明

### 13.1 常数解

令

\[
\phi(x)=C.
\]

若

\[
\sum_j\tau_j=1,
\]

则

\[
\phi_I=\sum_j\tau_jC=C.
\]

#### Dirichlet 常数解

若

\[
g_D=C,
\]

则

\[
J_\Gamma=\sigma\frac{g_D-\phi_I}{d}=\sigma\frac{C-C}{d}=0.
\]

#### Robin 常数解

常数解满足

\[
\partial_nC=0.
\]

因此一致 Robin 数据应为

\[
f=aC.
\]

则

\[
J_\Gamma
=
\sigma\frac{aC-a\phi_I}{b+ad}
=
\sigma\frac{aC-aC}{b+ad}=0.
\]

因此该闭合不会对常数解产生假 EB 通量。

### 13.2 法向线性函数

令

\[
\phi(x)=x\cdot n_\Gamma.
\]

则

\[
\partial_n\phi=1.
\]

由于

\[
x_I=x_\Gamma-dn_\Gamma,
\]

有

\[
\phi_I=x_I\cdot n_\Gamma
=(x_\Gamma-dn_\Gamma)\cdot n_\Gamma
=x_\Gamma\cdot n_\Gamma-d.
\]

而

\[
\phi_\Gamma=x_\Gamma\cdot n_\Gamma.
\]

所以

\[
\phi_\Gamma-\phi_I=d.
\]

因此

\[
\frac{\phi_\Gamma-\phi_I}{d}=1.
\]

只要 \(\phi_I\) 的插值对 affine functions 精确，该 closure 对法向线性 profile 精确。

### 13.3 Taylor 误差

Taylor 展开：

\[
\phi_I
=
\phi_\Gamma
-d\partial_n\phi_\Gamma
+\frac12d^2\partial_{nn}\phi_\Gamma
+O(d^3).
\]

所以

\[
\frac{\phi_\Gamma-\phi_I}{d}
=
\partial_n\phi_\Gamma
-\frac12d\partial_{nn}\phi_\Gamma
+O(d^2).
\]

Dirichlet 法向梯度通常是一阶准确：

\[
\partial_n\phi_h
=\partial_n\phi_\Gamma+O(h).
\]

这与 Bochkov-Gibou symmetric scheme 的性质一致：数值解可达到二阶，而边界附近梯度通常是一阶。若需要 EB gradient 二阶，应使用 higher-order WLS / nonsymmetric closure。

---

## 14. RZ 情况

RZ 方程：

\[
\frac1r\partial_r(r\sigma\partial_r\phi)
+
\partial_z(\sigma\partial_z\phi)=s.
\]

乘以 \(r\)：

\[
\partial_r(r\sigma\partial_r\phi)
+r\partial_z(\sigma\partial_z\phi)=rs.
\]

由于 \(r\) 与 \(z\) 无关：

\[
r\partial_z(\sigma\partial_z\phi)
=
\partial_z(r\sigma\partial_z\phi).
\]

因此

\[
\nabla_{r,z}\cdot(r\sigma\nabla_{r,z}\phi)=rs.
\]

对 \(K_i\) 积分：

\[
\int_{\partial K_i}r\sigma\nabla\phi\cdot n\,dS
=
\int_{K_i}rs\,dV.
\]

所以 RZ 与 Cartesian 的区别只是 measure：

\[
 dV\rightarrow r\,dV,
\qquad
 dS\rightarrow r\,dS.
\]

EB boundary closure 不变：

\[
J_\Gamma
=\sigma_\Gamma
\frac{f_\Gamma-a_\Gamma\phi_I}{b_\Gamma+a_\Gamma d_\Gamma}.
\]

EB 积分变为

\[
\int_{\Gamma_i^{EB}}rJ_\Gamma\,dS.
\]

因此

\[
\boxed{
M_q^{RZ}=w_q|\Gamma_q|r_q.
}
\]

并且

\[
\boxed{
\text{不要把 }1/r\text{ 放进 Robin / Dirichlet / Neumann 闭合。}
}
\]

RZ axis \(r=0\) 是几何 regularity boundary，不是普通 EB Robin：

\[
\partial_r\phi=0\quad\text{on } r=0.
\]

不要在 axis 上设置普通 Robin。

---

## 15. 对两个几何疑问的最终数学回答

### 15.1 控制域是多边形，有一条斜 EB 边

斜边属于

\[
\Gamma_i^{EB}.
\]

因此只计算

\[
\int_{\Gamma_i^{EB}}J_\Gamma\,dS
\]

或 RZ 下

\[
\int_{\Gamma_i^{EB}}rJ_\Gamma\,dS.
\]

它不计算 covered-side neighbor flux。不存在

\[
T_{ij}(\phi_j-\phi_i)
\]

这种跨 EB 到 covered 侧的 neighbor transmissibility。

### 15.2 EB 平行坐标方向穿过不完整控制域

即使 EB 与坐标方向平行，只要另一侧是 covered，它仍然属于

\[
\Gamma_i^{EB},
\]

不是

\[
F_{ij}^{open}.
\]

正确分解：

\[
\text{fluid--fluid open aperture}
\quad\Rightarrow\quad
\text{neighbor flux}.
\]

\[
\text{fluid--covered EB segment}
\quad\Rightarrow\quad
\text{EB boundary flux}.
\]

\[
\text{covered / inactive side}
\quad\Rightarrow\quad
\text{no neighbor flux}.
\]

---

## 16. 与 Chombo-discharge 的关系

Chombo-discharge 的 EB finite-volume 逻辑可以概括为：

1. FVM 需要 EB / domain faces 上的 flux。
2. Neumann 直接给 flux，所以简单。
3. Dirichlet 只给边界值，所以要在 EB 上构造 normal gradient。
4. 其 EB Dirichlet gradient reconstruction 可写成

   \[
   \frac{\partial\Phi}{\partial n}
   =
   w_B\Phi_B+
   \sum_iw_i\Phi_i.
   \]

5. Robin 写成

   \[
   A\partial_n\Phi+B\Phi=C
   \]

   并通过边界值插值或 gradient reconstruction 得到 EB flux。

本文的 Schur complement 正是把第 4 点和第 5 点统一：

\[
J_\Gamma
=\lambda_\Gamma\phi_\Gamma+
\sum_j\lambda_j\phi_j,
\qquad
A J_\Gamma+B\phi_\Gamma=C.
\]

消去 \(\phi_\Gamma\) 后得到

\[
J_\Gamma=J_{\Gamma,0}+\sum_jJ_{\Gamma j}\phi_j.
\]

normal-conductance closure 是该一般形式的低阶高效特例。

---

## 17. 与 Bochkov-Gibou symmetric FV scheme 的关系

Bochkov-Gibou 使用 Poisson-type equation

\[
-\nabla\cdot(\mu\nabla u)+ku=f
\]

和 Robin 条件

\[
\mu\partial_nu+
\alpha u=g.
\]

其 symmetric scheme 在 smooth boundary cell 中使用 normal Taylor relation，将 cell value、boundary value 和 normal derivative 联系起来，再结合 Robin 条件局部消元。该思想与本文 normal-conductance closure 等价。

将本文 Dirichlet / Robin closure 写成 flux form：

\[
J=\sigma\partial_n\phi,
\]

\[
a\phi+b\partial_n\phi=f.
\]

若取 \(\sigma=\mu\)、\(a=\alpha\)、\(b=\mu/\sigma=1\) 或直接使用 flux-form \(J+\alpha u=g\)，则本文的

\[
J=\sigma\frac{f-a\phi_I}{b+ad}
\]

就是 normal Taylor + Robin 消元的同类表达。

本文选择 nodal trace \(\phi_I=\sum_j\tau_j\phi_j\)，而 Bochkov-Gibou 的最简单 symmetric scheme 可视为 \(\phi_I\) 取 cell-centered unknown 的特例。

关键取舍也一致：

- symmetric / conductance closure：结构简单、对称、适合快速 solver；数值解可二阶，梯度通常一阶。
- nonsymmetric / higher-order WLS closure：stencil 更宽、矩阵可能不对称，但梯度可达到二阶。

Stage-2A 建议先采用 symmetric conductance closure；若后续强依赖 wall-normal electric field 精度，再加入 higher-order WLS 作为 Stage-2B。

---

## 18. MG 分层原则

本设计不依赖 HallRZ analytic aligned EB Robin 特化。即使 coarse level 上 EB 不再 aligned，也不改变数学类型。

每个 MG level 上都应满足同一数学方程：

\[
\text{open aperture neighbor flux}
+
\text{EB boundary flux closure}
=
\text{volume RHS}.
\]

coarse level 可以使用更低阶、更鲁棒的 \(\tau\)、\(d\)、quadrature 或 geometry fallback，但不能把 EB boundary flux 错当成 covered-side neighbor flux。

换句话说：

\[
\boxed{
\text{MG coarse operator 可以降阶，但不能换数学类型。}
}
\]

---

## 19. 验证测试要求

### 19.1 Neumann 回归

设置

\[
a=0,
\quad b=1,
\quad f=g_N.
\]

要求

\[
J=\sigma g_N.
\]

并且新路径的通量对账退化为当前 EB Neumann：

\[
q_{EB,total}\approx q_{EB,added}.
\]

RZ 下：

\[
q_{EB,total}^{RZ}\approx q_{EB,added}^{RZ}.
\]

### 19.2 Dirichlet 常数解

令

\[
\phi=C,
\qquad
 g_D=C.
\]

则

\[
\phi_I=C,
\qquad
J=\sigma\frac{C-C}{d}=0.
\]

### 19.3 Robin 常数解

令

\[
\phi=C,
\qquad
f=aC.
\]

则

\[
J=\sigma\frac{aC-aC}{b+ad}=0.
\]

这个测试检查 Robin RHS 项和 operator 项是否符号一致并精确抵消。

### 19.4 法向线性解

令

\[
\phi(x)=x\cdot n_\Gamma.
\]

如果 \(\tau\) affine exact，则

\[
\partial_n\phi_h=1.
\]

### 19.5 斜 EB cut

构造斜 EB 切过 nodal control volume。要求：

\[
\text{slanted EB segment}\Rightarrow\text{EB boundary flux only}.
\]

不得生成 covered-side neighbor flux。

### 19.6 坐标平行 EB cut-through

构造 EB 平行坐标方向并穿过 nodal control volume。要求：

\[
\text{open aperture part}\Rightarrow\text{neighbor flux},
\]

\[
\text{EB segment part}\Rightarrow\text{boundary flux},
\]

\[
\text{covered side}\Rightarrow\text{no neighbor flux}.
\]

### 19.7 RZ metric 回归

要求：

\[
M_q^{RZ}=w_q|\Gamma_q|r_q.
\]

Neumann 下：

\[
\sum_i\Delta rhs_i=-\int_\Gamma\sigma g\,r\,dS.
\]

Robin / Dirichlet 下：同样使用 \(r_q\) 乘在 EB surface measure 中，而不是改 boundary closure。

---

## 20. 最终数学 contract

Codex 后续实现必须满足以下数学 contract。

### Contract 1：拓扑分类

\[
\boxed{
F_{ij}^{open}\text{ only }\Rightarrow\text{neighbor flux}.
}
\]

\[
\boxed{
\Gamma^{EB}\text{ only }\Rightarrow\text{boundary flux}.
}
\]

EB 的斜率、是否坐标平行、是否靠近 axis，都不改变这个分类。

### Contract 2：统一边界通量

所有 EB BC 统一成

\[
\boxed{
J_\Gamma=J_{\Gamma,0}+\sum_jJ_{\Gamma j}\phi_j.
}
\]

Stage-2A 推荐

\[
\boxed{
J_\Gamma
=
\sigma_\Gamma
\frac{f_\Gamma-a_\Gamma\phi_I}{b_\Gamma+a_\Gamma d_\Gamma},
\qquad
\phi_I=\sum_j\tau_{\Gamma j}\phi_j.
}
\]

### Contract 3：Neumann 必须退化为当前能力

\[
a=0,
\quad b=1
\quad\Rightarrow\quad
J_\Gamma=\sigma g_N,
\quad
A^{EB}=0.
\]

### Contract 4：Dirichlet 必须产生 operator 项

\[
a=1,
\quad b=0
\quad\Rightarrow\quad
J_\Gamma=\sigma\frac{g_D-\phi_I}{d}.
\]

因此 Dirichlet EB 既有 RHS 项，也有 operator 项。

### Contract 5：Robin 不能在 \(b=0\) 时奇异

\[
J_\Gamma
=\sigma\frac{f-a\phi_I}{b+ad}
\]

在 \(b=0\) 时自然退化成 Dirichlet。

### Contract 6：守恒

每个 EB quadrature record 必须满足

\[
\sum_iW_{qi}=1.
\]

从而

\[
\sum_iB_{iq}^{EB}=M_qJ_q.
\]

### Contract 7：对称优先

若采用 symmetric Stage-2A closure，应使用

\[
W_{qi}=\tau_{qi},
\]

从而

\[
A_{ij}^{EB}\propto \tau_i\tau_j.
\]

### Contract 8：RZ metric 只进入 measure

\[
M_q^{RZ}=w_q|\Gamma_q|r_q.
\]

boundary closure 本身不加入 \(1/r\)。

---

## 21. 简短总结

最终需要实现的数学不是“给 Dirichlet 找一个 EB 邻居”，也不是“斜边和平行边分别 special-case”。正确逻辑是：

\[
\boxed{
\text{真实控制域 }K_i=C_i\cap\Omega
\text{ 的边界由 open aperture 和 EB boundary 组成。}
}
\]

\[
\boxed{
\text{open aperture 产生 neighbor flux；EB boundary 产生 boundary flux。}
}
\]

\[
\boxed{
\text{Dirichlet / Neumann / Robin 都通过同一个 }J_\Gamma(\phi)
\text{ 进入 FVM。}
}
\]

Stage-2A 推荐公式：

\[
\boxed{
J_\Gamma
=\sigma_\Gamma
\frac{f_\Gamma-a_\Gamma\sum_j\tau_j\phi_j}{b_\Gamma+a_\Gamma d_\Gamma}.
}
\]

放入当前 \(\nabla\cdot(\sigma\nabla\phi)=rhs\) 的 EB-FVM：

\[
\boxed{
rhs_i
\leftarrow
rhs_i
-
M_q\tau_i
\sigma_q\frac{f_q}{b_q+a_qd_q}.
}
\]

\[
\boxed{
A_{ij}^{EB}
\leftarrow
A_{ij}^{EB}
-
M_q\tau_i\tau_j
\sigma_q\frac{a_q}{b_q+a_qd_q}.
}
\]

RZ 中只替换

\[
M_q\rightarrow M_q^{RZ}=w_q|\Gamma_q|r_q.
\]

这套设计完成了 EB Neumann、Dirichlet、Robin 的数学统一，也给 slanted EB、coordinate-aligned EB cut-through、near-axis EB 和 generic MG coarse geometry 提供同一个逻辑闭环。
