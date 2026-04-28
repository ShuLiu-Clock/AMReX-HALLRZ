# EB-FVM / HallRZ 功能移植到官方 AMReX 的详细指南

本文档记录如何把当前已经验证的 nodal EB-FVM / RZ / HallRZ 功能移植到一个新的官方 AMReX 代码树中。目标是以后更新 AMReX 或重新下载官方代码时，可以按固定流程复现移植，而不是重新人工摸索。

本文档只描述 AMReX 层面的移植。WarpX 接入另行处理。

## 1. 当前功能范围

当前移植的功能包括：

```text
MLEBNodeFVLaplacian
+ nodal EB-FVM operator
+ EB inhomogeneous Neumann RHS injection
+ physical inhomogeneous Neumann
+ physical Robin
+ RZ metric mode
+ RZ integral residual path
+ user-provided EB nodal geometry on arbitrary MG levels
+ HallRZ analytic MG geometry support through tests
```

对应测试驱动包括：

```text
Tests/LinearSolvers/NodeEB_Neumann_Mix
Tests/LinearSolvers/NodeEB_HallRZ
Tests/LinearSolvers/NodeEB_HallRZ_PICSmoke
```

## 2. 推荐目录约定

假设：

```text
OLD_AMREX=/home/shuliu/work/warpx_20251210/amrex
NEW_AMREX=/home/shuliu/work/warpx_202604/AMReX
```

以后迁移到新的官方 AMReX 时，只需要把 `NEW_AMREX` 换成新树路径。

## 3. 移植文件清单

### 3.1 新增 solver 文件

这些文件在官方 AMReX 中通常不存在，需要从旧树复制到新树：

```text
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLaplacian.H
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLaplacian.cpp
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLap_K.H
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLap_1D_K.H
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLap_2D_K.H
Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLap_3D_K.H
```

复制命令：

```bash
cp "$OLD_AMREX/Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLaplacian.H"  "$NEW_AMREX/Src/LinearSolvers/MLMG/"
cp "$OLD_AMREX/Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLaplacian.cpp" "$NEW_AMREX/Src/LinearSolvers/MLMG/"
cp "$OLD_AMREX/Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLap_K.H"       "$NEW_AMREX/Src/LinearSolvers/MLMG/"
cp "$OLD_AMREX/Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLap_1D_K.H"    "$NEW_AMREX/Src/LinearSolvers/MLMG/"
cp "$OLD_AMREX/Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLap_2D_K.H"    "$NEW_AMREX/Src/LinearSolvers/MLMG/"
cp "$OLD_AMREX/Src/LinearSolvers/MLMG/AMReX_MLEBNodeFVLap_3D_K.H"    "$NEW_AMREX/Src/LinearSolvers/MLMG/"
```

### 3.2 修改官方已有文件

这些文件需要把旧树中的修改合入新树：

```text
Src/LinearSolvers/CMakeLists.txt
Src/LinearSolvers/MLMG/Make.package
Src/LinearSolvers/MLMG/AMReX_MLNodeLinOp.H
Src/LinearSolvers/MLMG/AMReX_MLNodeLinOp.cpp
Src/LinearSolvers/MLMG/AMReX_MLNodeLinOp_K.H
Src/LinearSolvers/MLMG/AMReX_MLNodeLinOp_2D_K.H
Src/LinearSolvers/MLMG/AMReX_MLNodeLinOp_3D_K.H
```

这些修改主要提供：

- Robin / inhomogeneous Neumann BC 数据存储。
- `setLevelBC` 扩展接口。
- Robin face data 注入。
- Robin degeneracy mask。
- physical Neumann / Robin RHS contribution。
- EB-FVM 所需底层 nodal operator 支持。
- FVM 文件加入 CMake/GNUmake build。

### 3.3 测试目录

从旧树复制：

```text
Tests/LinearSolvers/NodeEB_Neumann_Mix
Tests/LinearSolvers/NodeEB_HallRZ
Tests/LinearSolvers/NodeEB_HallRZ_PICSmoke
```

复制后必须删除编译产物：

```bash
find "$NEW_AMREX/Tests/LinearSolvers/NodeEB_Neumann_Mix" \
     "$NEW_AMREX/Tests/LinearSolvers/NodeEB_HallRZ" \
     "$NEW_AMREX/Tests/LinearSolvers/NodeEB_HallRZ_PICSmoke" \
     -maxdepth 1 \( -name 'tmp_build_dir' -o -name 'main*.ex' -o -name 'Backtrace.*' -o -name 'plot*' \) -print
```

确认无误后再删除：

```bash
rm -rf ...上面列出的编译产物...
```

### 3.4 文档

建议同时复制：

```text
EB_FVM_CURRENT_USAGE_CN.md
HALLRZ_CURRENT_USAGE_CN.md
EB_FVM_PORTING_GUIDE_CN.md
```

其中本文件就是迁移手册。

## 4. 推荐移植流程

### Step 0: 确认新官方 AMReX 干净

在新树中：

```bash
git -C "$NEW_AMREX" status --short
```

如果新树已经有用户改动，先记录，不要覆盖。

### Step 1: 复制新增 FVM solver 文件

按第 3.1 节复制 6 个新文件。

### Step 2: 合入已有文件修改

推荐做法是从旧树生成 patch，再在新树应用。

示例：

```bash
git -C "$OLD_AMREX" diff -- \
  Src/LinearSolvers/CMakeLists.txt \
  Src/LinearSolvers/MLMG/Make.package \
  Src/LinearSolvers/MLMG/AMReX_MLNodeLinOp.H \
  Src/LinearSolvers/MLMG/AMReX_MLNodeLinOp.cpp \
  Src/LinearSolvers/MLMG/AMReX_MLNodeLinOp_K.H \
  Src/LinearSolvers/MLMG/AMReX_MLNodeLinOp_2D_K.H \
  Src/LinearSolvers/MLMG/AMReX_MLNodeLinOp_3D_K.H \
  > /tmp/eb_fvm_mlnodelinop.patch
```

在新树应用：

```bash
git -C "$NEW_AMREX" apply /tmp/eb_fvm_mlnodelinop.patch
```

如果 patch 失败，不要强行覆盖整个文件。先看失败位置：

```bash
git -C "$NEW_AMREX" apply --reject /tmp/eb_fvm_mlnodelinop.patch
```

然后人工检查 `.rej`，按语义合并。

### Step 3: 注册 build system

确认 CMake 包含：

```text
AMReX_MLEBNodeFVLaplacian.H
AMReX_MLEBNodeFVLaplacian.cpp
AMReX_MLEBNodeFVLap_K.H
AMReX_MLEBNodeFVLap_${D}D_K.H
```

检查：

```bash
rg -n "MLEBNodeFVLap" "$NEW_AMREX/Src/LinearSolvers/CMakeLists.txt" \
                          "$NEW_AMREX/Src/LinearSolvers/MLMG/Make.package"
```

应该能看到 CMake 和 GNUmake 都注册了 FVM 文件。

### Step 4: 复制测试目录

复制：

```bash
cp -a "$OLD_AMREX/Tests/LinearSolvers/NodeEB_Neumann_Mix"      "$NEW_AMREX/Tests/LinearSolvers/"
cp -a "$OLD_AMREX/Tests/LinearSolvers/NodeEB_HallRZ"           "$NEW_AMREX/Tests/LinearSolvers/"
cp -a "$OLD_AMREX/Tests/LinearSolvers/NodeEB_HallRZ_PICSmoke"  "$NEW_AMREX/Tests/LinearSolvers/"
```

清理编译产物后再提交或保存补丁。

### Step 5: 复制文档

```bash
cp "$OLD_AMREX/EB_FVM_CURRENT_USAGE_CN.md" "$NEW_AMREX/"
cp "$OLD_AMREX/HALLRZ_CURRENT_USAGE_CN.md" "$NEW_AMREX/"
```

如果本迁移手册已有更新，以新树版本为准。

## 5. 最小编译验证

### 5.1 HallRZ debug/regression driver

```bash
cd "$NEW_AMREX/Tests/LinearSolvers/NodeEB_HallRZ"
make -j4
```

成功后应生成：

```text
main2d.gnu.TEST.TPROF.MPI.ex
```

运行：

```bash
mpiexec -n 1 ./main2d.gnu.TEST.TPROF.MPI.ex inputs.hall_rz_mms
```

当前新树移植后的参考结果约为：

```text
Final Iter = 7
q_EB_diff_RZ ~= -7e-15
relL2_Vr ~= 3.55e-05
```

数值不要求逐位完全一致，但应满足：

```text
q_EB_diff_RZ ~ 1e-14 或更小
Final Iter <= 20
relL2_Vr 在同数量级
```

### 5.2 HallRZ PIC smoke driver

```bash
cd "$NEW_AMREX/Tests/LinearSolvers/NodeEB_HallRZ_PICSmoke"
make -j4
mpiexec -n 1 ./main2d.gnu.TEST.MPI.ex inputs.hall_rz_pic_smoke_minimal
```

当前参考行为：

```text
50 step slowly-varying source 正常
q_EB_diff_RZ = 0
nan_count = 0
inf_count = 0
iter 通常在 0-10
phi/E 范围随 source 平滑变化
```

### 5.3 Generic RZ EB-FVM regression

```bash
cd "$NEW_AMREX/Tests/LinearSolvers/NodeEB_Neumann_Mix"
make -j4
mpiexec -n 1 ./main2d.gnu.TEST.TPROF.MPI.ex inputs.rz_axis_cut_mixed_dnr
```

当前参考结果约为：

```text
Final Iter = 5
q_EB_diff = 0
relL2_Vr ~= 5.81e-05
```

## 6. 最小运行验收标准

移植后至少满足：

```text
NodeEB_HallRZ 编译通过
NodeEB_HallRZ_PICSmoke 编译通过
NodeEB_Neumann_Mix 编译通过
HallRZ MMS q_EB_diff_RZ ~ roundoff
PICSmoke 50 step 无 NaN/Inf
Generic RZ mixed D/N/R 能正常 solve
```

如果只做 AMReX 层移植，不要求立即编译 WarpX。

## 7. 常见冲突与处理方式

### 7.1 `AMReX_MLEBNodeFDLaplacian.H` 冲突

某些新版官方 AMReX 可能已经包含少量注释或 Doxygen 改动。若旧 patch 中只涉及：

```text
/// \ingroup amrex_eb
```

这类无关改动，可以不移植。

不要因为这类注释冲突覆盖官方文件。

### 7.2 `MLNodeLinOp` API 漂移

如果新版 AMReX 修改了 `MLNodeLinOp` 的接口，重点检查：

```text
setLevelBC
applyBC
buildMasks
prepareForSolve
restriction/interpolation 相关调用
```

迁移原则：

- 保持官方新增逻辑。
- 只把 EB-FVM 需要的 Neumann/Robin 数据和 mask 逻辑合进去。
- 不要整文件覆盖新版官方代码。

### 7.3 FVM 文件没有参与编译

症状：

```text
undefined reference to amrex::MLEBNodeFVLaplacian...
```

检查：

```bash
rg -n "MLEBNodeFVLap" "$NEW_AMREX/Src/LinearSolvers"
```

如果 CMake 或 `Make.package` 没注册，补第 4.3 节内容。

### 7.4 RZ Hall coarse correction 失败

HallRZ 必须使用：

```text
hall_use_analytic_coarse_geom = 1
```

并在每个 aligned MG level 调用：

```text
setEBNodalGeometry(amrlev, mglev, mf)
```

若某个 coarse level 上 `lob/hib/out` 不再位于 cell face，应停止继续 coarse，不要用 generic coarsen 强行生成 Hall coarse geometry。

### 7.5 多 box EB flux 不闭合

必须检查：

```text
q_EB_total_RZ
q_EB_added_RZ
q_EB_diff_RZ
```

如果 single-box 闭合而 multi-box 不闭合，通常是 EB flux redistribution 跨 FAB / ghost / owner 累加口径问题。

当前移植版本已经包含修复后的 owner/ghost accumulation 逻辑。若未来重构导致回归，优先查：

```text
applyInhomogNeumannTerm
EB flux redistribution target accumulation
owner node q_EB_added sum
```

## 8. 不应移植或不应默认启用的内容

以下内容不要作为默认生产路径：

```text
periodic bottom solver experimental diagnostics
raw/owner/folded 高频日志
mass map / pmap 大文件输出
one-off projection experiments
```

periodic FV path 目前仍应标注为 experimental。

EB Robin 目前也不属于 Stage 1 已完成能力，不要和 EB Neumann 混在一起迁移成默认功能。

## 9. 移植完成后的清理

删除测试编译产物：

```bash
rm -rf \
  "$NEW_AMREX/Tests/LinearSolvers/NodeEB_HallRZ/tmp_build_dir" \
  "$NEW_AMREX/Tests/LinearSolvers/NodeEB_HallRZ/main2d.gnu.TEST.TPROF.MPI.ex" \
  "$NEW_AMREX/Tests/LinearSolvers/NodeEB_HallRZ_PICSmoke/tmp_build_dir" \
  "$NEW_AMREX/Tests/LinearSolvers/NodeEB_HallRZ_PICSmoke/main2d.gnu.TEST.MPI.ex" \
  "$NEW_AMREX/Tests/LinearSolvers/NodeEB_Neumann_Mix/tmp_build_dir" \
  "$NEW_AMREX/Tests/LinearSolvers/NodeEB_Neumann_Mix/main2d.gnu.TEST.TPROF.MPI.ex"
```

查看最终状态：

```bash
git -C "$NEW_AMREX" status --short -- Src/LinearSolvers Tests/LinearSolvers '*.md'
```

预期包括：

- `Src/LinearSolvers` 下 7 个已有文件修改。
- `AMReX_MLEBNodeFV...` 6 个新增文件。
- 3 个测试目录新增。
- 2-3 个说明文档新增。

## 10. 当前新树已验证状态

本次在：

```text
/home/shuliu/work/warpx_202604/AMReX
```

已完成：

```text
NodeEB_HallRZ 编译通过
NodeEB_HallRZ_PICSmoke 编译通过
NodeEB_Neumann_Mix 编译通过
HallRZ MMS runtime 通过
PICSmoke 50-step runtime 通过
Generic RZ mixed D/N/R runtime 通过
```

代表当前 AMReX 层迁移已经可作为后续 WarpX HallRZ 接入基础。

