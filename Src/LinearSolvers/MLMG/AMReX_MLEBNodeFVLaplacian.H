#ifndef AMREX_MLEBNODEFVLAPLACIAN_H_
#define AMREX_MLEBNODEFVLAPLACIAN_H_
#include <AMReX_Config.H>

#include <AMReX_Array.H>
#ifdef AMREX_USE_EB
#include <AMReX_EBFabFactory.H>
#include <AMReX_GpuContainers.H>
#endif
#include <AMReX_MLNodeLinOp.H>

#include <limits>

namespace amrex
{

    // Although the class has EB in the name, it works for non-EB build too.
    //
    // del dot (sigma grad phi) = rhs, for non-RZ
    // where phi and rhs are nodal multifab, and sigma is a tensor constant
    // with only diagonal components. Physical domain face Neumann/Robin data
    // inherited from MLNodeLinOp use positive coordinate derivatives on both
    // low and high faces. Legacy EB covered-node treatment uses Dirichlet
    // data; EB-FVM cut-cell boundary fluxes can be Neumann, Dirichlet, or
    // Robin through a*phi + b*dphi/dn = f with n from fluid to covered region.
    //
    // del dot (sigma grad phi) - alpha/r^2 phi = rhs, for RZ where alpha is a
    // scalar constant that is zero by default.
    //
    // New feature: for non-RZ, sigma can also be a single-component
    // cell-centered multifab.

    class MLEBNodeFVLaplacian
        : public MLNodeLinOp
    {
    public:
        MLEBNodeFVLaplacian() = default;

#ifdef AMREX_USE_EB
        MLEBNodeFVLaplacian(const Vector<Geometry> &a_geom,
                            const Vector<BoxArray> &a_grids,
                            const Vector<DistributionMapping> &a_dmap,
                            const LPInfo &a_info,
                            const Vector<EBFArrayBoxFactory const *> &a_factory);
#endif

        MLEBNodeFVLaplacian(const Vector<Geometry> &a_geom,
                            const Vector<BoxArray> &a_grids,
                            const Vector<DistributionMapping> &a_dmap,
                            const LPInfo &a_info);

        ~MLEBNodeFVLaplacian() override = default;

        MLEBNodeFVLaplacian(const MLEBNodeFVLaplacian &) = delete;
        MLEBNodeFVLaplacian(MLEBNodeFVLaplacian &&) = delete;
        MLEBNodeFVLaplacian &operator=(const MLEBNodeFVLaplacian &) = delete;
        MLEBNodeFVLaplacian &operator=(MLEBNodeFVLaplacian &&) = delete;

        void setSigma(Array<Real, AMREX_SPACEDIM> const &a_sigma) noexcept;

        void setSigma(int amrlev, MultiFab const &a_sigma);

        void setRZ(bool flag);

        void setAlpha(Real a_alpha);

#ifdef AMREX_USE_EB

        // Phi on EB for the legacy covered-node Dirichlet path.
        void setEBDirichlet(Real a_phi_eb);
        // EB inhomogeneous Neumann data on cut cells.
        // Sign convention:
        // n is defined from computational region to covered region.
        // Pass physical gn directly, i.e., dphi/dn = eb_gn_cc.
        // Input is cell-centered and only meaningful for cut cells.
        void setEBInhomogNeumann (int amrlev, MultiFab const& eb_gn_cc);
        // Unified EB-FVM boundary data on cut cells.  Here n is the EB normal
        // from computational fluid region to covered region, not a coordinate
        // face normal and not the MLNodeLinOp physical-face convention.
        // Data are stored internally as a*phi + b*dphi/dn = f.
        void setEBFVMRobin (int amrlev, MultiFab const& a_cc,
                            MultiFab const& b_cc, MultiFab const& f_cc);
        void setEBFVMDirichlet (int amrlev, MultiFab const& phi_eb_cc);
        // User-provided nodal EB geometry:
        // 2D: comp 0: V_i, comp 1: A_xm, comp 2: A_xp, comp 3: A_ym, comp 4: A_yp, comp 5: A_eb.
        // 3D: comp 0: V_i, comp 1: A_xm, comp 2: A_xp, comp 3: A_ym, comp 4: A_yp,
        //     comp 5: A_zm, comp 6: A_zp, comp 7: A_eb.
        // All quantities are physical measures (volume/area/length), not fractions.
        // In RZ EB-FVM, pass planar (r,z) measures.  The solver applies
        // RZ r factors to volume, open-face, and EB-face measures.
        void setEBNodalGeometry (int amrlev, int mglev, MultiFab const& eb_node_geom);
        void clearEBFVMBC (int amrlev);
        [[nodiscard]] bool hasEBFVMBC () const noexcept;
        void clearEBInhomogNeumann (int amrlev);
        [[nodiscard]] bool hasEBInhomogNeumann () const noexcept;
        // EB inhomogeneous Neumann flux-length modes (2D):
        // 0: legacy avg metric, 1: normal-based metric (recommended), 2: raw bndry-area.
        void setEBInhomogNeumannLengthMode (int mode) noexcept;
        // Legacy scale applied to the EB face measure used by unified EB-FVM records.
        void setEBInhomogNeumannFluxScale (Real s) noexcept;
        // Backward-compatible no-op. EB-FVM flux balance diagnostics are now
        // owned by test drivers, not solver runtime state.
        void setEBInhomogNeumannDiagnostics (bool f) noexcept;
        // Diagnostic helper: apply all currently configured inhomogeneous
        // Neumann/Robin RHS terms to a supplied rhs MultiFab.
        // This is intended for test diagnostics only.
        void diagnosticApplyInhomogNeumannTerm (int amrlev, MultiFab& rhs) const {
            applyInhomogNeumannTerm(amrlev, rhs);
        }

        [[nodiscard]] iMultiFab const* diagnosticGetDirichletMask (int amrlev, int mglev) const noexcept {
            return m_dirichlet_mask[amrlev][mglev].get();
        }
        [[nodiscard]] MultiFab const* diagnosticGetEBFVMNodalGeometry
            (int amrlev, int mglev) const noexcept
        {
            if (amrlev < 0 || amrlev >= static_cast<int>(m_eb_node_geom.size()) ||
                mglev < 0 ||
                mglev >= static_cast<int>(m_eb_node_geom[amrlev].size()))
            {
                return nullptr;
            }
            return m_eb_node_geom[amrlev][mglev].get();
        }
        [[nodiscard]] MultiFab const* diagnosticGetEBFVMOpRecords
            (int amrlev, int mglev) const noexcept
        {
            if (amrlev < 0 || amrlev >= static_cast<int>(m_eb_fvm_op_records.size()) ||
                mglev < 0 ||
                mglev >= static_cast<int>(m_eb_fvm_op_records[amrlev].size()))
            {
                return nullptr;
            }
            return m_eb_fvm_op_records[amrlev][mglev].get();
        }
        [[nodiscard]] MultiFab const* diagnosticGetEBFVMFluxRecords
            (int amrlev, int mglev) const noexcept
        {
            if (amrlev < 0 || amrlev >= static_cast<int>(m_eb_flux_records.size()) ||
                mglev < 0 ||
                mglev >= static_cast<int>(m_eb_flux_records[amrlev].size()))
            {
                return nullptr;
            }
            return m_eb_flux_records[amrlev][mglev].get();
        }
        [[nodiscard]] MultiFab const* diagnosticGetRobinBCDataMG
            (int amrlev, int mglev) const noexcept
        {
            if (amrlev < 0 || amrlev >= static_cast<int>(m_robin_bcval_mg.size()) ||
                mglev < 0 ||
                mglev >= static_cast<int>(m_robin_bcval_mg[amrlev].size()))
            {
                return nullptr;
            }
            return m_robin_bcval_mg[amrlev][mglev].get();
        }
        [[nodiscard]] iMultiFab const* diagnosticGetRobinActiveMask
            (int amrlev, int mglev) const noexcept
        {
            if (amrlev < 0 || amrlev >= static_cast<int>(m_robin_active_mask.size()) ||
                mglev < 0 ||
                mglev >= static_cast<int>(m_robin_active_mask[amrlev].size()))
            {
                return nullptr;
            }
            return m_robin_active_mask[amrlev][mglev].get();
        }
        [[nodiscard]] GpuArray<Real, AMREX_SPACEDIM> diagnosticGetSigma () const noexcept {
            return m_sigma;
        }
        [[nodiscard]] Real diagnosticGetRZAlpha () const noexcept {
            return m_rz_alpha;
        }
        [[nodiscard]] bool diagnosticIsRZ () const noexcept {
            return m_rz != 0;
        }
        // Redistribution mode for EB Neumann flux to nodal rhs:
        // 0: bilinear corner weights; 1: constrained least-squares (default).
        // 2: compatibility mode for 3D geometry-weighted redistribution; in 2D
        //    this follows the constrained path.
        void setEBInhomogNeumannRedistributionMode (int mode) noexcept;
        // Backward-compatible no-op. EB-FVM is enabled in RZ whenever
        // useEBFVM(...) is true.
        void setEBFVMAllowRZ (bool allow_rz) noexcept;
        // Backward-compatible no-op. EB-FVM is selected by an EB factory plus
        // user-provided nodal geometry; EB BC records are optional closure data.
        void setEBFVMForce (bool force_fvm) noexcept;
        // Compatibility setter.  Only metric_mode=1 is supported in production.
        void setEBFVMRZMetricMode (int metric_mode) noexcept;
        // Compatibility setter.  Only planar geometry (weighted=false) is
        // supported in production.
        void setEBFVMRZGeomWeighted (bool weighted) noexcept;
        // Backward-compatible no-op. Production RZ EB-FVM uses strict planar
        // geometry and no solver-side diagnostic branch.
        void setEBFVMRZDiagnostics (bool f) noexcept;
        //
        template <typename F>
        std::enable_if_t<IsCallableR<Real, F, AMREX_D_DECL(Real, Real, Real)>::value>
        setEBDirichlet(F const &f);

        void define(const Vector<Geometry> &a_geom,
                    const Vector<BoxArray> &a_grids,
                    const Vector<DistributionMapping> &a_dmap,
                    const LPInfo &a_info,
                    const Vector<EBFArrayBoxFactory const *> &a_factory);

        [[nodiscard]] std::unique_ptr<FabFactory<FArrayBox>> makeFactory(int amrlev, int mglev) const final;

        [[nodiscard]] bool scaleRHS(int amrlev, MultiFab *rhs) const final;

        void coarsenEBNodalGeometry (int amrlev, int fmglev, int cmglev);
        void coarsenEBBoundaryData (int amrlev, int fmglev, int cmglev);
        void buildEBFVMFluxRecords (int amrlev, int mglev);

#endif

        void applyInhomogNeumannTerm (int amrlev, MultiFab& rhs) const override;

        void define(const Vector<Geometry> &a_geom,
                    const Vector<BoxArray> &a_grids,
                    const Vector<DistributionMapping> &a_dmap,
                    const LPInfo &a_info);

        [[nodiscard]] std::string name() const override { return std::string("MLEBNodeFVLaplacian"); }

        void restriction(int amrlev, int cmglev, MultiFab &crse, MultiFab &fine) const final;
        void interpolation(int amrlev, int fmglev, MultiFab &fine, const MultiFab &crse) const final;

        [[nodiscard]] bool needsUpdate() const override
        {
            return (m_needs_update || MLNodeLinOp::needsUpdate());
        }
        [[nodiscard]] BottomSolver getDefaultBottomSolver () const override;
        void update() override;

        void prepareForSolve() final;
        void Fapply(int amrlev, int mglev, MultiFab &out, const MultiFab &in) const final;
        void Fsmooth(int amrlev, int mglev, MultiFab &sol, const MultiFab &rhs) const final;
        void normalize(int amrlev, int mglev, MultiFab &mf) const final;

        void fixUpResidualMask(int amrlev, iMultiFab &resmsk) final;

        [[nodiscard]] bool isSingular (int amrlev) const final
        { return MLNodeLinOp::isSingular(amrlev); }
        [[nodiscard]] bool isBottomSingular () const final
        { return MLNodeLinOp::isBottomSingular(); }

        void compGrad(int amrlev, const Array<MultiFab *, AMREX_SPACEDIM> &grad,
                      MultiFab &sol, Location /*loc*/) const override;

#if defined(AMREX_USE_HYPRE) && (AMREX_SPACEDIM > 1)
        void fillIJMatrix(MFIter const &mfi,
                          Array4<HypreNodeLap::AtomicInt const> const &gid,
                          Array4<int const> const &lid,
                          HypreNodeLap::Int *ncols,
                          HypreNodeLap::Int *cols,
                          Real *mat) const override;

        void fillRHS(MFIter const &mfi,
                     Array4<int const> const &lid,
                     Real *rhs,
                     Array4<Real const> const &bfab) const override;
#endif

        void postSolve(Vector<MultiFab *> const &sol) const override;

    private:
        GpuArray<Real, AMREX_SPACEDIM> m_sigma{{AMREX_D_DECL(1_rt, 1_rt, 1_rt)}};
        Vector<Vector<std::unique_ptr<MultiFab>>> m_sigma_mf;
        bool m_has_sigma_mf = false;
        bool m_needs_update = true;
        Real m_s_phi_eb = std::numeric_limits<Real>::lowest();
        Vector<MultiFab> m_phi_eb;
        Real m_rz_alpha = 0._rt;
#ifdef AMREX_USE_EB
        Vector<std::unique_ptr<MultiFab>> m_eb_inhomog_neumann_cc;
        Vector<int> m_has_eb_inhomog_neumann;
        // Cell-centered unified EB-FVM BC data on each [amrlev][mglev].
        // Components are 0:a, 1:b, 2:f in a*phi + b*dphi/dn = f. Here n is
        // the EB fluid-to-covered normal, not the physical domain face
        // coordinate-positive derivative convention.
        Vector<Vector<std::unique_ptr<MultiFab>>> m_eb_bc_cc;
        Vector<Vector<int>> m_eb_bc_user_provided;
        // Cell-centered EB boundary flux records on each [amrlev][mglev].
        // 2D layout: tau[0:3], MJ0, MG, active_count.
        Vector<Vector<std::unique_ptr<MultiFab>>> m_eb_flux_records;
        // Geometry-dependent part of the EB flux record.  2D layout:
        // tau[0:3], M*sigma, normal distance d, active_count.
        Vector<Vector<std::unique_ptr<MultiFab>>> m_eb_flux_geom_records;
        // Nodal open-face operator coefficients for EB-FVM.  2D layout:
        // xm, xp, ym, yp conductance coefficients in the active operator units.
        Vector<Vector<std::unique_ptr<MultiFab>>> m_eb_fvm_op_records;
        // Nodal EB geometry cache on each [amrlev][mglev].
        // Layout follows setEBNodalGeometry comment above.
        Vector<Vector<std::unique_ptr<MultiFab>>> m_eb_node_geom;
        // True for levels explicitly set via setEBNodalGeometry.  Those levels
        // must not be replaced by generic geometry coarsening.
        Vector<Vector<int>> m_eb_node_geom_user_provided;

    public:
        struct EBFVMAggregationStats {
            Real min_theta = Real(0.0);
            Real min_chi = Real(0.0);
            Real min_diag = Real(0.0);
            Real max_diag = Real(0.0);
            Long active_count = 0;
            Long healthy_count = 0;
            Long sliver_count = 0;
            Long dirichlet_count = 0;
            Long covered_count = 0;
            Long theta_lt_0p5_count = 0;
            Long theta_lt_0p1_count = 0;
            Long theta_lt_1e_2_count = 0;
            Long theta_lt_1e_3_count = 0;
            Long chi_lt_0p5_count = 0;
            Long chi_lt_0p1_count = 0;
            Long chi_lt_1e_2_count = 0;
            Long active_chi_lt_0p5_count = 0;
            Long active_chi_lt_0p1_count = 0;
            Long active_chi_lt_1e_2_count = 0;
            Long orphan_sliver_count = 0;
            Long illegal_master_count = 0;
            Real max_e_one_error = Real(0.0);
        };

        struct EBFVMGalerkinTailStats {
            int cache_backend = 0; // 0: none, 1: dense Schur, 2: sparse local stencil
            Long active_count = 0;
            Long master_count = 0;
            Long member_count = 0;
            Long duplicate_count = 0;
            Long inactive_count = 0;
            Long aggregate_count = 0;
            Long split_component_count = 0;
            Long illegal_count = 0;
            Long eb_touch_count = 0;
            Long phys_bndry_touch_count = 0;
            Long min_aggregate_size = std::numeric_limits<Long>::max();
            Long max_aggregate_size = 0;
            Real max_p_one_error = Real(0.0);
            Long nlev = 0;
            Long nf = 0;
            Long nc = 0;
            Long nnz_s = 0;
            Long nnz_h = 0;
            Long estimated_bytes = 0;
            Real cache_build_seconds = Real(0.0);
            int bottom_iterations = -1;
            Real bottom_relative_residual = Real(-1.0);
        };

    private:
        struct EBFVMGalerkinTailNode {
            int i = 0;
            int j = 0;
            int k = 0;
        };

        struct EBFVMGalerkinTailCSR {
            Vector<Long> offsets;
            Vector<Long> cols;
            Vector<Real> vals;
            Gpu::DeviceVector<Long> d_offsets;
            Gpu::DeviceVector<Long> d_cols;
            Gpu::DeviceVector<Real> d_vals;

            void clear () {
                offsets.clear();
                cols.clear();
                vals.clear();
                d_offsets.clear();
                d_cols.clear();
                d_vals.clear();
            }

            [[nodiscard]] Long nnz () const noexcept {
                return static_cast<Long>(vals.size());
            }

            [[nodiscard]] Long nrow () const noexcept {
                return offsets.empty() ? Long(0) : static_cast<Long>(offsets.size())-1;
            }

            [[nodiscard]] Long estimatedBytes () const noexcept {
                return static_cast<Long>(offsets.size()+cols.size())*
                    static_cast<Long>(sizeof(Long)) +
                    static_cast<Long>(vals.size())*static_cast<Long>(sizeof(Real));
            }

            void copyToDevice () {
                d_offsets.resize(offsets.size());
                d_cols.resize(cols.size());
                d_vals.resize(vals.size());
                if (!offsets.empty()) {
                    Gpu::copy(Gpu::hostToDevice, offsets.begin(), offsets.end(),
                              d_offsets.begin());
                }
                if (!cols.empty()) {
                    Gpu::copy(Gpu::hostToDevice, cols.begin(), cols.end(),
                              d_cols.begin());
                }
                if (!vals.empty()) {
                    Gpu::copy(Gpu::hostToDevice, vals.begin(), vals.end(),
                              d_vals.begin());
                }
            }
        };

        struct EBFVMGalerkinTailDenseCache {
            bool valid = false;
            Long nlev = 0;
            Long nf = 0;
            Long nc = 0;
            Long nnz_s = 0;
            Long nnz_h = 0;
            Real build_seconds = Real(0.0);
            Vector<EBFVMGalerkinTailNode> level_nodes;
            Vector<Long> f_dofs;
            Vector<Long> c_dofs;
            Vector<Real> aff_lu;
            Vector<Long> aff_pivots;
            Vector<Real> aff;
            Vector<Real> acf;
            Vector<Real> h;
            Vector<Real> s;
            Vector<Real> s_lu;
            Vector<Long> s_pivots;
            mutable Gpu::DeviceVector<Real> d_s;
            mutable Gpu::DeviceVector<Real> d_h;
            mutable Gpu::DeviceVector<Real> d_xc;
            mutable Gpu::DeviceVector<Real> d_yc;
            mutable Gpu::DeviceVector<Real> d_rf;
            mutable Gpu::DeviceVector<Real> d_rc;
            mutable Gpu::DeviceVector<Real> d_gf;
            mutable Gpu::DeviceVector<Real> d_ef;

            void clear () {
                valid = false;
                nlev = nf = nc = nnz_s = nnz_h = 0;
                build_seconds = Real(0.0);
                level_nodes.clear();
                f_dofs.clear();
                c_dofs.clear();
                aff_lu.clear();
                aff_pivots.clear();
                aff.clear();
                acf.clear();
                h.clear();
                s.clear();
                s_lu.clear();
                s_pivots.clear();
                d_s.clear();
                d_h.clear();
                d_xc.clear();
                d_yc.clear();
                d_rf.clear();
                d_rc.clear();
                d_gf.clear();
                d_ef.clear();
            }
        };

        struct EBFVMGalerkinTailSparseCache {
            bool valid = false;
            Long nlev = 0;
            Long nf = 0;
            Long nc = 0;
            Long nnz_s = 0;
            Long nnz_h = 0;
            Long estimated_bytes = 0;
            Real build_seconds = Real(0.0);
            int last_bottom_iterations = -1;
            Real last_bottom_relative_residual = Real(-1.0);
            Vector<EBFVMGalerkinTailNode> level_nodes;
            Vector<Long> f_dofs;
            Vector<Long> c_dofs;
            Vector<Real> aff_lu;
            Vector<Long> aff_pivots;
            EBFVMGalerkinTailCSR aff;
            EBFVMGalerkinTailCSR afc;
            EBFVMGalerkinTailCSR acf;
            EBFVMGalerkinTailCSR acc;
            EBFVMGalerkinTailCSR h_rows;
            EBFVMGalerkinTailCSR h_cols;
            EBFVMGalerkinTailCSR s;
            Vector<Real> s_lu;
            Vector<Long> s_pivots;
            mutable Gpu::DeviceVector<Real> d_xc;
            mutable Gpu::DeviceVector<Real> d_yc;
            mutable Gpu::DeviceVector<Real> d_rf;
            mutable Gpu::DeviceVector<Real> d_rc;
            mutable Gpu::DeviceVector<Real> d_gf;
            mutable Gpu::DeviceVector<Real> d_ef;
            mutable Long diagnostic_fold_calls = 0;
            mutable Long diagnostic_expand_calls = 0;
            mutable Long diagnostic_apply_calls = 0;
            mutable Long diagnostic_direct_solve_calls = 0;
            mutable Real diagnostic_last_direct_relres = Real(-1.0);

            void clear () {
                valid = false;
                nlev = nf = nc = nnz_s = nnz_h = estimated_bytes = 0;
                build_seconds = Real(0.0);
                last_bottom_iterations = -1;
                last_bottom_relative_residual = Real(-1.0);
                level_nodes.clear();
                f_dofs.clear();
                c_dofs.clear();
                aff_lu.clear();
                aff_pivots.clear();
                aff.clear();
                afc.clear();
                acf.clear();
                acc.clear();
                h_rows.clear();
                h_cols.clear();
                s.clear();
                s_lu.clear();
                s_pivots.clear();
                d_xc.clear();
                d_yc.clear();
                d_rf.clear();
                d_rc.clear();
                d_gf.clear();
                d_ef.clear();
                diagnostic_fold_calls = 0;
                diagnostic_expand_calls = 0;
                diagnostic_apply_calls = 0;
                diagnostic_direct_solve_calls = 0;
                diagnostic_last_direct_relres = Real(-1.0);
            }
        };

        bool m_eb_fvm_rz_aggregation_enabled = true;
        int m_eb_fvm_rz_aggregation_mode = 1; // 0: bottom-only, 1: all eligible MG levels
        Real m_eb_fvm_rz_aggregation_theta_target = Real(0.57);
        Real m_eb_fvm_rz_aggregation_geom_trigger_tau = Real(1.e-2);
        Real m_eb_fvm_rz_aggregation_geom_guard_tau = Real(1.e-3);
        int m_eb_fvm_rz_aggregation_max_hops = 4;
        int m_eb_fvm_rz_aggregation_verbose = 0;
        Long m_eb_fvm_rz_aggregation_max_level_active_count = 5000;
        Long m_eb_fvm_rz_aggregation_max_sliver_count = 64;
        int m_eb_fvm_rz_aggregated_bottom_amrlev = -1;
        int m_eb_fvm_rz_aggregated_bottom_mglev = -1;
        bool m_eb_fvm_rz_aggregated_bottom_valid = false;
        Vector<Vector<int>> m_eb_fvm_agg_level_valid;
        Vector<Vector<std::unique_ptr<iMultiFab>>> m_eb_fvm_agg_class;
        Vector<Vector<std::unique_ptr<iMultiFab>>> m_eb_fvm_agg_master;
        mutable Vector<Vector<std::unique_ptr<iMultiFab>>> m_eb_fvm_agg_owner_mask;
        mutable Vector<Vector<std::unique_ptr<MultiFab>>> m_eb_fvm_agg_apply_in_full;
        mutable Vector<Vector<std::unique_ptr<MultiFab>>> m_eb_fvm_agg_apply_out_full;
        mutable Vector<Vector<std::unique_ptr<MultiFab>>> m_eb_fvm_agg_fold_sliver_inc;
        bool m_eb_fvm_rz_galerkin_tail_enabled = false;
        int m_eb_fvm_rz_galerkin_tail_production = 0;
        int m_eb_fvm_rz_galerkin_tail_direct_bottom = 0;
        int m_eb_fvm_rz_galerkin_tail_vcycle_bottom = 0;
        int m_eb_fvm_rz_galerkin_tail_backend = 1; // 0: dense_schur, 1: sparse_local
        int m_eb_fvm_rz_galerkin_tail_verbose = 0;
        int m_eb_fvm_rz_galerkin_tail_tile_size = 2;
        int m_eb_fvm_rz_galerkin_tail_restriction_mode = 1; // 0: weighted Galerkin, 1: sampled core rows
        Long m_eb_fvm_rz_galerkin_tail_max_dof = 2000;
        int m_eb_fvm_rz_galerkin_tail_boundary_width = 1;
        int m_eb_fvm_rz_galerkin_tail_protect_eb = 1;
        int m_eb_fvm_rz_galerkin_tail_protect_sliver = 1;
        Real m_eb_fvm_rz_galerkin_tail_sliver_theta = Real(1.e-2);
        Real m_eb_fvm_rz_galerkin_tail_damping = Real(1.0);
        int m_eb_fvm_rz_galerkin_tail_amrlev = -1;
        int m_eb_fvm_rz_galerkin_tail_mglev = -1;
        bool m_eb_fvm_rz_galerkin_tail_valid = false;
        std::unique_ptr<iMultiFab> m_eb_fvm_tail_class;
        std::unique_ptr<iMultiFab> m_eb_fvm_tail_master;
        std::unique_ptr<iMultiFab> m_eb_fvm_tail_agg_size;
        std::unique_ptr<iMultiFab> m_eb_fvm_tail_index;
        mutable std::unique_ptr<iMultiFab> m_eb_fvm_tail_owner_mask;
        mutable std::unique_ptr<MultiFab> m_eb_fvm_tail_level_weight_mask;
        mutable std::unique_ptr<MultiFab> m_eb_fvm_tail_apply_in_eff;
        mutable std::unique_ptr<MultiFab> m_eb_fvm_tail_apply_out_eff;
        mutable std::unique_ptr<MultiFab> m_eb_fvm_tail_fold_inc;
        mutable EBFVMGalerkinTailDenseCache m_eb_fvm_tail_dense_cache;
        mutable EBFVMGalerkinTailSparseCache m_eb_fvm_tail_sparse_cache;
        int m_eb_inhomog_neumann_length_mode = 1;
        Real m_eb_inhomog_neumann_flux_scale = Real(1.0);
        int m_eb_inhomog_neumann_redist_mode = 1;
#endif

        void update_sigma();
        [[nodiscard]] bool supportRobinBC () const noexcept override { return true; }

        [[nodiscard]] bool supportInhomogNeumannBC () const noexcept override { return true; }

        void applyPhysInhomNeumannRHS (int amrlev, MultiFab& rhs) const;
        void applyRobinConstantRHS (int amrlev, MultiFab& rhs) const;
#ifdef AMREX_USE_EB
        void applyEBInhomNeumannRHS (int amrlev, MultiFab& rhs) const;
        void refreshEBFVMData ();
        MultiFab& defineEBFVMBCData (int amrlev);
        MultiFab& defineEBFVMFluxGeomRecords (int amrlev, int mglev);
        MultiFab& defineEBFVMFluxRecords (int amrlev, int mglev);
        MultiFab& defineEBFVMOpRecords (int amrlev, int mglev);
        void buildEBFVMFluxGeomRecords (int amrlev, int mglev);
        void buildEBFVMOpRecords (int amrlev, int mglev);
        void clearEBFVMOpRecords (int amrlev) noexcept;
        void clearEBFVMFluxGeomRecords (int amrlev) noexcept;
        void clearEBFVMFluxRecords (int amrlev) noexcept;
        void clearEBFVMAggregation () noexcept;
        void readEBFVMAggregationParameters ();
        void clearEBFVMGalerkinTail () noexcept;
        void readEBFVMGalerkinTailParameters ();
        [[nodiscard]] bool isAggregatedLevel (int amrlev, int mglev) const noexcept;
        [[nodiscard]] bool isAggregatedBottom (int amrlev, int mglev) const noexcept;
        [[nodiscard]] bool isGalerkinTailBottom (int amrlev, int mglev) const noexcept;
        [[nodiscard]] bool buildEBFVMGalerkinTailDenseCache ();
        [[nodiscard]] bool buildEBFVMGalerkinTailSparseCache ();
        void FapplyGalerkinTailDenseBottom (MultiFab& out, MultiFab const& in) const;
        [[nodiscard]] bool solveGalerkinTailDenseBottom (MultiFab& sol,
                                                         MultiFab const& rhs) const;
        void foldGalerkinTailDenseBottom (MultiFab& dst, MultiFab const& src) const;
        void expandGalerkinTailDenseBottom (MultiFab& dst, MultiFab const& src) const;

    public:
        // CUDA extended device lambdas cannot be enclosed by private/protected
        // member functions under nvcc.  These helpers are still implementation
        // details and should not be called by external solver users.
        [[nodiscard]] EBFVMAggregationStats analyzeEBFVMAggregationLevel
            (int amrlev, int mglev, bool build_relation);
        [[nodiscard]] EBFVMAggregationStats summarizeEBFVMAggregationLevel
            (int amrlev, int mglev) const;
        [[nodiscard]] EBFVMGalerkinTailStats summarizeEBFVMGalerkinTailBottom () const;
        void buildEBFVMGalerkinTailBottom ();
        [[nodiscard]] bool diagnosticIsEBFVMAggregatedLevel
            (int amrlev, int mglev) const noexcept
        { return isAggregatedLevel(amrlev, mglev); }
        [[nodiscard]] iMultiFab const* diagnosticGetEBFVMAggregationClass
            (int amrlev, int mglev) const noexcept
        {
            if (amrlev < 0 || amrlev >= static_cast<int>(m_eb_fvm_agg_class.size()) ||
                mglev < 0 ||
                mglev >= static_cast<int>(m_eb_fvm_agg_class[amrlev].size()))
            {
                return nullptr;
            }
            return m_eb_fvm_agg_class[amrlev][mglev].get();
        }
        [[nodiscard]] iMultiFab const* diagnosticGetEBFVMAggregationMaster
            (int amrlev, int mglev) const noexcept
        {
            if (amrlev < 0 || amrlev >= static_cast<int>(m_eb_fvm_agg_master.size()) ||
                mglev < 0 ||
                mglev >= static_cast<int>(m_eb_fvm_agg_master[amrlev].size()))
            {
                return nullptr;
            }
            return m_eb_fvm_agg_master[amrlev][mglev].get();
        }
        void applyEBFVMAggregationBottomDotMask ();
        void applyEBFVMGalerkinTailBottomDotMask ();
        void foldAggregatedLevel (int amrlev, int mglev, MultiFab& dst,
                                  MultiFab const& src) const;
        void foldAggregatedBottom (MultiFab& dst, MultiFab const& src) const;
        void expandAggregatedLevel (int amrlev, int mglev, MultiFab& dst,
                                    MultiFab const& src) const;
        void expandAggregatedBottom (MultiFab& dst, MultiFab const& src) const;
        [[nodiscard]] Real dotAggregatedLevel (int amrlev, int mglev,
                                               MultiFab const& x,
                                               MultiFab const& y,
                                               bool local) const;
        void expandGalerkinTailBottom (MultiFab& dst, MultiFab const& src) const;
        void foldGalerkinTailBottom (MultiFab& dst, MultiFab const& src) const;
        void maskGalerkinTailBottom (MultiFab& mf) const;
        [[nodiscard]] Real dotGalerkinTailExpandedBottom (MultiFab const& x,
                                                          MultiFab const& y,
                                                          bool local) const;
        void FapplyFull (int amrlev, int mglev, MultiFab& out, MultiFab const& in) const;
        void FapplyGalerkinTailSparseBottom (MultiFab& out, MultiFab const& in) const;
        void foldGalerkinTailSparseBottom (MultiFab& dst, MultiFab const& src) const;
        void expandGalerkinTailSparseBottom (MultiFab& dst, MultiFab const& src) const;
        [[nodiscard]] bool solveGalerkinTailSparseBottom (MultiFab& sol,
                                                          MultiFab const& rhs) const;
        void FapplyGalerkinTailBottom (int amrlev, int mglev, MultiFab& out,
                                       MultiFab const& in) const;
        void FapplyAggregatedLevel (int amrlev, int mglev, MultiFab& out,
                                    MultiFab const& in) const;
        void FapplyAggregatedBottom (int amrlev, int mglev, MultiFab& out,
                                     MultiFab const& in) const;
        void FsmoothAggregatedLevel (int amrlev, int mglev, MultiFab& sol,
                                     MultiFab const& rhs) const;
        void FsmoothAggregatedBottom (int amrlev, int mglev, MultiFab& sol,
                                      MultiFab const& rhs) const;

    private:
#endif
        [[nodiscard]] bool useEBFVM (int amrlev, int mglev) const noexcept;
    };

#ifdef AMREX_USE_EB

    template <typename F>
    std::enable_if_t<IsCallableR<Real, F, AMREX_D_DECL(Real, Real, Real)>::value>
    MLEBNodeFVLaplacian::setEBDirichlet(F const &f)
    {
        m_phi_eb.resize(m_num_amr_levels);
        for (int amrlev = 0; amrlev < m_num_amr_levels; ++amrlev)
        {
            auto const *factory = dynamic_cast<EBFArrayBoxFactory const *>(m_factory[amrlev][0].get());
            if (factory)
            {
                Geometry const &geom = m_geom[amrlev][0];
                auto const problo = geom.ProbLoArray();
                auto const cellsize = geom.CellSizeArray();
                if (m_phi_eb[amrlev].empty())
                {
                    m_phi_eb[amrlev].define(amrex::convert(m_grids[amrlev][0], IntVect(1)),
                                            m_dmap[amrlev][0], 1, 1);
                    m_phi_eb[amrlev].setVal(0.0);
                }
                auto const &flags = factory->getMultiEBCellFlagFab();
                auto const &levset = factory->getLevelSet();
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
                for (MFIter mfi(m_phi_eb[amrlev], TilingIfNotGPU()); mfi.isValid(); ++mfi)
                {
                    const Box &ndbx = mfi.growntilebox();
                    const auto &flag = flags[mfi];
                    if (flag.getType() != FabType::regular)
                    {
                        Array4<Real const> const lstarr = levset.const_array(mfi);
                        Array4<Real> const &phi = m_phi_eb[amrlev].array(mfi);
                        AMREX_HOST_DEVICE_FOR_3D(ndbx, i, j, k,
                                                 {
                                                     if (lstarr(i, j, k) >= Real(0.0))
                                                     {
                                                         phi(i, j, k) = f(AMREX_D_DECL(problo[0] + i * cellsize[0],
                                                                                       problo[1] + j * cellsize[1],
                                                                                       problo[2] + k * cellsize[2]));
                                                     }
                                                 });
                    }
                }
            }
        }
    }

#endif

}

#endif
