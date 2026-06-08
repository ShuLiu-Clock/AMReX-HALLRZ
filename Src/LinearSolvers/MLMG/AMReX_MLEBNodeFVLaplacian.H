#ifndef AMREX_MLEBNODEFVLAPLACIAN_H_
#define AMREX_MLEBNODEFVLAPLACIAN_H_
#include <AMReX_Config.H>

#include <AMReX_Array.H>
#ifdef AMREX_USE_EB
#include <AMReX_EBFabFactory.H>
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
