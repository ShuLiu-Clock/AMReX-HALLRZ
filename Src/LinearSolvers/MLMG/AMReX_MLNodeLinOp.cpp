
#include <AMReX_MLNodeLinOp.H>
#include <AMReX_MLNodeLinOp_K.H>
#include <AMReX_MLMG_K.H>
#include <AMReX_MultiFabUtil.H>

#ifdef AMREX_USE_EB
#include <AMReX_EBMultiFabUtil.H>
#endif

#ifdef AMREX_USE_OMP
#include <omp.h>
#endif

namespace amrex {

namespace {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int robin_coeff_comp (int face, int field) noexcept
{
    return 3*face + field;
}

}

MLNodeLinOp::MLNodeLinOp ()
{
    m_ixtype = IntVect::TheNodeVector();
}

void
MLNodeLinOp::define (const Vector<Geometry>& a_geom,
                     const Vector<BoxArray>& a_grids,
                     const Vector<DistributionMapping>& a_dmap,
                     const LPInfo& a_info,
                     const Vector<FabFactory<FArrayBox> const*>& a_factory,
                     int a_eb_limit_coarsening)
{
    bool eb_limit_coarsening;
    if (a_eb_limit_coarsening < 0) { // default
#if defined(AMREX_USE_HYPRE) && (AMREX_SPACEDIM > 1)
        eb_limit_coarsening = true;
#else
        eb_limit_coarsening = false;
#endif
    } else {
        eb_limit_coarsening = a_eb_limit_coarsening;
    }

    MLLinOp::define(a_geom, a_grids, a_dmap, a_info, a_factory, eb_limit_coarsening);

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!hasHiddenDimension(),
                                     "Nodal solver cannot have any hidden dimensions");

    m_dirichlet_mask.resize(m_num_amr_levels);
    for (int amrlev = 0; amrlev < m_num_amr_levels; ++amrlev) {
        m_dirichlet_mask[amrlev].resize(m_num_mg_levels[amrlev]);
        for (int mglev = 0; mglev < m_num_mg_levels[amrlev]; ++mglev)
        {
            m_dirichlet_mask[amrlev][mglev] = std::make_unique<iMultiFab>
                (amrex::convert(m_grids[amrlev][mglev],IntVect::TheNodeVector()),
                 m_dmap[amrlev][mglev], 1, 0);
            m_dirichlet_mask[amrlev][mglev]->setVal(0); // non-Dirichlet by default
        }
    }

    m_owner_mask_top = makeOwnerMask(m_grids[0][0],
                                      m_dmap[0][0],
                                      m_geom[0][0]);
    if (m_num_mg_levels[0] == 1) {
        m_owner_mask_bottom = std::make_unique<iMultiFab>(*m_owner_mask_top, amrex::make_alias, 0,
                                                          m_owner_mask_top->nComp());
    } else {
        m_owner_mask_bottom = makeOwnerMask(m_grids[0][m_num_mg_levels[0]-1],
                                             m_dmap[0][m_num_mg_levels[0]-1],
                                             m_geom[0][m_num_mg_levels[0]-1]);
    }

    m_cc_fine_mask.resize(m_num_amr_levels);
    m_nd_fine_mask.resize(m_num_amr_levels);
    m_has_fine_bndry.resize(m_num_amr_levels);
    for (int amrlev = 0; amrlev < m_num_amr_levels; ++amrlev)
    {
        if (amrlev < m_num_amr_levels-1)
        {
            m_nd_fine_mask[amrlev] = std::make_unique<iMultiFab>
                (amrex::convert(m_grids[amrlev][0],IntVect::TheNodeVector()),
                 m_dmap[amrlev][0], 1, 0);
            m_cc_fine_mask[amrlev] = std::make_unique<iMultiFab>
                (m_grids[amrlev][0], m_dmap[amrlev][0], 1, 1);
        } else {
            m_cc_fine_mask[amrlev] = std::make_unique<iMultiFab>
                (m_grids[amrlev][0], m_dmap[amrlev][0], 1, 1, MFInfo().SetAlloc(false));
        }
        m_has_fine_bndry[amrlev] = std::make_unique<LayoutData<int> >(m_grids[amrlev][0],
                                                                      m_dmap[amrlev][0]);
    }

    m_norm_fine_mask.resize(m_num_amr_levels-1);
    for (int amrlev = 0; amrlev < m_num_amr_levels-1; ++amrlev) {
        m_norm_fine_mask[amrlev] = std::make_unique<iMultiFab>
            (makeFineMask(amrex::convert(m_grids[amrlev][0], IntVect(1)), m_dmap[amrlev][0],
                          amrex::convert(m_grids[amrlev+1][0], IntVect(1)),
                          IntVect(m_amr_ref_ratio[amrlev]), 1, 0));
    }

    // Initialize BC data storage
    m_inhomog_neumann_bcval.resize(m_num_amr_levels);
    m_robin_bcval.resize(m_num_amr_levels);
    m_robin_bcval_mg.resize(m_num_amr_levels);
    m_robin_true_mask.resize(m_num_amr_levels);
    m_robin_active_mask.resize(m_num_amr_levels);
    for (int amrlev = 0; amrlev < m_num_amr_levels; ++amrlev) {
        m_robin_bcval_mg[amrlev].resize(m_num_mg_levels[amrlev]);
        m_robin_true_mask[amrlev].resize(m_num_mg_levels[amrlev]);
        m_robin_active_mask[amrlev].resize(m_num_mg_levels[amrlev]);
        for (int mglev = 0; mglev < m_num_mg_levels[amrlev]; ++mglev) {
            m_robin_true_mask[amrlev][mglev] = std::make_unique<iMultiFab>
                (amrex::convert(m_grids[amrlev][mglev], IntVect::TheNodeVector()),
                 m_dmap[amrlev][mglev], 2*AMREX_SPACEDIM, 0);
            m_robin_true_mask[amrlev][mglev]->setVal(0);
            m_robin_active_mask[amrlev][mglev] = std::make_unique<iMultiFab>
                (amrex::convert(m_grids[amrlev][mglev], IntVect::TheNodeVector()),
                 m_dmap[amrlev][mglev], 2*AMREX_SPACEDIM, 0);
            m_robin_active_mask[amrlev][mglev]->setVal(0);
        }
    }
    m_has_inhomog_neumann_lo.resize(m_num_amr_levels, Array<bool,AMREX_SPACEDIM>{false});
    m_has_inhomog_neumann_hi.resize(m_num_amr_levels, Array<bool,AMREX_SPACEDIM>{false});
    m_has_robin_lo.resize(m_num_amr_levels, Array<bool,AMREX_SPACEDIM>{false});
    m_has_robin_hi.resize(m_num_amr_levels, Array<bool,AMREX_SPACEDIM>{false});
}

void
MLNodeLinOp::prepareForSolve ()
{
    for (int amrlev = 0; amrlev < m_num_amr_levels-1; ++amrlev) {
        fixUpResidualMask(amrlev, *m_norm_fine_mask[amrlev]);
    }

    for (int amrlev = 0; amrlev < m_num_amr_levels; ++amrlev) {
        auto& rbc_mg = m_robin_bcval_mg[amrlev];
        for (auto& p : rbc_mg) { p.reset(); }

        if (m_robin_bcval[amrlev] == nullptr || !hasRobinBC()) { continue; }

        const int ncomp = m_robin_bcval[amrlev]->nComp();
        rbc_mg[0] = std::make_unique<MultiFab>
            (amrex::convert(m_grids[amrlev][0], IntVect(1)),
             m_dmap[amrlev][0], ncomp, 1);
        MultiFab::Copy(*rbc_mg[0], *m_robin_bcval[amrlev], 0, 0, ncomp, 1);
        rbc_mg[0]->FillBoundary(m_geom[amrlev][0].periodicity());

        for (int mglev = 1; mglev < m_num_mg_levels[amrlev]; ++mglev) {
            rbc_mg[mglev] = std::make_unique<MultiFab>
                (amrex::convert(m_grids[amrlev][mglev], IntVect(1)),
                 m_dmap[amrlev][mglev], ncomp, 1);
            rbc_mg[mglev]->setVal(0.0);

            // Robin data is only meaningful on physical boundary nodes.
            // Do face-wise injection from fine->coarse to avoid mixing with interior zeros
            // (average_down_nodal can dilute boundary a/b/f and destabilize coarse levels).
            IntVect ratio = m_geom[amrlev][mglev-1].Domain().length()
                / m_geom[amrlev][mglev].Domain().length();
            BoxArray ftmp_ba = amrex::refine(rbc_mg[mglev]->boxArray(), ratio);
            MultiFab ftmp(ftmp_ba, rbc_mg[mglev]->DistributionMap(), ncomp, 1);
            ftmp.setVal(0.0);
            ftmp.ParallelCopy(*rbc_mg[mglev-1], 0, 0, ncomp, 0, 1);
            ftmp.FillBoundary(m_geom[amrlev][mglev-1].periodicity());
            Box const nd_f = amrex::surroundingNodes(m_geom[amrlev][mglev-1].Domain());
            Box const nd_c = amrex::surroundingNodes(m_geom[amrlev][mglev].Domain());
            int const if0 = nd_f.smallEnd(0);
            int const jf0 = AMREX_D_PICK(0, nd_f.smallEnd(1), nd_f.smallEnd(1));
            int const kf0 = AMREX_D_PICK(0, 0, nd_f.smallEnd(2));
            int const ic0 = nd_c.smallEnd(0);
            int const jc0 = AMREX_D_PICK(0, nd_c.smallEnd(1), nd_c.smallEnd(1));
            int const kc0 = AMREX_D_PICK(0, 0, nd_c.smallEnd(2));
            int const rx = ratio[0];
            int const ry = AMREX_D_PICK(1, ratio[1], ratio[1]);
            int const rz = AMREX_D_PICK(1, 1, ratio[2]);

            MFItInfo mfi_info;
            if (Gpu::notInLaunchRegion()) { mfi_info.SetDynamic(true); }
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(*rbc_mg[mglev], mfi_info); mfi.isValid(); ++mfi) {
                Box const& bx = mfi.validbox();
                Array4<Real> const& cbc = rbc_mg[mglev]->array(mfi);
                Array4<Real const> const& fbc = ftmp.const_array(mfi);

                auto inject_face = [=] AMREX_GPU_DEVICE (int I, int J, int K, int n) noexcept {
                    int const i = if0 + (I - ic0) * rx;
                    int const j = jf0 + (J - jc0) * ry;
                    int const k = kf0 + (K - kc0) * rz;
                    cbc(I,J,K,n) = fbc(i,j,k,n);
                };

                for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                    if (m_lobc_orig[0][idim] == LinOpBCType::Robin &&
                        bx.smallEnd(idim) == nd_c.smallEnd(idim))
                    {
                        Box bface = bx;
                        bface.setSmall(idim, nd_c.smallEnd(idim));
                        bface.setBig(idim, nd_c.smallEnd(idim));
                        amrex::ParallelFor(bface, ncomp,
                        [=] AMREX_GPU_DEVICE (int I, int J, int K, int n) noexcept
                        {
                            inject_face(I,J,K,n);
                        });
                    }
                    if (m_hibc_orig[0][idim] == LinOpBCType::Robin &&
                        bx.bigEnd(idim) == nd_c.bigEnd(idim))
                    {
                        Box bface = bx;
                        bface.setSmall(idim, nd_c.bigEnd(idim));
                        bface.setBig(idim, nd_c.bigEnd(idim));
                        amrex::ParallelFor(bface, ncomp,
                        [=] AMREX_GPU_DEVICE (int I, int J, int K, int n) noexcept
                        {
                            inject_face(I,J,K,n);
                        });
                    }
                }
            }
            rbc_mg[mglev]->FillBoundary(m_geom[amrlev][mglev].periodicity());

        }
    }
}

std::unique_ptr<iMultiFab>
MLNodeLinOp::makeOwnerMask (const BoxArray& a_ba, const DistributionMapping& dm,
                            const Geometry& geom)
{
    const BoxArray& ba = amrex::convert(a_ba, IntVect::TheNodeVector());
    MultiFab foo(ba,dm,1,0, MFInfo().SetAlloc(false));
    return foo.OwnerMask(geom.periodicity());
}

void
MLNodeLinOp::nodalSync (int amrlev, int mglev, MultiFab& mf) const
{
    mf.OverrideSync(m_geom[amrlev][mglev].periodicity());
}

void
MLNodeLinOp::solutionResidual (int amrlev, MultiFab& resid, MultiFab& x, const MultiFab& b,
                               const MultiFab* /*crse_bcdata*/)
{
    const int mglev = 0;
    const int ncomp = b.nComp();
    apply(amrlev, mglev, resid, x, BCMode::Inhomogeneous, StateMode::Solution);

    const iMultiFab& dmsk = *m_dirichlet_mask[amrlev][0];
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(resid, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        Array4<Real> const& res = resid.array(mfi);
        Array4<Real const> const& bb = b.const_array(mfi);
        Array4<int const> const& dd = dmsk.const_array(mfi);
        AMREX_HOST_DEVICE_PARALLEL_FOR_4D ( bx, ncomp, i, j, k, n,
        {
            if (dd(i,j,k)) {
                res(i,j,k,n) = 0.0;
            } else {
                res(i,j,k,n) = bb(i,j,k,n) - res(i,j,k,n);
            }
        });
    }
}

void
MLNodeLinOp::correctionResidual (int amrlev, int mglev, MultiFab& resid, MultiFab& x, const MultiFab& b,
                                 BCMode /*bc_mode*/, const MultiFab* /*crse_bcdata*/)
{
    apply(amrlev, mglev, resid, x, BCMode::Homogeneous, StateMode::Correction);
    int ncomp = b.nComp();
    MultiFab::Xpay(resid, -1.0, b, 0, 0, ncomp, 0);
}

void
MLNodeLinOp::apply (int amrlev, int mglev, MultiFab& out, MultiFab& in, BCMode bc_mode,
                    StateMode s_mode, const MLMGBndry*) const
{
    applyBC(amrlev, mglev, in, bc_mode, s_mode);
    Fapply(amrlev, mglev, out, in);
}

void
MLNodeLinOp::smooth (int amrlev, int mglev, MultiFab& sol, const MultiFab& rhs,
                     bool skip_fillboundary, int niter) const
{
    for (int i = 0; i < niter; ++i) {
        if (!skip_fillboundary) {
            applyBC(amrlev, mglev, sol, BCMode::Homogeneous, StateMode::Correction);
        }
        Fsmooth(amrlev, mglev, sol, rhs);
        skip_fillboundary = false;
    }
}

Real
MLNodeLinOp::xdoty (int amrlev, int mglev, const MultiFab& x, const MultiFab& y, bool local) const
{
    amrex::ignore_unused(amrlev);
    AMREX_ASSERT(amrlev==0);
    AMREX_ASSERT(mglev+1==m_num_mg_levels[0] || mglev==0);
    const auto& mask = (mglev+1 == m_num_mg_levels[0]) ? m_bottom_dot_mask : m_coarse_dot_mask;
    const int ncomp = y.nComp();
    const IntVect nghost(0);
    Real result = amrex::Dot(mask, x, 0, y, 0, ncomp, nghost, true);
    if (!local) {
        ParallelAllReduce::Sum(result, ParallelContext::CommunicatorSub());
    }
    return result;
}

Real
MLNodeLinOp::dotProductPrecond (Vector<MultiFab const*> const& x,
                                Vector<MultiFab const*> const& y) const
{
    Real result = 0;
    const int ncomp = x[0]->nComp();
    for (int ilev = 0; ilev < NAMRLevels(); ++ilev) {
        result += amrex::Dot(m_precond_weight_mask[ilev],
                             *x[ilev],0,*y[ilev],0,ncomp,IntVect(0),true);
    }
    ParallelAllReduce::Sum(result, ParallelContext::CommunicatorSub());
    return result;
}

Real
MLNodeLinOp::norm2Precond (Vector<MultiFab const*> const& x) const
{
    Real result = 0;
    const int ncomp = x[0]->nComp();
    for (int ilev = 0; ilev < NAMRLevels(); ++ilev) {
        result += amrex::Dot(m_precond_weight_mask[ilev],
                             *x[ilev],0,ncomp,IntVect(0),true);
    }
    ParallelAllReduce::Sum(result, ParallelContext::CommunicatorSub());
    return std::sqrt(result);
}

Vector<Real>
MLNodeLinOp::getSolvabilityOffset (int amrlev, int mglev, MultiFab const& rhs) const
{
    amrex::ignore_unused(amrlev);
    AMREX_ASSERT(amrlev==0 && (mglev+1==m_num_mg_levels[0] || mglev==0));
    AMREX_ASSERT(getNComp() == 1);

    const auto& mask = (mglev+1 == m_num_mg_levels[0]) ? m_bottom_dot_mask : m_coarse_dot_mask;
    const auto& mask_ma = mask.const_arrays();
    const auto& rhs_ma = rhs.const_arrays();
    auto r = ParReduce(TypeList<ReduceOpSum,ReduceOpSum>{}, TypeList<Real,Real>{},
                       rhs, IntVect(0),
                       [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k) noexcept
                           -> GpuTuple<Real,Real>
                       {
                           return { mask_ma[box_no](i,j,k) * rhs_ma[box_no](i,j,k),
                                    mask_ma[box_no](i,j,k) };
                       });

    Real s1 = amrex::get<0>(r);
    Real s2 = amrex::get<1>(r);
    ParallelAllReduce::Sum<Real>({s1,s2}, ParallelContext::CommunicatorSub());
    return {s1/s2};
}

void
MLNodeLinOp::fixSolvabilityByOffset (int /*amrlev*/, int /*mglev*/, MultiFab& rhs,
                                     Vector<Real> const& offset) const
{
    rhs.plus(-offset[0], 0, 1);
}

namespace {

void MLNodeLinOp_set_dot_mask (MultiFab& dot_mask, iMultiFab const& omask, Geometry const& geom,
                               GpuArray<LinOpBCType,AMREX_SPACEDIM> const& lobc,
                               GpuArray<LinOpBCType,AMREX_SPACEDIM> const& hibc,
                               MLNodeLinOp::CoarseningStrategy strategy)
{
    Box nddomain = amrex::surroundingNodes(geom.Domain());

    if (strategy != MLNodeLinOp::CoarseningStrategy::Sigma) {
        nddomain.grow(1000); // hack to avoid masks being modified at Neumann boundary
    }

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dot_mask,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        Array4<Real> const& dfab = dot_mask.array(mfi);
        Array4<int const> const& sfab = omask.const_array(mfi);
        AMREX_LAUNCH_HOST_DEVICE_LAMBDA ( bx, tbx,
        {
            mlndlap_set_dot_mask(tbx, dfab, sfab, nddomain, lobc, hibc);
        });
    }
}

}

void
MLNodeLinOp::buildMasks ()
{
    if (m_masks_built) { return; }

    BL_PROFILE("MLNodeLinOp::buildMasks()");

    m_masks_built = true;

    m_is_bottom_singular = false;
    auto itlo = std::find(m_lobc[0].begin(), m_lobc[0].end(), BCType::Dirichlet); // NOLINT
    auto ithi = std::find(m_hibc[0].begin(), m_hibc[0].end(), BCType::Dirichlet); // NOLINT
    if (itlo == m_lobc[0].end() && ithi == m_hibc[0].end())
    {  // No Dirichlet
        m_is_bottom_singular = (m_domain_covered[0] && !m_overset_dirichlet_mask);
    }

    const auto lobc = LoBC();
    const auto hibc = HiBC();

    for (int amrlev = 0; amrlev < m_num_amr_levels; ++amrlev)
    {
        for (int mglev = 0; mglev < m_num_mg_levels[amrlev]; ++mglev)
        {
            const Geometry& geom = m_geom[amrlev][mglev];
            const auto& period = geom.periodicity();
            const Box& ccdomain = geom.Domain();
            const Box& nddomain = amrex::surroundingNodes(ccdomain);

            auto& dmask = *m_dirichlet_mask[amrlev][mglev];
            auto& robin_true_mf = *m_robin_true_mask[amrlev][mglev];
            auto& robin_active_mf = *m_robin_active_mask[amrlev][mglev];
            robin_true_mf.setVal(0);
            robin_active_mf.setVal(0);

            iMultiFab ccm(m_grids[amrlev][mglev],m_dmap[amrlev][mglev],1,1);
            ccm.BuildMask(ccdomain,period,0,1,2,0);

            MFItInfo mfi_info;
            if (Gpu::notInLaunchRegion()) { mfi_info.SetDynamic(true); }

            if (m_overset_dirichlet_mask && mglev > 0) {
                const auto& dmask_fine = *m_dirichlet_mask[amrlev][mglev-1];
                amrex::average_down_nodal(dmask_fine, dmask, IntVect(2));
            }
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(dmask, mfi_info); mfi.isValid(); ++mfi)
            {
                const Box& ndbx = mfi.validbox();
                Array4<int> const& mskarr = dmask.array(mfi);
                Array4<int const> const& ccarr = ccm.const_array(mfi);
                AMREX_LAUNCH_HOST_DEVICE_LAMBDA ( ndbx, tbx,
                {
                    mlndlap_set_dirichlet_mask(tbx, mskarr, ccarr, nddomain, lobc, hibc);
                });
            }

            // Step C: add Robin-degenerate points into Dirichlet mask.
            if (m_robin_bcval_mg[amrlev][mglev] != nullptr && hasRobinBC()) {
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(getNComp() == 1,
                    "Robin-degenerate Dirichlet mask currently supports ncomp=1");
                const Real eta_dirichlet = m_robin_eta_dirichlet;
                const auto dx = geom.CellSizeArray();
                constexpr int xlo_comp = 0;
                constexpr int xhi_comp = 1;
                constexpr int ylo_comp = 2;
                constexpr int yhi_comp = 3;
#if (AMREX_SPACEDIM == 3)
                constexpr int zlo_comp = 4;
                constexpr int zhi_comp = 5;
#endif
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
                for (MFIter mfi(dmask, mfi_info); mfi.isValid(); ++mfi)
                {
                    const Box& bx = mfi.validbox();
                    Array4<int> const& mskarr = dmask.array(mfi);
                    Array4<int> const& rtrue = robin_true_mf.array(mfi);
                    Array4<int> const& ractive = robin_active_mf.array(mfi);
                    Array4<Real const> const& rbc = m_robin_bcval_mg[amrlev][mglev]->const_array(mfi);

                    if (m_lobc_orig[0][0] == LinOpBCType::Robin && bx.smallEnd(0) == nddomain.smallEnd(0)) {
                        Box bnd = bx; bnd.setSmall(0, nddomain.smallEnd(0)); bnd.setBig(0, nddomain.smallEnd(0));
                        amrex::ParallelFor(bnd, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                            Real a = rbc(i,j,k,robin_coeff_comp(xlo_comp,0));
                            Real b = rbc(i,j,k,robin_coeff_comp(xlo_comp,1));
                            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(a == Real(0.0) && b == Real(0.0)),
                                                             "Invalid Robin BC: a and b cannot both be zero on a Robin face");
                            rtrue(i,j,k,xlo_comp) = 1;
                            if (b == Real(0.0) || (b != Real(0.0) && amrex::Math::abs(a*dx[0]/b) > eta_dirichlet)) {
                                mskarr(i,j,k) = 1;
                            } else {
                                ractive(i,j,k,xlo_comp) = 1;
                            }
                        });
                    }
                    if (m_hibc_orig[0][0] == LinOpBCType::Robin && bx.bigEnd(0) == nddomain.bigEnd(0)) {
                        Box bnd = bx; bnd.setSmall(0, nddomain.bigEnd(0)); bnd.setBig(0, nddomain.bigEnd(0));
                        amrex::ParallelFor(bnd, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                            Real a = rbc(i,j,k,robin_coeff_comp(xhi_comp,0));
                            Real b = rbc(i,j,k,robin_coeff_comp(xhi_comp,1));
                            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(a == Real(0.0) && b == Real(0.0)),
                                                             "Invalid Robin BC: a and b cannot both be zero on a Robin face");
                            rtrue(i,j,k,xhi_comp) = 1;
                            if (b == Real(0.0) || (b != Real(0.0) && amrex::Math::abs(a*dx[0]/b) > eta_dirichlet)) {
                                mskarr(i,j,k) = 1;
                            } else {
                                ractive(i,j,k,xhi_comp) = 1;
                            }
                        });
                    }
#if (AMREX_SPACEDIM >= 2)
                    if (m_lobc_orig[0][1] == LinOpBCType::Robin && bx.smallEnd(1) == nddomain.smallEnd(1)) {
                        Box bnd = bx; bnd.setSmall(1, nddomain.smallEnd(1)); bnd.setBig(1, nddomain.smallEnd(1));
                        amrex::ParallelFor(bnd, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                            Real a = rbc(i,j,k,robin_coeff_comp(ylo_comp,0));
                            Real b = rbc(i,j,k,robin_coeff_comp(ylo_comp,1));
                            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(a == Real(0.0) && b == Real(0.0)),
                                                             "Invalid Robin BC: a and b cannot both be zero on a Robin face");
                            rtrue(i,j,k,ylo_comp) = 1;
                            if (b == Real(0.0) || (b != Real(0.0) && amrex::Math::abs(a*dx[1]/b) > eta_dirichlet)) {
                                mskarr(i,j,k) = 1;
                            } else {
                                ractive(i,j,k,ylo_comp) = 1;
                            }
                        });
                    }
                    if (m_hibc_orig[0][1] == LinOpBCType::Robin && bx.bigEnd(1) == nddomain.bigEnd(1)) {
                        Box bnd = bx; bnd.setSmall(1, nddomain.bigEnd(1)); bnd.setBig(1, nddomain.bigEnd(1));
                        amrex::ParallelFor(bnd, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                            Real a = rbc(i,j,k,robin_coeff_comp(yhi_comp,0));
                            Real b = rbc(i,j,k,robin_coeff_comp(yhi_comp,1));
                            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(a == Real(0.0) && b == Real(0.0)),
                                                             "Invalid Robin BC: a and b cannot both be zero on a Robin face");
                            rtrue(i,j,k,yhi_comp) = 1;
                            if (b == Real(0.0) || (b != Real(0.0) && amrex::Math::abs(a*dx[1]/b) > eta_dirichlet)) {
                                mskarr(i,j,k) = 1;
                            } else {
                                ractive(i,j,k,yhi_comp) = 1;
                            }
                        });
                    }
#endif
#if (AMREX_SPACEDIM == 3)
                    if (m_lobc_orig[0][2] == LinOpBCType::Robin && bx.smallEnd(2) == nddomain.smallEnd(2)) {
                        Box bnd = bx; bnd.setSmall(2, nddomain.smallEnd(2)); bnd.setBig(2, nddomain.smallEnd(2));
                        amrex::ParallelFor(bnd, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                            Real a = rbc(i,j,k,robin_coeff_comp(zlo_comp,0));
                            Real b = rbc(i,j,k,robin_coeff_comp(zlo_comp,1));
                            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(a == Real(0.0) && b == Real(0.0)),
                                                             "Invalid Robin BC: a and b cannot both be zero on a Robin face");
                            rtrue(i,j,k,zlo_comp) = 1;
                            if (b == Real(0.0) || (b != Real(0.0) && amrex::Math::abs(a*dx[2]/b) > eta_dirichlet)) {
                                mskarr(i,j,k) = 1;
                            } else {
                                ractive(i,j,k,zlo_comp) = 1;
                            }
                        });
                    }
                    if (m_hibc_orig[0][2] == LinOpBCType::Robin && bx.bigEnd(2) == nddomain.bigEnd(2)) {
                        Box bnd = bx; bnd.setSmall(2, nddomain.bigEnd(2)); bnd.setBig(2, nddomain.bigEnd(2));
                        amrex::ParallelFor(bnd, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                            Real a = rbc(i,j,k,robin_coeff_comp(zhi_comp,0));
                            Real b = rbc(i,j,k,robin_coeff_comp(zhi_comp,1));
                            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(a == Real(0.0) && b == Real(0.0)),
                                                             "Invalid Robin BC: a and b cannot both be zero on a Robin face");
                            rtrue(i,j,k,zhi_comp) = 1;
                            if (b == Real(0.0) || (b != Real(0.0) && amrex::Math::abs(a*dx[2]/b) > eta_dirichlet)) {
                                mskarr(i,j,k) = 1;
                            } else {
                                ractive(i,j,k,zhi_comp) = 1;
                            }
                        });
                    }
#endif
                }
            }
        }
    }

    for (int amrlev = 0; amrlev < m_num_amr_levels-1; ++amrlev)
    {
        iMultiFab& cc_mask = *m_cc_fine_mask[amrlev];
        iMultiFab& nd_mask = *m_nd_fine_mask[amrlev];
        LayoutData<int>& has_cf = *m_has_fine_bndry[amrlev];
        const Box& ccdom = m_geom[amrlev][0].Domain();

        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(AMRRefRatio(amrlev) == 2 || AMRRefRatio(amrlev) == 4,
                                         "ref_ratio != 2 and 4 not supported");

        cc_mask = amrex::makeFineMask(cc_mask, *m_cc_fine_mask[amrlev+1], cc_mask.nGrowVect(),
                                      IntVect(AMRRefRatio(amrlev)), m_geom[amrlev][0].periodicity(),
                                      0, 1, has_cf); // coarse: 0, fine: 1

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(cc_mask); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.validbox();
            Array4<int> const& fab = cc_mask.array(mfi);
            mlndlap_fillbc_cc<int>(bx,fab,ccdom,lobc,hibc);
        }

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(nd_mask,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            Array4<int> const& nmsk = nd_mask.array(mfi);
            Array4<int const> const& cmsk = cc_mask.const_array(mfi);
            AMREX_HOST_DEVICE_PARALLEL_FOR_3D (bx, i, j, k,
            {
                mlndlap_set_nodal_mask(i,j,k,nmsk,cmsk);
            });
        }
    }

    auto& has_cf = *m_has_fine_bndry[m_num_amr_levels-1];
#ifdef AMREX_USE_OMP
#pragma omp parallel
#endif
    for (MFIter mfi(has_cf); mfi.isValid(); ++mfi)
    {
        has_cf[mfi] = 0;
    }

    {
        int amrlev = 0;
        int mglev = m_num_mg_levels[amrlev]-1;
        const Geometry& geom = m_geom[amrlev][mglev];
        const iMultiFab& omask = *m_owner_mask_bottom;
        m_bottom_dot_mask.define(omask.boxArray(), omask.DistributionMap(), 1, 0);
        MLNodeLinOp_set_dot_mask(m_bottom_dot_mask, omask, geom, lobc, hibc, m_coarsening_strategy);
    }

    if (isBottomSingular())
    {
        int amrlev = 0;
        int mglev = 0;
        const Geometry& geom = m_geom[amrlev][mglev];
        const iMultiFab& omask = *m_owner_mask_top;
        m_coarse_dot_mask.define(omask.boxArray(), omask.DistributionMap(), 1, 0);
        MLNodeLinOp_set_dot_mask(m_coarse_dot_mask, omask, geom, lobc, hibc, m_coarsening_strategy);
    }
}

void
MLNodeLinOp::preparePrecond ()
{
    if (m_precond_weight_mask.empty()) {
        m_precond_weight_mask.resize(m_num_amr_levels);
        for (int ilev = 0; ilev < m_num_amr_levels; ++ilev) {
            m_precond_weight_mask[ilev].define(amrex::convert(m_grids[ilev][0],IntVect(1)),
                                               m_dmap[ilev][0], 1, 0);
            auto omask = makeOwnerMask(m_grids[ilev][0],
                                       m_dmap[ilev][0],
                                       m_geom[ilev][0]);
            const auto lobc = LoBC();
            const auto hibc = HiBC();
            Box nddomain = amrex::surroundingNodes(m_geom[ilev][0].Domain());
            if (m_coarsening_strategy != MLNodeLinOp::CoarseningStrategy::Sigma) {
                nddomain.grow(1000); // hack to avoid masks being modified at Neumann boundary
            }
            if (ilev < m_num_amr_levels-1) {
                auto const& fmask = *m_nd_fine_mask[ilev];
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
                for (MFIter mfi(m_precond_weight_mask[ilev],TilingIfNotGPU());
                     mfi.isValid(); ++mfi)
                {
                    const Box& bx = mfi.tilebox();
                    Array4<Real> const& dfab = m_precond_weight_mask[ilev].array(mfi);
                    Array4<int const> const& sfab = omask->const_array(mfi);
                    Array4<int const> const& ffab = fmask.const_array(mfi);
                    AMREX_LAUNCH_HOST_DEVICE_LAMBDA ( bx, tbx,
                    {
                        mlndlap_set_dot_mask(tbx, dfab, sfab, ffab, nddomain, lobc, hibc);
                    });
                }
            } else {
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
                for (MFIter mfi(m_precond_weight_mask[ilev],TilingIfNotGPU());
                     mfi.isValid(); ++mfi)
                {
                    const Box& bx = mfi.tilebox();
                    Array4<Real> const& dfab = m_precond_weight_mask[ilev].array(mfi);
                    Array4<int const> const& sfab = omask->const_array(mfi);
                    AMREX_LAUNCH_HOST_DEVICE_LAMBDA ( bx, tbx,
                    {
                        mlndlap_set_dot_mask(tbx, dfab, sfab, nddomain, lobc, hibc);
                    });
                }
            }
        }
    }
}

void
MLNodeLinOp::setDirichletNodesToZero (int amrlev, int mglev, MultiFab& mf) const
{
    auto const& maskma = m_dirichlet_mask[amrlev][mglev]->const_arrays();
    auto const& ma = mf.arrays();
    const int ncomp = getNComp();
    ParallelFor(mf, IntVect(0), ncomp,
    [=] AMREX_GPU_DEVICE (int bno, int i, int j, int k, int n)
    {
        if (maskma[bno](i,j,k)) { ma[bno](i,j,k,n) = RT(0.0); }
    });
    if (!Gpu::inNoSyncRegion()) {
        Gpu::streamSynchronize();
    }
#ifdef AMREX_USE_EB
    EB_set_covered(mf, 0, ncomp, 0, RT(0.0));
#endif
}

void
MLNodeLinOp::setOversetMask (int amrlev, const iMultiFab& a_dmask)
{
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(*m_dirichlet_mask[amrlev][0], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        Array4<int const> const& omsk = a_dmask.const_array(mfi);
        Array4<int> const& dmsk = m_dirichlet_mask[amrlev][0]->array(mfi);
        Box const& bx = mfi.tilebox();
        AMREX_HOST_DEVICE_PARALLEL_FOR_3D(bx, i, j, k,
        {
            dmsk(i,j,k) = 1 - omsk(i,j,k);
        });
    }
    m_overset_dirichlet_mask = true;
}

void
MLNodeLinOp::applyBC (int amrlev, int mglev, MultiFab& phi, BCMode/* bc_mode*/,
                      StateMode state_mode, bool skip_fillboundary) const
{
    BL_PROFILE("MLNodeLinOp::applyBC()");

    m_in_solution_mode = state_mode == StateMode::Solution;

    const Geometry& geom = m_geom[amrlev][mglev];
    const Box& nd_domain = amrex::surroundingNodes(geom.Domain());

    if (!skip_fillboundary) {
        phi.FillBoundary(geom.periodicity());
    }

    // Step C: Robin-degenerate points are treated as Dirichlet points.
    // In solution mode, enforce phi = f/a on those boundary nodes.
    if (state_mode == StateMode::Solution &&
        m_robin_bcval_mg[amrlev][mglev] != nullptr && hasRobinBC())
    {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(getNComp() == 1,
                                         "Robin-degenerate Dirichlet enforcement currently supports ncomp=1");
        const Real eta_dirichlet = m_robin_eta_dirichlet;
        const auto dx = geom.CellSizeArray();

        for (MFIter mfi(phi); mfi.isValid(); ++mfi)
        {
            Array4<Real> const& fab = phi.array(mfi);
            Array4<Real const> const& rbc = m_robin_bcval_mg[amrlev][mglev]->const_array(mfi);
            const Box& bx = mfi.validbox();

            if (m_lobc_orig[0][0] == LinOpBCType::Robin && bx.smallEnd(0) == nd_domain.smallEnd(0)) {
                Box bnd = bx; bnd.setSmall(0, nd_domain.smallEnd(0)); bnd.setBig(0, nd_domain.smallEnd(0));
                amrex::ParallelFor(bnd, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    Real a = rbc(i,j,k,robin_coeff_comp(0,0));
                    Real b = rbc(i,j,k,robin_coeff_comp(0,1));
                    Real f = rbc(i,j,k,robin_coeff_comp(0,2));
                    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(a == Real(0.0) && b == Real(0.0)),
                                                     "Invalid Robin BC: a and b cannot both be zero on a Robin face");
                    if (b == Real(0.0) || (b != Real(0.0) && amrex::Math::abs(a*dx[0]/b) > eta_dirichlet)) {
                        AMREX_ASSERT(a != Real(0.0));
                        fab(i,j,k) = f/a;
                    }
                });
            }
            if (m_hibc_orig[0][0] == LinOpBCType::Robin && bx.bigEnd(0) == nd_domain.bigEnd(0)) {
                Box bnd = bx; bnd.setSmall(0, nd_domain.bigEnd(0)); bnd.setBig(0, nd_domain.bigEnd(0));
                amrex::ParallelFor(bnd, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    Real a = rbc(i,j,k,robin_coeff_comp(1,0));
                    Real b = rbc(i,j,k,robin_coeff_comp(1,1));
                    Real f = rbc(i,j,k,robin_coeff_comp(1,2));
                    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(a == Real(0.0) && b == Real(0.0)),
                                                     "Invalid Robin BC: a and b cannot both be zero on a Robin face");
                    if (b == Real(0.0) || (b != Real(0.0) && amrex::Math::abs(a*dx[0]/b) > eta_dirichlet)) {
                        AMREX_ASSERT(a != Real(0.0));
                        fab(i,j,k) = f/a;
                    }
                });
            }
#if (AMREX_SPACEDIM >= 2)
            if (m_lobc_orig[0][1] == LinOpBCType::Robin && bx.smallEnd(1) == nd_domain.smallEnd(1)) {
                Box bnd = bx; bnd.setSmall(1, nd_domain.smallEnd(1)); bnd.setBig(1, nd_domain.smallEnd(1));
                amrex::ParallelFor(bnd, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    Real a = rbc(i,j,k,robin_coeff_comp(2,0));
                    Real b = rbc(i,j,k,robin_coeff_comp(2,1));
                    Real f = rbc(i,j,k,robin_coeff_comp(2,2));
                    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(a == Real(0.0) && b == Real(0.0)),
                                                     "Invalid Robin BC: a and b cannot both be zero on a Robin face");
                    if (b == Real(0.0) || (b != Real(0.0) && amrex::Math::abs(a*dx[1]/b) > eta_dirichlet)) {
                        AMREX_ASSERT(a != Real(0.0));
                        fab(i,j,k) = f/a;
                    }
                });
            }
            if (m_hibc_orig[0][1] == LinOpBCType::Robin && bx.bigEnd(1) == nd_domain.bigEnd(1)) {
                Box bnd = bx; bnd.setSmall(1, nd_domain.bigEnd(1)); bnd.setBig(1, nd_domain.bigEnd(1));
                amrex::ParallelFor(bnd, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    Real a = rbc(i,j,k,robin_coeff_comp(3,0));
                    Real b = rbc(i,j,k,robin_coeff_comp(3,1));
                    Real f = rbc(i,j,k,robin_coeff_comp(3,2));
                    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(a == Real(0.0) && b == Real(0.0)),
                                                     "Invalid Robin BC: a and b cannot both be zero on a Robin face");
                    if (b == Real(0.0) || (b != Real(0.0) && amrex::Math::abs(a*dx[1]/b) > eta_dirichlet)) {
                        AMREX_ASSERT(a != Real(0.0));
                        fab(i,j,k) = f/a;
                    }
                });
            }
#endif
#if (AMREX_SPACEDIM == 3)
            if (m_lobc_orig[0][2] == LinOpBCType::Robin && bx.smallEnd(2) == nd_domain.smallEnd(2)) {
                Box bnd = bx; bnd.setSmall(2, nd_domain.smallEnd(2)); bnd.setBig(2, nd_domain.smallEnd(2));
                amrex::ParallelFor(bnd, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    Real a = rbc(i,j,k,robin_coeff_comp(4,0));
                    Real b = rbc(i,j,k,robin_coeff_comp(4,1));
                    Real f = rbc(i,j,k,robin_coeff_comp(4,2));
                    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(a == Real(0.0) && b == Real(0.0)),
                                                     "Invalid Robin BC: a and b cannot both be zero on a Robin face");
                    if (b == Real(0.0) || (b != Real(0.0) && amrex::Math::abs(a*dx[2]/b) > eta_dirichlet)) {
                        AMREX_ASSERT(a != Real(0.0));
                        fab(i,j,k) = f/a;
                    }
                });
            }
            if (m_hibc_orig[0][2] == LinOpBCType::Robin && bx.bigEnd(2) == nd_domain.bigEnd(2)) {
                Box bnd = bx; bnd.setSmall(2, nd_domain.bigEnd(2)); bnd.setBig(2, nd_domain.bigEnd(2));
                amrex::ParallelFor(bnd, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    Real a = rbc(i,j,k,robin_coeff_comp(5,0));
                    Real b = rbc(i,j,k,robin_coeff_comp(5,1));
                    Real f = rbc(i,j,k,robin_coeff_comp(5,2));
                    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(a == Real(0.0) && b == Real(0.0)),
                                                     "Invalid Robin BC: a and b cannot both be zero on a Robin face");
                    if (b == Real(0.0) || (b != Real(0.0) && amrex::Math::abs(a*dx[2]/b) > eta_dirichlet)) {
                        AMREX_ASSERT(a != Real(0.0));
                        fab(i,j,k) = f/a;
                    }
                });
            }
#endif
        }
    }

    if (m_coarsening_strategy == CoarseningStrategy::Sigma)
    {
        const auto lobc = LoBC();
        const auto hibc = HiBC();
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(phi); mfi.isValid(); ++mfi)
        {
            Array4<Real> const& fab = phi.array(mfi);
#if (AMREX_SPACEDIM == 2)
            if (m_rz) {
                Real dr = geom.CellSize(0);
                Real rlo = geom.ProbLo(0);
                mlndlap_applybc_rz(mfi.validbox(),fab,nd_domain,lobc,hibc,dr,rlo);
            }
            else {
                mlndlap_applybc(mfi.validbox(),fab,nd_domain,lobc,hibc);
            }
#else
            mlndlap_applybc(mfi.validbox(),fab,nd_domain,lobc,hibc);
#endif

            bool do_robin = (m_robin_bcval_mg[amrlev][mglev] != nullptr &&
                             hasRobinBC());
            if (do_robin) {
                Array4<Real const> const& rbc = m_robin_bcval_mg[amrlev][mglev]->const_array(mfi);
                const Box& bx = mfi.validbox();
                const auto dx = geom.CellSizeArray();
                const Real eta_dirichlet = m_robin_eta_dirichlet;
                const int icomp = 0;
#if (AMREX_SPACEDIM == 2)
                const bool is_rz = m_rz;
                const Real dr = dx[0];
                const Real rlo = geom.ProbLo(0);
#endif

                if (m_lobc_orig[icomp][0] == LinOpBCType::Robin &&
                    bx.smallEnd(0) == nd_domain.smallEnd(0))
                {
                    Box gbx = bx;
                    gbx.setSmall(0, nd_domain.smallEnd(0)-1);
                    gbx.setBig(0, nd_domain.smallEnd(0)-1);
                    amrex::ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        Real a = rbc(i+1,j,k,robin_coeff_comp(0,0));
                        Real b = rbc(i+1,j,k,robin_coeff_comp(0,1));
                        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(a == Real(0.0) && b == Real(0.0)),
                                                         "Invalid Robin BC: a and b cannot both be zero on a Robin face");
                        if (b != Real(0.0)) {
                            Real alpha = a*dx[0]/b;
                            Real eta = amrex::Math::abs(alpha);
                            if (eta <= eta_dirichlet) {
#if (AMREX_SPACEDIM == 2)
                                if (is_rz) {
                                    Real r_i = rlo + Real(i+1) * dr;
                                    Real factor1 = (r_i + Real(0.5)*dr) * (r_i - Real(0.25)*dr)
                                        / ((r_i - Real(0.5)*dr) * (r_i + Real(0.25)*dr));
                                    Real factor2 = r_i / (r_i - Real(0.5)*dr);
                                    Real phi_b = fab(i+1,j,k);
                                    fab(i,j,k) = (fab(i+2,j,k)-phi_b)*factor1 + phi_b
                                        + Real(2.0)*alpha*factor2*phi_b;
                                } else
#endif
                                {
                                fab(i,j,k) = fab(i+2,j,k) + Real(2.0)*alpha*fab(i+1,j,k);
                                }
                            }
                        }
                    });
                }

                if (m_hibc_orig[icomp][0] == LinOpBCType::Robin &&
                    bx.bigEnd(0) == nd_domain.bigEnd(0))
                {
                    Box gbx = bx;
                    gbx.setSmall(0, nd_domain.bigEnd(0)+1);
                    gbx.setBig(0, nd_domain.bigEnd(0)+1);
                    amrex::ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        Real a = rbc(i-1,j,k,robin_coeff_comp(1,0));
                        Real b = rbc(i-1,j,k,robin_coeff_comp(1,1));
                        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(a == Real(0.0) && b == Real(0.0)),
                                                         "Invalid Robin BC: a and b cannot both be zero on a Robin face");
                        if (b != Real(0.0)) {
                            Real alpha = a*dx[0]/b;
                            Real eta = amrex::Math::abs(alpha);
                            if (eta <= eta_dirichlet) {
#if (AMREX_SPACEDIM == 2)
                                if (is_rz) {
                                    Real r_i = rlo + Real(i-1) * dr;
                                    Real factor1 = (r_i - Real(0.5)*dr) * (r_i + Real(0.25)*dr)
                                        / ((r_i + Real(0.5)*dr) * (r_i - Real(0.25)*dr));
                                    Real factor2 = r_i / (r_i + Real(0.5)*dr);
                                    Real phi_b = fab(i-1,j,k);
                                    fab(i,j,k) = (fab(i-2,j,k)-phi_b)*factor1 + phi_b
                                        - Real(2.0)*alpha*factor2*phi_b;
                                } else
#endif
                                {
                                fab(i,j,k) = fab(i-2,j,k) - Real(2.0)*alpha*fab(i-1,j,k);
                                }
                            }
                        }
                    });
                }

#if (AMREX_SPACEDIM >= 2)
                if (m_lobc_orig[icomp][1] == LinOpBCType::Robin &&
                    bx.smallEnd(1) == nd_domain.smallEnd(1))
                {
                    Box gbx = bx;
                    gbx.setSmall(1, nd_domain.smallEnd(1)-1);
                    gbx.setBig(1, nd_domain.smallEnd(1)-1);
                    amrex::ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        Real a = rbc(i,j+1,k,robin_coeff_comp(2,0));
                        Real b = rbc(i,j+1,k,robin_coeff_comp(2,1));
                        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(a == Real(0.0) && b == Real(0.0)),
                                                         "Invalid Robin BC: a and b cannot both be zero on a Robin face");
                        if (b != Real(0.0)) {
                            Real alpha = a*dx[1]/b;
                            Real eta = amrex::Math::abs(alpha);
                            if (eta <= eta_dirichlet) {
                                fab(i,j,k) = fab(i,j+2,k) + Real(2.0)*alpha*fab(i,j+1,k);
                            }
                        }
                    });
                }

                if (m_hibc_orig[icomp][1] == LinOpBCType::Robin &&
                    bx.bigEnd(1) == nd_domain.bigEnd(1))
                {
                    Box gbx = bx;
                    gbx.setSmall(1, nd_domain.bigEnd(1)+1);
                    gbx.setBig(1, nd_domain.bigEnd(1)+1);
                    amrex::ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        Real a = rbc(i,j-1,k,robin_coeff_comp(3,0));
                        Real b = rbc(i,j-1,k,robin_coeff_comp(3,1));
                        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(a == Real(0.0) && b == Real(0.0)),
                                                         "Invalid Robin BC: a and b cannot both be zero on a Robin face");
                        if (b != Real(0.0)) {
                            Real alpha = a*dx[1]/b;
                            Real eta = amrex::Math::abs(alpha);
                            if (eta <= eta_dirichlet) {
                                fab(i,j,k) = fab(i,j-2,k) - Real(2.0)*alpha*fab(i,j-1,k);
                            }
                        }
                    });
                }
#endif

#if (AMREX_SPACEDIM == 3)
                if (m_lobc_orig[icomp][2] == LinOpBCType::Robin &&
                    bx.smallEnd(2) == nd_domain.smallEnd(2))
                {
                    Box gbx = bx;
                    gbx.setSmall(2, nd_domain.smallEnd(2)-1);
                    gbx.setBig(2, nd_domain.smallEnd(2)-1);
                    amrex::ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        Real a = rbc(i,j,k+1,robin_coeff_comp(4,0));
                        Real b = rbc(i,j,k+1,robin_coeff_comp(4,1));
                        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(a == Real(0.0) && b == Real(0.0)),
                                                         "Invalid Robin BC: a and b cannot both be zero on a Robin face");
                        if (b != Real(0.0)) {
                            Real alpha = a*dx[2]/b;
                            Real eta = amrex::Math::abs(alpha);
                            if (eta <= eta_dirichlet) {
                                fab(i,j,k) = fab(i,j,k+2) + Real(2.0)*alpha*fab(i,j,k+1);
                            }
                        }
                    });
                }

                if (m_hibc_orig[icomp][2] == LinOpBCType::Robin &&
                    bx.bigEnd(2) == nd_domain.bigEnd(2))
                {
                    Box gbx = bx;
                    gbx.setSmall(2, nd_domain.bigEnd(2)+1);
                    gbx.setBig(2, nd_domain.bigEnd(2)+1);
                    amrex::ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        Real a = rbc(i,j,k-1,robin_coeff_comp(5,0));
                        Real b = rbc(i,j,k-1,robin_coeff_comp(5,1));
                        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(a == Real(0.0) && b == Real(0.0)),
                                                         "Invalid Robin BC: a and b cannot both be zero on a Robin face");
                        if (b != Real(0.0)) {
                            Real alpha = a*dx[2]/b;
                            Real eta = amrex::Math::abs(alpha);
                            if (eta <= eta_dirichlet) {
                                fab(i,j,k) = fab(i,j,k-2) - Real(2.0)*alpha*fab(i,j,k-1);
                            }
                        }
                    });
                }
#endif
            }
        }
    }

}

void
MLNodeLinOp::setLevelBC (int amrlev, const MultiFab* levelbcdata,
                         const MultiFab* robinbc_a, const MultiFab* robinbc_b,
                         const MultiFab* robinbc_f)
{
    BL_PROFILE("MLNodeLinOp::setLevelBC()");

    AMREX_ASSERT_WITH_MESSAGE(amrlev >= 0 && amrlev < m_num_amr_levels,
                              "Invalid amrlev in setLevelBC");

    const int ncomp = getNComp();
    const Box& domain = m_geom[amrlev][0].Domain();
    const Box& nd_domain = amrex::surroundingNodes(domain);

    // Reset this level in case setLevelBC is called multiple times.
    m_inhomog_neumann_bcval[amrlev].reset();
    m_robin_bcval[amrlev].reset();
    for (auto& p : m_robin_bcval_mg[amrlev]) { p.reset(); }
    m_has_inhomog_neumann_lo[amrlev] = Array<bool,AMREX_SPACEDIM>{false};
    m_has_inhomog_neumann_hi[amrlev] = Array<bool,AMREX_SPACEDIM>{false};
    m_has_robin_lo[amrlev] = Array<bool,AMREX_SPACEDIM>{false};
    m_has_robin_hi[amrlev] = Array<bool,AMREX_SPACEDIM>{false};

    bool need_inhomog_neumann = false;
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        for (int icomp = 0; icomp < ncomp; ++icomp) {
            if (m_lobc_orig[icomp][idim] == LinOpBCType::inhomogNeumann ||
                m_hibc_orig[icomp][idim] == LinOpBCType::inhomogNeumann)
            {
                need_inhomog_neumann = true;
            }
        }
    }

    // Store inhomogeneous Neumann boundary data (levelbcdata).
    // Convention: levelbcdata stores dphi/dx_i along +x_i direction.
    // It does NOT store outward-normal derivative.
    // Component layout is face-resolved:
    // [xlo, xhi, ylo, yhi, zlo, zhi] for each scalar component.
    if (levelbcdata != nullptr && need_inhomog_neumann) {
        constexpr int nfaces = 2*AMREX_SPACEDIM;
        const int neumann_face_ncomp = nfaces*ncomp;
        AMREX_ASSERT_WITH_MESSAGE(levelbcdata->nComp() == neumann_face_ncomp,
                                  "levelbcdata must have (2*AMREX_SPACEDIM*ncomp) components "
                                  "with face-resolved layout");

        // Create storage for inhomogeneous Neumann values on this level.
        m_inhomog_neumann_bcval[amrlev] = std::make_unique<MultiFab>
            (amrex::convert(m_grids[amrlev][0], IntVect(1)),  // nodal
             m_dmap[amrlev][0], neumann_face_ncomp, 1);
        m_inhomog_neumann_bcval[amrlev]->setVal(Real(0.0));

        // Copy boundary data to storage using ParallelCopy for proper parallel distribution
        // levelbcdata has 0 ghost cells, m_inhomog_neumann_bcval has 1 ghost cell
        m_inhomog_neumann_bcval[amrlev]->ParallelCopy(*levelbcdata, 0, 0, neumann_face_ncomp, 0, 0);

        // Fill ghost cells to ensure boundary data is available on all processes
        m_inhomog_neumann_bcval[amrlev]->FillBoundary(m_geom[amrlev][0].periodicity());

    }

    // Mark which faces have inhomogeneous Neumann BC
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        for (int icomp = 0; icomp < ncomp; ++icomp) {
            if (m_lobc_orig[icomp][idim] == LinOpBCType::inhomogNeumann) {
                m_has_inhomog_neumann_lo[amrlev][idim] = true;
            }
            if (m_hibc_orig[icomp][idim] == LinOpBCType::inhomogNeumann) {
                m_has_inhomog_neumann_hi[amrlev][idim] = true;
            }
        }
    }

    // Mark which faces have Robin BC from the domain BC type directly.
    // This must be rank-consistent. If we infer from local boxes, different
    // MPI ranks can take different FillBoundary/prepare paths and deadlock.
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        for (int icomp = 0; icomp < ncomp; ++icomp) {
            if (m_lobc_orig[icomp][idim] == LinOpBCType::Robin) {
                m_has_robin_lo[amrlev][idim] = true;
            }
            if (m_hibc_orig[icomp][idim] == LinOpBCType::Robin) {
                m_has_robin_hi[amrlev][idim] = true;
            }
        }
    }

    AMREX_ASSERT_WITH_MESSAGE((robinbc_a == nullptr && robinbc_b == nullptr && robinbc_f == nullptr) ||
                              (robinbc_a != nullptr && robinbc_b != nullptr && robinbc_f != nullptr),
                              "Robin BC data must be all nullptr or all non-null");

    // Store Robin boundary data.  The nodal convention is
    // a*phi + b*dphi/dx_i = f with d/dx_i along the positive coordinate axis
    // on both low and high physical domain faces.
    if (robinbc_a != nullptr && robinbc_b != nullptr && robinbc_f != nullptr) {
        constexpr int nfaces = 2*AMREX_SPACEDIM;
        const int robin_face_ncomp = nfaces*ncomp;
        AMREX_ASSERT_WITH_MESSAGE(robinbc_a->nComp() == robin_face_ncomp &&
                                  robinbc_b->nComp() == robin_face_ncomp &&
                                  robinbc_f->nComp() == robin_face_ncomp,
                                  "Robin BC MultiFabs must have (2*AMREX_SPACEDIM*ncomp) components "
                                  "with face-resolved layout.");

        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ncomp == 1,
                                         "Robin BC currently supports ncomp=1");
        // Create storage for Robin BC with face-resolved coefficients:
        // [xlo(a,b,f), xhi(a,b,f), ylo(a,b,f), yhi(a,b,f), ...]
        m_robin_bcval[amrlev] = std::make_unique<MultiFab>
            (amrex::convert(m_grids[amrlev][0], IntVect(1)),  // nodal
             m_dmap[amrlev][0], 3*robin_face_ncomp, 1);
        m_robin_bcval[amrlev]->setVal(Real(0.0));

        // For nodal solver, domain boundary nodes are at domain.smallEnd/bigEnd
        // Pack Robin coefficients: [a_0, b_0, f_0, a_1, b_1, f_1, ...]
        // Only store on nodes adjacent to Robin boundary faces
        MFItInfo mfi_info;
        if (Gpu::notInLaunchRegion()) { mfi_info.SetDynamic(true); }

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(*m_robin_bcval[amrlev], mfi_info); mfi.isValid(); ++mfi) {
            Box const& vbx = mfi.validbox();
            Array4<Real> const& rbc = m_robin_bcval[amrlev]->array(mfi);
            Array4<Real const> const& ra = robinbc_a->const_array(mfi);
            Array4<Real const> const& rb = robinbc_b->const_array(mfi);
            Array4<Real const> const& rf = robinbc_f->const_array(mfi);

            for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                // Check if this level has Robin BC on this face
                bool has_lo_robin = false;
                bool has_hi_robin = false;
                for (int icomp = 0; icomp < ncomp; ++icomp) {
                    if (m_lobc_orig[icomp][idim] == LinOpBCType::Robin) has_lo_robin = true;
                    if (m_hibc_orig[icomp][idim] == LinOpBCType::Robin) has_hi_robin = true;
                }

                if (!has_lo_robin && !has_hi_robin) { continue; }

                // Low boundary face: boundary nodes at nd_domain.smallEnd(idim)
                // For nodal solver, vbx touches domain boundary exactly
                if (has_lo_robin && vbx.smallEnd(idim) == nd_domain.smallEnd(idim)) {
                    Box bface = vbx;
                    bface.setSmall(idim, nd_domain.smallEnd(idim));
                    bface.setBig(idim, nd_domain.smallEnd(idim));
                    int const face = 2*idim;
                    int const ia = robin_coeff_comp(face,0);
                    int const ib = robin_coeff_comp(face,1);
                    int const iff = robin_coeff_comp(face,2);
                    amrex::ParallelFor(bface, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        rbc(i,j,k,ia) = ra(i,j,k,face);
                        rbc(i,j,k,ib) = rb(i,j,k,face);
                        rbc(i,j,k,iff) = rf(i,j,k,face);
                    });
                }

                // High boundary face: boundary nodes at nd_domain.bigEnd(idim)
                if (has_hi_robin && vbx.bigEnd(idim) == nd_domain.bigEnd(idim)) {
                    Box bface = vbx;
                    bface.setSmall(idim, nd_domain.bigEnd(idim));
                    bface.setBig(idim, nd_domain.bigEnd(idim));
                    int const face = 2*idim+1;
                    int const ia = robin_coeff_comp(face,0);
                    int const ib = robin_coeff_comp(face,1);
                    int const iff = robin_coeff_comp(face,2);
                    amrex::ParallelFor(bface, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        rbc(i,j,k,ia) = ra(i,j,k,face);
                        rbc(i,j,k,ib) = rb(i,j,k,face);
                        rbc(i,j,k,iff) = rf(i,j,k,face);
                    });
                }
            }
        }
    }

    // BC data changes require masks (Dirichlet + Robin true/active) to be rebuilt.
    m_masks_built = false;
}

bool
MLNodeLinOp::hasInhomogNeumannBC () const noexcept
{
    for (int amrlev = 0; amrlev < m_num_amr_levels; ++amrlev) {
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            if (m_has_inhomog_neumann_lo[amrlev][idim] ||
                m_has_inhomog_neumann_hi[amrlev][idim]) {
                return true;
            }
        }
    }
    return false;
}

bool
MLNodeLinOp::hasRobinBC () const noexcept
{
    for (int amrlev = 0; amrlev < m_num_amr_levels; ++amrlev) {
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            if (m_has_robin_lo[amrlev][idim] ||
                m_has_robin_hi[amrlev][idim]) {
                return true;
            }
        }
    }
    return false;
}

void
MLNodeLinOp::resizeMultiGrid (int new_size)
{
    if (new_size <= 0 || new_size >= m_num_mg_levels[0]) { return; }

    if (m_dirichlet_mask[0].size() > new_size) {
        m_dirichlet_mask[0].resize(new_size);
    }
    if (m_robin_bcval_mg[0].size() > new_size) {
        m_robin_bcval_mg[0].resize(new_size);
    }
    if (m_robin_true_mask[0].size() > new_size) {
        m_robin_true_mask[0].resize(new_size);
    }
    if (m_robin_active_mask[0].size() > new_size) {
        m_robin_active_mask[0].resize(new_size);
    }

    if (m_masks_built)
    {
        const auto lobc = LoBC();
        const auto hibc = HiBC();
        int amrlev = 0;
        int mglev = new_size-1;
        if (mglev == 0) {
            m_owner_mask_bottom = std::make_unique<iMultiFab>(*m_owner_mask_top, amrex::make_alias, 0,
                                                              m_owner_mask_top->nComp());
        } else {
            m_owner_mask_bottom = makeOwnerMask(m_grids[0][mglev],
                                                 m_dmap[0][mglev],
                                                 m_geom[0][mglev]);
        }
        const Geometry& geom = m_geom[amrlev][mglev];
        const iMultiFab& omask = *m_owner_mask_bottom;
        m_bottom_dot_mask = MultiFab();
        m_bottom_dot_mask.define(omask.boxArray(), omask.DistributionMap(), 1, 0);
        MLNodeLinOp_set_dot_mask(m_bottom_dot_mask, omask, geom, lobc, hibc, m_coarsening_strategy);
    }

    MLLinOp::resizeMultiGrid(new_size);
}

Real
MLNodeLinOp::normInf (int amrlev, MultiFab const& mf, bool local) const
{
    const int ncomp = this->getNComp();
    const int finest_level = NAMRLevels() - 1;
    if (amrlev == finest_level) {
        return mf.norminf(0, ncomp, IntVect(0), local);
    } else {
        return mf.norminf(*m_norm_fine_mask[amrlev], 0, ncomp, IntVect(0), local);
    }
}

void
MLNodeLinOp::interpolationAmr (int famrlev, MultiFab& fine, const MultiFab& crse,
                               IntVect const& nghost) const
{
    const int ncomp = getNComp();
    const int refratio = AMRRefRatio(famrlev-1);

    AMREX_ALWAYS_ASSERT(refratio == 2 || refratio == 4);
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(fine, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box fbx = mfi.tilebox();
        fbx.grow(nghost);
        Array4<Real> const& ffab = fine.array(mfi);
        Array4<Real const> const& cfab = crse.const_array(mfi);

        if (refratio == 2) {
            AMREX_HOST_DEVICE_FOR_4D ( fbx, ncomp, i, j, k, n,
            {
                mlmg_lin_nd_interp_r2(i,j,k,n,ffab,cfab);
            });
        } else {
            AMREX_HOST_DEVICE_FOR_4D ( fbx, ncomp, i, j, k, n,
            {
                mlmg_lin_nd_interp_r4(i,j,k,n,ffab,cfab);
            });
        }
    }
}

void
MLNodeLinOp::averageDownAndSync (Vector<MultiFab>& sol) const
{
    const int ncomp = getNComp();
    const int finest_amr_lev = NAMRLevels() - 1;

    nodalSync(finest_amr_lev, 0, sol[finest_amr_lev]);

    for (int falev = finest_amr_lev; falev > 0; --falev)
    {
        const auto& fmf = sol[falev  ];
        auto&       cmf = sol[falev-1];

        auto rr = AMRRefRatio(falev-1);
        MultiFab tmpmf(amrex::coarsen(fmf.boxArray(), rr), fmf.DistributionMap(), ncomp, 0);
        amrex::average_down(fmf, tmpmf, 0, ncomp, rr);
        cmf.ParallelCopy(tmpmf, 0, 0, ncomp);
        nodalSync(falev-1, 0, cmf);
    }
}

void
MLNodeLinOp::interpAssign (int amrlev, int fmglev, MultiFab& fine, MultiFab& crse) const
{
    const int ncomp = getNComp();

    const Geometry& crse_geom = Geom(amrlev,fmglev+1);
    const IntVect refratio = (amrlev > 0) ? IntVect(2) : mg_coarsen_ratio_vec[fmglev];
    AMREX_ALWAYS_ASSERT(refratio == 2);

    MultiFab cfine;
    const MultiFab* cmf;

    if (amrex::isMFIterSafe(crse, fine))
    {
        crse.FillBoundary(crse_geom.periodicity());
        cmf = &crse;
    }
    else
    {
        BoxArray cba = fine.boxArray();
        cba.coarsen(refratio);
        cfine.define(cba, fine.DistributionMap(), ncomp, 0);
        cfine.ParallelCopy(crse, 0, 0, ncomp, 0, 0, crse_geom.periodicity());
        cmf = & cfine;
    }

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(fine, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& fbx = mfi.tilebox();
        Array4<Real> const& ffab = fine.array(mfi);
        Array4<Real const> const& cfab = cmf->const_array(mfi);

        AMREX_HOST_DEVICE_FOR_4D ( fbx, ncomp, i, j, k, n,
        {
            mlmg_lin_nd_interp_r2(i,j,k,n,ffab,cfab);
        });
    }
}

#if defined(AMREX_USE_HYPRE) && (AMREX_SPACEDIM > 1)
std::unique_ptr<HypreNodeLap>
MLNodeLinOp::makeHypreNodeLap (int bottom_verbose, const std::string& options_namespace) const
{
    const BoxArray& ba = m_grids[0].back();
    const DistributionMapping& dm = m_dmap[0].back();
    const Geometry& geom = m_geom[0].back();
    const auto& factory = *(m_factory[0].back());
    const auto& owner_mask = *m_owner_mask_bottom;
    const auto& dirichlet_mask = *(m_dirichlet_mask[0].back());
    MPI_Comm comm = BottomCommunicator();

    return std::make_unique<amrex::HypreNodeLap>(ba, dm, geom, factory, owner_mask, dirichlet_mask,
                                                 comm, this, bottom_verbose, options_namespace);
}
#endif

}
