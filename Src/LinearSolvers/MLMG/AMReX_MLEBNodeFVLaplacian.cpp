#include <AMReX_MLEBNodeFVLaplacian.H>
#include <AMReX_MLEBNodeFVLap_K.H>
#include <AMReX_MLNodeLinOp_K.H>
#include <AMReX_MLNodeTensorLap_K.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_Reduce.H>
#include <AMReX_ParmParse.H>
#include <array>
#include <fstream>
#include <vector>
#include <algorithm>

#ifdef AMREX_USE_EB
#include <AMReX_EB2.H>
#include <AMReX_EBMultiFabUtil.H>
#endif

namespace amrex {

namespace {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int robin_coeff_comp (int face, int field) noexcept
{
    return 3*face + field;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int neumann_face_comp (int face, int icomp, int ncomp) noexcept
{
    return face*ncomp + icomp;
}

}


#ifdef AMREX_USE_EB
MLEBNodeFVLaplacian::MLEBNodeFVLaplacian (
    const Vector<Geometry>& a_geom,
    const Vector<BoxArray>& a_grids,
    const Vector<DistributionMapping>& a_dmap,
    const LPInfo& a_info,
    const Vector<EBFArrayBoxFactory const*>& a_factory)
{
    define(a_geom, a_grids, a_dmap, a_info, a_factory);
}
#endif

MLEBNodeFVLaplacian::MLEBNodeFVLaplacian (
    const Vector<Geometry>& a_geom,
    const Vector<BoxArray>& a_grids,
    const Vector<DistributionMapping>& a_dmap,
    const LPInfo& a_info)
{
    define(a_geom, a_grids, a_dmap, a_info);
}

void
MLEBNodeFVLaplacian::setSigma (Array<Real,AMREX_SPACEDIM> const& a_sigma) noexcept
{
    for (int i = 0; i < AMREX_SPACEDIM; ++i) {
        m_sigma[i] = a_sigma[i];
    }
}

void
MLEBNodeFVLaplacian::setSigma (int amrlev, MultiFab const& a_sigma)
{
    m_needs_update = true;
    m_has_sigma_mf = true;
    m_sigma_mf[amrlev][0] = std::make_unique<MultiFab>
        (this->m_grids[amrlev][0], this->m_dmap[amrlev][0], 1, 1, MFInfo{},
         *(this->m_factory[amrlev][0]));
    MultiFab::Copy(*m_sigma_mf[amrlev][0], a_sigma, 0, 0, 1, 0);
#ifdef AMREX_USE_EB
    amrex::EB_set_covered(*m_sigma_mf[amrlev][0], Real(0.0));
#endif
}

void
MLEBNodeFVLaplacian::setRZ (bool flag) // NOLINT
{
#if (AMREX_SPACEDIM == 2)
    m_rz = flag;
#else
    amrex::ignore_unused(flag, m_rz);
#endif
}

void
MLEBNodeFVLaplacian::setAlpha (Real a_alpha) // NOLINT
{
#if (AMREX_SPACEDIM == 2)
    m_rz_alpha = a_alpha;
#else
    amrex::ignore_unused(a_alpha);
#endif
}

#ifdef AMREX_USE_EB
void
MLEBNodeFVLaplacian::setEBInhomogNeumann (int amrlev, MultiFab const& eb_gn_cc)
{
    AMREX_ASSERT(amrlev >= 0 && amrlev < m_num_amr_levels);
    AMREX_ASSERT(eb_gn_cc.ixType().cellCentered());
    AMREX_ASSERT(eb_gn_cc.nComp() == 1);

    auto const* factory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][0].get());
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(factory != nullptr,
                                     "setEBInhomogNeumann requires an EB factory");

    if (m_eb_inhomog_neumann_cc.size() != static_cast<std::size_t>(m_num_amr_levels)) {
        m_eb_inhomog_neumann_cc.resize(m_num_amr_levels);
    }
    if (m_has_eb_inhomog_neumann.size() != static_cast<std::size_t>(m_num_amr_levels)) {
        m_has_eb_inhomog_neumann.resize(m_num_amr_levels, 0);
    }

    m_eb_inhomog_neumann_cc[amrlev] = std::make_unique<MultiFab>
        (m_grids[amrlev][0], m_dmap[amrlev][0], 1, 0, MFInfo{}, *factory);
    MultiFab::Copy(*m_eb_inhomog_neumann_cc[amrlev], eb_gn_cc, 0, 0, 1, 0);
    m_has_eb_inhomog_neumann[amrlev] = 1;
}

void
MLEBNodeFVLaplacian::setEBNodalGeometry (int amrlev, int mglev, MultiFab const& eb_node_geom)
{
    AMREX_ASSERT(amrlev >= 0 && amrlev < m_num_amr_levels);
    AMREX_ASSERT(mglev >= 0 && mglev < m_num_mg_levels[amrlev]);
    AMREX_ASSERT(eb_node_geom.ixType().nodeCentered());
    constexpr int ngeom_comp = (AMREX_SPACEDIM == 2) ? 6 : 8;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(eb_node_geom.nComp() >= ngeom_comp,
                                     "setEBNodalGeometry requires >=6 (2D) or >=8 (3D) components");

    auto const* factory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][mglev].get());
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(factory != nullptr,
                                     "setEBNodalGeometry requires an EB factory");

    if (amrlev >= static_cast<int>(m_eb_node_geom.size())) {
        m_eb_node_geom.resize(m_num_amr_levels);
    }
    if (amrlev >= static_cast<int>(m_eb_node_geom_user_provided.size())) {
        m_eb_node_geom_user_provided.resize(m_num_amr_levels);
    }
    if (m_eb_node_geom[amrlev].size() != static_cast<std::size_t>(m_num_mg_levels[amrlev])) {
        m_eb_node_geom[amrlev].resize(m_num_mg_levels[amrlev]);
    }
    if (m_eb_node_geom_user_provided[amrlev].size() !=
        static_cast<std::size_t>(m_num_mg_levels[amrlev])) {
        m_eb_node_geom_user_provided[amrlev].resize(m_num_mg_levels[amrlev], 0);
    }

    m_eb_node_geom[amrlev][mglev] = std::make_unique<MultiFab>(
        amrex::convert(m_grids[amrlev][mglev], IntVect(1)),
        m_dmap[amrlev][mglev], ngeom_comp, 1, MFInfo{}, *factory);
    m_eb_node_geom[amrlev][mglev]->setVal(Real(0.0));
    m_eb_node_geom[amrlev][mglev]->ParallelCopy(eb_node_geom, 0, 0, ngeom_comp, 0, 1);
    m_eb_node_geom[amrlev][mglev]->FillBoundary(m_geom[amrlev][mglev].periodicity());
    m_eb_node_geom_user_provided[amrlev][mglev] = 1;
}

void
MLEBNodeFVLaplacian::clearEBInhomogNeumann (int amrlev)
{
    AMREX_ASSERT(amrlev >= 0 && amrlev < m_num_amr_levels);
    if (m_eb_inhomog_neumann_cc.size() == static_cast<std::size_t>(m_num_amr_levels)) {
        m_eb_inhomog_neumann_cc[amrlev].reset();
    }
    if (m_has_eb_inhomog_neumann.size() == static_cast<std::size_t>(m_num_amr_levels)) {
        m_has_eb_inhomog_neumann[amrlev] = 0;
    }
}

bool
MLEBNodeFVLaplacian::hasEBInhomogNeumann () const noexcept
{
    for (int amrlev = 0; amrlev < m_num_amr_levels; ++amrlev) {
        if (amrlev < static_cast<int>(m_has_eb_inhomog_neumann.size()) &&
            m_has_eb_inhomog_neumann[amrlev] != 0)
        {
            return true;
        }
    }
    return false;
}

void
MLEBNodeFVLaplacian::setEBInhomogNeumannLengthMode (int mode) noexcept
{
    if (mode >= 0 && mode <= 2) {
        m_eb_inhomog_neumann_length_mode = mode;
    }
}

void
MLEBNodeFVLaplacian::setEBInhomogNeumannFluxScale (Real s) noexcept
{
    m_eb_inhomog_neumann_flux_scale = s;
}

void
MLEBNodeFVLaplacian::setEBInhomogNeumannDiagnostics (bool f) noexcept
{
    m_eb_inhomog_neumann_diag = f;
}

void
MLEBNodeFVLaplacian::setEBInhomogNeumannRedistributionMode (int mode) noexcept
{
    if (mode == 0 || mode == 1 || mode == 2) {
        m_eb_inhomog_neumann_redist_mode = mode;
    }
}

void
MLEBNodeFVLaplacian::setEBFVMAllowRZ (bool allow_rz) noexcept
{
    amrex::ignore_unused(allow_rz);
}

void
MLEBNodeFVLaplacian::setEBFVMForce (bool force_fvm) noexcept
{
    m_eb_fvm_force = force_fvm;
}

void
MLEBNodeFVLaplacian::setEBFVMRZMetricMode (int metric_mode) noexcept
{
    if (metric_mode == 0 || metric_mode == 1) {
        m_eb_fvm_rz_metric_mode = metric_mode;
    }
}

void
MLEBNodeFVLaplacian::setEBFVMRZGeomWeighted (bool weighted) noexcept
{
    m_eb_fvm_rz_geom_weighted = weighted;
}

void
MLEBNodeFVLaplacian::setEBFVMRZDiagnostics (bool f) noexcept
{
    m_eb_fvm_rz_diag = f;
}

bool
MLEBNodeFVLaplacian::useEBFVM (int amrlev, int mglev) const noexcept
{
    if (!m_eb_fvm_experimental) { return false; }
    if (amrlev < 0 || amrlev >= m_num_amr_levels) { return false; }
    if (mglev < 0 || mglev >= m_num_mg_levels[amrlev]) { return false; }
    auto const* eb_factory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][mglev].get());
    if (eb_factory == nullptr) { return false; }
    if (amrlev >= static_cast<int>(m_eb_node_geom.size()) ||
        mglev < 0 || mglev >= static_cast<int>(m_eb_node_geom[amrlev].size()) ||
        m_eb_node_geom[amrlev][mglev] == nullptr)
    {
        return false;
    }
    return true;
}

void
MLEBNodeFVLaplacian::coarsenEBNodalGeometry (int amrlev, int fmglev, int cmglev)
{
    AMREX_ASSERT(amrlev >= 0 && amrlev < m_num_amr_levels);
    AMREX_ASSERT(fmglev >= 0 && fmglev < m_num_mg_levels[amrlev]);
    AMREX_ASSERT(cmglev >= 0 && cmglev < m_num_mg_levels[amrlev]);
    AMREX_ASSERT(cmglev == fmglev + 1);
    AMREX_ASSERT(amrlev < static_cast<int>(m_eb_node_geom.size()) &&
                 fmglev < static_cast<int>(m_eb_node_geom[amrlev].size()) &&
                 m_eb_node_geom[amrlev][fmglev] != nullptr);
    int constexpr ngeom_comp = (AMREX_SPACEDIM == 2) ? 6 : 8;

    auto const* cfactory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][cmglev].get());
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(cfactory != nullptr,
                                     "coarsenEBNodalGeometry requires EB factory on coarse mg level");

    if (m_eb_node_geom[amrlev][cmglev] == nullptr) {
        m_eb_node_geom[amrlev][cmglev] = std::make_unique<MultiFab>(
            amrex::convert(m_grids[amrlev][cmglev], IntVect(1)),
            m_dmap[amrlev][cmglev], ngeom_comp, 1, MFInfo{}, *cfactory);
    }
    if (amrlev >= static_cast<int>(m_eb_node_geom_user_provided.size())) {
        m_eb_node_geom_user_provided.resize(m_num_amr_levels);
    }
    if (m_eb_node_geom_user_provided[amrlev].size() !=
        static_cast<std::size_t>(m_num_mg_levels[amrlev])) {
        m_eb_node_geom_user_provided[amrlev].resize(m_num_mg_levels[amrlev], 0);
    }
    auto& cgeom = *m_eb_node_geom[amrlev][cmglev];
    cgeom.setVal(Real(0.0));
    auto const& fgeom = *m_eb_node_geom[amrlev][fmglev];

    IntVect ratio = (amrlev > 0) ? IntVect(2) : mg_coarsen_ratio_vec[fmglev];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(AMREX_D_TERM(ratio[0] >= 1, && ratio[1] >= 1, && ratio[2] >= 1),
                                     "coarsenEBNodalGeometry: invalid coarsening ratio");
    int const rx = AMREX_D_PICK(ratio[0], ratio[0], ratio[0]);
    int const ry = AMREX_D_PICK(1, ratio[1], ratio[1]);
    int const rz = AMREX_D_PICK(1, 1, ratio[2]);

    // Redistribute fine-level nodal geometry onto a fine box layout aligned with coarse DM/indexing.
    BoxArray ftmp_ba = amrex::refine(cgeom.boxArray(), ratio);
    // Temporary holder only for numeric geometry data redistribution.
    // Do not use EB factory here because refined coarse-box layouts may not
    // match EB flag boxes expected by EBFArrayBox.
    MultiFab ftmp(ftmp_ba, cgeom.DistributionMap(), ngeom_comp, 1);
    ftmp.setVal(Real(0.0));
    ftmp.ParallelCopy(fgeom, 0, 0, ngeom_comp, 0, 1);
    ftmp.FillBoundary(m_geom[amrlev][fmglev].periodicity());

    Box const nd_f = amrex::surroundingNodes(m_geom[amrlev][fmglev].Domain());
    Box const nd_c = amrex::surroundingNodes(m_geom[amrlev][cmglev].Domain());
    int const if0 = nd_f.smallEnd(0);
    int const jf0 = AMREX_D_PICK(0, nd_f.smallEnd(1), nd_f.smallEnd(1));
    int const kf0 = AMREX_D_PICK(0, 0, nd_f.smallEnd(2));
    int const ic0 = nd_c.smallEnd(0);
    int const jc0 = AMREX_D_PICK(0, nd_c.smallEnd(1), nd_c.smallEnd(1));
    int const kc0 = AMREX_D_PICK(0, 0, nd_c.smallEnd(2));

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(cgeom, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box const& bx = mfi.tilebox();
        Array4<Real> const& cg = cgeom.array(mfi);
        Array4<Real const> const& fg = ftmp.const_array(mfi);

        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int I, int J, int K) noexcept
        {
            int const i0 = if0 + (I - ic0) * rx;
            int const j0 = jf0 + (J - jc0) * ry;
            int const k0 = kf0 + (K - kc0) * rz;
#if (AMREX_SPACEDIM == 2)
            // 2D: use overlap-based nodal-dual aggregation for regular-limit consistency.
            auto overlap_1d = [] AMREX_GPU_DEVICE (Real a0, Real a1, Real b0, Real b1) noexcept -> Real
            {
                Real lo = amrex::max(a0, b0);
                Real hi = amrex::min(a1, b1);
                return amrex::max(Real(0.0), hi-lo);
            };

            int const ic = i0;
            int const jc = j0;
            Real const if0r = Real(if0);
            Real const jf0r = Real(jf0);
            Real const if1r = Real(nd_f.bigEnd(0));
            Real const jf1r = Real(nd_f.bigEnd(1));
            Real const hcx = Real(0.5) * Real(rx);
            Real const hcy = Real(0.5) * Real(ry);

            Real const cx0 = amrex::max(Real(ic)-hcx, if0r);
            Real const cx1 = amrex::min(Real(ic)+hcx, if1r);
            Real const cy0 = amrex::max(Real(jc)-hcy, jf0r);
            Real const cy1 = amrex::min(Real(jc)+hcy, jf1r);

            Real wx[3] = {Real(0.0), Real(0.0), Real(0.0)};
            Real wy[3] = {Real(0.0), Real(0.0), Real(0.0)};
            Real fxfrac[3] = {Real(0.0), Real(0.0), Real(0.0)};
            Real fyfrac[3] = {Real(0.0), Real(0.0), Real(0.0)};
            for (int oi = -1; oi <= 1; ++oi) {
                int const ip = ic + oi;
                Real const fx0 = amrex::max(Real(ip)-Real(0.5), if0r);
                Real const fx1 = amrex::min(Real(ip)+Real(0.5), if1r);
                wx[oi+1] = overlap_1d(cx0, cx1, fx0, fx1);
                Real const lx = amrex::max(Real(0.0), fx1-fx0);
                fxfrac[oi+1] = (lx > Real(0.0)) ? (wx[oi+1]/lx) : Real(0.0);
            }
            for (int oj = -1; oj <= 1; ++oj) {
                int const jp = jc + oj;
                Real const fy0 = amrex::max(Real(jp)-Real(0.5), jf0r);
                Real const fy1 = amrex::min(Real(jp)+Real(0.5), jf1r);
                wy[oj+1] = overlap_1d(cy0, cy1, fy0, fy1);
                Real const ly = amrex::max(Real(0.0), fy1-fy0);
                fyfrac[oj+1] = (ly > Real(0.0)) ? (wy[oj+1]/ly) : Real(0.0);
            }

            Real V = Real(0.0);
            for (int oj = -1; oj <= 1; ++oj) {
                for (int oi = -1; oi <= 1; ++oi) {
                    Real const w = fxfrac[oi+1] * fyfrac[oj+1];
                    if (w > Real(0.0)) {
                        V += w * fg(ic+oi, jc+oj, K, 0);
                    }
                }
            }

            Real Axm = Real(0.0);
            Real Axp = Real(0.0);
            for (int oj = -1; oj <= 1; ++oj) {
                Real const wyj = fyfrac[oj+1];
                if (wyj > Real(0.0)) {
                    Axm += wyj * fg(ic, jc+oj, K, 1);
                    Axp += wyj * fg(ic, jc+oj, K, 2);
                }
            }

            Real Aym = Real(0.0);
            Real Ayp = Real(0.0);
            for (int oi = -1; oi <= 1; ++oi) {
                Real const wxi = fxfrac[oi+1];
                if (wxi > Real(0.0)) {
                    Aym += wxi * fg(ic+oi, jc, K, 3);
                    Ayp += wxi * fg(ic+oi, jc, K, 4);
                }
            }

            // Keep EB measure coarsening unchanged in this step.
            Real Aeb = Real(0.0);
            for (int jj = 0; jj < ry; ++jj) {
                for (int ii = 0; ii < rx; ++ii) {
                    Aeb += fg(i0+ii, j0+jj, K, ngeom_comp-1);
                }
            }

            cg(I,J,K,0) = V;
            cg(I,J,K,1) = Axm;
            cg(I,J,K,2) = Axp;
            cg(I,J,K,3) = Aym;
            cg(I,J,K,4) = Ayp;
            cg(I,J,K,5) = Aeb;
#else
            Real V = Real(0.0);
            Real Aeb = Real(0.0);
            for (int kk = 0; kk < rz; ++kk) {
                for (int jj = 0; jj < ry; ++jj) {
                    for (int ii = 0; ii < rx; ++ii) {
                        V += fg(i0+ii, j0+jj, k0+kk, 0);
                        Aeb += fg(i0+ii, j0+jj, k0+kk, ngeom_comp-1);
                    }
                }
            }

            Real Axm = Real(0.0);
            Real Axp = Real(0.0);
            for (int kk = 0; kk < rz; ++kk) {
                for (int jj = 0; jj < ry; ++jj) {
                    Axm += fg(i0,      j0+jj, k0+kk, 1);
                    Axp += fg(i0+rx-1, j0+jj, k0+kk, 2);
                }
            }

            Real Aym = Real(0.0);
            Real Ayp = Real(0.0);
            for (int kk = 0; kk < rz; ++kk) {
                for (int ii = 0; ii < rx; ++ii) {
                    Aym += fg(i0+ii, j0,      k0+kk, 3);
                    Ayp += fg(i0+ii, j0+ry-1, k0+kk, 4);
                }
            }

            cg(I,J,K,0) = V;
            cg(I,J,K,1) = Axm;
            cg(I,J,K,2) = Axp;
            cg(I,J,K,3) = Aym;
            cg(I,J,K,4) = Ayp;
            Real Azm = Real(0.0);
            Real Azp = Real(0.0);
            for (int jj = 0; jj < ry; ++jj) {
                for (int ii = 0; ii < rx; ++ii) {
                    Azm += fg(i0+ii, j0+jj, k0,      5);
                    Azp += fg(i0+ii, j0+jj, k0+rz-1, 6);
                }
            }
            cg(I,J,K,5) = Azm;
            cg(I,J,K,6) = Azp;
            cg(I,J,K,7) = Aeb;
#endif
        });
    }

    cgeom.FillBoundary(m_geom[amrlev][cmglev].periodicity());
    m_eb_node_geom_user_provided[amrlev][cmglev] = 0;
}

#endif

#ifndef AMREX_USE_EB
bool
MLEBNodeFVLaplacian::useEBFVM (int amrlev, int mglev) const noexcept
{
    amrex::ignore_unused(amrlev, mglev);
    return false;
}
#endif

void
MLEBNodeFVLaplacian::applyInhomogNeumannTerm (int amrlev, MultiFab& rhs) const
{
    BL_PROFILE("MLEBNodeFVLaplacian::applyInhomogNeumannTerm()");

    bool has_inhomog_neumann = hasInhomogNeumannBC();
    bool has_robin = hasRobinBC();
#ifdef AMREX_USE_EB
    bool has_eb_inhomog_neumann = (amrlev < static_cast<int>(m_has_eb_inhomog_neumann.size()) &&
                                    m_has_eb_inhomog_neumann[amrlev] != 0 &&
                                    amrlev < static_cast<int>(m_eb_inhomog_neumann_cc.size()) &&
                                    m_eb_inhomog_neumann_cc[amrlev] != nullptr);
#else
    bool has_eb_inhomog_neumann = false;
#endif
    if (!has_inhomog_neumann && !has_robin && !has_eb_inhomog_neumann) { return; }

    AMREX_ASSERT_WITH_MESSAGE(amrlev >= 0 && amrlev < m_num_amr_levels,
                              "Invalid amrlev in applyInhomogNeumannTerm");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(getNComp() == 1,
                                     "MLEBNodeFVLaplacian Robin/Inhomogeneous Neumann currently supports ncomp=1");
    if (has_inhomog_neumann) {
        AMREX_ASSERT_WITH_MESSAGE(m_inhomog_neumann_bcval[amrlev] != nullptr,
                                  "Inhomogeneous Neumann BC data not set");
    }
    if (has_robin) {
        AMREX_ASSERT_WITH_MESSAGE(m_robin_bcval[amrlev] != nullptr,
                                  "Robin BC data not set");
    }

    const auto dxi = m_geom[amrlev][0].InvCellSizeArray();
    const auto dx = m_geom[amrlev][0].CellSizeArray();
    AMREX_D_TERM(const Real sx = m_sigma[0]*dxi[0];,
                 const Real sy = m_sigma[1]*dxi[1];,
                 const Real sz = m_sigma[2]*dxi[2];)
    const Box& domain = m_geom[amrlev][0].Domain();
    const Box& nd_domain = amrex::surroundingNodes(domain);

    // RZ-specific values (used only in 2D RZ paths). Keep defaults for 3D build.
    bool is_rz = false;
    Real dr = Real(0.0);
    Real rlo = Real(0.0);
    int i_r_axis = -1;
    int rz_metric_mode = 0;
    int rz_geom_weighted = 0;
#if (AMREX_SPACEDIM == 2)
    is_rz = static_cast<bool>(m_rz);
    dr = m_geom[amrlev][0].CellSize(0);
    rlo = m_geom[amrlev][0].ProbLo(0);
    i_r_axis = (rlo == Real(0.0)) ? nd_domain.smallEnd(0) : -1;
#ifdef AMREX_USE_EB
    rz_metric_mode = m_eb_fvm_rz_metric_mode;
    rz_geom_weighted = static_cast<int>(m_eb_fvm_rz_geom_weighted);
#endif
#endif

    MultiFab* neumann_data_mf = has_inhomog_neumann ? m_inhomog_neumann_bcval[amrlev].get() : nullptr;
    MultiFab* robin_data_mf = has_robin ? m_robin_bcval[amrlev].get() : nullptr;
    const Real eta_dirichlet = m_robin_eta_dirichlet;
    Real robin_rhs_scale = Real(1.0);
    {
        ParmParse pp;
        pp.query("robin_rhs_scale", robin_rhs_scale);
    }
#ifdef AMREX_USE_EB
    auto const* eb_factory = has_eb_inhomog_neumann
        ? dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][0].get()) : nullptr;
    if (eb_factory == nullptr) {
        has_eb_inhomog_neumann = false;
    }
    MultiFab eb_rhs_inc;
    if (has_eb_inhomog_neumann) {
        // EB flux redistribution can target nodes owned by an adjacent FAB.
        // Accumulate into one ghost layer first, then SumBoundary() below
        // folds ghost contributions onto owner nodes.
        eb_rhs_inc.define(rhs.boxArray(), rhs.DistributionMap(), 1, 1, MFInfo{}, rhs.Factory());
        eb_rhs_inc.setVal(Real(0.0));
    }
#if (AMREX_SPACEDIM == 2)
    constexpr int n_node_cand = 4;
#endif
#endif

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(rhs, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        Array4<Real> const& rhs_arr = rhs.array(mfi);
        Array4<Real const> neumann_data;
        Array4<Real const> robin_data;
        Array4<Real const> eb_geom;
        Array4<Real const> eb_levset;
        Array4<int const>  eb_dmsk;
        int do_physbc_eb_fvm = 0;
#ifdef AMREX_USE_EB
        if (useEBFVM(amrlev, 0) &&
            amrlev < static_cast<int>(m_eb_node_geom.size()) &&
            !m_eb_node_geom[amrlev].empty() &&
            m_eb_node_geom[amrlev][0] != nullptr)
        {
            auto const* fac = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][0].get());
            if (fac != nullptr && m_dirichlet_mask[amrlev][0] != nullptr) {
                eb_geom = m_eb_node_geom[amrlev][0]->const_array(mfi);
                eb_levset = fac->getLevelSet().const_array(mfi);
                eb_dmsk = m_dirichlet_mask[amrlev][0]->const_array(mfi);
                do_physbc_eb_fvm = 1;
            }
        }
#endif
        if (has_inhomog_neumann) {
            neumann_data = neumann_data_mf->const_array(mfi);
        }
        if (has_robin) {
            robin_data = robin_data_mf->const_array(mfi);
        }

        // x-low boundary (r=r_min in RZ)
        // g convention: g = dphi/dx along +x. Therefore low/high faces use
        // different signs when converted into RHS correction.
        // RZ factor (FVM derivation): r_i / (r_i + 0.25*dr)
        // Based on flux balance: flux = g * 2*pi*r*dz, volume = dz*pi*[r*dr + 0.25*dr^2]
        // For r=0 axis: axisymmetry requires dphi/dr = 0, inhomogNeumann is ignored
        if (has_inhomog_neumann && m_has_inhomog_neumann_lo[amrlev][0]) {
            const int i = nd_domain.smallEnd(0);
            if (i >= bx.smallEnd(0) && i <= bx.bigEnd(0)) {
                Box bndbox = bx;
                bndbox.setSmall(0, i);
                bndbox.setBig(0, i);

                if (do_physbc_eb_fvm) {
                    amrex::ParallelFor(bndbox, [=] AMREX_GPU_DEVICE (int ii, int jj, int kk) noexcept {
                        Real g = neumann_data(ii, jj, kk, neumann_face_comp(0,0,1));
#if (AMREX_SPACEDIM == 2)
                        Real coef = mlebndfvlap_physbc_rhscoef_2d_ebfvm
                            (1, 0, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, m_sigma[0],
                             static_cast<int>(is_rz), rz_metric_mode, rz_geom_weighted,
                             rlo, dr, nd_domain.smallEnd(0));
#else
                        Real coef = mlebndfvlap_physbc_rhscoef_3d_ebfvm
                            (1, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, m_sigma[0]);
#endif
                        rhs_arr(ii, jj, kk) += coef * g;
                    });
                } else
#if (AMREX_SPACEDIM == 2)
                if (is_rz) {
                    if (i == i_r_axis) {
                        // RZ axis (r=0): axisymmetry requires homogeneous Neumann (dphi/dr = 0)
                        // Inhomogeneous Neumann at r=0 has no physical meaning, ignore it
                    } else {
                        // RZ at r = r_min > 0
                        // factor = r_i / (r_i + 0.25*dr)
                        amrex::ParallelFor(bndbox, [=] AMREX_GPU_DEVICE (int ii, int jj, int kk) noexcept {
                            Real g = neumann_data(ii, jj, kk, neumann_face_comp(0,0,1));
                            Real r_i = rlo + Real(ii) * dr;
                            Real factor = r_i / (r_i + Real(0.25) * dr);
                            rhs_arr(ii, jj, kk) += Real(2.0) * sx * g * factor;
                        });
                    }
                } else
#endif
                {
                    // Cartesian case
                    amrex::ParallelFor(bndbox, [=] AMREX_GPU_DEVICE (int ii, int jj, int kk) noexcept {
                        Real g = neumann_data(ii, jj, kk, neumann_face_comp(0,0,1));
                        rhs_arr(ii, jj, kk) += Real(2.0) * sx * g;
                    });
                }
            }
        }

        // x-high boundary (r=r_max in RZ)
        // RZ factor (FVM derivation): r_i / (r_i - 0.25*dr)
        if (has_inhomog_neumann && m_has_inhomog_neumann_hi[amrlev][0]) {
            const int i = nd_domain.bigEnd(0);
            if (i >= bx.smallEnd(0) && i <= bx.bigEnd(0)) {
                Box bndbox = bx;
                bndbox.setSmall(0, i);
                bndbox.setBig(0, i);

                if (do_physbc_eb_fvm) {
                    amrex::ParallelFor(bndbox, [=] AMREX_GPU_DEVICE (int ii, int jj, int kk) noexcept {
                        Real g = neumann_data(ii, jj, kk, neumann_face_comp(1,0,1));
#if (AMREX_SPACEDIM == 2)
                        Real coef = mlebndfvlap_physbc_rhscoef_2d_ebfvm
                            (2, 0, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, m_sigma[0],
                             static_cast<int>(is_rz), rz_metric_mode, rz_geom_weighted,
                             rlo, dr, nd_domain.smallEnd(0));
#else
                        Real coef = mlebndfvlap_physbc_rhscoef_3d_ebfvm
                            (2, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, m_sigma[0]);
#endif
                        rhs_arr(ii, jj, kk) -= coef * g;
                    });
                } else
#if (AMREX_SPACEDIM == 2)
                if (is_rz) {
                    // RZ: factor = r_i / (r_i - 0.25*dr)
                    amrex::ParallelFor(bndbox, [=] AMREX_GPU_DEVICE (int ii, int jj, int kk) noexcept {
                        Real g = neumann_data(ii, jj, kk, neumann_face_comp(1,0,1));
                        Real r_i = rlo + Real(ii) * dr;
                        Real factor = r_i / (r_i - Real(0.25) * dr);
                        rhs_arr(ii, jj, kk) -= Real(2.0) * sx * g * factor;
                    });
                } else
#endif
                {
                    // Cartesian case
                    amrex::ParallelFor(bndbox, [=] AMREX_GPU_DEVICE (int ii, int jj, int kk) noexcept {
                        Real g = neumann_data(ii, jj, kk, neumann_face_comp(1,0,1));
                        rhs_arr(ii, jj, kk) -= Real(2.0) * sx * g;
                    });
                }
            }
        }

#if (AMREX_SPACEDIM >= 2)
        // y-low boundary (z=z_min in RZ)
        if (has_inhomog_neumann && m_has_inhomog_neumann_lo[amrlev][1]) {
            const int j = nd_domain.smallEnd(1);
            if (j >= bx.smallEnd(1) && j <= bx.bigEnd(1)) {
                Box bndbox = bx;
                bndbox.setSmall(1, j);
                bndbox.setBig(1, j);
                if (do_physbc_eb_fvm) {
                    amrex::ParallelFor(bndbox, [=] AMREX_GPU_DEVICE (int ii, int jj, int kk) noexcept {
                        Real g = neumann_data(ii, jj, kk, neumann_face_comp(2,0,1));
#if (AMREX_SPACEDIM == 2)
                        Real coef = mlebndfvlap_physbc_rhscoef_2d_ebfvm
                            (3, 1, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, m_sigma[1],
                             static_cast<int>(is_rz), rz_metric_mode, rz_geom_weighted,
                             rlo, dr, nd_domain.smallEnd(0));
#else
                        Real coef = mlebndfvlap_physbc_rhscoef_3d_ebfvm
                            (3, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, m_sigma[1]);
#endif
                        rhs_arr(ii, jj, kk) += coef * g;
                    });
                } else {
                    // For RZ, z-direction is same as Cartesian
                    amrex::ParallelFor(bndbox, [=] AMREX_GPU_DEVICE (int ii, int jj, int kk) noexcept {
                        Real g = neumann_data(ii, jj, kk, neumann_face_comp(2,0,1));
                        rhs_arr(ii, jj, kk) += 2.0_rt * sy * g;
                    });
                }
            }
        }

        // y-high boundary (z=z_max in RZ)
        if (has_inhomog_neumann && m_has_inhomog_neumann_hi[amrlev][1]) {
            const int j = nd_domain.bigEnd(1);
            if (j >= bx.smallEnd(1) && j <= bx.bigEnd(1)) {
                Box bndbox = bx;
                bndbox.setSmall(1, j);
                bndbox.setBig(1, j);
                if (do_physbc_eb_fvm) {
                    amrex::ParallelFor(bndbox, [=] AMREX_GPU_DEVICE (int ii, int jj, int kk) noexcept {
                        Real g = neumann_data(ii, jj, kk, neumann_face_comp(3,0,1));
#if (AMREX_SPACEDIM == 2)
                        Real coef = mlebndfvlap_physbc_rhscoef_2d_ebfvm
                            (4, 1, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, m_sigma[1],
                             static_cast<int>(is_rz), rz_metric_mode, rz_geom_weighted,
                             rlo, dr, nd_domain.smallEnd(0));
#else
                        Real coef = mlebndfvlap_physbc_rhscoef_3d_ebfvm
                            (4, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, m_sigma[1]);
#endif
                        rhs_arr(ii, jj, kk) -= coef * g;
                    });
                } else {
                    // For RZ, z-direction is same as Cartesian
                    amrex::ParallelFor(bndbox, [=] AMREX_GPU_DEVICE (int ii, int jj, int kk) noexcept {
                        Real g = neumann_data(ii, jj, kk, neumann_face_comp(3,0,1));
                        rhs_arr(ii, jj, kk) -= 2.0_rt * sy * g;
                    });
                }
            }
        }
#endif

#if (AMREX_SPACEDIM == 3)
        // z-low boundary
        if (has_inhomog_neumann && m_has_inhomog_neumann_lo[amrlev][2]) {
            const int k = nd_domain.smallEnd(2);
            if (k >= bx.smallEnd(2) && k <= bx.bigEnd(2)) {
                Box bndbox = bx;
                bndbox.setSmall(2, k);
                bndbox.setBig(2, k);
                if (do_physbc_eb_fvm) {
                    amrex::ParallelFor(bndbox, [=] AMREX_GPU_DEVICE (int ii, int jj, int kk) noexcept {
                        Real g = neumann_data(ii, jj, kk, neumann_face_comp(4,0,1));
                        Real coef = mlebndfvlap_physbc_rhscoef_3d_ebfvm
                            (5, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, m_sigma[2]);
                        rhs_arr(ii, jj, kk) += coef * g;
                    });
                } else {
                    amrex::ParallelFor(bndbox, [=] AMREX_GPU_DEVICE (int ii, int jj, int kk) noexcept {
                        Real g = neumann_data(ii, jj, kk, neumann_face_comp(4,0,1));
                        rhs_arr(ii, jj, kk) += 2.0_rt * sz * g;
                    });
                }
            }
        }

        // z-high boundary
        if (has_inhomog_neumann && m_has_inhomog_neumann_hi[amrlev][2]) {
            const int k = nd_domain.bigEnd(2);
            if (k >= bx.smallEnd(2) && k <= bx.bigEnd(2)) {
                Box bndbox = bx;
                bndbox.setSmall(2, k);
                bndbox.setBig(2, k);
                if (do_physbc_eb_fvm) {
                    amrex::ParallelFor(bndbox, [=] AMREX_GPU_DEVICE (int ii, int jj, int kk) noexcept {
                        Real g = neumann_data(ii, jj, kk, neumann_face_comp(5,0,1));
                        Real coef = mlebndfvlap_physbc_rhscoef_3d_ebfvm
                            (6, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, m_sigma[2]);
                        rhs_arr(ii, jj, kk) -= coef * g;
                    });
                } else {
                    amrex::ParallelFor(bndbox, [=] AMREX_GPU_DEVICE (int ii, int jj, int kk) noexcept {
                        Real g = neumann_data(ii, jj, kk, neumann_face_comp(5,0,1));
                        rhs_arr(ii, jj, kk) -= 2.0_rt * sz * g;
                    });
                }
            }
        }
#endif

        // Robin RHS correction from g = f/b.
        bool do_robin = has_robin;
        if (do_robin) {
            if (m_has_robin_lo[amrlev][0]) {
                const int i = nd_domain.smallEnd(0);
                if (i >= bx.smallEnd(0) && i <= bx.bigEnd(0)) {
                    Box bndbox = bx;
                    bndbox.setSmall(0, i);
                    bndbox.setBig(0, i);
                    amrex::ParallelFor(bndbox, [=] AMREX_GPU_DEVICE (int ii, int jj, int kk) noexcept {
                        Real a = robin_data(ii,jj,kk,robin_coeff_comp(0,0));
                        Real b = robin_data(ii,jj,kk,robin_coeff_comp(0,1));
                        Real f = robin_data(ii,jj,kk,robin_coeff_comp(0,2));
                        if (a == Real(0.0) && b == Real(0.0)) {
                            AMREX_ASSERT(false);
                        } else if (b != Real(0.0)) {
                            Real eta = amrex::Math::abs(a/(b*dxi[0]));
                            if (eta <= eta_dirichlet) {
#if (AMREX_SPACEDIM == 2)
                                if (do_physbc_eb_fvm) {
                                    Real coef = mlebndfvlap_physbc_rhscoef_2d_ebfvm
                                        (1, 0, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, m_sigma[0],
                                         static_cast<int>(is_rz), rz_metric_mode, rz_geom_weighted,
                                         rlo, dr, nd_domain.smallEnd(0));
                                    rhs_arr(ii,jj,kk) += coef * (robin_rhs_scale*(f/b));
                                } else if (is_rz) {
                                    Real r_i = rlo + Real(ii) * dr;
                                    Real factor = r_i / (r_i + Real(0.25) * dr);
                                    rhs_arr(ii,jj,kk) += Real(2.0) * sx * (robin_rhs_scale*(f/b)) * factor;
                                } else
#endif
                                {
#if (AMREX_SPACEDIM == 3)
                                    if (do_physbc_eb_fvm) {
                                        Real coef = mlebndfvlap_physbc_rhscoef_3d_ebfvm
                                            (1, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, m_sigma[0]);
                                        rhs_arr(ii,jj,kk) += coef * (robin_rhs_scale*(f/b));
                                    } else
#endif
                                rhs_arr(ii,jj,kk) += Real(2.0) * sx * (robin_rhs_scale*(f/b));
                                }
                            }
                        }
                    });
                }
            }

            if (m_has_robin_hi[amrlev][0]) {
                const int i = nd_domain.bigEnd(0);
                if (i >= bx.smallEnd(0) && i <= bx.bigEnd(0)) {
                    Box bndbox = bx;
                    bndbox.setSmall(0, i);
                    bndbox.setBig(0, i);
                    amrex::ParallelFor(bndbox, [=] AMREX_GPU_DEVICE (int ii, int jj, int kk) noexcept {
                        Real a = robin_data(ii,jj,kk,robin_coeff_comp(1,0));
                        Real b = robin_data(ii,jj,kk,robin_coeff_comp(1,1));
                        Real f = robin_data(ii,jj,kk,robin_coeff_comp(1,2));
                        if (a == Real(0.0) && b == Real(0.0)) {
                            AMREX_ASSERT(false);
                        } else if (b != Real(0.0)) {
                            Real eta = amrex::Math::abs(a/(b*dxi[0]));
                            if (eta <= eta_dirichlet) {
#if (AMREX_SPACEDIM == 2)
                                if (do_physbc_eb_fvm) {
                                    Real coef = mlebndfvlap_physbc_rhscoef_2d_ebfvm
                                        (2, 0, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, m_sigma[0],
                                         static_cast<int>(is_rz), rz_metric_mode, rz_geom_weighted,
                                         rlo, dr, nd_domain.smallEnd(0));
                                    rhs_arr(ii,jj,kk) -= coef * (robin_rhs_scale*(f/b));
                                } else if (is_rz) {
                                    Real r_i = rlo + Real(ii) * dr;
                                    Real factor = r_i / (r_i - Real(0.25) * dr);
                                    rhs_arr(ii,jj,kk) -= Real(2.0) * sx * (robin_rhs_scale*(f/b)) * factor;
                                } else
#endif
                                {
#if (AMREX_SPACEDIM == 3)
                                    if (do_physbc_eb_fvm) {
                                        Real coef = mlebndfvlap_physbc_rhscoef_3d_ebfvm
                                            (2, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, m_sigma[0]);
                                        rhs_arr(ii,jj,kk) -= coef * (robin_rhs_scale*(f/b));
                                    } else
#endif
                                rhs_arr(ii,jj,kk) -= Real(2.0) * sx * (robin_rhs_scale*(f/b));
                                }
                            }
                        }
                    });
                }
            }

#if (AMREX_SPACEDIM >= 2)
            if (m_has_robin_lo[amrlev][1]) {
                const int j = nd_domain.smallEnd(1);
                if (j >= bx.smallEnd(1) && j <= bx.bigEnd(1)) {
                    Box bndbox = bx;
                    bndbox.setSmall(1, j);
                    bndbox.setBig(1, j);
                    amrex::ParallelFor(bndbox, [=] AMREX_GPU_DEVICE (int ii, int jj, int kk) noexcept {
                        Real a = robin_data(ii,jj,kk,robin_coeff_comp(2,0));
                        Real b = robin_data(ii,jj,kk,robin_coeff_comp(2,1));
                        Real f = robin_data(ii,jj,kk,robin_coeff_comp(2,2));
                        if (a == Real(0.0) && b == Real(0.0)) {
                            AMREX_ASSERT(false);
                        } else if (b != Real(0.0)) {
                            Real eta = amrex::Math::abs(a/(b*dxi[1]));
                            if (eta <= eta_dirichlet) {
                                if (do_physbc_eb_fvm) {
#if (AMREX_SPACEDIM == 2)
                                    Real coef = mlebndfvlap_physbc_rhscoef_2d_ebfvm
                                        (3, 1, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, m_sigma[1],
                                         static_cast<int>(is_rz), rz_metric_mode, rz_geom_weighted,
                                         rlo, dr, nd_domain.smallEnd(0));
#else
                                    Real coef = mlebndfvlap_physbc_rhscoef_3d_ebfvm
                                        (3, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, m_sigma[1]);
#endif
                                    rhs_arr(ii,jj,kk) += coef * (robin_rhs_scale*(f/b));
                                } else {
                                    rhs_arr(ii,jj,kk) += Real(2.0) * sy * (robin_rhs_scale*(f/b));
                                }
                            }
                        }
                    });
                }
            }

            if (m_has_robin_hi[amrlev][1]) {
                const int j = nd_domain.bigEnd(1);
                if (j >= bx.smallEnd(1) && j <= bx.bigEnd(1)) {
                    Box bndbox = bx;
                    bndbox.setSmall(1, j);
                    bndbox.setBig(1, j);
                    amrex::ParallelFor(bndbox, [=] AMREX_GPU_DEVICE (int ii, int jj, int kk) noexcept {
                        Real a = robin_data(ii,jj,kk,robin_coeff_comp(3,0));
                        Real b = robin_data(ii,jj,kk,robin_coeff_comp(3,1));
                        Real f = robin_data(ii,jj,kk,robin_coeff_comp(3,2));
                        if (a == Real(0.0) && b == Real(0.0)) {
                            AMREX_ASSERT(false);
                        } else if (b != Real(0.0)) {
                            Real eta = amrex::Math::abs(a/(b*dxi[1]));
                            if (eta <= eta_dirichlet) {
                                if (do_physbc_eb_fvm) {
#if (AMREX_SPACEDIM == 2)
                                    Real coef = mlebndfvlap_physbc_rhscoef_2d_ebfvm
                                        (4, 1, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, m_sigma[1],
                                         static_cast<int>(is_rz), rz_metric_mode, rz_geom_weighted,
                                         rlo, dr, nd_domain.smallEnd(0));
#else
                                    Real coef = mlebndfvlap_physbc_rhscoef_3d_ebfvm
                                        (4, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, m_sigma[1]);
#endif
                                    rhs_arr(ii,jj,kk) -= coef * (robin_rhs_scale*(f/b));
                                } else {
                                    rhs_arr(ii,jj,kk) -= Real(2.0) * sy * (robin_rhs_scale*(f/b));
                                }
                            }
                        }
                    });
                }
            }
#endif

#if (AMREX_SPACEDIM == 3)
            if (m_has_robin_lo[amrlev][2]) {
                const int k = nd_domain.smallEnd(2);
                if (k >= bx.smallEnd(2) && k <= bx.bigEnd(2)) {
                    Box bndbox = bx;
                    bndbox.setSmall(2, k);
                    bndbox.setBig(2, k);
                    amrex::ParallelFor(bndbox, [=] AMREX_GPU_DEVICE (int ii, int jj, int kk) noexcept {
                        Real a = robin_data(ii,jj,kk,robin_coeff_comp(4,0));
                        Real b = robin_data(ii,jj,kk,robin_coeff_comp(4,1));
                        Real f = robin_data(ii,jj,kk,robin_coeff_comp(4,2));
                        if (a == Real(0.0) && b == Real(0.0)) {
                            AMREX_ASSERT(false);
                        } else if (b != Real(0.0)) {
                            Real eta = amrex::Math::abs(a/(b*dxi[2]));
                            if (eta <= eta_dirichlet) {
                                if (do_physbc_eb_fvm) {
                                    Real coef = mlebndfvlap_physbc_rhscoef_3d_ebfvm
                                        (5, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, m_sigma[2]);
                                    rhs_arr(ii,jj,kk) += coef * (robin_rhs_scale*(f/b));
                                } else {
                                    rhs_arr(ii,jj,kk) += Real(2.0) * sz * (robin_rhs_scale*(f/b));
                                }
                            }
                        }
                    });
                }
            }

            if (m_has_robin_hi[amrlev][2]) {
                const int k = nd_domain.bigEnd(2);
                if (k >= bx.smallEnd(2) && k <= bx.bigEnd(2)) {
                    Box bndbox = bx;
                    bndbox.setSmall(2, k);
                    bndbox.setBig(2, k);
                    amrex::ParallelFor(bndbox, [=] AMREX_GPU_DEVICE (int ii, int jj, int kk) noexcept {
                        Real a = robin_data(ii,jj,kk,robin_coeff_comp(5,0));
                        Real b = robin_data(ii,jj,kk,robin_coeff_comp(5,1));
                        Real f = robin_data(ii,jj,kk,robin_coeff_comp(5,2));
                        if (a == Real(0.0) && b == Real(0.0)) {
                            AMREX_ASSERT(false);
                        } else if (b != Real(0.0)) {
                            Real eta = amrex::Math::abs(a/(b*dxi[2]));
                            if (eta <= eta_dirichlet) {
                                if (do_physbc_eb_fvm) {
                                    Real coef = mlebndfvlap_physbc_rhscoef_3d_ebfvm
                                        (6, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, m_sigma[2]);
                                    rhs_arr(ii,jj,kk) -= coef * (robin_rhs_scale*(f/b));
                                } else {
                                    rhs_arr(ii,jj,kk) -= Real(2.0) * sz * (robin_rhs_scale*(f/b));
                                }
                            }
                        }
                    });
                }
            }
#endif
        }

#ifdef AMREX_USE_EB
#if (AMREX_SPACEDIM == 2)
        if (has_eb_inhomog_neumann && eb_factory->getBndryArea().ok(mfi)) {
            bool const use_eb_fvm = useEBFVM(amrlev, 0);
            Array4<Real const> const& gn_arr = m_eb_inhomog_neumann_cc[amrlev]->const_array(mfi);
            Array4<Real const> const& ba_arr = eb_factory->getBndryArea().const_array(mfi);
            Array4<Real const> const& bc_arr = eb_factory->getBndryCent().const_array(mfi);
            Array4<Real const> const& bn_arr = eb_factory->getBndryNormal().const_array(mfi);
            Array4<EBCellFlag const> const& flg_arr = eb_factory->getMultiEBCellFlagFab().const_array(mfi);
            Array4<int const> const& dmsk_arr = m_dirichlet_mask[amrlev][0]->const_array(mfi);
            Array4<Real const> geom_arr;
            bool const have_geom = (amrlev < static_cast<int>(m_eb_node_geom.size()) &&
                                    0 < static_cast<int>(m_eb_node_geom[amrlev].size()) &&
                                    m_eb_node_geom[amrlev][0] != nullptr);
            if (have_geom) {
                geom_arr = m_eb_node_geom[amrlev][0]->const_array(mfi);
            }
            Array4<Real> const& ebinc_arr = eb_rhs_inc.array(mfi);

            // Iterate only over cells owned by the current cell-centered EB
            // FAB.  Deriving cells from the nodal rhs FAB and growing high
            // crosses cell-FAB boundaries in multi-box layouts, which can
            // lose or double count EB flux.  Node targets may still land in
            // eb_rhs_inc ghost cells and are summed to owners below.
            Box ccbx = (*m_eb_inhomog_neumann_cc[amrlev])[mfi].box();
            ccbx &= m_geom[amrlev][0].Domain();

            Box const ndfab = eb_rhs_inc[mfi].box();
            int const ndfab_lo_x = ndfab.smallEnd(0);
            int const ndfab_hi_x = ndfab.bigEnd(0);
            int const ndfab_lo_y = ndfab.smallEnd(1);
            int const ndfab_hi_y = ndfab.bigEnd(1);
            Real const dx2 = m_geom[amrlev][0].CellSize(0);
            Real const dy2 = m_geom[amrlev][0].CellSize(1);
            Real const node_vol = Real(0.25) * dx2 * dy2;
            Real const inv_node_vol = Real(1.0) / node_vol;
            Real const sigma_eb = m_sigma[0];
            int const len_mode = m_eb_inhomog_neumann_length_mode;
            Real const flux_scale = m_eb_inhomog_neumann_flux_scale;
            int const redist_mode = m_eb_inhomog_neumann_redist_mode;
            int const rz_fvm_integral_mode =
                (use_eb_fvm && is_rz && (m_eb_fvm_rz_metric_mode != 0)) ? 1 : 0;

            amrex::ParallelFor(ccbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                mlebndfvlap_eb_inhom_neu_inject_2d(
                    i, j, k,
                    ebinc_arr,
                    gn_arr, ba_arr, bc_arr, bn_arr, flg_arr, dmsk_arr,
                    geom_arr, static_cast<int>(have_geom),
                    static_cast<int>(use_eb_fvm),
                    static_cast<int>(is_rz), rz_fvm_integral_mode, rz_geom_weighted,
                    rlo, dx2, dy2,
                    node_vol, inv_node_vol,
                    sigma_eb, len_mode, flux_scale, redist_mode,
                    nd_domain.smallEnd(0), nd_domain.bigEnd(0),
                    nd_domain.smallEnd(1), nd_domain.bigEnd(1),
                    ndfab_lo_x, ndfab_hi_x, ndfab_lo_y, ndfab_hi_y);
            });
        }
#endif
#if (AMREX_SPACEDIM == 3)
        if (has_eb_inhomog_neumann && eb_factory->getBndryArea().ok(mfi)) {
            bool const use_eb_fvm = useEBFVM(amrlev, 0);
            Array4<Real const> const& gn_arr = m_eb_inhomog_neumann_cc[amrlev]->const_array(mfi);
            Array4<Real const> const& ba_arr = eb_factory->getBndryArea().const_array(mfi);
            Array4<Real const> const& bc_arr = eb_factory->getBndryCent().const_array(mfi);
            Array4<Real const> const& bn_arr = eb_factory->getBndryNormal().const_array(mfi);
            Array4<EBCellFlag const> const& flg_arr = eb_factory->getMultiEBCellFlagFab().const_array(mfi);
            Array4<int const> const& dmsk_arr = m_dirichlet_mask[amrlev][0]->const_array(mfi);
            Array4<Real const> geom_arr;
            bool const have_geom = (amrlev < static_cast<int>(m_eb_node_geom.size()) &&
                                    0 < static_cast<int>(m_eb_node_geom[amrlev].size()) &&
                                    m_eb_node_geom[amrlev][0] != nullptr);
            if (have_geom) {
                geom_arr = m_eb_node_geom[amrlev][0]->const_array(mfi);
            }
            Array4<Real> const& ebinc_arr = eb_rhs_inc.array(mfi);

            Box ccbx = (*m_eb_inhomog_neumann_cc[amrlev])[mfi].box();
            ccbx &= m_geom[amrlev][0].Domain();

            Box const ndfab = eb_rhs_inc[mfi].box();
            int const ndfab_lo_x = ndfab.smallEnd(0);
            int const ndfab_hi_x = ndfab.bigEnd(0);
            int const ndfab_lo_y = ndfab.smallEnd(1);
            int const ndfab_hi_y = ndfab.bigEnd(1);
            int const ndfab_lo_z = ndfab.smallEnd(2);
            int const ndfab_hi_z = ndfab.bigEnd(2);
            Real const dx3 = m_geom[amrlev][0].CellSize(0);
            Real const dy3 = m_geom[amrlev][0].CellSize(1);
            Real const dz3 = m_geom[amrlev][0].CellSize(2);
            Real const node_vol = Real(0.125) * dx3 * dy3 * dz3;
            Real const sigma_eb = m_sigma[0];
            int const len_mode = m_eb_inhomog_neumann_length_mode;
            Real const flux_scale = m_eb_inhomog_neumann_flux_scale;
            int const redist_mode = m_eb_inhomog_neumann_redist_mode;

            amrex::ParallelFor(ccbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                mlebndfvlap_eb_inhom_neu_inject_3d(
                    i, j, k,
                    ebinc_arr,
                    gn_arr, ba_arr, bc_arr, bn_arr, flg_arr, dmsk_arr,
                    geom_arr, static_cast<int>(have_geom),
                    static_cast<int>(use_eb_fvm), redist_mode,
                    sigma_eb, len_mode, flux_scale,
                    dx3, dy3, dz3, node_vol,
                    nd_domain.smallEnd(0), nd_domain.bigEnd(0),
                    nd_domain.smallEnd(1), nd_domain.bigEnd(1),
                    nd_domain.smallEnd(2), nd_domain.bigEnd(2),
                    ndfab_lo_x, ndfab_hi_x,
                    ndfab_lo_y, ndfab_hi_y,
                    ndfab_lo_z, ndfab_hi_z);
            });
        }
#endif
#endif
    }

#ifdef AMREX_USE_EB
    if (has_eb_inhomog_neumann) {
        eb_rhs_inc.SumBoundary(0, 1, IntVect(1), m_geom[amrlev][0].periodicity());
        rhs.plus(eb_rhs_inc, 0, 1, 0);
    }
#endif
}

#ifdef AMREX_USE_EB

void
MLEBNodeFVLaplacian::setEBDirichlet (Real a_phi_eb)
{
    m_s_phi_eb = a_phi_eb;
}

void
MLEBNodeFVLaplacian::define (const Vector<Geometry>& a_geom,
                             const Vector<BoxArray>& a_grids,
                             const Vector<DistributionMapping>& a_dmap,
                             const LPInfo& a_info,
                             const Vector<EBFArrayBoxFactory const*>& a_factory)
{
    static_assert(AMREX_SPACEDIM > 1, "MLEBNodeFVLaplacian: 1D not supported");

    BL_PROFILE("MLEBNodeFVLaplacian::define()");

    // This makes sure grids are cell-centered;
    Vector<BoxArray> cc_grids = a_grids;
    for (auto& ba : cc_grids) {
        ba.enclosedCells();
    }

    if (a_grids.size() > 1) {
        amrex::Abort("MLEBNodeFVLaplacian: multi-level not supported");
    }

    Vector<FabFactory<FArrayBox> const*> _factory;
    for (const auto *x : a_factory) {
        _factory.push_back(static_cast<FabFactory<FArrayBox> const*>(x));
    }

    int eb_limit_coarsening = true;
    m_coarsening_strategy = CoarseningStrategy::Sigma; // This will fill nodes outside Neumann BC
    MLNodeLinOp::define(a_geom, cc_grids, a_dmap, a_info, _factory, eb_limit_coarsening);

    m_sigma_mf.resize(this->m_num_amr_levels);
    for (int ilev = 0; ilev < this->m_num_amr_levels; ++ilev) {
        m_sigma_mf[ilev].resize(this->m_num_mg_levels[ilev]);
    }
    m_eb_inhomog_neumann_cc.resize(this->m_num_amr_levels);
    m_has_eb_inhomog_neumann.resize(this->m_num_amr_levels, 0);
    m_eb_node_geom.resize(this->m_num_amr_levels);
    m_eb_node_geom_user_provided.resize(this->m_num_amr_levels);
    for (int ilev = 0; ilev < this->m_num_amr_levels; ++ilev) {
        m_eb_node_geom[ilev].resize(this->m_num_mg_levels[ilev]);
        m_eb_node_geom_user_provided[ilev].resize(this->m_num_mg_levels[ilev], 0);
    }

}

#endif

void
MLEBNodeFVLaplacian::define (const Vector<Geometry>& a_geom,
                             const Vector<BoxArray>& a_grids,
                             const Vector<DistributionMapping>& a_dmap,
                             const LPInfo& a_info)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(AMREX_SPACEDIM>1, "MLEBNodeFVLaplacian: 1D not supported");

    BL_PROFILE("MLEBNodeFVLaplacian::define()");

    // This makes sure grids are cell-centered;
    Vector<BoxArray> cc_grids = a_grids;
    for (auto& ba : cc_grids) {
        ba.enclosedCells();
    }

    if (a_grids.size() > 1) {
        amrex::Abort("MLEBNodeFVLaplacian: multi-level not supported");
    }

    m_coarsening_strategy = CoarseningStrategy::Sigma; // This will fill nodes outside Neumann BC
    MLNodeLinOp::define(a_geom, cc_grids, a_dmap, a_info);

    m_sigma_mf.resize(this->m_num_amr_levels);
    for (int ilev = 0; ilev < this->m_num_amr_levels; ++ilev) {
        m_sigma_mf[ilev].resize(this->m_num_mg_levels[ilev]);
    }
}

#ifdef AMREX_USE_EB
std::unique_ptr<FabFactory<FArrayBox> >
MLEBNodeFVLaplacian::makeFactory (int amrlev, int mglev) const
{
    if (EB2::TopIndexSpaceIfPresent()) {
        return makeEBFabFactory(m_geom[amrlev][mglev],
                                m_grids[amrlev][mglev],
                                m_dmap[amrlev][mglev],
                                {1,1,1}, EBSupport::full);
    } else {
        return MLNodeLinOp::makeFactory(amrlev, mglev);
    }
}
#endif

void
MLEBNodeFVLaplacian::restriction (int amrlev, int cmglev, MultiFab& crse, MultiFab& fine) const
{
    BL_PROFILE("MLEBNodeFVLaplacian::restriction()");

    applyBC(amrlev, cmglev-1, fine, BCMode::Homogeneous, StateMode::Solution);

    IntVect const ratio = (amrlev > 0) ? IntVect(2) : mg_coarsen_ratio_vec[cmglev-1];
    int semicoarsening_dir = info.semicoarsening_direction;

    bool need_parallel_copy = !amrex::isMFIterSafe(crse, fine);
    MultiFab cfine;
    if (need_parallel_copy) {
        const BoxArray& ba = amrex::coarsen(fine.boxArray(), ratio);
        cfine.define(ba, fine.DistributionMap(), 1, 0);
    }

    MultiFab* pcrse = (need_parallel_copy) ? &cfine : &crse;
    const iMultiFab& dmsk = *m_dirichlet_mask[amrlev][cmglev-1];
    const iMultiFab& cdmsk_src = *m_dirichlet_mask[amrlev][cmglev];
    bool const do_eb_fvm = useEBFVM(amrlev, cmglev-1);
    int use_induced_mass = 0;
    int use_integral_residual = 0;
    int p_mode = 0;
    int skip_coarse_covered = 0;
#ifdef AMREX_USE_EB
    use_induced_mass = m_eb_fvm_restriction_use_induced_mass ? 1 : 0;
    use_integral_residual =
        (do_eb_fvm && m_rz && m_eb_fvm_rz_metric_mode != 0) ? 1 : 0;
    bool is_periodic = false;
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        is_periodic = is_periodic || m_geom[amrlev][cmglev-1].isPeriodic(idim);
    }
    p_mode = (m_eb_fvm_p_mode < 0)
        ? (is_periodic ? 0 : 1)
        : amrex::max(0, amrex::min(m_eb_fvm_p_mode, 2));
    skip_coarse_covered = m_eb_fvm_transfer_skip_coarse_covered ? 1 : 0;
#endif
    MultiFab const* fgeom_mf = nullptr;
    MultiFab const* cgeom_mf = nullptr;
    std::unique_ptr<MultiFab> fgeom_aligned;
    std::unique_ptr<MultiFab> cgeom_aligned;
    std::unique_ptr<iMultiFab> cdmsk_aligned;
    iMultiFab const* cdmsk = &cdmsk_src;
#ifdef AMREX_USE_EB
    if (do_eb_fvm) {
        fgeom_mf = m_eb_node_geom[amrlev][cmglev-1].get();
        cgeom_mf = m_eb_node_geom[amrlev][cmglev].get();
        if (fgeom_mf->boxArray() != fine.boxArray() ||
            fgeom_mf->DistributionMap() != fine.DistributionMap())
        {
            fgeom_aligned = std::make_unique<MultiFab>(
                fine.boxArray(), fine.DistributionMap(), fgeom_mf->nComp(),
                fgeom_mf->nGrowVect());
            fgeom_aligned->setVal(Real(0.0));
            fgeom_aligned->ParallelCopy(*fgeom_mf, 0, 0, fgeom_mf->nComp(),
                                        fgeom_mf->nGrowVect(), fgeom_aligned->nGrowVect(),
                                        m_geom[amrlev][cmglev-1].periodicity());
            fgeom_mf = fgeom_aligned.get();
        }
        if (cgeom_mf->boxArray() != pcrse->boxArray() ||
            cgeom_mf->DistributionMap() != pcrse->DistributionMap())
        {
            cgeom_aligned = std::make_unique<MultiFab>(
                pcrse->boxArray(), pcrse->DistributionMap(), cgeom_mf->nComp(),
                cgeom_mf->nGrowVect());
            cgeom_aligned->setVal(Real(0.0));
            cgeom_aligned->ParallelCopy(*cgeom_mf, 0, 0, cgeom_mf->nComp(),
                                        cgeom_mf->nGrowVect(), cgeom_aligned->nGrowVect(),
                                        m_geom[amrlev][cmglev].periodicity());
            cgeom_mf = cgeom_aligned.get();
        }
        if (cdmsk->boxArray() != pcrse->boxArray() ||
            cdmsk->DistributionMap() != pcrse->DistributionMap())
        {
            cdmsk_aligned = std::make_unique<iMultiFab>(
                pcrse->boxArray(), pcrse->DistributionMap(), cdmsk->nComp(),
                cdmsk->nGrowVect());
            cdmsk_aligned->setVal(0);
            cdmsk_aligned->ParallelCopy(*cdmsk, 0, 0, cdmsk->nComp(),
                                        cdmsk->nGrowVect(), cdmsk_aligned->nGrowVect(),
                                        m_geom[amrlev][cmglev].periodicity());
            cdmsk = cdmsk_aligned.get();
        }
    }
#endif
    Box const fnd_domain = amrex::surroundingNodes(m_geom[amrlev][cmglev-1].Domain());
    Box const cnd_domain = amrex::surroundingNodes(m_geom[amrlev][cmglev].Domain());
    int const flo = fnd_domain.smallEnd(0);
    int const fhi = fnd_domain.bigEnd(0);
    int const jflo = fnd_domain.smallEnd(1);
    int const jfhi = fnd_domain.bigEnd(1);
    int const clo = cnd_domain.smallEnd(0);
    int const chi = cnd_domain.bigEnd(0);
    int const jclo = cnd_domain.smallEnd(1);
    int const jchi = cnd_domain.bigEnd(1);
    int const per0 = m_geom[amrlev][cmglev-1].isPeriodic(0) ? 1 : 0;
    int const per1 = m_geom[amrlev][cmglev-1].isPeriodic(1) ? 1 : 0;

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(*pcrse, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        Array4<Real> cfab = pcrse->array(mfi);
        Array4<Real const> const& ffab = fine.const_array(mfi);
        Array4<int const> const& mfab = dmsk.const_array(mfi);
        if (ratio == 2) {
            if (do_eb_fvm) {
                Array4<Real const> const& gfab = fgeom_mf->const_array(mfi);
                Array4<Real const> const& cgfab = cgeom_mf->const_array(mfi);
                Array4<int const> const& cmfab = cdmsk->const_array(mfi);
                AMREX_HOST_DEVICE_PARALLEL_FOR_3D(bx, i, j, k,
                {
#if (AMREX_SPACEDIM == 2)
                    mlebndfvlap_fvm_restriction(i,j,k,cfab,ffab,mfab,cmfab,gfab,cgfab,
                                                use_induced_mass,use_integral_residual,p_mode,
                                                skip_coarse_covered,
                                                flo,fhi,jflo,jfhi,clo,chi,jclo,jchi,per0,per1);
#else
                    mlebndfvlap_fvm_restriction(i,j,k,cfab,ffab,mfab,gfab);
#endif
                });
            } else {
                AMREX_HOST_DEVICE_PARALLEL_FOR_3D(bx, i, j, k,
                {
                    mlndlap_restriction(i,j,k,cfab,ffab,mfab);
                });
            }
        } else {
            if (do_eb_fvm) {
                Array4<Real const> const& gfab = fgeom_mf->const_array(mfi);
                Array4<Real const> const& cgfab = cgeom_mf->const_array(mfi);
                Array4<int const> const& cmfab = cdmsk->const_array(mfi);
                AMREX_HOST_DEVICE_PARALLEL_FOR_3D(bx, i, j, k,
                {
#if (AMREX_SPACEDIM == 2)
                    mlebndfvlap_fvm_semi_restriction(i,j,k,cfab,ffab,mfab,cmfab,gfab,cgfab,
                                                     semicoarsening_dir,use_induced_mass,
                                                     use_integral_residual,p_mode,
                                                     skip_coarse_covered,
                                                     flo,fhi,jflo,jfhi,clo,chi,jclo,jchi,per0,per1);
#else
                    mlebndfvlap_fvm_semi_restriction(i,j,k,cfab,ffab,mfab,gfab,semicoarsening_dir);
#endif
                });
            } else {
                AMREX_HOST_DEVICE_PARALLEL_FOR_3D(bx, i, j, k,
                {
                    mlndlap_semi_restriction(i,j,k,cfab,ffab,mfab, semicoarsening_dir);
                });
            }
        }
    }

    if (need_parallel_copy) {
        crse.ParallelCopy(cfine);
    }
}

void
MLEBNodeFVLaplacian::interpolation (int amrlev, int fmglev, MultiFab& fine,
                                    const MultiFab& crse) const
{
    BL_PROFILE("MLEBNodeFVLaplacian::interpolation()");

    IntVect const ratio = (amrlev > 0) ? IntVect(2) : mg_coarsen_ratio_vec[fmglev];
    int semicoarsening_dir = info.semicoarsening_direction;

    bool need_parallel_copy = !amrex::isMFIterSafe(crse, fine);
    MultiFab cfine;
    const MultiFab* cmf = &crse;
    if (need_parallel_copy) {
        const BoxArray& ba = amrex::coarsen(fine.boxArray(), ratio);
        cfine.define(ba, fine.DistributionMap(), 1, 0);
        cfine.ParallelCopy(crse);
        cmf = &cfine;
    }

    const iMultiFab& dmsk = *m_dirichlet_mask[amrlev][fmglev];
    const iMultiFab& cdmsk_src = *m_dirichlet_mask[amrlev][fmglev+1];
    bool const do_eb_fvm = useEBFVM(amrlev, fmglev);
    int p_mode = 0;
    int skip_coarse_covered = 0;
#ifdef AMREX_USE_EB
    bool is_periodic = false;
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        is_periodic = is_periodic || m_geom[amrlev][fmglev].isPeriodic(idim);
    }
    p_mode = (m_eb_fvm_p_mode < 0)
        ? (is_periodic ? 0 : 1)
        : amrex::max(0, amrex::min(m_eb_fvm_p_mode, 2));
    skip_coarse_covered = m_eb_fvm_transfer_skip_coarse_covered ? 1 : 0;
#endif
    MultiFab const* cgeom_mf = nullptr;
    std::unique_ptr<MultiFab> cgeom_aligned;
    iMultiFab const* cdmsk = &cdmsk_src;
    std::unique_ptr<iMultiFab> cdmsk_aligned;
#ifdef AMREX_USE_EB
    if (do_eb_fvm && (fmglev+1) < static_cast<int>(m_eb_node_geom[amrlev].size())) {
        cgeom_mf = m_eb_node_geom[amrlev][fmglev+1].get();
        if (cgeom_mf != nullptr &&
            (cgeom_mf->boxArray() != cmf->boxArray() ||
             cgeom_mf->DistributionMap() != cmf->DistributionMap()))
        {
            cgeom_aligned = std::make_unique<MultiFab>(
                cmf->boxArray(), cmf->DistributionMap(), cgeom_mf->nComp(),
                cgeom_mf->nGrowVect());
            cgeom_aligned->setVal(Real(0.0));
            cgeom_aligned->ParallelCopy(*cgeom_mf, 0, 0, cgeom_mf->nComp(),
                                        cgeom_mf->nGrowVect(), cgeom_aligned->nGrowVect(),
                                        m_geom[amrlev][fmglev+1].periodicity());
            cgeom_mf = cgeom_aligned.get();
        }
        if (cdmsk->boxArray() != cmf->boxArray() ||
            cdmsk->DistributionMap() != cmf->DistributionMap())
        {
            cdmsk_aligned = std::make_unique<iMultiFab>(
                cmf->boxArray(), cmf->DistributionMap(), cdmsk->nComp(),
                cdmsk->nGrowVect());
            cdmsk_aligned->setVal(0);
            cdmsk_aligned->ParallelCopy(*cdmsk, 0, 0, cdmsk->nComp(),
                                        cdmsk->nGrowVect(), cdmsk_aligned->nGrowVect(),
                                        m_geom[amrlev][fmglev+1].periodicity());
            cdmsk = cdmsk_aligned.get();
        }
    }
#endif
    Box const fnd_domain = amrex::surroundingNodes(m_geom[amrlev][fmglev].Domain());
    Box const cnd_domain = amrex::surroundingNodes(m_geom[amrlev][fmglev+1].Domain());
    int const flo = fnd_domain.smallEnd(0);
    int const fhi = fnd_domain.bigEnd(0);
    int const jflo = fnd_domain.smallEnd(1);
    int const jfhi = fnd_domain.bigEnd(1);
    int const clo = cnd_domain.smallEnd(0);
    int const chi = cnd_domain.bigEnd(0);
    int const jclo = cnd_domain.smallEnd(1);
    int const jchi = cnd_domain.bigEnd(1);
    int const per0 = m_geom[amrlev][fmglev].isPeriodic(0) ? 1 : 0;
    int const per1 = m_geom[amrlev][fmglev].isPeriodic(1) ? 1 : 0;

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(fine, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box const& bx = mfi.tilebox();
        Array4<Real> const& ffab = fine.array(mfi);
        Array4<Real const> const& cfab = cmf->const_array(mfi);
        Array4<int const> const& mfab = dmsk.const_array(mfi);
        if (ratio == 2) {
            if (do_eb_fvm && cgeom_mf != nullptr) {
                Array4<Real const> const& gfab = cgeom_mf->const_array(mfi);
                Array4<int const> const& cmfab = cdmsk->const_array(mfi);
                AMREX_HOST_DEVICE_PARALLEL_FOR_3D(bx, i, j, k,
                {
                    mlebndfvlap_fvm_interpadd(i,j,k,ffab,cfab,mfab,gfab,cmfab,p_mode,
                                              skip_coarse_covered,
                                              flo,fhi,jflo,jfhi,clo,chi,jclo,jchi,per0,per1);
                });
            } else {
                AMREX_HOST_DEVICE_PARALLEL_FOR_3D(bx, i, j, k,
                {
                    mlndtslap_interpadd(i,j,k,ffab,cfab,mfab);
                });
            }
        } else {
            if (do_eb_fvm && cgeom_mf != nullptr) {
                Array4<Real const> const& gfab = cgeom_mf->const_array(mfi);
                Array4<int const> const& cmfab = cdmsk->const_array(mfi);
                AMREX_HOST_DEVICE_PARALLEL_FOR_3D(bx, i, j, k,
                {
                    mlebndfvlap_fvm_semi_interpadd(i,j,k,ffab,cfab,mfab,gfab,cmfab,
                                                   semicoarsening_dir,p_mode,
                                                   skip_coarse_covered,
                                                   flo,fhi,jflo,jfhi,clo,chi,jclo,jchi,per0,per1);
                });
            } else {
                AMREX_HOST_DEVICE_PARALLEL_FOR_3D(bx, i, j, k,
                {
                    mlndtslap_semi_interpadd(i,j,k,ffab,cfab,mfab,semicoarsening_dir);
                });
            }
        }
    }
}

void
MLEBNodeFVLaplacian::prepareForSolve ()
{
    BL_PROFILE("MLEBNodeFVLaplacian::prepareForSolve()");

    MLNodeLinOp::prepareForSolve();
#ifdef AMREX_USE_EB
    m_eb_fvm_rz_diag_done = false;
    m_eb_fvm_ah_rahp_diag_done = false;
#endif

    buildMasks();

#ifdef AMREX_USE_EB
    // Set covered nodes to Dirichlet, but with a negative value.
    // compGrad relies on the negative value to detect EB.
    for (int amrlev = 0; amrlev < m_num_amr_levels; ++amrlev) {
        for (int mglev = 0; mglev < m_num_mg_levels[amrlev]; ++mglev) {
            const auto *factory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][mglev].get());
            if (factory) {
                auto const& levset_mf = factory->getLevelSet();
                auto const& levset_ar = levset_mf.const_arrays();
                auto& dmask_mf = *m_dirichlet_mask[amrlev][mglev];
                auto const& dmask_ar = dmask_mf.arrays();
                bool const do_eb_fvm = useEBFVM(amrlev, mglev);
                amrex::ParallelFor(dmask_mf,
                [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k) noexcept
                {
                    Real const ls = levset_ar[box_no](i,j,k);
                    // In EB-FVM Neumann mode we keep ls==0 boundary nodes as active unknowns.
                    // Covered region remains ls>0. Legacy EB path keeps ls>=0 covered.
                    if (do_eb_fvm ? (ls > Real(0.0)) : (ls >= Real(0.0))) {
                        dmask_ar[box_no](i,j,k) = -1;
                    }
                });
            }
        }
    }
#endif

    {
        int amrlev = 0;
        int mglev = m_num_mg_levels[amrlev]-1;
        auto const& dotmasks = m_bottom_dot_mask.arrays();
        auto const& dirmasks = m_dirichlet_mask[amrlev][mglev]->const_arrays();
        amrex::ParallelFor(m_bottom_dot_mask,
        [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k) noexcept
        {
            if (dirmasks[box_no](i,j,k)) {
                dotmasks[box_no](i,j,k) = Real(0.);
            }
        });
    }

    // FV path also supports singular-bottom problems (e.g. fully periodic / pure Neumann).

    Gpu::streamSynchronize();

#if (AMREX_SPACEDIM == 2)
    if (m_rz) {
        if (m_geom[0][0].ProbLo(0) == 0._rt) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_lobc[0][0] == BCType::Neumann,
                                             "The lo-x BC must be Neumann for 2d RZ");
        }
        if (m_sigma[0] == 0._rt) {
            m_sigma[0] = 1._rt; // For backward compatibility
        }
        AMREX_ASSERT(!m_has_sigma_mf);
    }
#endif

    if (m_has_sigma_mf) {
        update_sigma();
    }

#ifdef AMREX_USE_EB
    {
        ParmParse pp;
        int use_induced_mass = 0;
        pp.query("eb_fvm_restriction_use_induced_mass", use_induced_mass);
        m_eb_fvm_restriction_use_induced_mass = (use_induced_mass != 0);
        int p_mode = -1;
        pp.query("eb_fvm_p_mode", p_mode);
        ParmParse pp_amrex("amrex");
        pp_amrex.query("eb_fvm_p_mode", p_mode);
        m_eb_fvm_p_mode = p_mode;
        int skip_coarse_covered = 1;
        // Debug fallback only. The default EB-FVM transfer semantics exclude
        // covered coarse nodes because they are not correction unknowns.
        pp.query("eb_fvm_transfer_skip_coarse_covered", skip_coarse_covered);
        pp_amrex.query("eb_fvm_transfer_skip_coarse_covered", skip_coarse_covered);
        m_eb_fvm_transfer_skip_coarse_covered = (skip_coarse_covered != 0);
    }

	    for (int amrlev = 0; amrlev < m_num_amr_levels; ++amrlev) {
	        auto const* eb_factory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][0].get());
	        if (eb_factory != nullptr)
	        {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                !m_has_sigma_mf,
                "MLEBNodeFVLaplacian: EB-FV path currently does not support cell-centered sigma MultiFab");
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                amrlev < static_cast<int>(m_eb_node_geom.size()) &&
                0 < static_cast<int>(m_eb_node_geom[amrlev].size()) &&
                m_eb_node_geom[amrlev][0] != nullptr,
                "EB-FV mode requires user-provided nodal geometry on mglev=0. "
                "Call setEBNodalGeometry(amrlev, 0, ...).");
            if (amrlev >= static_cast<int>(m_eb_node_geom_user_provided.size())) {
                m_eb_node_geom_user_provided.resize(m_num_amr_levels);
            }
            if (m_eb_node_geom_user_provided[amrlev].size() !=
                static_cast<std::size_t>(m_num_mg_levels[amrlev])) {
                m_eb_node_geom_user_provided[amrlev].resize(m_num_mg_levels[amrlev], 0);
            }
            for (int mglev = 1; mglev < m_num_mg_levels[amrlev]; ++mglev) {
                bool const user_provided =
                    (m_eb_node_geom_user_provided[amrlev][mglev] != 0);
                if (m_eb_node_geom[amrlev][mglev] == nullptr && !user_provided) {
                    coarsenEBNodalGeometry(amrlev, mglev-1, mglev);
                }
	            }
	        }
	    }

#if (AMREX_SPACEDIM == 2)
	    auto rz_min_vratio = [this] (int amrlev, int mglev) -> Real
	    {
	        auto const& geom_mf = *m_eb_node_geom[amrlev][mglev];
	        auto const dx = m_geom[amrlev][mglev].CellSizeArray();
	        Box const nd = amrex::surroundingNodes(m_geom[amrlev][mglev].Domain());
	        int const ilo = nd.smallEnd(0);
	        int const ihi = nd.bigEnd(0);
	        int const jlo = nd.smallEnd(1);
	        int const jhi = nd.bigEnd(1);
	        Real min_ratio = std::numeric_limits<Real>::max();
	        for (MFIter mfi(geom_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
	            Box const& bx = mfi.tilebox();
	            auto const& gg = geom_mf.const_array(mfi);
	            ReduceOps<ReduceOpMin> reduce_op;
	            ReduceData<Real> reduce_data(reduce_op);
	            using ReduceTuple = typename decltype(reduce_data)::Type;
	            reduce_op.eval(bx, reduce_data,
	            [=] AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTuple
	            {
	                Real const V = gg(i,j,k,0);
	                if (V <= Real(0.0)) {
	                    return {std::numeric_limits<Real>::max()};
	                }
	                Real const lx = (i == ilo || i == ihi) ? Real(0.5)*dx[0] : dx[0];
	                Real const lz = (j == jlo || j == jhi) ? Real(0.5)*dx[1] : dx[1];
	                Real const Vreg = lx * lz;
	                Real const ratio = (Vreg > Real(0.0)) ? (V/Vreg) : Real(0.0);
	                return {ratio};
	            });
	            min_ratio = amrex::min(min_ratio, amrex::get<0>(reduce_data.value()));
	        }
	        ParallelDescriptor::ReduceRealMin(min_ratio);
	        if (min_ratio == std::numeric_limits<Real>::max()) {
	            min_ratio = Real(0.0);
	        }
	        return min_ratio;
	    };

	    {
	        Real rz_cut_stop_tau = Real(0.0);
	        Real cut2d_stop_tau = Real(0.0);
	        ParmParse pp;
	        pp.query("eb_fvm_rz_cut_coarsen_stop_tau", rz_cut_stop_tau);
	        pp.query("eb_fvm_2d_cut_coarsen_stop_tau", cut2d_stop_tau);
	        Real const cut_stop_tau = (m_rz && m_eb_fvm_rz_metric_mode != 0)
	            ? rz_cut_stop_tau : cut2d_stop_tau;
	        if (cut_stop_tau > Real(0.0) && m_num_amr_levels == 1)
	        {
	            int new_size = m_num_mg_levels[0];
	            Real trigger_ratio = Real(0.0);
	            for (int mglev = 1; mglev < m_num_mg_levels[0]; ++mglev) {
	                if (!useEBFVM(0, mglev)) { continue; }
	                Real const min_ratio = rz_min_vratio(0, mglev);
	                if (min_ratio < cut_stop_tau) {
	                    new_size = mglev;
	                    trigger_ratio = min_ratio;
	                    break;
	                }
	            }
	            if (new_size < m_num_mg_levels[0]) {
	                amrex::Print() << (m_rz ? "diag_rz_coarsen_stop: tau="
	                                         : "diag_2d_coarsen_stop: tau=") << cut_stop_tau
	                               << ", old_mg_levels=" << m_num_mg_levels[0]
	                               << ", new_mg_levels=" << new_size
	                               << ", trigger_min_Vratio=" << trigger_ratio
	                               << "\n";
	                resizeMultiGrid(new_size);
	            } else {
	                amrex::Print() << (m_rz ? "diag_rz_coarsen_stop: tau="
	                                         : "diag_2d_coarsen_stop: tau=") << cut_stop_tau
	                               << ", old_mg_levels=" << m_num_mg_levels[0]
	                               << ", new_mg_levels=" << new_size
	                               << ", trigger_min_Vratio=none\n";
	            }
	        }
	    }

	    {
	        int diag_rz_mggeom = 0;
	        Real diag_eb_line_b = std::numeric_limits<Real>::quiet_NaN();
	        ParmParse pp;
	        pp.query("eb_fvm_diag_rz_mggeom", diag_rz_mggeom);
	        pp.query("eb_line_b", diag_eb_line_b);
	        if (diag_rz_mggeom && m_rz && m_eb_fvm_rz_metric_mode != 0) {
	            for (int amrlev = 0; amrlev < m_num_amr_levels; ++amrlev) {
	                for (int mglev = 0; mglev < m_num_mg_levels[amrlev]; ++mglev) {
	                    if (!useEBFVM(amrlev, mglev)) { continue; }
	                    auto const& geom_mf = *m_eb_node_geom[amrlev][mglev];
	                    auto const dx = m_geom[amrlev][mglev].CellSizeArray();
	                    Real const rlo = m_geom[amrlev][mglev].ProbLo(0);
	                    Real const zlo = m_geom[amrlev][mglev].ProbLo(1);
	                    Box const nd = amrex::surroundingNodes(m_geom[amrlev][mglev].Domain());
	                    int const ilo = nd.smallEnd(0);
	                    int const ihi = nd.bigEnd(0);
	                    int const jlo = nd.smallEnd(1);
	                    int const jhi = nd.bigEnd(1);
	                    Real npos = Real(0.0);
	                    Real min_vrz = std::numeric_limits<Real>::max();
	                    Real min_ratio = std::numeric_limits<Real>::max();
	                    Real n_lt_1e3 = Real(0.0);
	                    Real n_lt_1e2 = Real(0.0);

	                    for (MFIter mfi(geom_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
	                        Box const& bx = mfi.tilebox();
	                        auto const& gg = geom_mf.const_array(mfi);
	                        ReduceOps<ReduceOpSum, ReduceOpMin, ReduceOpMin,
	                                  ReduceOpSum, ReduceOpSum> reduce_op;
	                        ReduceData<Real, Real, Real, Real, Real> reduce_data(reduce_op);
	                        using ReduceTuple = typename decltype(reduce_data)::Type;
	                        reduce_op.eval(bx, reduce_data,
	                        [=] AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTuple
	                        {
	                            Real const V = gg(i,j,k,0);
	                            if (V <= Real(0.0)) {
	                                return {Real(0.0), std::numeric_limits<Real>::max(),
	                                        std::numeric_limits<Real>::max(), Real(0.0), Real(0.0)};
	                            }
	                            Real const lx = (i == ilo || i == ihi) ? Real(0.5)*dx[0] : dx[0];
	                            Real const lz = (j == jlo || j == jhi) ? Real(0.5)*dx[1] : dx[1];
	                            Real const Vreg = lx * lz;
	                            Real const rnode = rlo + Real(i)*dx[0];
	                            Real const rcv = (rlo == Real(0.0) && i == ilo)
	                                ? Real(0.25)*dx[0]
	                                : amrex::max(rnode, Real(0.25)*dx[0]);
	                            Real const ratio = (Vreg > Real(0.0)) ? (V/Vreg) : Real(0.0);
	                            Real const Vrz = V * rcv;
	                            return {Real(1.0), Vrz, ratio,
	                                    (ratio < Real(1.e-3)) ? Real(1.0) : Real(0.0),
	                                    (ratio < Real(1.e-2)) ? Real(1.0) : Real(0.0)};
	                        });
	                        auto hv = reduce_data.value();
	                        npos += amrex::get<0>(hv);
	                        min_vrz = amrex::min(min_vrz, amrex::get<1>(hv));
	                        min_ratio = amrex::min(min_ratio, amrex::get<2>(hv));
	                        n_lt_1e3 += amrex::get<3>(hv);
	                        n_lt_1e2 += amrex::get<4>(hv);
	                    }

	                    ParallelDescriptor::ReduceRealSum(npos);
	                    ParallelDescriptor::ReduceRealMin(min_vrz);
	                    ParallelDescriptor::ReduceRealMin(min_ratio);
	                    ParallelDescriptor::ReduceRealSum(n_lt_1e3);
	                    ParallelDescriptor::ReduceRealSum(n_lt_1e2);
	                    if (min_vrz == std::numeric_limits<Real>::max()) { min_vrz = Real(0.0); }
	                    if (min_ratio == std::numeric_limits<Real>::max()) { min_ratio = Real(0.0); }

	                    Real phase_coord = std::numeric_limits<Real>::quiet_NaN();
	                    Real phase_frac = std::numeric_limits<Real>::quiet_NaN();
	                    if (amrex::Math::isfinite(diag_eb_line_b)) {
	                        phase_coord = (diag_eb_line_b - zlo) / dx[1];
	                        phase_frac = phase_coord - std::floor(phase_coord);
	                    }
	                    amrex::Print() << "diag_rz_mggeom(amrlev=" << amrlev
	                                   << ", mglev=" << mglev
	                                   << "): H_z=" << dx[1]
	                                   << ", eb_phase_coord=" << phase_coord
	                                   << ", eb_phase_frac=" << phase_frac
	                                   << ", n_posV=" << npos
	                                   << ", min_V_RZ=" << min_vrz
	                                   << ", min_Vratio=" << min_ratio
	                                   << ", count_ratio_lt_1e-3=" << n_lt_1e3
	                                   << ", count_ratio_lt_1e-2=" << n_lt_1e2
	                                   << "\n";
	                }
	            }
	        }
	    }
#endif

	    int do_ah_rahp_diag = 0;
	    ParmParse pp;
    pp.query("eb_fvm_diag_ah_rahp", do_ah_rahp_diag);
    if (do_ah_rahp_diag && !m_eb_fvm_ah_rahp_diag_done) {
        for (int amrlev = 0; amrlev < m_num_amr_levels; ++amrlev) {
            if (m_num_mg_levels[amrlev] < 2) { continue; }
            int diag_cmglev = 1;
            pp.query("eb_fvm_diag_cmglev", diag_cmglev);
            diag_cmglev = amrex::max(1, amrex::min(diag_cmglev, m_num_mg_levels[amrlev]-1));
            int const cmglev = diag_cmglev;
            int const fmglev = cmglev - 1;
            if (!useEBFVM(amrlev, fmglev) || !useEBFVM(amrlev, cmglev)) { continue; }

            const BoxArray& fba = amrex::convert(m_grids[amrlev][fmglev], IntVect(1));
            const BoxArray& cba = amrex::convert(m_grids[amrlev][cmglev], IntVect(1));
            const DistributionMapping& fdm = m_dmap[amrlev][fmglev];
            const DistributionMapping& cdm = m_dmap[amrlev][cmglev];
            auto const& ffac = *m_factory[amrlev][fmglev];
            auto const& cfac = *m_factory[amrlev][cmglev];

            auto weighted_inner = [this] (MultiFab const& a, MultiFab const& b,
                                          int alev, int mlev, bool use_owner) -> Real
            {
                auto const& dmask = *m_dirichlet_mask[alev][mlev];
                auto const& geom = *m_eb_node_geom[alev][mlev];
                Box const nd_dom = amrex::surroundingNodes(m_geom[alev][mlev].Domain());
                int const hi0 = nd_dom.bigEnd(0);
#if (AMREX_SPACEDIM >= 2)
                int const hi1 = nd_dom.bigEnd(1);
#endif
#if (AMREX_SPACEDIM == 3)
                int const hi2 = nd_dom.bigEnd(2);
#endif
                bool const per0 = m_geom[alev][mlev].isPeriodic(0);
#if (AMREX_SPACEDIM >= 2)
                bool const per1 = m_geom[alev][mlev].isPeriodic(1);
#endif
#if (AMREX_SPACEDIM == 3)
                bool const per2 = m_geom[alev][mlev].isPeriodic(2);
#endif
                Real s = Real(0.0);
                for (MFIter mfi(a, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    Box const& bx = mfi.tilebox();
                    auto const& aa = a.const_array(mfi);
                    auto const& bb = b.const_array(mfi);
                    auto const& dm = dmask.const_array(mfi);
                    auto const& gg = geom.const_array(mfi);
                    ReduceOps<ReduceOpSum> reduce_op;
                    ReduceData<Real> reduce_data(reduce_op);
                    reduce_op.eval(bx, reduce_data,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k) -> GpuTuple<Real>
                    {
                        bool owner = true;
                        if (use_owner) {
                            if (per0 && i == hi0) { owner = false; }
#if (AMREX_SPACEDIM >= 2)
                            if (per1 && j == hi1) { owner = false; }
#endif
#if (AMREX_SPACEDIM == 3)
                            if (per2 && k == hi2) { owner = false; }
#endif
                        }
                        if (owner && dm(i,j,k) == 0 && gg(i,j,k,0) > Real(0.0)) {
                            return {gg(i,j,k,0) * aa(i,j,k) * bb(i,j,k)};
                        }
                        return {Real(0.0)};
                    });
                    s += amrex::get<0>(reduce_data.value());
                }
                ParallelDescriptor::ReduceRealSum(s);
                return s;
            };

            auto weighted_inner_with_weight = [this] (MultiFab const& a, MultiFab const& b,
                                                      MultiFab const& wgt,
                                                      int alev, int mlev, bool use_owner) -> Real
            {
                auto const& dmask = *m_dirichlet_mask[alev][mlev];
                Box const nd_dom = amrex::surroundingNodes(m_geom[alev][mlev].Domain());
                int const hi0 = nd_dom.bigEnd(0);
#if (AMREX_SPACEDIM >= 2)
                int const hi1 = nd_dom.bigEnd(1);
#endif
#if (AMREX_SPACEDIM == 3)
                int const hi2 = nd_dom.bigEnd(2);
#endif
                bool const per0 = m_geom[alev][mlev].isPeriodic(0);
#if (AMREX_SPACEDIM >= 2)
                bool const per1 = m_geom[alev][mlev].isPeriodic(1);
#endif
#if (AMREX_SPACEDIM == 3)
                bool const per2 = m_geom[alev][mlev].isPeriodic(2);
#endif
                Real s = Real(0.0);
                for (MFIter mfi(a, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    Box const& bx = mfi.tilebox();
                    auto const& aa = a.const_array(mfi);
                    auto const& bb = b.const_array(mfi);
                    auto const& ww = wgt.const_array(mfi);
                    auto const& dm = dmask.const_array(mfi);
                    ReduceOps<ReduceOpSum> reduce_op;
                    ReduceData<Real> reduce_data(reduce_op);
                    reduce_op.eval(bx, reduce_data,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k) -> GpuTuple<Real>
                    {
                        bool owner = true;
                        if (use_owner) {
                            if (per0 && i == hi0) { owner = false; }
#if (AMREX_SPACEDIM >= 2)
                            if (per1 && j == hi1) { owner = false; }
#endif
#if (AMREX_SPACEDIM == 3)
                            if (per2 && k == hi2) { owner = false; }
#endif
                        }
                        if (owner && dm(i,j,k) == 0 && ww(i,j,k) > Real(0.0)) {
                            return {ww(i,j,k) * aa(i,j,k) * bb(i,j,k)};
                        }
                        return {Real(0.0)};
                    });
                    s += amrex::get<0>(reduce_data.value());
                }
                ParallelDescriptor::ReduceRealSum(s);
                return s;
            };

            auto active_weight_sum = [this] (int alev, int mlev, bool use_owner) -> Real
            {
                auto const& dmask = *m_dirichlet_mask[alev][mlev];
                auto const& geom = *m_eb_node_geom[alev][mlev];
                Box const nd_dom = amrex::surroundingNodes(m_geom[alev][mlev].Domain());
                int const hi0 = nd_dom.bigEnd(0);
#if (AMREX_SPACEDIM >= 2)
                int const hi1 = nd_dom.bigEnd(1);
#endif
#if (AMREX_SPACEDIM == 3)
                int const hi2 = nd_dom.bigEnd(2);
#endif
                bool const per0 = m_geom[alev][mlev].isPeriodic(0);
#if (AMREX_SPACEDIM >= 2)
                bool const per1 = m_geom[alev][mlev].isPeriodic(1);
#endif
#if (AMREX_SPACEDIM == 3)
                bool const per2 = m_geom[alev][mlev].isPeriodic(2);
#endif
                Real s = Real(0.0);
                for (MFIter mfi(dmask, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    Box const& bx = mfi.tilebox();
                    auto const& dm = dmask.const_array(mfi);
                    auto const& gg = geom.const_array(mfi);
                    ReduceOps<ReduceOpSum> reduce_op;
                    ReduceData<Real> reduce_data(reduce_op);
                    reduce_op.eval(bx, reduce_data,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k) -> GpuTuple<Real>
                    {
                        bool owner = true;
                        if (use_owner) {
                            if (per0 && i == hi0) { owner = false; }
#if (AMREX_SPACEDIM >= 2)
                            if (per1 && j == hi1) { owner = false; }
#endif
#if (AMREX_SPACEDIM == 3)
                            if (per2 && k == hi2) { owner = false; }
#endif
                        }
                        if (owner && dm(i,j,k) == 0 && gg(i,j,k,0) > Real(0.0)) {
                            return {gg(i,j,k,0)};
                        }
                        return {Real(0.0)};
                    });
                    s += amrex::get<0>(reduce_data.value());
                }
                ParallelDescriptor::ReduceRealSum(s);
                return s;
            };

            auto active_count = [this] (int alev, int mlev, bool use_owner) -> Long
            {
                auto const& dmask = *m_dirichlet_mask[alev][mlev];
                auto const& geom = *m_eb_node_geom[alev][mlev];
                Box const nd_dom = amrex::surroundingNodes(m_geom[alev][mlev].Domain());
                int const hi0 = nd_dom.bigEnd(0);
#if (AMREX_SPACEDIM >= 2)
                int const hi1 = nd_dom.bigEnd(1);
#endif
#if (AMREX_SPACEDIM == 3)
                int const hi2 = nd_dom.bigEnd(2);
#endif
                bool const per0 = m_geom[alev][mlev].isPeriodic(0);
#if (AMREX_SPACEDIM >= 2)
                bool const per1 = m_geom[alev][mlev].isPeriodic(1);
#endif
#if (AMREX_SPACEDIM == 3)
                bool const per2 = m_geom[alev][mlev].isPeriodic(2);
#endif
                Long s = 0;
                for (MFIter mfi(dmask, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    Box const& bx = mfi.tilebox();
                    auto const& dm = dmask.const_array(mfi);
                    auto const& gg = geom.const_array(mfi);
                    ReduceOps<ReduceOpSum> reduce_op;
                    ReduceData<Long> reduce_data(reduce_op);
                    reduce_op.eval(bx, reduce_data,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k) -> GpuTuple<Long>
                    {
                        bool owner = true;
                        if (use_owner) {
                            if (per0 && i == hi0) { owner = false; }
#if (AMREX_SPACEDIM >= 2)
                            if (per1 && j == hi1) { owner = false; }
#endif
#if (AMREX_SPACEDIM == 3)
                            if (per2 && k == hi2) { owner = false; }
#endif
                        }
                        if (owner && dm(i,j,k) == 0 && gg(i,j,k,0) > Real(0.0)) {
                            return {Long(1)};
                        }
                        return {Long(0)};
                    });
                    s += amrex::get<0>(reduce_data.value());
                }
                ParallelDescriptor::ReduceLongSum(s);
                return s;
            };

            auto subtract_weighted_mean = [this, &weighted_inner, &active_weight_sum]
                                          (MultiFab& x, int alev, int mlev, bool use_owner)
            {
                MultiFab ones(x.boxArray(), x.DistributionMap(), 1, 0);
                ones.setVal(Real(0.0));
                auto const& dmask = *m_dirichlet_mask[alev][mlev];
                auto const& geom = *m_eb_node_geom[alev][mlev];
                Box const nd_dom = amrex::surroundingNodes(m_geom[alev][mlev].Domain());
                int const hi0 = nd_dom.bigEnd(0);
#if (AMREX_SPACEDIM >= 2)
                int const hi1 = nd_dom.bigEnd(1);
#endif
#if (AMREX_SPACEDIM == 3)
                int const hi2 = nd_dom.bigEnd(2);
#endif
                bool const per0 = m_geom[alev][mlev].isPeriodic(0);
#if (AMREX_SPACEDIM >= 2)
                bool const per1 = m_geom[alev][mlev].isPeriodic(1);
#endif
#if (AMREX_SPACEDIM == 3)
                bool const per2 = m_geom[alev][mlev].isPeriodic(2);
#endif
                for (MFIter mfi(ones, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    Box const& bx = mfi.tilebox();
                    auto const& oo = ones.array(mfi);
                    auto const& dm = dmask.const_array(mfi);
                    auto const& gg = geom.const_array(mfi);
                    amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        bool owner = true;
                        if (use_owner) {
                            if (per0 && i == hi0) { owner = false; }
#if (AMREX_SPACEDIM >= 2)
                            if (per1 && j == hi1) { owner = false; }
#endif
#if (AMREX_SPACEDIM == 3)
                            if (per2 && k == hi2) { owner = false; }
#endif
                        }
                        if (owner && dm(i,j,k) == 0 && gg(i,j,k,0) > Real(0.0)) {
                            oo(i,j,k) = Real(1.0);
                        }
                    });
                }
                Real const denom = active_weight_sum(alev, mlev, use_owner);
                if (denom <= Real(0.0)) { return; }
                Real const mean = weighted_inner(x, ones, alev, mlev, use_owner) / denom;
                for (MFIter mfi(x, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    Box const& bx = mfi.tilebox();
                    auto const& xx = x.array(mfi);
                    auto const& dm = dmask.const_array(mfi);
                    auto const& gg = geom.const_array(mfi);
                    amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        bool owner = true;
                        if (use_owner) {
                            if (per0 && i == hi0) { owner = false; }
#if (AMREX_SPACEDIM >= 2)
                            if (per1 && j == hi1) { owner = false; }
#endif
#if (AMREX_SPACEDIM == 3)
                            if (per2 && k == hi2) { owner = false; }
#endif
                        }
                        if (owner && dm(i,j,k) == 0 && gg(i,j,k,0) > Real(0.0)) {
                            xx(i,j,k) -= mean;
                        } else {
                            xx(i,j,k) = Real(0.0);
                        }
                    });
                }
            };

            auto fill_mode = [this] (MultiFab& x, int alev, int mlev, int mode)
            {
                auto const& dmask = *m_dirichlet_mask[alev][mlev];
                auto const& geom = *m_eb_node_geom[alev][mlev];
                Box const nd_dom = amrex::surroundingNodes(m_geom[alev][mlev].Domain());
                IntVect const lo = nd_dom.smallEnd();
                IntVect const hi = nd_dom.bigEnd();
                Real const cx = Real(0.5) * (Real(lo[0]) + Real(hi[0]));
                Real const cy = Real(0.5) * (Real(lo[1]) + Real(hi[1]));
                x.setVal(Real(0.0));
                for (MFIter mfi(x, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    Box const& bx = mfi.tilebox();
                    auto const& xx = x.array(mfi);
                    auto const& dm = dmask.const_array(mfi);
                    auto const& gg = geom.const_array(mfi);
                    amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        if (dm(i,j,k) != 0 || gg(i,j,k,0) <= Real(0.0)) {
                            xx(i,j,k) = Real(0.0);
                            return;
                        }
                        if (mode == 0) {
                            xx(i,j,k) = std::sin(Real(0.13)*(Real(i)+Real(1.0)))
                                      * std::cos(Real(0.17)*(Real(j)+Real(2.0)));
                        } else if (mode == 1) {
                            xx(i,j,k) = std::sin(Real(0.41)*(Real(i)+Real(0.5)))
                                      * std::cos(Real(0.29)*(Real(j)+Real(1.3)))
                                      + Real(0.3)*std::sin(Real(0.07)*(Real(i)+Real(j)+Real(1.0)));
                        } else {
                            Real const dx = Real(i) - cx;
                            Real const dy = Real(j) - cy;
                            xx(i,j,k) = Real(1.0) / (Real(1.0) + Real(0.05)*(dx*dx + dy*dy));
                        }
                    });
                }
            };

            auto active_err_const = [this] (MultiFab const& x, int alev, int mlev,
                                            Real cst, bool use_owner) -> GpuArray<Real,2>
            {
                auto const& dmask = *m_dirichlet_mask[alev][mlev];
                auto const& geom = *m_eb_node_geom[alev][mlev];
                Box const nd_dom = amrex::surroundingNodes(m_geom[alev][mlev].Domain());
                int const hi0 = nd_dom.bigEnd(0);
#if (AMREX_SPACEDIM >= 2)
                int const hi1 = nd_dom.bigEnd(1);
#endif
#if (AMREX_SPACEDIM == 3)
                int const hi2 = nd_dom.bigEnd(2);
#endif
                bool const per0 = m_geom[alev][mlev].isPeriodic(0);
#if (AMREX_SPACEDIM >= 2)
                bool const per1 = m_geom[alev][mlev].isPeriodic(1);
#endif
#if (AMREX_SPACEDIM == 3)
                bool const per2 = m_geom[alev][mlev].isPeriodic(2);
#endif
                Real linf = Real(0.0);
                Real s2 = Real(0.0);
                Real sv = Real(0.0);
                for (MFIter mfi(x, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    Box const& bx = mfi.tilebox();
                    auto const& xx = x.const_array(mfi);
                    auto const& dm = dmask.const_array(mfi);
                    auto const& gg = geom.const_array(mfi);
                    ReduceOps<ReduceOpMax,ReduceOpSum,ReduceOpSum> reduce_op;
                    ReduceData<Real,Real,Real> reduce_data(reduce_op);
                    reduce_op.eval(bx, reduce_data,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k) -> GpuTuple<Real,Real,Real>
                    {
                        bool owner = true;
                        if (use_owner) {
                            if (per0 && i == hi0) { owner = false; }
#if (AMREX_SPACEDIM >= 2)
                            if (per1 && j == hi1) { owner = false; }
#endif
#if (AMREX_SPACEDIM == 3)
                            if (per2 && k == hi2) { owner = false; }
#endif
                        }
                        if (owner && dm(i,j,k) == 0 && gg(i,j,k,0) > Real(0.0)) {
                            Real const d = xx(i,j,k) - cst;
                            Real const ad = amrex::Math::abs(d);
                            Real const v = gg(i,j,k,0);
                            return {ad, v*d*d, v};
                        }
                        return {Real(0.0), Real(0.0), Real(0.0)};
                    });
                    auto hv = reduce_data.value();
                    linf = amrex::max(linf, amrex::get<0>(hv));
                    s2 += amrex::get<1>(hv);
                    sv += amrex::get<2>(hv);
                }
                ParallelDescriptor::ReduceRealMax(linf);
                ParallelDescriptor::ReduceRealSum(s2);
                ParallelDescriptor::ReduceRealSum(sv);
                Real const l2 = (sv > Real(0.0)) ? std::sqrt(s2/sv) : Real(0.0);
                return {linf, l2};
            };

            auto mass_closure_stats = [this] (MultiFab const& r1, int alev, int mlev,
                                              bool use_owner) -> GpuArray<Real,4>
            {
                auto const& dmask = *m_dirichlet_mask[alev][mlev];
                auto const& geom = *m_eb_node_geom[alev][mlev];
                Box const nd_dom = amrex::surroundingNodes(m_geom[alev][mlev].Domain());
                int const hi0 = nd_dom.bigEnd(0);
#if (AMREX_SPACEDIM >= 2)
                int const hi1 = nd_dom.bigEnd(1);
#endif
#if (AMREX_SPACEDIM == 3)
                int const hi2 = nd_dom.bigEnd(2);
#endif
                bool const per0 = m_geom[alev][mlev].isPeriodic(0);
#if (AMREX_SPACEDIM >= 2)
                bool const per1 = m_geom[alev][mlev].isPeriodic(1);
#endif
#if (AMREX_SPACEDIM == 3)
                bool const per2 = m_geom[alev][mlev].isPeriodic(2);
#endif
                Real ratio_min = std::numeric_limits<Real>::max();
                Real ratio_max = -std::numeric_limits<Real>::max();
                Real linf = Real(0.0);
                Real num = Real(0.0), den = Real(0.0);
                for (MFIter mfi(r1, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    Box const& bx = mfi.tilebox();
                    auto const& rr = r1.const_array(mfi);
                    auto const& dm = dmask.const_array(mfi);
                    auto const& gg = geom.const_array(mfi);
                    ReduceOps<ReduceOpMin,ReduceOpMax,ReduceOpMax,ReduceOpSum,ReduceOpSum> reduce_op;
                    ReduceData<Real,Real,Real,Real,Real> reduce_data(reduce_op);
                    reduce_op.eval(bx, reduce_data,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k)
                        -> GpuTuple<Real,Real,Real,Real,Real>
                    {
                        bool owner = true;
                        if (use_owner) {
                            if (per0 && i == hi0) { owner = false; }
#if (AMREX_SPACEDIM >= 2)
                            if (per1 && j == hi1) { owner = false; }
#endif
#if (AMREX_SPACEDIM == 3)
                            if (per2 && k == hi2) { owner = false; }
#endif
                        }
                        if (owner && dm(i,j,k) == 0 && gg(i,j,k,0) > Real(0.0)) {
                            Real const ratio = rr(i,j,k);
                            Real const e = ratio - Real(1.0);
                            Real const v = gg(i,j,k,0);
                            return {ratio, ratio, amrex::Math::abs(e), v*e*e, v};
                        }
                        return {std::numeric_limits<Real>::max(),
                                -std::numeric_limits<Real>::max(),
                                Real(0.0), Real(0.0), Real(0.0)};
                    });
                    auto hv = reduce_data.value();
                    ratio_min = amrex::min(ratio_min, amrex::get<0>(hv));
                    ratio_max = amrex::max(ratio_max, amrex::get<1>(hv));
                    linf = amrex::max(linf, amrex::get<2>(hv));
                    num += amrex::get<3>(hv);
                    den += amrex::get<4>(hv);
                }
                ParallelDescriptor::ReduceRealMin(ratio_min);
                ParallelDescriptor::ReduceRealMax(ratio_max);
                ParallelDescriptor::ReduceRealMax(linf);
                ParallelDescriptor::ReduceRealSum(num);
                ParallelDescriptor::ReduceRealSum(den);
                if (den <= Real(0.0)) {
                    ratio_min = Real(0.0);
                    ratio_max = Real(0.0);
                }
                Real const rel = (den > Real(0.0)) ? std::sqrt(num/den) : Real(0.0);
                return {ratio_min, ratio_max, linf, rel};
            };

            auto mass_closure_stats_folded = [this] (MultiFab const& r1, int alev, int mlev)
                -> GpuArray<Real,4>
            {
                auto const& dmask = *m_dirichlet_mask[alev][mlev];
                auto const& geom = *m_eb_node_geom[alev][mlev];
                Box const nd_dom = amrex::surroundingNodes(m_geom[alev][mlev].Domain());
                int const lo0 = nd_dom.smallEnd(0);
                int const hi0 = nd_dom.bigEnd(0);
#if (AMREX_SPACEDIM >= 2)
                int const lo1 = nd_dom.smallEnd(1);
                int const hi1 = nd_dom.bigEnd(1);
#else
                int const lo1 = 0;
                int const hi1 = 0;
#endif
#if (AMREX_SPACEDIM == 3)
                int const lo2 = nd_dom.smallEnd(2);
                int const hi2 = nd_dom.bigEnd(2);
#else
                int const lo2 = 0;
                int const hi2 = 0;
#endif
                bool const per0 = m_geom[alev][mlev].isPeriodic(0);
#if (AMREX_SPACEDIM >= 2)
                bool const per1 = m_geom[alev][mlev].isPeriodic(1);
#else
                bool const per1 = false;
#endif
#if (AMREX_SPACEDIM == 3)
                bool const per2 = m_geom[alev][mlev].isPeriodic(2);
#else
                bool const per2 = false;
#endif

                Long const nx = hi0 - lo0 + 1;
                Long const ny = hi1 - lo1 + 1;
                Long const nz = hi2 - lo2 + 1;
                Long const nall = nx * ny * nz;
                std::vector<Real> sum_v(static_cast<std::size_t>(nall), Real(0.0));
                std::vector<Real> sum_m(static_cast<std::size_t>(nall), Real(0.0));

                auto idx3 = [=] (int i, int j, int k) -> std::size_t
                {
                    Long const ii = i - lo0;
                    Long const jj = j - lo1;
                    Long const kk = k - lo2;
                    return static_cast<std::size_t>(ii + nx*(jj + ny*kk));
                };

                for (MFIter mfi(r1, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    Box const& bx = mfi.validbox();
                    auto const& rr = r1.const_array(mfi);
                    auto const& dm = dmask.const_array(mfi);
                    auto const& gg = geom.const_array(mfi);
                    int const klo = AMREX_D_PICK(0, 0, bx.smallEnd(2));
                    int const khi = AMREX_D_PICK(0, 0, bx.bigEnd(2));
                    for (int k = klo; k <= khi; ++k) {
                        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                                if (dm(i,j,k) != 0 || gg(i,j,k,0) <= Real(0.0)) { continue; }
                                int io = (per0 && i == hi0) ? lo0 : i;
                                int jo = (per1 && j == hi1) ? lo1 : j;
                                int ko = (per2 && k == hi2) ? lo2 : k;
                                std::size_t id = idx3(io,jo,ko);
                                Real const v = gg(i,j,k,0);
                                sum_v[id] += v;
                                sum_m[id] += v * rr(i,j,k);
                            }
                        }
                    }
                }

                ParallelDescriptor::ReduceRealSum(sum_v.data(), nall);
                ParallelDescriptor::ReduceRealSum(sum_m.data(), nall);

                Real ratio_min = std::numeric_limits<Real>::max();
                Real ratio_max = -std::numeric_limits<Real>::max();
                Real linf = Real(0.0);
                Real num = Real(0.0), den = Real(0.0);
                int const k0 = AMREX_D_PICK(0, 0, lo2);
                int const k1 = AMREX_D_PICK(0, 0, hi2);
                for (int k = k0; k <= k1; ++k) {
                    for (int j = lo1; j <= hi1; ++j) {
                        for (int i = lo0; i <= hi0; ++i) {
                            bool owner = true;
                            if (per0 && i == hi0) { owner = false; }
                            if (per1 && j == hi1) { owner = false; }
                            if (per2 && k == hi2) { owner = false; }
                            if (!owner) { continue; }
                            std::size_t id = idx3(i,j,k);
                            Real const v = sum_v[id];
                            if (v <= Real(0.0)) { continue; }
                            Real const ratio = sum_m[id] / v;
                            Real const e = ratio - Real(1.0);
                            ratio_min = amrex::min(ratio_min, ratio);
                            ratio_max = amrex::max(ratio_max, ratio);
                            linf = amrex::max(linf, amrex::Math::abs(e));
                            num += v * e * e;
                            den += v;
                        }
                    }
                }
                if (den <= Real(0.0)) {
                    ratio_min = Real(0.0);
                    ratio_max = Real(0.0);
                }
                Real const rel = (den > Real(0.0)) ? std::sqrt(num/den) : Real(0.0);
                return {ratio_min, ratio_max, linf, rel};
            };

            MultiFab uH(cba, cdm, 1, 1, MFInfo{}, cfac);
            MultiFab vF(fba, fdm, 1, 1, MFInfo{}, ffac);
            MultiFab Pu(fba, fdm, 1, 1, MFInfo{}, ffac);
            MultiFab Rv(cba, cdm, 1, 0, MFInfo{}, cfac);
            MultiFab RvGeom(cba, cdm, 1, 0, MFInfo{}, cfac);
            MultiFab McInd(cba, cdm, 1, 0, MFInfo{}, cfac);
            MultiFab AHe(cba, cdm, 1, 0, MFInfo{}, cfac);
            MultiFab RAhPe(cba, cdm, 1, 0, MFInfo{}, cfac);
            MultiFab delta(cba, cdm, 1, 0, MFInfo{}, cfac);
            MultiFab eH(cba, cdm, 1, 1, MFInfo{}, cfac);
            MultiFab Pe(fba, fdm, 1, 1, MFInfo{}, ffac);
            MultiFab AhPe(fba, fdm, 1, 1, MFInfo{}, ffac);

            bool has_dirichlet = false;
            bool has_robin = false;
            bool has_neumann_or_periodic_only = true;
            for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                auto const lo = m_lobc[0][idim];
                auto const hi = m_hibc[0][idim];
                if (lo == BCType::Dirichlet || hi == BCType::Dirichlet) {
                    has_dirichlet = true;
                    has_neumann_or_periodic_only = false;
                }
                if (lo == BCType::Robin || hi == BCType::Robin) {
                    has_robin = true;
                    has_neumann_or_periodic_only = false;
                }
            }
            bool const const_repro_expected = has_neumann_or_periodic_only;
            Real const wsum_f = active_weight_sum(amrlev, fmglev, false);
            Real const wsum_c = active_weight_sum(amrlev, cmglev, false);
            Real const wsum_f_owner = active_weight_sum(amrlev, fmglev, true);
            Real const wsum_c_owner = active_weight_sum(amrlev, cmglev, true);
            Long const nactive_f = active_count(amrlev, fmglev, false);
            Long const nactive_c = active_count(amrlev, cmglev, false);
            Long const nactive_f_owner = active_count(amrlev, fmglev, true);
            Long const nactive_c_owner = active_count(amrlev, cmglev, true);
            bool is_periodic_diag = false;
            for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                is_periodic_diag = is_periodic_diag || m_geom[amrlev][cmglev].isPeriodic(idim);
            }
            int const p_mode_resolved = (m_eb_fvm_p_mode < 0)
                ? (is_periodic_diag ? 0 : 1)
                : amrex::max(0, amrex::min(m_eb_fvm_p_mode, 2));
            bool const integral_residual_diag =
                (m_rz && m_eb_fvm_rz_metric_mode != 0);
            amrex::Print() << "diag_fvm_space(amrlev=" << amrlev
                           << ", cmglev=" << cmglev
                           << "): nactive_f=" << nactive_f
                           << ", nactive_c=" << nactive_c
                           << ", nactive_f_owner=" << nactive_f_owner
                           << ", nactive_c_owner=" << nactive_c_owner
                           << ", wsum_f=" << wsum_f
                           << ", wsum_c=" << wsum_c
                           << ", wsum_f_owner=" << wsum_f_owner
                           << ", wsum_c_owner=" << wsum_c_owner
                           << ", has_dirichlet=" << int(has_dirichlet)
                           << ", has_robin=" << int(has_robin)
                           << ", const_repro_expected=" << int(const_repro_expected)
                           << ", use_induced_restriction=" << int(m_eb_fvm_restriction_use_induced_mass)
                           << ", integral_residual_restriction=" << int(integral_residual_diag)
                           << ", p_mode_cfg=" << m_eb_fvm_p_mode
                           << ", p_mode_resolved=" << p_mode_resolved
                           << ", zero_mode_removed=1\n";
            if (integral_residual_diag) {
                amrex::Print()
                    << "diag_fvm_space_note: RZ EB-FVM uses integral-form residual restriction "
                    << "(R=P^T for residuals); per-volume R1/mass/adjoin diagnostics are auxiliary only.\n";
            }

            // Constant reproduction: P 1_H and R 1_h on active unknowns.
            uH.setVal(Real(0.0));
            {
                auto const& dmaskc = *m_dirichlet_mask[amrlev][cmglev];
                auto const& geomc = *m_eb_node_geom[amrlev][cmglev];
                for (MFIter mfi(uH, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    Box const& bx = mfi.tilebox();
                    auto const& uu = uH.array(mfi);
                    auto const& dm = dmaskc.const_array(mfi);
                    auto const& gg = geomc.const_array(mfi);
                    amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        if (dm(i,j,k) == 0 && gg(i,j,k,0) > Real(0.0)) {
                            uu(i,j,k) = Real(1.0);
                        }
                    });
                }
            }
            Pu.setVal(Real(0.0));
            interpolation(amrlev, fmglev, Pu, uH);
            auto err_p1 = active_err_const(Pu, amrlev, fmglev, Real(1.0), false);
            auto err_p1_owner = active_err_const(Pu, amrlev, fmglev, Real(1.0), true);

            vF.setVal(Real(0.0));
            {
                auto const& dmaskf = *m_dirichlet_mask[amrlev][fmglev];
                auto const& geomf = *m_eb_node_geom[amrlev][fmglev];
                for (MFIter mfi(vF, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    Box const& bx = mfi.tilebox();
                    auto const& vv = vF.array(mfi);
                    auto const& dm = dmaskf.const_array(mfi);
                    auto const& gg = geomf.const_array(mfi);
                    amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        if (dm(i,j,k) == 0 && gg(i,j,k,0) > Real(0.0)) {
                            vv(i,j,k) = Real(1.0);
                        }
                    });
                }
            }
            Rv.setVal(Real(0.0));
            restriction(amrlev, cmglev, Rv, vF);
            {
                bool const old_use_ind = m_eb_fvm_restriction_use_induced_mass;
                m_eb_fvm_restriction_use_induced_mass = false;
                RvGeom.setVal(Real(0.0));
                restriction(amrlev, cmglev, RvGeom, vF);
                m_eb_fvm_restriction_use_induced_mass = old_use_ind;
            }
            {
                auto const& dmaskc = *m_dirichlet_mask[amrlev][cmglev];
                auto const& geomc = *m_eb_node_geom[amrlev][cmglev];
                for (MFIter mfi(McInd, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    Box const& bx = mfi.tilebox();
                    auto const& mm = McInd.array(mfi);
                    auto const& rr = RvGeom.const_array(mfi);
                    auto const& dm = dmaskc.const_array(mfi);
                    auto const& gg = geomc.const_array(mfi);
                    amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        if (dm(i,j,k) == 0 && gg(i,j,k,0) > Real(0.0)) {
                            mm(i,j,k) = gg(i,j,k,0) * rr(i,j,k);
                        } else {
                            mm(i,j,k) = Real(0.0);
                        }
                    });
                }
            }
            auto err_r1 = active_err_const(Rv, amrlev, cmglev, Real(1.0), false);
            auto err_r1_owner = active_err_const(Rv, amrlev, cmglev, Real(1.0), true);
            auto err_r1_geom = active_err_const(RvGeom, amrlev, cmglev, Real(1.0), false);
            auto err_r1_geom_owner = active_err_const(RvGeom, amrlev, cmglev, Real(1.0), true);
            auto mc_nomask = mass_closure_stats(RvGeom, amrlev, cmglev, false);
            auto mc_owner = mass_closure_stats(RvGeom, amrlev, cmglev, true);
            auto mc_folded = mass_closure_stats_folded(RvGeom, amrlev, cmglev);

            amrex::Print() << "diag_const_repro(amrlev=" << amrlev
                           << ", cmglev=" << cmglev
                           << "): P1_err_inf=" << err_p1[0]
                           << ", P1_err_l2w=" << err_p1[1]
                           << ", P1_err_inf_owner=" << err_p1_owner[0]
                           << ", P1_err_l2w_owner=" << err_p1_owner[1]
                           << ", R1_err_inf=" << err_r1[0]
                           << ", R1_err_l2w=" << err_r1[1]
                           << ", R1_err_inf_owner=" << err_r1_owner[0]
                           << ", R1_err_l2w_owner=" << err_r1_owner[1]
                           << ", R1_err_geom_inf=" << err_r1_geom[0]
                           << ", R1_err_geom_l2w=" << err_r1_geom[1]
                           << ", R1_err_geom_inf_owner=" << err_r1_geom_owner[0]
                           << ", R1_err_geom_l2w_owner=" << err_r1_geom_owner[1]
                           << ", R1_err_geom_inf_folded=" << mc_folded[2]
                           << ", R1_err_geom_l2w_folded=" << mc_folded[3]
                           << ", expected=" << int(const_repro_expected) << "\n";
            amrex::Print() << "diag_mass_closure(amrlev=" << amrlev
                           << ", cmglev=" << cmglev
                           << "): ratio_min=" << mc_nomask[0]
                           << ", ratio_max=" << mc_nomask[1]
                           << ", linf=" << mc_nomask[2]
                           << ", rel_l2=" << mc_nomask[3]
                           << ", ratio_min_owner=" << mc_owner[0]
                           << ", ratio_max_owner=" << mc_owner[1]
                           << ", linf_owner=" << mc_owner[2]
                           << ", rel_l2_owner=" << mc_owner[3]
                           << ", ratio_min_folded=" << mc_folded[0]
                           << ", ratio_max_folded=" << mc_folded[1]
                           << ", linf_folded=" << mc_folded[2]
                           << ", rel_l2_folded=" << mc_folded[3] << "\n";
            if (is_periodic_diag) {
                amrex::Print() << "diag_periodic_primary(amrlev=" << amrlev
                               << ", cmglev=" << cmglev
                               << "): R1_err_folded_inf=" << mc_folded[2]
                               << ", R1_err_folded_l2w=" << mc_folded[3]
                               << ", mass_ratio_folded_min=" << mc_folded[0]
                               << ", mass_ratio_folded_max=" << mc_folded[1]
                               << " (raw/owner are auxiliary)\n";
            }

#if (AMREX_SPACEDIM == 2)
            int diag_periodic_pmap = 0;
            pp.query("eb_fvm_diag_periodic_pmap", diag_periodic_pmap);
            if (diag_periodic_pmap != 0 && is_periodic_diag) {
                int pmap_topk = 16;
                pp.query("eb_fvm_diag_periodic_pmap_topk", pmap_topk);
                pmap_topk = amrex::max(1, pmap_topk);
                std::string pmap_file = "eb_fvm_periodic_pmap.dat";
                pp.query("eb_fvm_diag_periodic_pmap_file", pmap_file);

                auto const& dmaskf = *m_dirichlet_mask[amrlev][fmglev];
                auto const& geomf = *m_eb_node_geom[amrlev][fmglev];
                auto const& dmaskc = *m_dirichlet_mask[amrlev][cmglev];
                auto const& geomc = *m_eb_node_geom[amrlev][cmglev];
                Box const ndf = amrex::surroundingNodes(m_geom[amrlev][fmglev].Domain());
                Box const ndc = amrex::surroundingNodes(m_geom[amrlev][cmglev].Domain());
                int const flo0 = ndf.smallEnd(0), fhi0 = ndf.bigEnd(0);
                int const flo1 = ndf.smallEnd(1), fhi1 = ndf.bigEnd(1);
                int const clo0 = ndc.smallEnd(0), chi0 = ndc.bigEnd(0);
                int const clo1 = ndc.smallEnd(1), chi1 = ndc.bigEnd(1);
                bool const per0c = m_geom[amrlev][cmglev].isPeriodic(0);
                bool const per1c = m_geom[amrlev][cmglev].isPeriodic(1);
                bool const per0f = m_geom[amrlev][fmglev].isPeriodic(0);
                bool const per1f = m_geom[amrlev][fmglev].isPeriodic(1);
                int const coh0 = per0c ? (chi0-1) : chi0;
                int const coh1 = per1c ? (chi1-1) : chi1;
                Long const nx = coh0 - clo0 + 1;
                Long const ny = coh1 - clo1 + 1;
                Long const nall = nx*ny;
                auto idx_owner = [=] (int i, int j) -> std::size_t {
                    return static_cast<std::size_t>((i-clo0) + nx*(j-clo1));
                };

                std::vector<Real> vc_folded(static_cast<std::size_t>(nall), Real(0.0));
                std::vector<Real> mind_folded(static_cast<std::size_t>(nall), Real(0.0));

                for (MFIter mfi(geomc, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    auto const& gg = geomc.const_array(mfi);
                    auto const& dm = dmaskc.const_array(mfi);
                    Box const& bx = mfi.validbox();
                    for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                        for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                            if (dm(i,j,0) != 0 || gg(i,j,0,0) <= Real(0.0)) { continue; }
                            int const io = (per0c && i == chi0) ? clo0 : i;
                            int const jo = (per1c && j == chi1) ? clo1 : j;
                            vc_folded[idx_owner(io,jo)] += gg(i,j,0,0);
                        }
                    }
                }

                struct PRow {
                    int i, j, fio, fjo, ic, jc, ico, jco;
                    Real x, y, xper, yper, p, vf, rowsum;
                };
                std::vector<PRow> rows;
                rows.reserve(4096);
                Real row_linf = Real(0.0), row_num = Real(0.0), row_den = Real(0.0);

                for (MFIter mfi(geomf, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    auto const& gf = geomf.const_array(mfi);
                    auto const& dm = dmaskf.const_array(mfi);
                    auto const& gc = geomc.const_array(mfi);
                    Box const& bx = mfi.validbox();
                    for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                        for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                            if (dm(i,j,0) != 0 || gf(i,j,0,0) <= Real(0.0)) { continue; }
                            Real const vf = gf(i,j,0,0);
                            int const fio = (per0f && i == fhi0) ? flo0 : i;
                            int const fjo = (per1f && j == fhi1) ? flo1 : j;
                            bool const dup = (per0f && i == fhi0) || (per1f && j == fhi1);

                            int const ic = amrex::coarsen(i,2);
                            int const jc = amrex::coarsen(j,2);
                            bool const iodd = (ic*2 != i);
                            bool const jodd = (jc*2 != j);
                            Real wx[2] = {Real(1.0), Real(0.0)};
                            Real wy[2] = {Real(1.0), Real(0.0)};
                            int nxloc = 1, nyloc = 1;
                            if (iodd) { wx[0] = Real(0.5); wx[1] = Real(0.5); nxloc = 2; }
                            if (jodd) { wy[0] = Real(0.5); wy[1] = Real(0.5); nyloc = 2; }

                            Real wsum = Real(0.0);
                            for (int oy = 0; oy < nyloc; ++oy) {
                                for (int ox = 0; ox < nxloc; ++ox) {
                                    int const icn = ic + ox;
                                    int const jcn = jc + oy;
                                    if (icn < clo0 || icn > chi0 || jcn < clo1 || jcn > chi1) { continue; }
                                    Real const vc = amrex::max(gc(icn,jcn,0,0), Real(0.0));
                                    if (vc <= Real(0.0)) { continue; }
                                    Real const wb = wx[ox] * wy[oy];
                                    wsum += (p_mode_resolved == 0) ? (wb*vc) : wb;
                                }
                            }
                            if (wsum <= Real(0.0)) { continue; }

                            Real row_folded = Real(0.0);
                            for (int oy = 0; oy < nyloc; ++oy) {
                                for (int ox = 0; ox < nxloc; ++ox) {
                                    int const icn = ic + ox;
                                    int const jcn = jc + oy;
                                    if (icn < clo0 || icn > chi0 || jcn < clo1 || jcn > chi1) { continue; }
                                    Real const vc = amrex::max(gc(icn,jcn,0,0), Real(0.0));
                                    if (vc <= Real(0.0)) { continue; }
                                    Real const wb = wx[ox] * wy[oy];
                                    Real const w = (p_mode_resolved == 0) ? (wb*vc) : wb;
                                    Real const p = w / wsum;
                                    int const ico = (per0c && icn == chi0) ? clo0 : icn;
                                    int const jco = (per1c && jcn == chi1) ? clo1 : jcn;
                                    row_folded += p;
                                    mind_folded[idx_owner(ico,jco)] += vf * p;

                                    if (dup) {
                                        auto const plo = m_geom[amrlev][fmglev].ProbLoArray();
                                        auto const phi = m_geom[amrlev][fmglev].ProbHiArray();
                                        auto const dx = m_geom[amrlev][fmglev].CellSizeArray();
                                        Real const x = plo[0] + Real(i) * dx[0];
                                        Real const y = plo[1] + Real(j) * dx[1];
                                        Real const xper = x - ((per0f && i == fhi0) ? (phi[0]-plo[0]) : Real(0.0));
                                        Real const yper = y - ((per1f && j == fhi1) ? (phi[1]-plo[1]) : Real(0.0));
                                        rows.push_back({i,j,fio,fjo,icn,jcn,ico,jco,x,y,xper,yper,p,vf,row_folded});
                                    }
                                }
                            }
                            Real const re = amrex::Math::abs(row_folded - Real(1.0));
                            row_linf = amrex::max(row_linf, re);
                            row_num += vf * re * re;
                            row_den += vf;
                        }
                    }
                }
                ParallelDescriptor::ReduceRealMax(row_linf);
                ParallelDescriptor::ReduceRealSum(row_num);
                ParallelDescriptor::ReduceRealSum(row_den);
                ParallelDescriptor::ReduceRealSum(vc_folded.data(), nall);
                ParallelDescriptor::ReduceRealSum(mind_folded.data(), nall);

                Real const row_l2 = (row_den > Real(0.0)) ? std::sqrt(row_num/row_den) : Real(0.0);
                amrex::Print() << "diag_periodic_row_sum(amrlev=" << amrlev
                               << ", cmglev=" << cmglev
                               << "): folded_linf=" << row_linf
                               << ", folded_l2w=" << row_l2 << "\n";

                struct Worst { int i,j; Real vc,mind,ratio,err; const char* cat; };
                std::vector<Worst> worst;
                worst.reserve(static_cast<std::size_t>(nall));
                for (int j = clo1; j <= coh1; ++j) {
                    for (int i = clo0; i <= coh0; ++i) {
                        std::size_t id = idx_owner(i,j);
                        Real const vc = vc_folded[id];
                        if (vc <= Real(0.0)) { continue; }
                        Real const mind = mind_folded[id];
                        Real const ratio = mind / vc;
                        Real const err = amrex::Math::abs(ratio - Real(1.0));
                        bool onx = (i == clo0 || i == coh0);
                        bool ony = (j == clo1 || j == coh1);
                        const char* cat = (onx&&ony) ? "corner" : (onx ? "xedge" : (ony ? "yedge" : "interior"));
                        worst.push_back({i,j,vc,mind,ratio,err,cat});
                    }
                }
                std::sort(worst.begin(), worst.end(),
                          [] (Worst const& a, Worst const& b) { return a.err > b.err; });
                int const nprint = amrex::min(pmap_topk, static_cast<int>(worst.size()));
                for (int n = 0; n < nprint; ++n) {
                    auto const& w = worst[static_cast<std::size_t>(n)];
                    amrex::Print() << "diag_periodic_worst_owner(amrlev=" << amrlev
                                   << ", cmglev=" << cmglev
                                   << ", rank=" << (n+1)
                                   << "): I=" << w.i << ", J=" << w.j
                                   << ", Vc_folded=" << w.vc
                                   << ", mind_folded=" << w.mind
                                   << ", ratio=" << w.ratio
                                   << ", abs_err=" << w.err
                                   << ", cat=" << w.cat << "\n";
                }

                if (!rows.empty()) {
                    std::string fname = pmap_file;
                    int rank = ParallelDescriptor::MyProc();
                    if (ParallelDescriptor::NProcs() > 1) {
                        fname += ".rank" + std::to_string(rank);
                    }
                    std::ofstream ofs(fname, std::ios::out|std::ios::trunc);
                    ofs << "# i j fio fjo x y xper yper ic jc ico jco p vf row_sum_folded\n";
                    for (auto const& r : rows) {
                        ofs << r.i << " " << r.j << " " << r.fio << " " << r.fjo << " "
                            << r.x << " " << r.y << " "
                            << r.xper << " " << r.yper << " "
                            << r.ic << " " << r.jc << " "
                            << r.ico << " " << r.jco << " "
                            << r.p << " " << r.vf << " " << r.rowsum << "\n";
                    }
                }
            }
#endif

            // Step 1/2 diagnostics: pointwise map and category stats for mind/Vc (geom path).
#if (AMREX_SPACEDIM == 2)
            {
                Box const nd_dom = amrex::surroundingNodes(m_geom[amrlev][cmglev].Domain());
                int const ilo = nd_dom.smallEnd(0);
                int const ihi = nd_dom.bigEnd(0);
#if (AMREX_SPACEDIM >= 2)
                int const jlo = nd_dom.smallEnd(1);
                int const jhi = nd_dom.bigEnd(1);
#endif
                auto const dx = m_geom[amrlev][cmglev].CellSizeArray();
                auto const plo = m_geom[amrlev][cmglev].ProbLoArray();
                bool const per0 = m_geom[amrlev][cmglev].isPeriodic(0);
#if (AMREX_SPACEDIM >= 2)
                bool const per1 = m_geom[amrlev][cmglev].isPeriodic(1);
#endif

                enum Cat : int { interior=0, xlo=1, xhi=2, ylo=3, yhi=4, corners=5, ncat=6 };
                static char const* cat_name[ncat] = {
                    "interior","xlo","xhi","ylo","yhi","corners"
                };
                std::array<Real,ncat> cmin, cmax, clinf, csum2;
                std::array<Long,ncat> ccnt;
                cmin.fill(std::numeric_limits<Real>::max());
                cmax.fill(-std::numeric_limits<Real>::max());
                clinf.fill(Real(0.0));
                csum2.fill(Real(0.0));
                ccnt.fill(Long(0));
                Real omin = std::numeric_limits<Real>::max();
                Real omax = -std::numeric_limits<Real>::max();
                Real olinf = Real(0.0), osum2 = Real(0.0);
                Long ocnt = 0;
                Real nmin = std::numeric_limits<Real>::max();
                Real nmax = -std::numeric_limits<Real>::max();
                Real nlinf = Real(0.0), nsum2 = Real(0.0);
                Long ncnt = 0;

                int dump_map = 0;
                std::string dump_file = "eb_fvm_mass_map.dat";
                pp.query("eb_fvm_dump_mass_map", dump_map);
                pp.query("eb_fvm_mass_map_file", dump_file);
                std::ofstream ofs;
#if (AMREX_SPACEDIM == 2)
                if (dump_map != 0) {
                    std::string fname = dump_file;
                    int rank = ParallelDescriptor::MyProc();
                    if (ParallelDescriptor::NProcs() > 1) {
                        fname += ".rank" + std::to_string(rank);
                    }
                    ofs.open(fname, std::ios::out|std::ios::trunc);
                    ofs << "# I J x y dmsk owner Vc mind ratio abs_ratio_err node_category\n";
                }
#endif

                auto const& dmaskc = *m_dirichlet_mask[amrlev][cmglev];
                auto const& geomc = *m_eb_node_geom[amrlev][cmglev];
                for (MFIter mfi(RvGeom, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    Box const& bx = mfi.tilebox();
                    auto const& rr = RvGeom.const_array(mfi);
                    auto const& mm = McInd.const_array(mfi);
                    auto const& dm = dmaskc.const_array(mfi);
                    auto const& gg = geomc.const_array(mfi);
                    auto lo = amrex::lbound(bx);
                    auto hi = amrex::ubound(bx);
                    for (int j = lo.y; j <= hi.y; ++j) {
                        for (int i = lo.x; i <= hi.x; ++i) {
                            if (dm(i,j,0) != 0 || gg(i,j,0,0) <= Real(0.0)) { continue; }
                            bool owner = true;
                            if (per0 && i == ihi) { owner = false; }
#if (AMREX_SPACEDIM >= 2)
                            if (per1 && j == jhi) { owner = false; }
#endif
                            bool on_xlo = (i == ilo);
                            bool on_xhi = (i == ihi);
#if (AMREX_SPACEDIM >= 2)
                            bool on_ylo = (j == jlo);
                            bool on_yhi = (j == jhi);
                            int nb = int(on_xlo||on_xhi) + int(on_ylo||on_yhi);
#else
                            int nb = int(on_xlo||on_xhi);
#endif
                            int cat = interior;
                            if (nb >= 2) {
                                cat = corners;
                            } else if (on_xlo) {
                                cat = xlo;
                            } else if (on_xhi) {
                                cat = xhi;
#if (AMREX_SPACEDIM >= 2)
                            } else if (on_ylo) {
                                cat = ylo;
                            } else if (on_yhi) {
                                cat = yhi;
#endif
                            }
                            Real ratio = rr(i,j,0);
                            Real ae = amrex::Math::abs(ratio - Real(1.0));
                            cmin[cat] = amrex::min(cmin[cat], ratio);
                            cmax[cat] = amrex::max(cmax[cat], ratio);
                            clinf[cat] = amrex::max(clinf[cat], ae);
                            csum2[cat] += ae*ae;
                            ccnt[cat] += 1;
                            if (owner) {
                                omin = amrex::min(omin, ratio);
                                omax = amrex::max(omax, ratio);
                                olinf = amrex::max(olinf, ae);
                                osum2 += ae*ae;
                                ocnt += 1;
                            } else {
                                nmin = amrex::min(nmin, ratio);
                                nmax = amrex::max(nmax, ratio);
                                nlinf = amrex::max(nlinf, ae);
                                nsum2 += ae*ae;
                                ncnt += 1;
                            }
#if (AMREX_SPACEDIM == 2)
                            if (dump_map != 0) {
                                Real x = plo[0] + Real(i) * dx[0];
                                Real y = plo[1] + Real(j) * dx[1];
                                ofs << i << " " << j << " "
                                    << x << " " << y << " "
                                    << dm(i,j,0) << " " << int(owner) << " "
                                    << gg(i,j,0,0) << " " << mm(i,j,0) << " "
                                    << ratio << " " << ae << " " << cat_name[cat] << "\n";
                            }
#endif
                        }
                    }
                }
                if (ofs.is_open()) { ofs.close(); }

                for (int ic = 0; ic < ncat; ++ic) {
                    ParallelDescriptor::ReduceRealMin(cmin[ic]);
                    ParallelDescriptor::ReduceRealMax(cmax[ic]);
                    ParallelDescriptor::ReduceRealMax(clinf[ic]);
                    ParallelDescriptor::ReduceRealSum(csum2[ic]);
                    ParallelDescriptor::ReduceLongSum(ccnt[ic]);
                    if (ccnt[ic] == 0) {
                        cmin[ic] = Real(0.0);
                        cmax[ic] = Real(0.0);
                    }
                    Real const l2 = (ccnt[ic] > 0) ? std::sqrt(csum2[ic]/Real(ccnt[ic])) : Real(0.0);
                    amrex::Print() << "diag_mass_cat(amrlev=" << amrlev
                                   << ", cmglev=" << cmglev
                                   << ", cat=" << cat_name[ic]
                                   << "): count=" << ccnt[ic]
                                   << ", ratio_min=" << cmin[ic]
                                   << ", ratio_max=" << cmax[ic]
                                   << ", linf=" << clinf[ic]
                                   << ", l2=" << l2 << "\n";
                }

                ParallelDescriptor::ReduceRealMin(omin);
                ParallelDescriptor::ReduceRealMax(omax);
                ParallelDescriptor::ReduceRealMax(olinf);
                ParallelDescriptor::ReduceRealSum(osum2);
                ParallelDescriptor::ReduceLongSum(ocnt);
                if (ocnt == 0) { omin = Real(0.0); omax = Real(0.0); }
                Real const ol2 = (ocnt > 0) ? std::sqrt(osum2/Real(ocnt)) : Real(0.0);
                ParallelDescriptor::ReduceRealMin(nmin);
                ParallelDescriptor::ReduceRealMax(nmax);
                ParallelDescriptor::ReduceRealMax(nlinf);
                ParallelDescriptor::ReduceRealSum(nsum2);
                ParallelDescriptor::ReduceLongSum(ncnt);
                if (ncnt == 0) { nmin = Real(0.0); nmax = Real(0.0); }
                Real const nl2 = (ncnt > 0) ? std::sqrt(nsum2/Real(ncnt)) : Real(0.0);
                amrex::Print() << "diag_mass_owner(amrlev=" << amrlev
                               << ", cmglev=" << cmglev
                               << ", owner=1): count=" << ocnt
                               << ", ratio_min=" << omin
                               << ", ratio_max=" << omax
                               << ", linf=" << olinf
                               << ", l2=" << ol2 << "\n";
                amrex::Print() << "diag_mass_owner(amrlev=" << amrlev
                               << ", cmglev=" << cmglev
                               << ", owner=0): count=" << ncnt
                               << ", ratio_min=" << nmin
                               << ", ratio_max=" << nmax
                               << ", linf=" << nlinf
                               << ", l2=" << nl2 << "\n";

                // Coarse nodal geometry regular-limit diagnostics (2D):
                // compare V/A to exact nodal-dual values on a regular non-cut grid.
                int diag_geom_regular = 0;
                std::string geom_map_file = "eb_fvm_geom_regular_map.dat";
                pp.query("eb_fvm_diag_geom_regular", diag_geom_regular);
                pp.query("eb_fvm_geom_regular_map_file", geom_map_file);
                if (diag_geom_regular != 0) {
                    constexpr int nfield = 5; // V, Axm, Axp, Aym, Ayp
                    static char const* field_name[nfield] = {"V","Axm","Axp","Aym","Ayp"};

                    struct Stats {
                        Real rmin = std::numeric_limits<Real>::max();
                        Real rmax = -std::numeric_limits<Real>::max();
                        Real linf = Real(0.0);
                        Real sumwerr2 = Real(0.0);
                        Real sumw = Real(0.0);
                        Long cnt = 0;
                    };

                    std::array<std::array<Stats,nfield>,ncat> gs;
                    std::ofstream gofs;
                    if (dump_map != 0) {
                        std::string gname = geom_map_file;
                        int rank = ParallelDescriptor::MyProc();
                        if (ParallelDescriptor::NProcs() > 1) {
                            gname += ".rank" + std::to_string(rank);
                        }
                        gofs.open(gname, std::ios::out|std::ios::trunc);
                        gofs << "# I J x y cat "
                             << "Vc Vex Vratio "
                             << "Axm Axm_ex Axm_ratio "
                             << "Axp Axp_ex Axp_ratio "
                             << "Aym Aym_ex Aym_ratio "
                             << "Ayp Ayp_ex Ayp_ratio\n";
                    }

                    Real const Hx = dx[0];
                    Real const Hy = dx[1];
                    auto const& gmf = *m_eb_node_geom[amrlev][cmglev];
                    for (MFIter mfi(gmf, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                        Box const& bx = mfi.tilebox();
                        auto const& gg = gmf.const_array(mfi);
                        auto const& dm = dmaskc.const_array(mfi);
                        auto lo = amrex::lbound(bx);
                        auto hi = amrex::ubound(bx);
                        for (int j = lo.y; j <= hi.y; ++j) {
                            for (int i = lo.x; i <= hi.x; ++i) {
                                if (dm(i,j,0) != 0) { continue; }

                                bool on_xlo = (i == ilo);
                                bool on_xhi = (i == ihi);
                                bool on_ylo = (j == jlo);
                                bool on_yhi = (j == jhi);
                                int nb = int(on_xlo||on_xhi) + int(on_ylo||on_yhi);
                                int cat = interior;
                                if (nb >= 2) {
                                    cat = corners;
                                } else if (on_xlo) {
                                    cat = xlo;
                                } else if (on_xhi) {
                                    cat = xhi;
                                } else if (on_ylo) {
                                    cat = ylo;
                                } else if (on_yhi) {
                                    cat = yhi;
                                }

                                Real const wx = (on_xlo || on_xhi) ? Real(0.5)*Hx : Hx;
                                Real const wy = (on_ylo || on_yhi) ? Real(0.5)*Hy : Hy;
                                Real const ex[nfield] = {
                                    wx*wy, // V
                                    wy,    // Axm
                                    wy,    // Axp
                                    wx,    // Aym
                                    wx     // Ayp
                                };
                                Real const val[nfield] = {
                                    gg(i,j,0,0), gg(i,j,0,1), gg(i,j,0,2), gg(i,j,0,3), gg(i,j,0,4)
                                };
                                Real ratio[nfield];
                                for (int f = 0; f < nfield; ++f) {
                                    ratio[f] = (ex[f] > Real(0.0)) ? (val[f] / ex[f]) : Real(0.0);
                                    Real const ae = amrex::Math::abs(ratio[f] - Real(1.0));
                                    gs[cat][f].rmin = amrex::min(gs[cat][f].rmin, ratio[f]);
                                    gs[cat][f].rmax = amrex::max(gs[cat][f].rmax, ratio[f]);
                                    gs[cat][f].linf = amrex::max(gs[cat][f].linf, ae);
                                    gs[cat][f].sumwerr2 += ex[f] * ae * ae;
                                    gs[cat][f].sumw += ex[f];
                                    gs[cat][f].cnt += 1;
                                }

                                if (gofs.is_open()) {
                                    Real x = plo[0] + Real(i) * dx[0];
                                    Real y = plo[1] + Real(j) * dx[1];
                                    gofs << i << " " << j << " " << x << " " << y << " " << cat_name[cat] << " "
                                         << val[0] << " " << ex[0] << " " << ratio[0] << " "
                                         << val[1] << " " << ex[1] << " " << ratio[1] << " "
                                         << val[2] << " " << ex[2] << " " << ratio[2] << " "
                                         << val[3] << " " << ex[3] << " " << ratio[3] << " "
                                         << val[4] << " " << ex[4] << " " << ratio[4] << "\n";
                                }
                            }
                        }
                    }
                    if (gofs.is_open()) { gofs.close(); }

                    for (int ic = 0; ic < ncat; ++ic) {
                        for (int f = 0; f < nfield; ++f) {
                            ParallelDescriptor::ReduceRealMin(gs[ic][f].rmin);
                            ParallelDescriptor::ReduceRealMax(gs[ic][f].rmax);
                            ParallelDescriptor::ReduceRealMax(gs[ic][f].linf);
                            ParallelDescriptor::ReduceRealSum(gs[ic][f].sumwerr2);
                            ParallelDescriptor::ReduceRealSum(gs[ic][f].sumw);
                            ParallelDescriptor::ReduceLongSum(gs[ic][f].cnt);
                            if (gs[ic][f].cnt == 0) {
                                gs[ic][f].rmin = Real(0.0);
                                gs[ic][f].rmax = Real(0.0);
                            }
                            Real const wl2 = (gs[ic][f].sumw > Real(0.0))
                                ? std::sqrt(gs[ic][f].sumwerr2 / gs[ic][f].sumw)
                                : Real(0.0);
                            amrex::Print() << "diag_geom_regular(amrlev=" << amrlev
                                           << ", cmglev=" << cmglev
                                           << ", field=" << field_name[f]
                                           << ", cat=" << cat_name[ic]
                                           << "): count=" << gs[ic][f].cnt
                                           << ", ratio_min=" << gs[ic][f].rmin
                                           << ", ratio_max=" << gs[ic][f].rmax
                                           << ", linf=" << gs[ic][f].linf
                                           << ", weighted_l2=" << wl2 << "\n";
                        }
                    }
                }
            }
#endif

            for (int mode = 0; mode < 3; ++mode) {
                fill_mode(uH, amrlev, cmglev, mode);
                fill_mode(vF, amrlev, fmglev, mode);
                subtract_weighted_mean(uH, amrlev, cmglev, false);
                subtract_weighted_mean(vF, amrlev, fmglev, false);

                Pu.setVal(Real(0.0));
                interpolation(amrlev, fmglev, Pu, uH);
                Rv.setVal(Real(0.0));
                restriction(amrlev, cmglev, Rv, vF);

                Real const lhs = weighted_inner(Pu, vF, amrlev, fmglev, false);
                Real const rhs = weighted_inner(uH, Rv, amrlev, cmglev, false);
                Real const lhs_owner = weighted_inner(Pu, vF, amrlev, fmglev, true);
                Real const rhs_owner = weighted_inner(uH, Rv, amrlev, cmglev, true);
                Real const adj = amrex::Math::abs(lhs-rhs) /
                                 (amrex::Math::abs(lhs)+amrex::Math::abs(rhs)+Real(1.0e-30));
                Real const adj_owner = amrex::Math::abs(lhs_owner-rhs_owner) /
                    (amrex::Math::abs(lhs_owner)+amrex::Math::abs(rhs_owner)+Real(1.0e-30));
                Real const rhs_ind = weighted_inner_with_weight(uH, Rv, McInd, amrlev, cmglev, false);
                Real const rhs_ind_owner = weighted_inner_with_weight(uH, Rv, McInd, amrlev, cmglev, true);
                Real const adj_ind = amrex::Math::abs(lhs-rhs_ind) /
                    (amrex::Math::abs(lhs)+amrex::Math::abs(rhs_ind)+Real(1.0e-30));
                Real const adj_ind_owner = amrex::Math::abs(lhs_owner-rhs_ind_owner) /
                    (amrex::Math::abs(lhs_owner)+amrex::Math::abs(rhs_ind_owner)+Real(1.0e-30));

                // Old A_H - R A_h P indicator on active set (Linf and weighted L2)
                fill_mode(eH, amrlev, cmglev, mode);
                subtract_weighted_mean(eH, amrlev, cmglev, false);
                Pe.setVal(Real(0.0));
                interpolation(amrlev, fmglev, Pe, eH);
                AhPe.setVal(Real(0.0));
                Fapply(amrlev, fmglev, AhPe, Pe);
                RAhPe.setVal(Real(0.0));
                restriction(amrlev, cmglev, RAhPe, AhPe);
                AHe.setVal(Real(0.0));
                Fapply(amrlev, cmglev, AHe, eH);
                MultiFab::Copy(delta, AHe, 0, 0, 1, 0);
                MultiFab::Subtract(delta, RAhPe, 0, 0, 1, 0);

                auto const& dmaskc = *m_dirichlet_mask[amrlev][cmglev];
                auto const& geomc = *m_eb_node_geom[amrlev][cmglev];
                Real dlinf = Real(0.0), d2 = Real(0.0), dv = Real(0.0);
                for (MFIter mfi(delta, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    Box const& bx = mfi.tilebox();
                    auto const& dd = delta.const_array(mfi);
                    auto const& dm = dmaskc.const_array(mfi);
                    auto const& gg = geomc.const_array(mfi);
                    ReduceOps<ReduceOpMax,ReduceOpSum,ReduceOpSum> reduce_op;
                    ReduceData<Real,Real,Real> reduce_data(reduce_op);
                    reduce_op.eval(bx, reduce_data,
                    [=] AMREX_GPU_DEVICE (int i, int j, int k) -> GpuTuple<Real,Real,Real>
                    {
                        if (dm(i,j,k) == 0 && gg(i,j,k,0) > Real(0.0)) {
                            Real const ad = amrex::Math::abs(dd(i,j,k));
                            Real const v = gg(i,j,k,0);
                            return {ad, v*dd(i,j,k)*dd(i,j,k), v};
                        }
                        return {Real(0.0), Real(0.0), Real(0.0)};
                    });
                    auto hv = reduce_data.value();
                    dlinf = amrex::max(dlinf, amrex::get<0>(hv));
                    d2 += amrex::get<1>(hv);
                    dv += amrex::get<2>(hv);
                }
                ParallelDescriptor::ReduceRealMax(dlinf);
                ParallelDescriptor::ReduceRealSum(d2);
                ParallelDescriptor::ReduceRealSum(dv);
                Real const dl2w = (dv > Real(0.0)) ? std::sqrt(d2/dv) : Real(0.0);
                Real const ahinf = AHe.norm0(0, 0, true);
                Real const rel_old = (ahinf > Real(0.0)) ? (dlinf/ahinf) : Real(0.0);

                // Energy consistency
                Real const eh_ah_eh = weighted_inner(eH, AHe, amrlev, cmglev, false);
                Real const pe_ah_pe = weighted_inner(Pe, AhPe, amrlev, fmglev, false);
                Real const energy_err = amrex::Math::abs(eh_ah_eh - pe_ah_pe) /
                                        (amrex::Math::abs(eh_ah_eh)+amrex::Math::abs(pe_ah_pe)+Real(1.0e-30));
                Real const eh_ah_eh_owner = weighted_inner(eH, AHe, amrlev, cmglev, true);
                Real const pe_ah_pe_owner = weighted_inner(Pe, AhPe, amrlev, fmglev, true);
                Real const energy_err_owner = amrex::Math::abs(eh_ah_eh_owner - pe_ah_pe_owner) /
                    (amrex::Math::abs(eh_ah_eh_owner)+amrex::Math::abs(pe_ah_pe_owner)+Real(1.0e-30));
                Real const eh_ah_eh_ind = weighted_inner_with_weight(eH, AHe, McInd, amrlev, cmglev, false);
                Real const eh_ah_eh_ind_owner = weighted_inner_with_weight(eH, AHe, McInd, amrlev, cmglev, true);
                Real const energy_err_ind = amrex::Math::abs(eh_ah_eh_ind - pe_ah_pe) /
                    (amrex::Math::abs(eh_ah_eh_ind)+amrex::Math::abs(pe_ah_pe)+Real(1.0e-30));
                Real const energy_err_ind_owner = amrex::Math::abs(eh_ah_eh_ind_owner - pe_ah_pe_owner) /
                    (amrex::Math::abs(eh_ah_eh_ind_owner)+amrex::Math::abs(pe_ah_pe_owner)+Real(1.0e-30));

                amrex::Print() << "diag_fvm_transfer(amrlev=" << amrlev
                               << ", cmglev=" << cmglev
                               << ", mode=" << mode
                               << "): adjoint_err=" << adj
                               << ", adjoint_err_owner=" << adj_owner
                               << ", adjoint_err_induced=" << adj_ind
                               << ", adjoint_err_induced_owner=" << adj_ind_owner
                               << ", energy_err=" << energy_err
                               << ", energy_err_owner=" << energy_err_owner
                               << ", energy_err_induced=" << energy_err_ind
                               << ", energy_err_induced_owner=" << energy_err_ind_owner
                               << ", old_rel_inf=" << rel_old
                               << ", old_l2w=" << dl2w << "\n";
            }
        }
        m_eb_fvm_ah_rahp_diag_done = true;
    }
#endif
}

#ifdef AMREX_USE_EB
bool
MLEBNodeFVLaplacian::scaleRHS (int amrlev, MultiFab* rhs) const
{
    const auto *factory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][0].get());

    if (!factory) {return false; }
    if (useEBFVM(amrlev, 0)) {
        if (rhs != nullptr) {
            AMREX_ASSERT(amrlev < static_cast<int>(m_eb_node_geom.size()) &&
                         0 < static_cast<int>(m_eb_node_geom[amrlev].size()) &&
                         m_eb_node_geom[amrlev][0] != nullptr);
            auto const& dmask = *m_dirichlet_mask[amrlev][0];
            auto const& levset = factory->getLevelSet();
            auto const& geomarr = *m_eb_node_geom[amrlev][0];
#if (AMREX_SPACEDIM == 2)
            bool const do_rz_metric_rhs = (m_rz && m_eb_fvm_rz_metric_mode != 0);
            Real const dr_rz = m_geom[amrlev][0].CellSize(0);
            Real const rlo_rz = m_geom[amrlev][0].ProbLo(0);
            int const ilo_rz = m_geom[amrlev][0].Domain().smallEnd(0);
#endif
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(*rhs, TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                Box const& box = mfi.tilebox();
                auto const& r = rhs->array(mfi);
                auto const& dm = dmask.const_array(mfi);
                auto const& ls = levset.const_array(mfi);
                auto const& ng = geomarr.const_array(mfi);
                amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    if (dm(i,j,k) != 0 || ls(i,j,k) > Real(0.0) || ng(i,j,k,0) <= Real(0.0)) {
                        r(i,j,k) = Real(0.0);
                        return;
                    }
#if (AMREX_SPACEDIM == 2)
                    bool has_conn = false;
                    if (ng(i,j,k,1) > Real(0.0) && (dm(i-1,j,k) > 0 || ls(i-1,j,k) <= Real(0.0))) { has_conn = true; }
                    if (ng(i,j,k,2) > Real(0.0) && (dm(i+1,j,k) > 0 || ls(i+1,j,k) <= Real(0.0))) { has_conn = true; }
                    if (ng(i,j,k,3) > Real(0.0) && (dm(i,j-1,k) > 0 || ls(i,j-1,k) <= Real(0.0))) { has_conn = true; }
                    if (ng(i,j,k,4) > Real(0.0) && (dm(i,j+1,k) > 0 || ls(i,j+1,k) <= Real(0.0))) { has_conn = true; }
                    if (!has_conn) {
                        r(i,j,k) = Real(0.0);
                        return;
                    }
                    if (do_rz_metric_rhs) {
                        if (m_eb_fvm_rz_geom_weighted) {
                            r(i,j,k) *= ng(i,j,k,0);
                        } else {
                            Real const rnode = rlo_rz + Real(i) * dr_rz;
                            Real rcv;
                            if (rlo_rz == Real(0.0) && i == ilo_rz) {
                                rcv = Real(0.25) * dr_rz;
                            } else {
                                rcv = amrex::max(rnode, Real(0.25) * dr_rz);
                            }
                            r(i,j,k) *= ng(i,j,k,0) * rcv;
                        }
                    }
#elif (AMREX_SPACEDIM == 3)
                    bool has_conn = false;
                    if (ng(i,j,k,1) > Real(0.0) && (dm(i-1,j,k) > 0 || ls(i-1,j,k) <= Real(0.0))) { has_conn = true; }
                    if (ng(i,j,k,2) > Real(0.0) && (dm(i+1,j,k) > 0 || ls(i+1,j,k) <= Real(0.0))) { has_conn = true; }
                    if (ng(i,j,k,3) > Real(0.0) && (dm(i,j-1,k) > 0 || ls(i,j-1,k) <= Real(0.0))) { has_conn = true; }
                    if (ng(i,j,k,4) > Real(0.0) && (dm(i,j+1,k) > 0 || ls(i,j+1,k) <= Real(0.0))) { has_conn = true; }
                    if (ng(i,j,k,5) > Real(0.0) && (dm(i,j,k-1) > 0 || ls(i,j,k-1) <= Real(0.0))) { has_conn = true; }
                    if (ng(i,j,k,6) > Real(0.0) && (dm(i,j,k+1) > 0 || ls(i,j,k+1) <= Real(0.0))) { has_conn = true; }
                    if (!has_conn) {
                        r(i,j,k) = Real(0.0);
                        return;
                    }
#endif
                });
            }
        }
        return true;
    }

    if (rhs) {
        auto const& dmask = *m_dirichlet_mask[amrlev][0];
        auto const& edgecent = factory->getEdgeCent();

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(*rhs,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& box = mfi.tilebox();
            Array4<Real> const& rhsarr = rhs->array(mfi);
            Array4<int const> const& dmarr = dmask.const_array(mfi);
            bool cutfab = edgecent[0]->ok(mfi);
            if (cutfab) {
                AMREX_D_TERM(Array4<Real const> const& ecx = edgecent[0]->const_array(mfi);,
                             Array4<Real const> const& ecy = edgecent[1]->const_array(mfi);,
                             Array4<Real const> const& ecz = edgecent[2]->const_array(mfi));
                AMREX_HOST_DEVICE_FOR_3D(box, i, j, k,
                {
                    mlebndfvlap_scale_rhs(i,j,k,rhsarr,dmarr,AMREX_D_DECL(ecx,ecy,ecz));
                });
            }
        }
    }

    return true;
}
#endif

void
MLEBNodeFVLaplacian::Fapply (int amrlev, int mglev, MultiFab& out, const MultiFab& in) const
{
    BL_PROFILE("MLEBNodeFVLaplacian::Fapply()");

    const Box& nd_domain = amrex::surroundingNodes(m_geom[amrlev][mglev].Domain());
    const auto dxinv = m_geom[amrlev][mglev].InvCellSizeArray();
#if (AMREX_SPACEDIM == 2)
    const auto sig0 = m_sigma[0];
    const auto dx0 = m_geom[amrlev][mglev].CellSize(0);
    const auto dx1 = m_geom[amrlev][mglev].CellSize(1)/std::sqrt(m_sigma[1]);
    const auto xlo = m_geom[amrlev][mglev].ProbLo(0);
    const int  ilo = m_geom[amrlev][mglev].Domain().smallEnd(0);
    const auto alpha = m_rz_alpha;
#endif
    AMREX_D_TERM(const Real bx = m_sigma[0]*dxinv[0]*dxinv[0];,
                 const Real by = m_sigma[1]*dxinv[1]*dxinv[1];,
                 const Real bz = m_sigma[2]*dxinv[2]*dxinv[2];)

    auto const& dmask = *m_dirichlet_mask[amrlev][mglev];
    bool const do_eb_fvm = useEBFVM(amrlev, mglev);

#if (AMREX_SPACEDIM == 2)
    bool diag_periodic_apply = false;
    int diag_periodic_apply_max_print = 6;
    bool periodic_sync_apply_output = false;
    bool periodic_apply_owner_only = false;
    {
        ParmParse pp;
        int id = 0;
        pp.query("eb_fvm_diag_periodic_apply_drift", id);
        diag_periodic_apply = (id != 0);
        pp.query("eb_fvm_diag_periodic_apply_max_print", diag_periodic_apply_max_print);
        id = 0;
        pp.query("eb_fvm_periodic_sync_apply_output", id);
        periodic_sync_apply_output = (id != 0);
        id = 0;
        pp.query("eb_fvm_periodic_apply_owner_only", id);
        periodic_apply_owner_only = (id != 0);
    }
#endif

#ifdef AMREX_USE_EB
    const auto phieb = (m_in_solution_mode && !this->m_precond_mode) ? m_s_phi_eb : Real(0.0);
    const auto *factory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][mglev].get());
    Array<const MultiCutFab*,AMREX_SPACEDIM> edgecent {AMREX_D_DECL(nullptr,nullptr,nullptr)};
    if (factory) {
        edgecent = factory->getEdgeCent();
    }
#endif

#if defined(AMREX_USE_EB) && (AMREX_SPACEDIM == 2)
    bool const is_periodic_apply = m_geom[amrlev][mglev].isPeriodic(0) || m_geom[amrlev][mglev].isPeriodic(1);
    struct ApplyDiagStats {
        Real raw_sumvf = Real(0.0);
        Real owner_sumvf = Real(0.0);
        Real folded_sumvf = Real(0.0);
        Real raw_rel = Real(0.0);
        Real owner_rel = Real(0.0);
        Real folded_rel = Real(0.0);
        Real dx_pair = Real(0.0);
        Real dy_pair = Real(0.0);
    };

    auto periodic_apply_stats = [&] (MultiFab const& mf, iMultiFab const* owner_mask_local) -> ApplyDiagStats
    {
        ApplyDiagStats s;
#ifdef AMREX_USE_EB
        if (!(do_eb_fvm && factory && is_periodic_apply)) {
            return s;
        }
        if (amrlev >= static_cast<int>(m_eb_node_geom.size()) ||
            mglev >= static_cast<int>(m_eb_node_geom[amrlev].size()) ||
            m_eb_node_geom[amrlev][mglev] == nullptr) {
            return s;
        }

        Box const nd = amrex::surroundingNodes(m_geom[amrlev][mglev].Domain());
        int const ilo = nd.smallEnd(0);
        int const ihi = nd.bigEnd(0);
        int const jlo = nd.smallEnd(1);
        int const jhi = nd.bigEnd(1);
        bool const periodic_x = m_geom[amrlev][mglev].isPeriodic(0);
        bool const periodic_y = m_geom[amrlev][mglev].isPeriodic(1);
        int const iowner_hi = periodic_x ? (ihi-1) : ihi;
        int const jowner_hi = periodic_y ? (jhi-1) : jhi;
        Long const nx = static_cast<Long>(iowner_hi - ilo + 1);
        Long const ny = static_cast<Long>(jowner_hi - jlo + 1);
        std::size_t const nall = static_cast<std::size_t>(nx*ny);

        std::vector<Real> vfold(nall, Real(0.0));
        std::vector<Real> vffold(nall, Real(0.0));
        std::vector<Real> vabsffold(nall, Real(0.0));
        std::vector<Real> xlo_v(ny, Real(0.0));
        std::vector<Real> xhi_v(ny, Real(0.0));
        std::vector<Real> ylo_v(nx, Real(0.0));
        std::vector<Real> yhi_v(nx, Real(0.0));
        std::vector<Long> xlo_n(ny, 0), xhi_n(ny, 0), ylo_n(nx, 0), yhi_n(nx, 0);

        auto idx = [=] (int i, int j) -> std::size_t {
            return static_cast<std::size_t>((i-ilo) + nx*(j-jlo));
        };
        auto jidx = [=] (int j) -> std::size_t {
            return static_cast<std::size_t>(j-jlo);
        };
        auto iidx = [=] (int i) -> std::size_t {
            return static_cast<std::size_t>(i-ilo);
        };

        auto const& levset_mf = factory->getLevelSet();
        auto const& geommf = *m_eb_node_geom[amrlev][mglev];
        Real raw_sum_v = Real(0.0), raw_sum_vf = Real(0.0), raw_sum_vabsf = Real(0.0);
        Real owner_sum_v = Real(0.0), owner_sum_vf = Real(0.0), owner_sum_vabsf = Real(0.0);

        for (MFIter mfi(mf, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.validbox();
            auto const& fa = mf.const_array(mfi);
            auto const& ga = geommf.const_array(mfi);
            auto const& ls = levset_mf.const_array(mfi);
            auto const& dm = dmask.const_array(mfi);
            Array4<int const> om;
            if (owner_mask_local) { om = owner_mask_local->const_array(mfi); }
            auto lo = amrex::lbound(bx);
            auto hi = amrex::ubound(bx);
            for (int j = lo.y; j <= hi.y; ++j) {
                for (int i = lo.x; i <= hi.x; ++i) {
                    if (dm(i,j,0) != 0 || ls(i,j,0) > Real(0.0)) { continue; }
                    Real const V = ga(i,j,0,0);
                    if (V <= Real(0.0)) { continue; }
                    Real const fv = fa(i,j,0);
                    raw_sum_v += V;
                    raw_sum_vf += V*fv;
                    raw_sum_vabsf += V*amrex::Math::abs(fv);
                    if (owner_mask_local && om(i,j,0) != 0) {
                        owner_sum_v += V;
                        owner_sum_vf += V*fv;
                        owner_sum_vabsf += V*amrex::Math::abs(fv);
                    }

                    int io = i;
                    int jo = j;
                    if (periodic_x && io == ihi) { io = ilo; }
                    if (periodic_y && jo == jhi) { jo = jlo; }
                    auto const id = idx(io, jo);
                    vfold[id] += V;
                    vffold[id] += V*fv;
                    vabsffold[id] += V*amrex::Math::abs(fv);

                    if (periodic_x) {
                        if (i == ilo) {
                            auto const jj = jidx(jo);
                            xlo_v[jj] += fv;
                            xlo_n[jj] += 1;
                        } else if (i == ihi) {
                            auto const jj = jidx(jo);
                            xhi_v[jj] += fv;
                            xhi_n[jj] += 1;
                        }
                    }
                    if (periodic_y) {
                        if (j == jlo) {
                            auto const ii = iidx(io);
                            ylo_v[ii] += fv;
                            ylo_n[ii] += 1;
                        } else if (j == jhi) {
                            auto const ii = iidx(io);
                            yhi_v[ii] += fv;
                            yhi_n[ii] += 1;
                        }
                    }
                }
            }
        }

        ParallelDescriptor::ReduceRealSum(raw_sum_v);
        ParallelDescriptor::ReduceRealSum(raw_sum_vf);
        ParallelDescriptor::ReduceRealSum(raw_sum_vabsf);
        ParallelDescriptor::ReduceRealSum(owner_sum_v);
        ParallelDescriptor::ReduceRealSum(owner_sum_vf);
        ParallelDescriptor::ReduceRealSum(owner_sum_vabsf);
        if (nall > 0) {
            ParallelDescriptor::ReduceRealSum(vfold.data(), static_cast<int>(nall));
            ParallelDescriptor::ReduceRealSum(vffold.data(), static_cast<int>(nall));
            ParallelDescriptor::ReduceRealSum(vabsffold.data(), static_cast<int>(nall));
        }
        if (periodic_x && ny > 0) {
            ParallelDescriptor::ReduceRealSum(xlo_v.data(), static_cast<int>(ny));
            ParallelDescriptor::ReduceRealSum(xhi_v.data(), static_cast<int>(ny));
            ParallelDescriptor::ReduceLongSum(xlo_n.data(), static_cast<int>(ny));
            ParallelDescriptor::ReduceLongSum(xhi_n.data(), static_cast<int>(ny));
        }
        if (periodic_y && nx > 0) {
            ParallelDescriptor::ReduceRealSum(ylo_v.data(), static_cast<int>(nx));
            ParallelDescriptor::ReduceRealSum(yhi_v.data(), static_cast<int>(nx));
            ParallelDescriptor::ReduceLongSum(ylo_n.data(), static_cast<int>(nx));
            ParallelDescriptor::ReduceLongSum(yhi_n.data(), static_cast<int>(nx));
        }

        Real folded_sum_v = Real(0.0), folded_sum_vf = Real(0.0), folded_sum_vabsf = Real(0.0);
        for (std::size_t n = 0; n < nall; ++n) {
            if (vfold[n] > Real(0.0)) {
                folded_sum_v += vfold[n];
                folded_sum_vf += vffold[n];
                folded_sum_vabsf += vabsffold[n];
            }
        }
        s.raw_sumvf = raw_sum_vf;
        s.owner_sumvf = owner_sum_vf;
        s.folded_sumvf = folded_sum_vf;
        s.raw_rel = amrex::Math::abs(raw_sum_vf) / amrex::max(Real(1.0e-50), raw_sum_vabsf);
        s.owner_rel = amrex::Math::abs(owner_sum_vf) / amrex::max(Real(1.0e-50), owner_sum_vabsf);
        s.folded_rel = amrex::Math::abs(folded_sum_vf) / amrex::max(Real(1.0e-50), folded_sum_vabsf);

        if (periodic_x) {
            Real d = Real(0.0);
            for (std::size_t jj = 0; jj < static_cast<std::size_t>(ny); ++jj) {
                if (xlo_n[jj] > 0 && xhi_n[jj] > 0) {
                    Real const vlo = xlo_v[jj] / static_cast<Real>(xlo_n[jj]);
                    Real const vhi = xhi_v[jj] / static_cast<Real>(xhi_n[jj]);
                    d = amrex::max(d, amrex::Math::abs(vlo-vhi));
                }
            }
            s.dx_pair = d;
        }
        if (periodic_y) {
            Real d = Real(0.0);
            for (std::size_t ii = 0; ii < static_cast<std::size_t>(nx); ++ii) {
                if (ylo_n[ii] > 0 && yhi_n[ii] > 0) {
                    Real const vlo = ylo_v[ii] / static_cast<Real>(ylo_n[ii]);
                    Real const vhi = yhi_v[ii] / static_cast<Real>(yhi_n[ii]);
                    d = amrex::max(d, amrex::Math::abs(vlo-vhi));
                }
            }
            s.dy_pair = d;
        }
#else
        amrex::ignore_unused(mf, owner_mask_local);
#endif
        return s;
    };

    bool const do_diag_periodic_apply = [=] () noexcept {
#ifdef AMREX_USE_EB
        return do_eb_fvm && is_periodic_apply && diag_periodic_apply &&
               (m_eb_fvm_periodic_apply_diag_print_count < diag_periodic_apply_max_print);
#else
        return false;
#endif
    }();

    std::unique_ptr<iMultiFab> owner_mask_apply;
    ApplyDiagStats apply_in_stats;
    if (do_diag_periodic_apply) {
        owner_mask_apply = MLNodeLinOp::makeOwnerMask(
            m_grids[amrlev][mglev], m_dmap[amrlev][mglev], m_geom[amrlev][mglev]);
        apply_in_stats = periodic_apply_stats(in, owner_mask_apply.get());
    }
#endif

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(out,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& box = mfi.tilebox();
        Array4<Real const> const& xarr = in.const_array(mfi);
        Array4<Real> const& yarr = out.array(mfi);
        Array4<int const> const& dmarr = dmask.const_array(mfi);
#ifdef AMREX_USE_EB
            bool cutfab = edgecent[0] && edgecent[0]->ok(mfi);
            if (factory) { // clang-tidy is not that smart
                auto const& levset = factory->getLevelSet().const_array(mfi);
                if (do_eb_fvm) {
#if (AMREX_SPACEDIM == 2)
                    AMREX_ASSERT(amrlev < static_cast<int>(m_eb_node_geom.size()) &&
                                 mglev < static_cast<int>(m_eb_node_geom[amrlev].size()) &&
                                 m_eb_node_geom[amrlev][mglev] != nullptr);
                    auto const& geomarr = m_eb_node_geom[amrlev][mglev]->const_array(mfi);
                    auto const dx = m_geom[amrlev][mglev].CellSizeArray();
                    bool const do_robin_fvm_linear =
                        (m_robin_bcval_mg[amrlev][mglev] != nullptr && hasRobinBC());
                    Array4<Real const> robin_data_arr;
                    Array4<int const> robin_active_arr;
                    if (do_robin_fvm_linear) {
                        robin_data_arr = m_robin_bcval_mg[amrlev][mglev]->const_array(mfi);
                        robin_active_arr = m_robin_active_mask[amrlev][mglev]->const_array(mfi);
                    }
                    int const ilo_nd = nd_domain.smallEnd(0);
                    int const ihi_nd = nd_domain.bigEnd(0);
                    int const jlo_nd = nd_domain.smallEnd(1);
                    int const jhi_nd = nd_domain.bigEnd(1);
                    AMREX_HOST_DEVICE_FOR_3D(box, i, j, k,
                    {
                        if (m_rz && m_eb_fvm_rz_metric_mode != 0) {
                            mlebndfvlap_fvm_adotx_rz_eb(i,j,k,yarr,xarr,levset,dmarr,geomarr,
                                                        robin_data_arr, robin_active_arr,
                                                        static_cast<int>(do_robin_fvm_linear),
                                                        ilo_nd, ihi_nd, jlo_nd, jhi_nd,
                                                        m_sigma[0], m_sigma[1],
                                                        dx[0], dx[1], xlo, ilo,
                                                        static_cast<int>(m_eb_fvm_rz_geom_weighted),
                                                        alpha);
                        } else {
                            mlebndfvlap_fvm_adotx_eb(i,j,k,yarr,xarr,levset,dmarr,geomarr,
                                                     robin_data_arr, robin_active_arr,
                                                     static_cast<int>(do_robin_fvm_linear),
                                                     ilo_nd, ihi_nd, jlo_nd, jhi_nd,
                                                     m_sigma[0], m_sigma[1], dx[0], dx[1]);
                        }
                    });
#elif (AMREX_SPACEDIM == 3)
                    AMREX_ASSERT(amrlev < static_cast<int>(m_eb_node_geom.size()) &&
                                 mglev < static_cast<int>(m_eb_node_geom[amrlev].size()) &&
                                 m_eb_node_geom[amrlev][mglev] != nullptr);
                    auto const& geomarr = m_eb_node_geom[amrlev][mglev]->const_array(mfi);
                    auto const dx = m_geom[amrlev][mglev].CellSizeArray();
                    bool const do_robin_fvm_linear =
                        (m_robin_bcval_mg[amrlev][mglev] != nullptr && hasRobinBC());
                    Array4<Real const> robin_data_arr;
                    Array4<int const> robin_active_arr;
                    if (do_robin_fvm_linear) {
                        robin_data_arr = m_robin_bcval_mg[amrlev][mglev]->const_array(mfi);
                        robin_active_arr = m_robin_active_mask[amrlev][mglev]->const_array(mfi);
                    }
                    int const ilo_nd = nd_domain.smallEnd(0);
                    int const ihi_nd = nd_domain.bigEnd(0);
                    int const jlo_nd = nd_domain.smallEnd(1);
                    int const jhi_nd = nd_domain.bigEnd(1);
                    int const klo_nd = nd_domain.smallEnd(2);
                    int const khi_nd = nd_domain.bigEnd(2);
                    AMREX_HOST_DEVICE_FOR_3D(box, i, j, k,
                    {
                        mlebndfvlap_fvm_adotx_eb(i,j,k,yarr,xarr,levset,dmarr,geomarr,
                                                 robin_data_arr, robin_active_arr,
                                                 static_cast<int>(do_robin_fvm_linear),
                                                 ilo_nd, ihi_nd, jlo_nd, jhi_nd, klo_nd, khi_nd,
                                                 m_sigma[0], m_sigma[1], m_sigma[2],
                                                 dx[0], dx[1], dx[2]);
                    });
#endif
                    continue;
                }
            }
            if (cutfab && factory) {
                AMREX_D_TERM(Array4<Real const> const& ecx = edgecent[0]->const_array(mfi);,
                             Array4<Real const> const& ecy = edgecent[1]->const_array(mfi);,
                             Array4<Real const> const& ecz = edgecent[2]->const_array(mfi));
                auto const& levset = factory->getLevelSet().const_array(mfi);
                if (phieb == std::numeric_limits<Real>::lowest()) {
                auto const& phiebarr = m_phi_eb[amrlev].const_array(mfi);
#if (AMREX_SPACEDIM == 2)
                if (m_rz) {
                    AMREX_HOST_DEVICE_FOR_3D(box, i, j, k,
                    {
                        mlebndfvlap_adotx_rz_eb(i,j,k,yarr,xarr,levset,dmarr,ecx,ecy,
                                                phiebarr, sig0, dx0, dx1, xlo, alpha);
                    });
                } else
#endif
                if (m_has_sigma_mf) {
                    auto const& sigarr = m_sigma_mf[amrlev][mglev]->const_array(mfi);
                    auto const& vfrc = factory->getVolFrac().const_array(mfi);
                    AMREX_HOST_DEVICE_FOR_3D(box, i, j, k,
                    {
                        mlebndfvlap_sig_adotx_eb(i,j,k,yarr,xarr,levset,dmarr,AMREX_D_DECL(ecx,ecy,ecz),
                                                 sigarr, vfrc, phiebarr, AMREX_D_DECL(bx,by,bz));
                    });
                } else {
                    AMREX_HOST_DEVICE_FOR_3D(box, i, j, k,
                    {
                        mlebndfvlap_adotx_eb(i,j,k,yarr,xarr,levset,dmarr,AMREX_D_DECL(ecx,ecy,ecz),
                                             phiebarr, AMREX_D_DECL(bx,by,bz));
                    });
                }
            } else {
#if (AMREX_SPACEDIM == 2)
                if (m_rz) {
                    AMREX_HOST_DEVICE_FOR_3D(box, i, j, k,
                    {
                        mlebndfvlap_adotx_rz_eb(i,j,k,yarr,xarr,levset,dmarr,ecx,ecy,
                                                phieb, sig0, dx0, dx1, xlo, alpha);
                    });
                } else
#endif
                if (m_has_sigma_mf) {
                    auto const& sigarr = m_sigma_mf[amrlev][mglev]->const_array(mfi);
                    auto const& vfrc = factory->getVolFrac().const_array(mfi);
                    AMREX_HOST_DEVICE_FOR_3D(box, i, j, k,
                    {
                        mlebndfvlap_sig_adotx_eb(i,j,k,yarr,xarr,levset,dmarr,AMREX_D_DECL(ecx,ecy,ecz),
                                                 sigarr, vfrc, phieb, AMREX_D_DECL(bx,by,bz));
                    });
                } else {
                    AMREX_HOST_DEVICE_FOR_3D(box, i, j, k,
                    {
                        mlebndfvlap_adotx_eb(i,j,k,yarr,xarr,levset,dmarr,AMREX_D_DECL(ecx,ecy,ecz),
                                             phieb, AMREX_D_DECL(bx,by,bz));
                    });
                }
            }
        } else
#endif // AMREX_USE_EB
        {
#if (AMREX_SPACEDIM == 2)
            if (m_rz) {
                AMREX_HOST_DEVICE_FOR_3D(box, i, j, k,
                {
                    mlebndfvlap_adotx_rz(i,j,k,yarr,xarr,dmarr,sig0,dx0,dx1,xlo,alpha);
                });
            } else
#endif
            if (m_has_sigma_mf) {
                auto const& sigarr = m_sigma_mf[amrlev][mglev]->const_array(mfi);
                AMREX_HOST_DEVICE_FOR_3D(box, i, j, k,
                {
                    mlebndfvlap_sig_adotx(i,j,k,yarr,xarr,dmarr,sigarr,AMREX_D_DECL(bx,by,bz));
                });
            } else {
                AMREX_HOST_DEVICE_FOR_3D(box, i, j, k,
                {
                    mlebndfvlap_adotx(i,j,k,yarr,xarr,dmarr,AMREX_D_DECL(bx,by,bz));
                });
            }
        }
    }

#if defined(AMREX_USE_EB) && (AMREX_SPACEDIM == 2)
    if (do_eb_fvm && is_periodic_apply && periodic_apply_owner_only) {
        auto owner_mask_apply_only = MLNodeLinOp::makeOwnerMask(
            m_grids[amrlev][mglev], m_dmap[amrlev][mglev], m_geom[amrlev][mglev]);
        for (MFIter mfi(out, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.tilebox();
            auto const& ya = out.array(mfi);
            auto const& om = owner_mask_apply_only->const_array(mfi);
            AMREX_HOST_DEVICE_FOR_3D(bx, i, j, k,
            {
                if (om(i,j,k) == 0) { ya(i,j,k) = Real(0.0); }
            });
        }
        nodalSync(amrlev, mglev, out);
    } else if (do_eb_fvm && is_periodic_apply && periodic_sync_apply_output) {
        nodalSync(amrlev, mglev, out);
    }

    if (do_diag_periodic_apply) {
        auto const apply_out_stats = periodic_apply_stats(out, owner_mask_apply.get());
        amrex::Print() << "diag_fvm_periodic_apply(amrlev=" << amrlev
                       << ", mglev=" << mglev
                       << ", call=" << m_eb_fvm_periodic_apply_diag_print_count
                       << "): in(raw_sumvf=" << apply_in_stats.raw_sumvf
                       << ", owner_sumvf=" << apply_in_stats.owner_sumvf
                       << ", folded_sumvf=" << apply_in_stats.folded_sumvf
                       << ", raw_rel=" << apply_in_stats.raw_rel
                       << ", owner_rel=" << apply_in_stats.owner_rel
                       << ", folded_rel=" << apply_in_stats.folded_rel
                       << ", Dx=" << apply_in_stats.dx_pair
                       << ", Dy=" << apply_in_stats.dy_pair
                       << "), out(raw_sumvf=" << apply_out_stats.raw_sumvf
                       << ", owner_sumvf=" << apply_out_stats.owner_sumvf
                       << ", folded_sumvf=" << apply_out_stats.folded_sumvf
                       << ", raw_rel=" << apply_out_stats.raw_rel
                       << ", owner_rel=" << apply_out_stats.owner_rel
                       << ", folded_rel=" << apply_out_stats.folded_rel
                       << ", Dx=" << apply_out_stats.dx_pair
                       << ", Dy=" << apply_out_stats.dy_pair
                       << ", owner_only=" << int(periodic_apply_owner_only)
                       << ", sync_out=" << int(periodic_sync_apply_output)
                       << ")\n";
        ++m_eb_fvm_periodic_apply_diag_print_count;
    }
#endif
}

void
MLEBNodeFVLaplacian::Fsmooth (int amrlev, int mglev, MultiFab& sol, const MultiFab& rhs) const
{
    BL_PROFILE("MLEBNodeFVLaplacian::Fsmooth()");

    const Box& nd_domain = amrex::surroundingNodes(m_geom[amrlev][mglev].Domain());
    const auto dxinv = m_geom[amrlev][mglev].InvCellSizeArray();
#if (AMREX_SPACEDIM == 2)
    const auto sig0 = m_sigma[0];
    const auto dx0 = m_geom[amrlev][mglev].CellSize(0);
    const auto dx1 = m_geom[amrlev][mglev].CellSize(1)/std::sqrt(m_sigma[1]);
    const auto xlo = m_geom[amrlev][mglev].ProbLo(0);
    const int  ilo = m_geom[amrlev][mglev].Domain().smallEnd(0);
    const auto alpha = m_rz_alpha;
#endif
    AMREX_D_TERM(const Real bx = m_sigma[0]*dxinv[0]*dxinv[0];,
                 const Real by = m_sigma[1]*dxinv[1]*dxinv[1];,
                 const Real bz = m_sigma[2]*dxinv[2]*dxinv[2];)

    auto const& dmask = *m_dirichlet_mask[amrlev][mglev];
    bool const do_eb_fvm = useEBFVM(amrlev, mglev);

#if defined(AMREX_USE_EB) && (AMREX_SPACEDIM == 2)
    bool diag_periodic_owner_drift = false;
    bool project_after_smooth_folded = false;
    bool project_after_smooth_owner = false;
    int diag_periodic_owner_drift_max_print = 6;
    {
        ParmParse pp;
        int id = 0;
        pp.query("eb_fvm_diag_periodic_owner_drift", id);
        diag_periodic_owner_drift = (id != 0);
        id = 0;
        pp.query("eb_fvm_periodic_project_after_smooth_folded", id);
        project_after_smooth_folded = (id != 0);
        id = 0;
        pp.query("eb_fvm_periodic_project_after_smooth_owner", id);
        project_after_smooth_owner = (id != 0);
        pp.query("eb_fvm_diag_periodic_owner_drift_max_print", diag_periodic_owner_drift_max_print);
    }

    bool const is_periodic = m_geom[amrlev][mglev].isPeriodic(0) || m_geom[amrlev][mglev].isPeriodic(1);
    bool const need_periodic_ops = do_eb_fvm && is_periodic &&
        (diag_periodic_owner_drift || project_after_smooth_folded || project_after_smooth_owner);

    struct SpaceStats {
        Real raw_mean = Real(0.0);
        Real raw_rel = Real(0.0);
        Real owner_mean = Real(0.0);
        Real owner_rel = Real(0.0);
        Real folded_mean = Real(0.0);
        Real folded_rel = Real(0.0);
        Real raw_sumvf = Real(0.0);
        Real owner_sumvf = Real(0.0);
        Real folded_sumvf = Real(0.0);
    };

    std::unique_ptr<iMultiFab> owner_mask_local;
    if (need_periodic_ops && (diag_periodic_owner_drift || project_after_smooth_owner)) {
        owner_mask_local = MLNodeLinOp::makeOwnerMask(
            m_grids[amrlev][mglev], m_dmap[amrlev][mglev], m_geom[amrlev][mglev]);
    }

    auto periodic_space_stats = [&] (MultiFab const& mf) -> SpaceStats
    {
        SpaceStats s;
        if (!need_periodic_ops) { return s; }
        auto const* factory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][mglev].get());
        if (!factory) { return s; }
        if (amrlev >= static_cast<int>(m_eb_node_geom.size()) ||
            mglev >= static_cast<int>(m_eb_node_geom[amrlev].size()) ||
            m_eb_node_geom[amrlev][mglev] == nullptr) { return s; }

        auto const& levset_mf = factory->getLevelSet();
        auto const& geommf = *m_eb_node_geom[amrlev][mglev];
        Box const nd = amrex::surroundingNodes(m_geom[amrlev][mglev].Domain());
        int const ilo = nd.smallEnd(0);
        int const ihi = nd.bigEnd(0);
        int const jlo = nd.smallEnd(1);
        int const jhi = nd.bigEnd(1);
        int const iowner_hi = m_geom[amrlev][mglev].isPeriodic(0) ? (ihi-1) : ihi;
        int const jowner_hi = m_geom[amrlev][mglev].isPeriodic(1) ? (jhi-1) : jhi;
        Long const nx = static_cast<Long>(iowner_hi - ilo + 1);
        Long const ny = static_cast<Long>(jowner_hi - jlo + 1);
        std::size_t const nall = static_cast<std::size_t>(nx*ny);

        std::vector<Real> vfold(nall, Real(0.0));
        std::vector<Real> vffold(nall, Real(0.0));
        std::vector<Real> vabsffold(nall, Real(0.0));

        auto idx = [=] (int i, int j) -> std::size_t {
            return static_cast<std::size_t>((i-ilo) + nx*(j-jlo));
        };

        Real raw_sum_v = Real(0.0), raw_sum_vf = Real(0.0), raw_sum_vabsf = Real(0.0);
        Real owner_sum_v = Real(0.0), owner_sum_vf = Real(0.0), owner_sum_vabsf = Real(0.0);

        for (MFIter mfi(mf, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.validbox();
            auto const& fa = mf.const_array(mfi);
            auto const& ga = geommf.const_array(mfi);
            auto const& ls = levset_mf.const_array(mfi);
            auto const& dm = dmask.const_array(mfi);
            Array4<int const> om;
            if (owner_mask_local) { om = owner_mask_local->const_array(mfi); }

            auto lo = amrex::lbound(bx);
            auto hi = amrex::ubound(bx);
            for (int j = lo.y; j <= hi.y; ++j) {
                for (int i = lo.x; i <= hi.x; ++i) {
                    if (dm(i,j,0) != 0 || ls(i,j,0) > Real(0.0)) { continue; }
                    Real const V = ga(i,j,0,0);
                    if (V <= Real(0.0)) { continue; }
                    Real const fv = fa(i,j,0);
                    raw_sum_v += V;
                    raw_sum_vf += V*fv;
                    raw_sum_vabsf += V*amrex::Math::abs(fv);
                    if (owner_mask_local && om(i,j,0) != 0) {
                        owner_sum_v += V;
                        owner_sum_vf += V*fv;
                        owner_sum_vabsf += V*amrex::Math::abs(fv);
                    }
                    int io = i;
                    int jo = j;
                    if (m_geom[amrlev][mglev].isPeriodic(0) && io == ihi) { io = ilo; }
                    if (m_geom[amrlev][mglev].isPeriodic(1) && jo == jhi) { jo = jlo; }
                    auto const id = idx(io, jo);
                    vfold[id] += V;
                    vffold[id] += V*fv;
                    vabsffold[id] += V*amrex::Math::abs(fv);
                }
            }
        }

        ParallelDescriptor::ReduceRealSum(raw_sum_v);
        ParallelDescriptor::ReduceRealSum(raw_sum_vf);
        ParallelDescriptor::ReduceRealSum(raw_sum_vabsf);
        ParallelDescriptor::ReduceRealSum(owner_sum_v);
        ParallelDescriptor::ReduceRealSum(owner_sum_vf);
        ParallelDescriptor::ReduceRealSum(owner_sum_vabsf);
        if (nall > 0) {
            ParallelDescriptor::ReduceRealSum(vfold.data(), static_cast<int>(nall));
            ParallelDescriptor::ReduceRealSum(vffold.data(), static_cast<int>(nall));
            ParallelDescriptor::ReduceRealSum(vabsffold.data(), static_cast<int>(nall));
        }

        Real folded_sum_v = Real(0.0), folded_sum_vf = Real(0.0), folded_sum_vabsf = Real(0.0);
        for (std::size_t n = 0; n < nall; ++n) {
            if (vfold[n] > Real(0.0)) {
                folded_sum_v += vfold[n];
                folded_sum_vf += vffold[n];
                folded_sum_vabsf += vabsffold[n];
            }
        }

        s.raw_sumvf = raw_sum_vf;
        s.owner_sumvf = owner_sum_vf;
        s.folded_sumvf = folded_sum_vf;
        if (raw_sum_v > Real(0.0)) { s.raw_mean = raw_sum_vf / raw_sum_v; }
        if (owner_sum_v > Real(0.0)) { s.owner_mean = owner_sum_vf / owner_sum_v; }
        if (folded_sum_v > Real(0.0)) { s.folded_mean = folded_sum_vf / folded_sum_v; }
        s.raw_rel = amrex::Math::abs(raw_sum_vf) / amrex::max(Real(1.0e-50), raw_sum_vabsf);
        s.owner_rel = amrex::Math::abs(owner_sum_vf) / amrex::max(Real(1.0e-50), owner_sum_vabsf);
        s.folded_rel = amrex::Math::abs(folded_sum_vf) / amrex::max(Real(1.0e-50), folded_sum_vabsf);
        return s;
    };

    auto periodic_project_folded_mean = [&] (MultiFab& mf)
    {
        if (!need_periodic_ops) { return; }
        auto const* factory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][mglev].get());
        if (!factory) { return; }
        if (amrlev >= static_cast<int>(m_eb_node_geom.size()) ||
            mglev >= static_cast<int>(m_eb_node_geom[amrlev].size()) ||
            m_eb_node_geom[amrlev][mglev] == nullptr) { return; }

        auto const& stats = periodic_space_stats(mf);
        Real const mean = stats.folded_mean;
        auto const& levset = factory->getLevelSet();
        auto const& geommf = *m_eb_node_geom[amrlev][mglev];
        for (MFIter mfi(mf, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.validbox();
            auto const& fa = mf.array(mfi);
            auto const& ga = geommf.const_array(mfi);
            auto const& ls = levset.const_array(mfi);
            auto const& dm = dmask.const_array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                if (dm(i,j,k) == 0 && ls(i,j,k) <= Real(0.0) && ga(i,j,k,0) > Real(0.0)) {
                    fa(i,j,k) -= mean;
                }
            });
        }
    };

    auto periodic_project_owner_mean = [&] (MultiFab& mf)
    {
        if (!need_periodic_ops || !owner_mask_local) { return; }
        auto const* factory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][mglev].get());
        if (!factory) { return; }
        if (amrlev >= static_cast<int>(m_eb_node_geom.size()) ||
            mglev >= static_cast<int>(m_eb_node_geom[amrlev].size()) ||
            m_eb_node_geom[amrlev][mglev] == nullptr) { return; }

        auto const& stats = periodic_space_stats(mf);
        Real const mean = stats.owner_mean;
        auto const& levset = factory->getLevelSet();
        auto const& geommf = *m_eb_node_geom[amrlev][mglev];
        for (MFIter mfi(mf, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.validbox();
            auto const& fa = mf.array(mfi);
            auto const& ga = geommf.const_array(mfi);
            auto const& ls = levset.const_array(mfi);
            auto const& dm = dmask.const_array(mfi);
            auto const& om = owner_mask_local->const_array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                if (dm(i,j,k) == 0 && ls(i,j,k) <= Real(0.0) && ga(i,j,k,0) > Real(0.0) && om(i,j,k) != 0) {
                    fa(i,j,k) -= mean;
                }
            });
        }
    };

    bool const do_diag_periodic_owner_drift = need_periodic_ops && diag_periodic_owner_drift &&
        (m_eb_fvm_periodic_smooth_diag_print_count < diag_periodic_owner_drift_max_print);
    SpaceStats stats_pre;
    if (do_diag_periodic_owner_drift) {
        stats_pre = periodic_space_stats(sol);
    }
#endif

#ifdef AMREX_USE_EB
#if (AMREX_SPACEDIM == 2)
    if (do_eb_fvm && m_rz && m_eb_fvm_rz_diag && !m_eb_fvm_rz_diag_done) {
        auto const* factory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][mglev].get());
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(factory != nullptr, "RZ-FVM diag requires EB factory");
        AMREX_ASSERT(amrlev < static_cast<int>(m_eb_node_geom.size()) &&
                     mglev < static_cast<int>(m_eb_node_geom[amrlev].size()) &&
                     m_eb_node_geom[amrlev][mglev] != nullptr);
        auto const& dom = m_geom[amrlev][mglev].Domain();
        Long const domlo_i = static_cast<Long>(dom.smallEnd(0));
        Long const domlo_j = static_cast<Long>(dom.smallEnd(1));
        Long const nx = static_cast<Long>(dom.length(0));
        auto const xlo = m_geom[amrlev][mglev].ProbLo(0);
        auto const dx = m_geom[amrlev][mglev].CellSizeArray();
        int const ilo = dom.smallEnd(0);

        Real n_active = Real(0.0);
        Real n_bad = Real(0.0);
        Real gamma_min = std::numeric_limits<Real>::max();
        Real gamma_max = -std::numeric_limits<Real>::max();
        Long first_bad = std::numeric_limits<Long>::max();
        Real max_face_mis_x = Real(0.0);
        Real max_face_mis_y = Real(0.0);

        for (MFIter mfi(sol, TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            Box const& box = mfi.tilebox();
            auto const& levset = factory->getLevelSet().const_array(mfi);
            auto const& dmskarr = dmask.const_array(mfi);
            auto const& geomarr = m_eb_node_geom[amrlev][mglev]->const_array(mfi);

            ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpMin, ReduceOpMax, ReduceOpMin> reduce_op;
            ReduceData<Real, Real, Real, Real, Long> reduce_data(reduce_op);
            using ReduceTuple = typename decltype(reduce_data)::Type;

            reduce_op.eval(box, reduce_data,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTuple
            {
                Real const rnode = xlo + Real(i)*dx[0];
                if (dmskarr(i,j,k) != 0 || levset(i,j,k) > Real(0.0) ||
                    (rnode == Real(0.0) && alpha != Real(0.0)))
                {
                    return {Real(0.0), Real(0.0),
                            std::numeric_limits<Real>::max(),
                            -std::numeric_limits<Real>::max(),
                            std::numeric_limits<Long>::max()};
                }

                Real const V = geomarr(i,j,k,0);
                if (V <= Real(0.0)) {
                    Long lin = (Long(i)-domlo_i) + nx*(Long(j)-domlo_j);
                    return {Real(1.0), Real(1.0),
                            std::numeric_limits<Real>::max(),
                            -std::numeric_limits<Real>::max(),
                            lin};
                }

                Real gamma = Real(0.0);
                if (m_eb_fvm_rz_metric_mode == 0) {
                    Real const invV = Real(1.0)/V;
                    auto add_c = [=] AMREX_GPU_DEVICE (Real A, Real sig, Real h, int ii, int jj) noexcept -> Real {
                        Real c = sig * A / h * invV;
                        if (dmskarr(ii,jj,k) > 0 || levset(ii,jj,k) <= Real(0.0)) {
                            return c;
                        }
                        return Real(0.0);
                    };
                    gamma -= add_c(geomarr(i,j,k,1), m_sigma[0], dx[0], i-1, j);
                    gamma -= add_c(geomarr(i,j,k,2), m_sigma[0], dx[0], i+1, j);
                    gamma -= add_c(geomarr(i,j,k,3), m_sigma[1], dx[1], i, j-1);
                    gamma -= add_c(geomarr(i,j,k,4), m_sigma[1], dx[1], i, j+1);
                } else {
                    Real rcv;
                    if (xlo == Real(0.0) && i == ilo) {
                        rcv = Real(0.25) * dx[0];
                    } else {
                        rcv = amrex::max(rnode, Real(0.25) * dx[0]);
                    }
                    Real const rm = amrex::max(rnode - Real(0.5)*dx[0], Real(0.0));
                    Real const rp = amrex::max(rnode + Real(0.5)*dx[0], Real(0.0));
                    Real const invVr = Real(1.0)/(V * rcv);
                    auto add_c = [=] AMREX_GPU_DEVICE (Real A, Real sig, Real rf, Real h, int ii, int jj) noexcept -> Real {
                        Real c = sig * A * rf / h * invVr;
                        if (dmskarr(ii,jj,k) > 0 || levset(ii,jj,k) <= Real(0.0)) {
                            return c;
                        }
                        return Real(0.0);
                    };
                    gamma -= add_c(geomarr(i,j,k,1), m_sigma[0], rm,  dx[0], i-1, j);
                    gamma -= add_c(geomarr(i,j,k,2), m_sigma[0], rp,  dx[0], i+1, j);
                    gamma -= add_c(geomarr(i,j,k,3), m_sigma[1], rcv, dx[1], i, j-1);
                    gamma -= add_c(geomarr(i,j,k,4), m_sigma[1], rcv, dx[1], i, j+1);
                    if (rnode != Real(0.0)) {
                        gamma -= alpha/(rnode*rnode);
                    }
                }

                bool bad = (!(gamma < Real(0.0))) || !amrex::Math::isfinite(gamma);
                Long lin = bad ? ((Long(i)-domlo_i) + nx*(Long(j)-domlo_j))
                               : std::numeric_limits<Long>::max();
                return {Real(1.0), bad ? Real(1.0) : Real(0.0), gamma, gamma, lin};
            });

            auto hv = reduce_data.value();
            n_active += amrex::get<0>(hv);
            n_bad += amrex::get<1>(hv);
            gamma_min = amrex::min(gamma_min, amrex::get<2>(hv));
            gamma_max = amrex::max(gamma_max, amrex::get<3>(hv));
            first_bad = amrex::min(first_bad, amrex::get<4>(hv));

            ReduceOps<ReduceOpMax, ReduceOpMax> rop2;
            ReduceData<Real, Real> rdat2(rop2);
            using RT2 = typename decltype(rdat2)::Type;
            rop2.eval(box, rdat2,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) -> RT2
            {
                if (dmskarr(i,j,k) != 0 || levset(i,j,k) > Real(0.0)) {
                    return {Real(0.0), Real(0.0)};
                }
                Real mx = Real(0.0);
                Real my = Real(0.0);
                if (levset(i+1,j,k) <= Real(0.0) && dmskarr(i+1,j,k) == 0) {
                    Real a = geomarr(i,j,k,2);
                    Real b = geomarr(i+1,j,k,1);
                    Real den = amrex::max(amrex::max(amrex::Math::abs(a), amrex::Math::abs(b)), Real(1.0e-30));
                    mx = amrex::max(mx, amrex::Math::abs(a-b)/den);
                }
                if (levset(i,j+1,k) <= Real(0.0) && dmskarr(i,j+1,k) == 0) {
                    Real a = geomarr(i,j,k,4);
                    Real b = geomarr(i,j+1,k,3);
                    Real den = amrex::max(amrex::max(amrex::Math::abs(a), amrex::Math::abs(b)), Real(1.0e-30));
                    my = amrex::max(my, amrex::Math::abs(a-b)/den);
                }
                return {mx, my};
            });
            auto h2 = rdat2.value();
            max_face_mis_x = amrex::max(max_face_mis_x, amrex::get<0>(h2));
            max_face_mis_y = amrex::max(max_face_mis_y, amrex::get<1>(h2));
        }

        ParallelDescriptor::ReduceRealSum(n_active);
        ParallelDescriptor::ReduceRealSum(n_bad);
        ParallelDescriptor::ReduceRealMin(gamma_min);
        ParallelDescriptor::ReduceRealMax(gamma_max);
        ParallelDescriptor::ReduceRealMax(max_face_mis_x);
        ParallelDescriptor::ReduceRealMax(max_face_mis_y);
        ParallelDescriptor::ReduceLongMin(first_bad);

        if (ParallelDescriptor::IOProcessor()) {
            amrex::Print() << "RZ-FVM diag (amrlev " << amrlev << ", mglev " << mglev
                           << "): active=" << n_active
                           << " bad_gamma=" << n_bad
                           << " gamma_min=" << gamma_min
                           << " gamma_max=" << gamma_max;
            amrex::Print() << " max_face_mis_x=" << max_face_mis_x
                           << " max_face_mis_y=" << max_face_mis_y;
            if (first_bad != std::numeric_limits<Long>::max()) {
                Long ii = first_bad % nx + domlo_i;
                Long jj = first_bad / nx + domlo_j;
                amrex::Print() << " first_bad_node=(" << ii << "," << jj << ")";
            }
            amrex::Print() << " metric_mode=" << m_eb_fvm_rz_metric_mode
                           << "\n";
        }
        m_eb_fvm_rz_diag_done = true;
    }
#endif
#endif

    int const rz_fvm_metric_mode =
#ifdef AMREX_USE_EB
        m_eb_fvm_rz_metric_mode;
#else
        0;
#endif
    for (int redblack = 0; redblack < 2; ++redblack) {
        if ((do_eb_fvm && m_rz && rz_fvm_metric_mode != 0) || redblack > 0) {
            applyBC(amrlev, mglev, sol, BCMode::Homogeneous, StateMode::Correction);
        }

#ifdef AMREX_USE_EB
        const auto *factory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][mglev].get());
        Array<const MultiCutFab*,AMREX_SPACEDIM> edgecent {AMREX_D_DECL(nullptr,nullptr,nullptr)};
        if (factory) {
            edgecent = factory->getEdgeCent();
        }
#endif

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(sol,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& box = mfi.tilebox();
            Array4<Real> const& solarr = sol.array(mfi);
            Array4<Real const> const& rhsarr = rhs.const_array(mfi);
            Array4<int const> const& dmskarr = dmask.const_array(mfi);
#ifdef AMREX_USE_EB
            bool cutfab = edgecent[0] && edgecent[0]->ok(mfi);
            if (factory) { // clang-tidy is not that smart
                auto const& levset = factory->getLevelSet().const_array(mfi);
                if (do_eb_fvm) {
#if (AMREX_SPACEDIM == 2)
                    AMREX_ASSERT(amrlev < static_cast<int>(m_eb_node_geom.size()) &&
                                 mglev < static_cast<int>(m_eb_node_geom[amrlev].size()) &&
                                 m_eb_node_geom[amrlev][mglev] != nullptr);
                    auto const& geomarr = m_eb_node_geom[amrlev][mglev]->const_array(mfi);
                    auto const dx = m_geom[amrlev][mglev].CellSizeArray();
                    bool const do_robin_fvm_linear =
                        (m_robin_bcval_mg[amrlev][mglev] != nullptr && hasRobinBC());
                    Array4<Real const> robin_data_arr;
                    Array4<int const> robin_active_arr;
                    if (do_robin_fvm_linear) {
                        robin_data_arr = m_robin_bcval_mg[amrlev][mglev]->const_array(mfi);
                        robin_active_arr = m_robin_active_mask[amrlev][mglev]->const_array(mfi);
                    }
                    int const ilo_nd = nd_domain.smallEnd(0);
                    int const ihi_nd = nd_domain.bigEnd(0);
                    int const jlo_nd = nd_domain.smallEnd(1);
                    int const jhi_nd = nd_domain.bigEnd(1);
                    AMREX_HOST_DEVICE_FOR_3D(box, i, j, k,
                    {
                        if (m_rz && m_eb_fvm_rz_metric_mode != 0) {
                            mlebndfvlap_fvm_gsrb_rz_eb(i,j,k,solarr,rhsarr,levset,dmskarr,geomarr,
                                                       robin_data_arr, robin_active_arr,
                                                       static_cast<int>(do_robin_fvm_linear),
                                                       ilo_nd, ihi_nd, jlo_nd, jhi_nd,
                                                       m_sigma[0], m_sigma[1],
                                                       dx[0], dx[1], xlo, ilo, redblack,
                                                       static_cast<int>(m_eb_fvm_rz_geom_weighted),
                                                       alpha);
                        } else {
                            mlebndfvlap_fvm_gsrb_eb(i,j,k,solarr,rhsarr,levset,dmskarr,geomarr,
                                                    robin_data_arr, robin_active_arr,
                                                    static_cast<int>(do_robin_fvm_linear),
                                                    ilo_nd, ihi_nd, jlo_nd, jhi_nd,
                                                    m_sigma[0], m_sigma[1], dx[0], dx[1],
                                                    redblack);
                        }
                    });
#elif (AMREX_SPACEDIM == 3)
                    AMREX_ASSERT(amrlev < static_cast<int>(m_eb_node_geom.size()) &&
                                 mglev < static_cast<int>(m_eb_node_geom[amrlev].size()) &&
                                 m_eb_node_geom[amrlev][mglev] != nullptr);
                    auto const& geomarr = m_eb_node_geom[amrlev][mglev]->const_array(mfi);
                    auto const dx = m_geom[amrlev][mglev].CellSizeArray();
                    bool const do_robin_fvm_linear =
                        (m_robin_bcval_mg[amrlev][mglev] != nullptr && hasRobinBC());
                    Array4<Real const> robin_data_arr;
                    Array4<int const> robin_active_arr;
                    if (do_robin_fvm_linear) {
                        robin_data_arr = m_robin_bcval_mg[amrlev][mglev]->const_array(mfi);
                        robin_active_arr = m_robin_active_mask[amrlev][mglev]->const_array(mfi);
                    }
                    int const ilo_nd = nd_domain.smallEnd(0);
                    int const ihi_nd = nd_domain.bigEnd(0);
                    int const jlo_nd = nd_domain.smallEnd(1);
                    int const jhi_nd = nd_domain.bigEnd(1);
                    int const klo_nd = nd_domain.smallEnd(2);
                    int const khi_nd = nd_domain.bigEnd(2);
                    AMREX_HOST_DEVICE_FOR_3D(box, i, j, k,
                    {
                        mlebndfvlap_fvm_gsrb_eb(i,j,k,solarr,rhsarr,levset,dmskarr,geomarr,
                                                robin_data_arr, robin_active_arr,
                                                static_cast<int>(do_robin_fvm_linear),
                                                ilo_nd, ihi_nd, jlo_nd, jhi_nd, klo_nd, khi_nd,
                                                m_sigma[0], m_sigma[1], m_sigma[2],
                                                dx[0], dx[1], dx[2], redblack);
                    });
#endif
                    continue;
                }
            }
            if (cutfab && factory) {
                AMREX_D_TERM(Array4<Real const> const& ecx = edgecent[0]->const_array(mfi);,
                             Array4<Real const> const& ecy = edgecent[1]->const_array(mfi);,
                             Array4<Real const> const& ecz = edgecent[2]->const_array(mfi));
                auto const& levset = factory->getLevelSet().const_array(mfi);
#if (AMREX_SPACEDIM == 2)
                if (m_rz) {
                    AMREX_HOST_DEVICE_FOR_3D(box, i, j, k,
                    {
                        mlebndfvlap_gsrb_rz_eb(i,j,k,solarr,rhsarr,levset,dmskarr,ecx,ecy,
                                               sig0, dx0, dx1, xlo, redblack, alpha);
                    });
                } else
#endif
                if (m_has_sigma_mf) {
                    auto const& sigarr = m_sigma_mf[amrlev][mglev]->const_array(mfi);
                    auto const& vfrc = factory->getVolFrac().const_array(mfi);
                    AMREX_HOST_DEVICE_FOR_3D(box, i, j, k,
                    {
                        mlebndfvlap_sig_gsrb_eb(i,j,k,solarr,rhsarr,levset,dmskarr,AMREX_D_DECL(ecx,ecy,ecz),
                                                sigarr, vfrc, AMREX_D_DECL(bx,by,bz), redblack);
                    });
                } else {
                    AMREX_HOST_DEVICE_FOR_3D(box, i, j, k,
                    {
                        mlebndfvlap_gsrb_eb(i,j,k,solarr,rhsarr,levset,dmskarr,AMREX_D_DECL(ecx,ecy,ecz),
                                            AMREX_D_DECL(bx,by,bz), redblack);
                    });
                }
            } else
#endif // AMREX_USE_EB
            {
#if (AMREX_SPACEDIM == 2)
                if (m_rz) {
                    AMREX_HOST_DEVICE_FOR_3D(box, i, j, k,
                    {
                        mlebndfvlap_gsrb_rz(i,j,k,solarr,rhsarr,dmskarr,
                                            sig0, dx0, dx1, xlo, redblack, alpha);
                    });
                } else
#endif
                if (m_has_sigma_mf) {
                    auto const& sigarr = m_sigma_mf[amrlev][mglev]->const_array(mfi);
                    AMREX_HOST_DEVICE_FOR_3D(box, i, j, k,
                    {
                        mlebndfvlap_sig_gsrb(i,j,k,solarr,rhsarr,dmskarr,sigarr,
                                             AMREX_D_DECL(bx,by,bz), redblack);
                    });
                } else {
                    AMREX_HOST_DEVICE_FOR_3D(box, i, j, k,
                    {
                        mlebndfvlap_gsrb(i,j,k,solarr,rhsarr,dmskarr,
                                         AMREX_D_DECL(bx,by,bz), redblack);
                    });
                }
            }
        }
    }

#if defined(AMREX_USE_EB) && (AMREX_SPACEDIM == 2)
    SpaceStats stats_mid;
    if (do_diag_periodic_owner_drift) {
        stats_mid = periodic_space_stats(sol);
    }
    if (need_periodic_ops && project_after_smooth_folded) {
        periodic_project_folded_mean(sol);
    }
    if (need_periodic_ops && project_after_smooth_owner) {
        periodic_project_owner_mean(sol);
    }
#endif

    nodalSync(amrlev, mglev, sol);

#if defined(AMREX_USE_EB) && (AMREX_SPACEDIM == 2)
    if (do_diag_periodic_owner_drift) {
        auto const stats_post = periodic_space_stats(sol);
        amrex::Print() << "diag_fvm_periodic_owner_drift(amrlev=" << amrlev
                       << ", mglev=" << mglev
                       << ", call=" << m_eb_fvm_periodic_smooth_diag_print_count
                       << "): pre(raw_sumvf=" << stats_pre.raw_sumvf
                       << ", owner_sumvf=" << stats_pre.owner_sumvf
                       << ", folded_sumvf=" << stats_pre.folded_sumvf
                       << ", raw_rel=" << stats_pre.raw_rel
                       << ", owner_rel=" << stats_pre.owner_rel
                       << ", folded_rel=" << stats_pre.folded_rel
                       << "), mid(raw_sumvf=" << stats_mid.raw_sumvf
                       << ", owner_sumvf=" << stats_mid.owner_sumvf
                       << ", folded_sumvf=" << stats_mid.folded_sumvf
                       << ", raw_rel=" << stats_mid.raw_rel
                       << ", owner_rel=" << stats_mid.owner_rel
                       << ", folded_rel=" << stats_mid.folded_rel
                       << "), post(raw_sumvf=" << stats_post.raw_sumvf
                       << ", owner_sumvf=" << stats_post.owner_sumvf
                       << ", folded_sumvf=" << stats_post.folded_sumvf
                       << ", raw_rel=" << stats_post.raw_rel
                       << ", owner_rel=" << stats_post.owner_rel
                       << ", folded_rel=" << stats_post.folded_rel
                       << "), proj_folded=" << int(project_after_smooth_folded)
                       << ", proj_owner=" << int(project_after_smooth_owner)
                       << "\n";
        ++m_eb_fvm_periodic_smooth_diag_print_count;
    }
#endif
}

void
MLEBNodeFVLaplacian::normalize (int amrlev, int mglev, MultiFab& mf) const
{
    amrex::ignore_unused(amrlev, mglev, mf);
}

void
MLEBNodeFVLaplacian::fixUpResidualMask (int /*amrlev*/, iMultiFab& /*resmsk*/)
{
    amrex::Abort("MLEBNodeFVLaplacian::fixUpResidualMask: TODO");
}

void
MLEBNodeFVLaplacian::compGrad (int amrlev, const Array<MultiFab*,AMREX_SPACEDIM>& grad,
                               MultiFab& sol, Location /*loc*/) const
{
    BL_PROFILE("MLEBNodeFVLaplacian::compGrad()");

    AMREX_ASSERT(AMREX_D_TERM(grad[0]->ixType() == IndexType(IntVect(AMREX_D_DECL(0,1,1))),
                           && grad[1]->ixType() == IndexType(IntVect(AMREX_D_DECL(1,0,1))),
                           && grad[2]->ixType() == IndexType(IntVect(AMREX_D_DECL(1,1,0)))));
    const int mglev = 0;
    AMREX_D_TERM(const auto dxi = m_geom[amrlev][mglev].InvCellSize(0);,
                 const auto dyi = m_geom[amrlev][mglev].InvCellSize(1);,
                 const auto dzi = m_geom[amrlev][mglev].InvCellSize(2);)

#ifdef AMREX_USE_EB
    auto const& dmask = *m_dirichlet_mask[amrlev][mglev];
    const auto phieb = m_s_phi_eb;
    const auto *factory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][mglev].get());
    Array<const MultiCutFab*,AMREX_SPACEDIM> edgecent {AMREX_D_DECL(nullptr,nullptr,nullptr)};
    if (factory) {
        edgecent = factory->getEdgeCent();
    }
#endif

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(*grad[0],TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        AMREX_D_TERM(const Box& xbox = mfi.tilebox(IntVect(AMREX_D_DECL(0,1,1)));,
                     const Box& ybox = mfi.tilebox(IntVect(AMREX_D_DECL(1,0,1)));,
                     const Box& zbox = mfi.tilebox(IntVect(AMREX_D_DECL(1,1,0)));)
        Array4<Real const> const& p = sol.const_array(mfi);
        AMREX_D_TERM(Array4<Real> const& gpx = grad[0]->array(mfi);,
                     Array4<Real> const& gpy = grad[1]->array(mfi);,
                     Array4<Real> const& gpz = grad[2]->array(mfi);)
#ifdef AMREX_USE_EB
        if (factory) {
            Array4<int const> const& dmarr = dmask.const_array(mfi);
            bool cutfab = edgecent[0] && edgecent[0]->ok(mfi);
            AMREX_D_TERM(Array4<Real const> const& ecx
                             = cutfab ? edgecent[0]->const_array(mfi) : Array4<Real const>{};,
                         Array4<Real const> const& ecy
                             = cutfab ? edgecent[1]->const_array(mfi) : Array4<Real const>{};,
                         Array4<Real const> const& ecz
                             = cutfab ? edgecent[2]->const_array(mfi) : Array4<Real const>{};)
            if (phieb == std::numeric_limits<Real>::lowest()) {
                auto const& phiebarr = m_phi_eb[amrlev].const_array(mfi);
                AMREX_LAUNCH_HOST_DEVICE_LAMBDA_DIM(
                    xbox, txbox,
                    {
                        mlebndfvlap_grad_x(txbox, gpx, p, dmarr, ecx, phiebarr, dxi);
                    }
                    , ybox, tybox,
                    {
                        mlebndfvlap_grad_y(tybox, gpy, p, dmarr, ecy, phiebarr, dyi);
                    }
                    , zbox, tzbox,
                    {
                        mlebndfvlap_grad_z(tzbox, gpz, p, dmarr, ecz, phiebarr, dzi);
                    });
            } else {
                AMREX_LAUNCH_HOST_DEVICE_LAMBDA_DIM(
                    xbox, txbox,
                    {
                        mlebndfvlap_grad_x(txbox, gpx, p, dmarr, ecx, phieb, dxi);
                    }
                    , ybox, tybox,
                    {
                        mlebndfvlap_grad_y(tybox, gpy, p, dmarr, ecy, phieb, dyi);
                    }
                    , zbox, tzbox,
                    {
                        mlebndfvlap_grad_z(tzbox, gpz, p, dmarr, ecz, phieb, dzi);
                    });
            }
        } else
#endif
        {
            AMREX_LAUNCH_HOST_DEVICE_LAMBDA_DIM(
                    xbox, txbox,
                    {
                        mlebndfvlap_grad_x(txbox, gpx, p, dxi);
                    }
                    , ybox, tybox,
                    {
                        mlebndfvlap_grad_y(tybox, gpy, p, dyi);
                    }
                    , zbox, tzbox,
                    {
                        mlebndfvlap_grad_z(tzbox, gpz, p, dzi);
                    });
        }
    }
}

#if defined(AMREX_USE_HYPRE) && (AMREX_SPACEDIM > 1)
void
MLEBNodeFVLaplacian::fillIJMatrix (MFIter const& /*mfi*/,
                                   Array4<HypreNodeLap::AtomicInt const> const& /*gid*/,
                                   Array4<int const> const& /*lid*/,
                                   HypreNodeLap::Int* /*ncols*/,
                                   HypreNodeLap::Int* /*cols*/,
                                   Real* /*mat*/) const
{
    amrex::Abort("MLEBNodeFVLaplacian::fillIJMatrix: todo");
}

void
MLEBNodeFVLaplacian::fillRHS (MFIter const& /*mfi*/, Array4<int const> const& /*lid*/,
                              Real* /*rhs*/, Array4<Real const> const& /*bfab*/) const
{
    amrex::Abort("MLEBNodeFVLaplacian::fillRHS: todo");
}
#endif

void
MLEBNodeFVLaplacian::postSolve (Vector<MultiFab*> const& sol) const
{
#ifdef AMREX_USE_EB
    if (this->m_precond_mode) { return; }
    bool const has_phieb_mf = (m_phi_eb.size() == static_cast<std::size_t>(m_num_amr_levels));
    for (int amrlev = 0; amrlev < m_num_amr_levels; ++amrlev) {
        const auto phieb = m_s_phi_eb;
        const auto *factory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][0].get());
        if (!factory) { return; }
        auto const& levset_mf = factory->getLevelSet();
        auto const& levset_ar = levset_mf.const_arrays();
        MultiFab& mf = *sol[amrlev];
        auto const& sol_ar = mf.arrays();
        if (phieb == std::numeric_limits<Real>::lowest()) {
            // EB Dirichlet value is optional for EB-Neumann usage. If not provided,
            // keep covered-node values unchanged instead of reading uninitialized data.
            if (!has_phieb_mf || m_phi_eb[amrlev].empty()) {
                continue;
            }
            auto const& phieb_ar = m_phi_eb[amrlev].const_arrays();
            amrex::ParallelFor(mf, IntVect(1),
            [=] AMREX_GPU_DEVICE (int bi, int i, int j, int k) noexcept
            {
                if (levset_ar[bi](i,j,k) >= Real(0.0)) {
                    sol_ar[bi](i,j,k) = phieb_ar[bi](i,j,k);
                }
            });
        } else {
            amrex::ParallelFor(mf, IntVect(1),
            [=] AMREX_GPU_DEVICE (int bi, int i, int j, int k) noexcept
            {
                if (levset_ar[bi](i,j,k) >= Real(0.0)) {
                    sol_ar[bi](i,j,k) = phieb;
                }
            });
        }
    }
#else
    amrex::ignore_unused(sol);
#endif
}

void
MLEBNodeFVLaplacian::update ()
{
    if (MLNodeLinOp::needsUpdate()) {
        MLNodeLinOp::update();
    }

    if (m_needs_update && m_has_sigma_mf) {
        update_sigma();
    }
    m_needs_update = false;
}

void
MLEBNodeFVLaplacian::update_sigma ()
{
    AMREX_D_TERM(m_sigma[0] = Real(1.0);,
                 m_sigma[1] = Real(1.0);,
                 m_sigma[2] = Real(1.0));
    AMREX_ALWAYS_ASSERT(this->m_num_amr_levels == 1);
    for (int amrlev = 0; amrlev < this->m_num_amr_levels; ++amrlev) {
        for (int mglev = 1; mglev < this->m_num_mg_levels[amrlev]; ++mglev) {
            if (m_sigma_mf[amrlev][mglev] == nullptr) {
                m_sigma_mf[amrlev][mglev] = std::make_unique<MultiFab>
                    (this->m_grids[amrlev][mglev], this->m_dmap[amrlev][mglev], 1, 1,
                     MFInfo{}, *(this->m_factory[amrlev][mglev]));
            }
            IntVect const ratio = (amrlev > 0) ? IntVect (2)
                : this->mg_coarsen_ratio_vec[mglev-1];
#ifdef AMREX_USE_EB
            amrex::EB_average_down
#else
            amrex::average_down
#endif
                (*m_sigma_mf[amrlev][mglev-1],
                 *m_sigma_mf[amrlev][mglev], 0, 1, ratio);
        }

        for (int mglev = 0; mglev < this->m_num_mg_levels[amrlev]; ++mglev) {
            auto const& geom = this->m_geom[amrlev][mglev];
            auto& sigma = *m_sigma_mf[amrlev][mglev];
            sigma.FillBoundary(geom.periodicity());

            const Box& domain = geom.Domain();
            const auto lobc = LoBC();
            const auto hibc = HiBC();

            MFItInfo mfi_info;
            if (Gpu::notInLaunchRegion()) { mfi_info.SetDynamic(true); }
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(sigma, mfi_info); mfi.isValid(); ++mfi)
            {
                Array4<Real> const& sfab = sigma.array(mfi);
                mlndlap_fillbc_cc<Real>(mfi.validbox(),sfab,domain,lobc,hibc);
            }
        }
    }
}

}
