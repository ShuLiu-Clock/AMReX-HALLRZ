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

constexpr int eb_bc_a_comp = 0;
constexpr int eb_bc_b_comp = 1;
constexpr int eb_bc_f_comp = 2;
constexpr int eb_bc_ncomp = 3;

int
semi_coarsening_dir (IntVect const& ratio, int fallback) noexcept
{
#if (AMREX_SPACEDIM == 1)
    amrex::ignore_unused(ratio, fallback);
    return 0;
#else
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        if (ratio[idim] == 1) {
            return idim;
        }
    }
    return fallback;
#endif
}

#if defined(AMREX_USE_EB) && (AMREX_SPACEDIM == 2)

void
build_eb_fvm_flux_geom_records_2d (MultiFab& records,
                                   MultiCutFab const& barea,
                                   MultiCutFab const& bcent,
                                   MultiCutFab const& bnorm,
                                   FabArray<EBCellFlagFab> const& flags,
                                   iMultiFab const& dmask,
                                   MultiFab const& geom_mf,
                                   Geometry const& geom,
                                   Real sigma_eb,
                                   int len_mode,
                                   Real flux_scale,
                                   int redist_mode,
                                   bool rz) noexcept
{
    auto const dx = geom.CellSizeArray();
    Real const rlo = geom.ProbLo(0);
    Box const nd_domain = amrex::surroundingNodes(geom.Domain());
    int const nd_lo_x = nd_domain.smallEnd(0);
    int const nd_hi_x = nd_domain.bigEnd(0);
    int const nd_lo_y = nd_domain.smallEnd(1);
    int const nd_hi_y = nd_domain.bigEnd(1);
    int const is_rz = static_cast<int>(rz);

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(records, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        if (!barea.ok(mfi) || !bcent.ok(mfi) || !bnorm.ok(mfi)) {
            continue;
        }

        Box ccbx = mfi.validbox();
        ccbx &= geom.Domain();

        auto const& rec = records.array(mfi);
        auto const& ba = barea.const_array(mfi);
        auto const& bcen = bcent.const_array(mfi);
        auto const& bn = bnorm.const_array(mfi);
        auto const& flg = flags.const_array(mfi);
        auto const& dm = dmask.const_array(mfi);
        auto const& ng = geom_mf.const_array(mfi);

        amrex::ParallelFor(ccbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            mlebndfvlap_eb_build_flux_geom_record_2d(
                i, j, k,
                rec, ba, bcen, bn, flg, dm, ng, 1,
                is_rz, rlo,
                dx[0], dx[1], sigma_eb,
                len_mode, flux_scale, redist_mode,
                nd_lo_x, nd_hi_x, nd_lo_y, nd_hi_y);
        });
    }
}

void
build_eb_fvm_op_records_2d (MultiFab& records,
                            iMultiFab const& dmask,
                            MultiFab const& geom_mf,
                            MultiFab const& levset_mf,
                            Geometry const& geom,
                            Real sigma0,
                            Real sigma1,
                            bool rz) noexcept
{
    auto const dx = geom.CellSizeArray();
    Real const rlo = geom.ProbLo(0);
    Box const nd_domain = amrex::surroundingNodes(geom.Domain());
    int const nd_lo_x = nd_domain.smallEnd(0);
    int const nd_hi_x = nd_domain.bigEnd(0);
    int const nd_lo_y = nd_domain.smallEnd(1);
    int const nd_hi_y = nd_domain.bigEnd(1);
    int const ilo_dom = geom.Domain().smallEnd(0);
    int const is_rz = static_cast<int>(rz);

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(records, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        Box bx = mfi.tilebox();
        bx &= nd_domain;

        auto const& rec = records.array(mfi);
        auto const& ls = levset_mf.const_array(mfi);
        auto const& dm = dmask.const_array(mfi);
        auto const& ng = geom_mf.const_array(mfi);

        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            mlebndfvlap_eb_build_fvm_op_record_2d(
                i, j, k, rec, ls, dm, ng, is_rz, rlo,
                sigma0, sigma1, dx[0], dx[1],
                nd_lo_x, nd_hi_x, nd_lo_y, nd_hi_y, ilo_dom);
        });
    }
}

#endif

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
#ifdef AMREX_USE_EB
    for (int amrlev = 0; amrlev < m_num_amr_levels; ++amrlev) {
        clearEBFVMFluxGeomRecords(amrlev);
    }
    m_needs_update = true;
#endif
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
    if (m_rz != flag) {
        m_rz = flag;
#ifdef AMREX_USE_EB
        for (int amrlev = 0; amrlev < m_num_amr_levels; ++amrlev) {
            clearEBFVMFluxGeomRecords(amrlev);
        }
        m_needs_update = true;
#endif
    }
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
MultiFab&
MLEBNodeFVLaplacian::defineEBFVMFluxGeomRecords (int amrlev, int mglev)
{
    AMREX_ASSERT(amrlev >= 0 && amrlev < m_num_amr_levels);
    AMREX_ASSERT(mglev >= 0 && mglev < m_num_mg_levels[amrlev]);

    auto const* factory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][mglev].get());
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(factory != nullptr,
                                     "defineEBFVMFluxGeomRecords requires an EB factory");

    if (m_eb_flux_geom_records.size() != static_cast<std::size_t>(m_num_amr_levels)) {
        m_eb_flux_geom_records.resize(m_num_amr_levels);
    }
    if (m_eb_flux_geom_records[amrlev].size() !=
        static_cast<std::size_t>(m_num_mg_levels[amrlev])) {
        m_eb_flux_geom_records[amrlev].resize(m_num_mg_levels[amrlev]);
    }

    auto& records = m_eb_flux_geom_records[amrlev][mglev];
#if (AMREX_SPACEDIM == 2)
    constexpr int nrec = mlebndfvlap_eb_flux_geom_ncomp;
    constexpr int ngrow = 1;
#else
    constexpr int nrec = 1;
    constexpr int ngrow = 0;
#endif
    records = std::make_unique<MultiFab>
        (m_grids[amrlev][mglev], m_dmap[amrlev][mglev], nrec, ngrow, MFInfo{}, *factory);
    records->setVal(Real(0.0));
    return *records;
}

MultiFab&
MLEBNodeFVLaplacian::defineEBFVMFluxRecords (int amrlev, int mglev)
{
    AMREX_ASSERT(amrlev >= 0 && amrlev < m_num_amr_levels);
    AMREX_ASSERT(mglev >= 0 && mglev < m_num_mg_levels[amrlev]);

    auto const* factory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][mglev].get());
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(factory != nullptr,
                                     "defineEBFVMFluxRecords requires an EB factory");

    if (m_eb_flux_records.size() != static_cast<std::size_t>(m_num_amr_levels)) {
        m_eb_flux_records.resize(m_num_amr_levels);
    }
    if (m_eb_flux_records[amrlev].size() !=
        static_cast<std::size_t>(m_num_mg_levels[amrlev])) {
        m_eb_flux_records[amrlev].resize(m_num_mg_levels[amrlev]);
    }

    auto& records = m_eb_flux_records[amrlev][mglev];
#if (AMREX_SPACEDIM == 2)
    constexpr int nrec = mlebndfvlap_eb_flux_ncomp;
    constexpr int ngrow = 1;
#else
    constexpr int nrec = 1;
    constexpr int ngrow = 0;
#endif
    records = std::make_unique<MultiFab>
        (m_grids[amrlev][mglev], m_dmap[amrlev][mglev], nrec, ngrow, MFInfo{}, *factory);
    records->setVal(Real(0.0));
    return *records;
}

MultiFab&
MLEBNodeFVLaplacian::defineEBFVMOpRecords (int amrlev, int mglev)
{
    AMREX_ASSERT(amrlev >= 0 && amrlev < m_num_amr_levels);
    AMREX_ASSERT(mglev >= 0 && mglev < m_num_mg_levels[amrlev]);

    auto const* factory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][mglev].get());
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(factory != nullptr,
                                     "defineEBFVMOpRecords requires an EB factory");

    if (m_eb_fvm_op_records.size() != static_cast<std::size_t>(m_num_amr_levels)) {
        m_eb_fvm_op_records.resize(m_num_amr_levels);
    }
    if (m_eb_fvm_op_records[amrlev].size() !=
        static_cast<std::size_t>(m_num_mg_levels[amrlev])) {
        m_eb_fvm_op_records[amrlev].resize(m_num_mg_levels[amrlev]);
    }

    auto& records = m_eb_fvm_op_records[amrlev][mglev];
#if (AMREX_SPACEDIM == 2)
    constexpr int nrec = mlebndfvlap_eb_fvm_op_ncomp;
    BoxArray const ba = amrex::convert(m_grids[amrlev][mglev], IntVect(1));
#else
    constexpr int nrec = 1;
    BoxArray const ba = m_grids[amrlev][mglev];
#endif
    records = std::make_unique<MultiFab>
        (ba, m_dmap[amrlev][mglev], nrec, 0, MFInfo{}, *factory);
    records->setVal(Real(0.0));
    return *records;
}

void
MLEBNodeFVLaplacian::clearEBFVMFluxGeomRecords (int amrlev) noexcept
{
    if (amrlev < 0 || amrlev >= m_num_amr_levels) { return; }
    if (m_eb_flux_geom_records.size() == static_cast<std::size_t>(m_num_amr_levels) &&
        amrlev < static_cast<int>(m_eb_flux_geom_records.size()))
    {
        for (auto& rec : m_eb_flux_geom_records[amrlev]) {
            rec.reset();
        }
    }
    clearEBFVMOpRecords(amrlev);
    clearEBFVMFluxRecords(amrlev);
}

void
MLEBNodeFVLaplacian::clearEBFVMOpRecords (int amrlev) noexcept
{
    if (amrlev < 0 || amrlev >= m_num_amr_levels) { return; }
    if (m_eb_fvm_op_records.size() == static_cast<std::size_t>(m_num_amr_levels) &&
        amrlev < static_cast<int>(m_eb_fvm_op_records.size()))
    {
        for (auto& rec : m_eb_fvm_op_records[amrlev]) {
            rec.reset();
        }
    }
}

void
MLEBNodeFVLaplacian::clearEBFVMFluxRecords (int amrlev) noexcept
{
    if (amrlev < 0 || amrlev >= m_num_amr_levels) { return; }
    if (m_eb_flux_records.size() == static_cast<std::size_t>(m_num_amr_levels) &&
        amrlev < static_cast<int>(m_eb_flux_records.size()))
    {
        for (auto& rec : m_eb_flux_records[amrlev]) {
            rec.reset();
        }
    }
}

MultiFab&
MLEBNodeFVLaplacian::defineEBFVMBCData (int amrlev)
{
    AMREX_ASSERT(amrlev >= 0 && amrlev < m_num_amr_levels);

    auto const* factory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][0].get());
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(factory != nullptr,
                                     "defineEBFVMBCData requires an EB factory");

    if (m_eb_bc_cc.size() != static_cast<std::size_t>(m_num_amr_levels)) {
        m_eb_bc_cc.resize(m_num_amr_levels);
    }
    if (m_eb_bc_user_provided.size() != static_cast<std::size_t>(m_num_amr_levels)) {
        m_eb_bc_user_provided.resize(m_num_amr_levels);
    }
    if (m_eb_bc_cc[amrlev].size() != static_cast<std::size_t>(m_num_mg_levels[amrlev])) {
        m_eb_bc_cc[amrlev].resize(m_num_mg_levels[amrlev]);
    }
    if (m_eb_bc_user_provided[amrlev].size() !=
        static_cast<std::size_t>(m_num_mg_levels[amrlev])) {
        m_eb_bc_user_provided[amrlev].resize(m_num_mg_levels[amrlev], 0);
    }

    auto& eb_bc = m_eb_bc_cc[amrlev][0];
    eb_bc = std::make_unique<MultiFab>
        (m_grids[amrlev][0], m_dmap[amrlev][0], eb_bc_ncomp, 0, MFInfo{}, *factory);
    eb_bc->setVal(Real(0.0));
    m_eb_bc_user_provided[amrlev][0] = 1;
    for (int mglev = 1; mglev < m_num_mg_levels[amrlev]; ++mglev) {
        m_eb_bc_cc[amrlev][mglev].reset();
        m_eb_bc_user_provided[amrlev][mglev] = 0;
    }
    clearEBFVMFluxRecords(amrlev);
    return *eb_bc;
}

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

    MultiFab& eb_bc = defineEBFVMBCData(amrlev);
    eb_bc.setVal(Real(0.0), eb_bc_a_comp, 1, 0);
    eb_bc.setVal(Real(1.0), eb_bc_b_comp, 1, 0);
    MultiFab::Copy(eb_bc, eb_gn_cc, 0, eb_bc_f_comp, 1, 0);
    m_needs_update = true;
}

void
MLEBNodeFVLaplacian::setEBFVMRobin (int amrlev, MultiFab const& a_cc,
                                    MultiFab const& b_cc, MultiFab const& f_cc)
{
    AMREX_ASSERT(amrlev >= 0 && amrlev < m_num_amr_levels);
    AMREX_ASSERT(a_cc.ixType().cellCentered());
    AMREX_ASSERT(b_cc.ixType().cellCentered());
    AMREX_ASSERT(f_cc.ixType().cellCentered());
    AMREX_ASSERT(a_cc.nComp() >= 1);
    AMREX_ASSERT(b_cc.nComp() >= 1);
    AMREX_ASSERT(f_cc.nComp() >= 1);

    if (m_eb_inhomog_neumann_cc.size() == static_cast<std::size_t>(m_num_amr_levels)) {
        m_eb_inhomog_neumann_cc[amrlev].reset();
    }
    if (m_has_eb_inhomog_neumann.size() == static_cast<std::size_t>(m_num_amr_levels)) {
        m_has_eb_inhomog_neumann[amrlev] = 0;
    }

    MultiFab& eb_bc = defineEBFVMBCData(amrlev);
    MultiFab::Copy(eb_bc, a_cc, 0, eb_bc_a_comp, 1, 0);
    MultiFab::Copy(eb_bc, b_cc, 0, eb_bc_b_comp, 1, 0);
    MultiFab::Copy(eb_bc, f_cc, 0, eb_bc_f_comp, 1, 0);
    m_needs_update = true;
}

void
MLEBNodeFVLaplacian::setEBFVMDirichlet (int amrlev, MultiFab const& phi_eb_cc)
{
    AMREX_ASSERT(amrlev >= 0 && amrlev < m_num_amr_levels);
    AMREX_ASSERT(phi_eb_cc.ixType().cellCentered());
    AMREX_ASSERT(phi_eb_cc.nComp() >= 1);

    if (m_eb_inhomog_neumann_cc.size() == static_cast<std::size_t>(m_num_amr_levels)) {
        m_eb_inhomog_neumann_cc[amrlev].reset();
    }
    if (m_has_eb_inhomog_neumann.size() == static_cast<std::size_t>(m_num_amr_levels)) {
        m_has_eb_inhomog_neumann[amrlev] = 0;
    }

    MultiFab& eb_bc = defineEBFVMBCData(amrlev);
    eb_bc.setVal(Real(1.0), eb_bc_a_comp, 1, 0);
    eb_bc.setVal(Real(0.0), eb_bc_b_comp, 1, 0);
    MultiFab::Copy(eb_bc, phi_eb_cc, 0, eb_bc_f_comp, 1, 0);
    m_needs_update = true;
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
    for (int cmglev = mglev+1; cmglev < m_num_mg_levels[amrlev]; ++cmglev) {
        if (m_eb_node_geom_user_provided[amrlev][cmglev] == 0) {
            m_eb_node_geom[amrlev][cmglev].reset();
        }
    }
    clearEBFVMFluxGeomRecords(amrlev);
    m_needs_update = true;
}

void
MLEBNodeFVLaplacian::clearEBFVMBC (int amrlev)
{
    AMREX_ASSERT(amrlev >= 0 && amrlev < m_num_amr_levels);
    if (m_eb_bc_cc.size() == static_cast<std::size_t>(m_num_amr_levels) &&
        m_eb_bc_cc[amrlev].size() > 0)
    {
        for (auto& bc : m_eb_bc_cc[amrlev]) {
            bc.reset();
        }
    }
    if (m_eb_bc_user_provided.size() == static_cast<std::size_t>(m_num_amr_levels) &&
        m_eb_bc_user_provided[amrlev].size() > 0)
    {
        std::fill(m_eb_bc_user_provided[amrlev].begin(),
                  m_eb_bc_user_provided[amrlev].end(), 0);
    }
    if (m_eb_inhomog_neumann_cc.size() == static_cast<std::size_t>(m_num_amr_levels)) {
        m_eb_inhomog_neumann_cc[amrlev].reset();
    }
    if (m_has_eb_inhomog_neumann.size() == static_cast<std::size_t>(m_num_amr_levels)) {
        m_has_eb_inhomog_neumann[amrlev] = 0;
    }
    clearEBFVMFluxRecords(amrlev);
    m_needs_update = true;
}

bool
MLEBNodeFVLaplacian::hasEBFVMBC () const noexcept
{
    for (int amrlev = 0; amrlev < m_num_amr_levels; ++amrlev) {
        if (amrlev < static_cast<int>(m_eb_bc_cc.size()) &&
            !m_eb_bc_cc[amrlev].empty())
        {
            for (auto const& bc : m_eb_bc_cc[amrlev]) {
                if (bc != nullptr) {
                    return true;
                }
            }
        }
    }
    return false;
}

void
MLEBNodeFVLaplacian::clearEBInhomogNeumann (int amrlev)
{
    clearEBFVMBC(amrlev);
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
        for (int amrlev = 0; amrlev < m_num_amr_levels; ++amrlev) {
            clearEBFVMFluxGeomRecords(amrlev);
        }
        m_needs_update = true;
    }
}

void
MLEBNodeFVLaplacian::setEBInhomogNeumannFluxScale (Real s) noexcept
{
    m_eb_inhomog_neumann_flux_scale = s;
    for (int amrlev = 0; amrlev < m_num_amr_levels; ++amrlev) {
        clearEBFVMFluxGeomRecords(amrlev);
    }
    m_needs_update = true;
}

void
MLEBNodeFVLaplacian::setEBInhomogNeumannDiagnostics (bool f) noexcept
{
    amrex::ignore_unused(f);
}

void
MLEBNodeFVLaplacian::setEBInhomogNeumannRedistributionMode (int mode) noexcept
{
    if (mode == 0 || mode == 1 || mode == 2) {
        m_eb_inhomog_neumann_redist_mode = mode;
        for (int amrlev = 0; amrlev < m_num_amr_levels; ++amrlev) {
            clearEBFVMFluxGeomRecords(amrlev);
        }
        m_needs_update = true;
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
    amrex::ignore_unused(force_fvm);
}

void
MLEBNodeFVLaplacian::setEBFVMRZMetricMode (int metric_mode) noexcept
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        metric_mode == 1,
        "MLEBNodeFVLaplacian RZ EB-FVM only supports strict metric_mode=1");
    amrex::ignore_unused(metric_mode);
}

void
MLEBNodeFVLaplacian::setEBFVMRZGeomWeighted (bool weighted) noexcept
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !weighted,
        "MLEBNodeFVLaplacian RZ EB-FVM expects planar geometry; preweighted geometry is unsupported");
    amrex::ignore_unused(weighted);
}

void
MLEBNodeFVLaplacian::setEBFVMRZDiagnostics (bool f) noexcept
{
    amrex::ignore_unused(f);
}

bool
MLEBNodeFVLaplacian::useEBFVM (int amrlev, int mglev) const noexcept
{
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
#if (AMREX_SPACEDIM == 3)
    int const rz = ratio[2];
#endif

    // Redistribute fine-level nodal geometry onto a fine box layout aligned with coarse DM/indexing.
    BoxArray ftmp_ba = amrex::refine(cgeom.boxArray(), ratio);
    // Local holder only for numeric geometry data redistribution.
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
    int const ic0 = nd_c.smallEnd(0);
    int const jc0 = AMREX_D_PICK(0, nd_c.smallEnd(1), nd_c.smallEnd(1));
#if (AMREX_SPACEDIM == 3)
    int const kf0 = nd_f.smallEnd(2);
    int const kc0 = nd_c.smallEnd(2);
#endif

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
            int const k0 = kf0 + (K - kc0) * rz;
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

void
MLEBNodeFVLaplacian::coarsenEBBoundaryData (int amrlev, int fmglev, int cmglev)
{
    AMREX_ASSERT(amrlev >= 0 && amrlev < m_num_amr_levels);
    AMREX_ASSERT(fmglev >= 0 && fmglev < m_num_mg_levels[amrlev]);
    AMREX_ASSERT(cmglev >= 0 && cmglev < m_num_mg_levels[amrlev]);
    AMREX_ASSERT(m_eb_bc_cc[amrlev][fmglev] != nullptr);

    auto const* ffactory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][fmglev].get());
    auto const* cfactory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][cmglev].get());
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ffactory != nullptr && cfactory != nullptr,
                                     "coarsenEBBoundaryData requires EB factories");

    auto& cbc_ptr = m_eb_bc_cc[amrlev][cmglev];
    if (cbc_ptr == nullptr) {
        cbc_ptr = std::make_unique<MultiFab>
            (m_grids[amrlev][cmglev], m_dmap[amrlev][cmglev],
             eb_bc_ncomp, 0, MFInfo{}, *cfactory);
    }
    cbc_ptr->setVal(Real(0.0));
    cbc_ptr->setVal(Real(1.0), eb_bc_b_comp, 1, 0);

    MultiFab fweight(m_grids[amrlev][fmglev], m_dmap[amrlev][fmglev],
                     1, 0, MFInfo{}, *ffactory);
    MultiFab fweighted_bc(m_grids[amrlev][fmglev], m_dmap[amrlev][fmglev],
                          eb_bc_ncomp, 0, MFInfo{}, *ffactory);
    fweight.setVal(Real(0.0));
    fweighted_bc.setVal(Real(0.0));

    auto const& fbc_mf = *m_eb_bc_cc[amrlev][fmglev];
    auto const& barea = ffactory->getBndryArea();
    auto const& flags = ffactory->getMultiEBCellFlagFab();
#if (AMREX_SPACEDIM == 2)
    auto const& bcent = ffactory->getBndryCent();
    auto const& bnorm = ffactory->getBndryNormal();
    Real const dx0 = m_geom[amrlev][fmglev].CellSize(0);
    Real const dx1 = m_geom[amrlev][fmglev].CellSize(1);
    Real const rlo = m_geom[amrlev][fmglev].ProbLo(0);
    bool const use_rz_weight = m_rz;
#endif

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(fweight, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
#if (AMREX_SPACEDIM == 2)
        if (!barea.ok(mfi) || !bnorm.ok(mfi) || (use_rz_weight && !bcent.ok(mfi))) {
            continue;
        }
#else
        if (!barea.ok(mfi)) {
            continue;
        }
#endif
        Box bx = mfi.tilebox();
        bx &= m_geom[amrlev][fmglev].Domain();
        auto const& bc = fbc_mf.const_array(mfi);
        auto const& w = fweight.array(mfi);
        auto const& wbc = fweighted_bc.array(mfi);
        auto const& ba = barea.const_array(mfi);
        auto const& flg = flags.const_array(mfi);
#if (AMREX_SPACEDIM == 2)
        auto const& bn = bnorm.const_array(mfi);
        Array4<Real const> bcen;
        if (use_rz_weight) {
            bcen = bcent.const_array(mfi);
        }
#endif
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real wt = Real(0.0);
            if (flg(i,j,k).isSingleValued()) {
                Real const area = ba(i,j,k);
                if (area > Real(0.0)) {
#if (AMREX_SPACEDIM == 2)
                    Real const nx = bn(i,j,k,0);
                    Real const ny = bn(i,j,k,1);
                    Real const len_scale = std::sqrt((dx0*ny)*(dx0*ny) +
                                                     (dx1*nx)*(dx1*nx));
                    wt = area * len_scale;
                    if (use_rz_weight) {
                        Real const fx = amrex::max(Real(0.0),
                            amrex::min(Real(1.0), Real(0.5) + bcen(i,j,k,0)));
                        Real const tx = -ny;
                        Real const half_len = Real(0.5) * wt;
                        Real const gauss_absc = Real(0.57735026918962576451);
                        Real r_avg = Real(0.0);
                        for (int iq = 0; iq < 2; ++iq) {
                            Real const sign = (iq == 0) ? Real(-1.0) : Real(1.0);
                            Real fxq = fx + sign * half_len * gauss_absc * tx / dx0;
                            fxq = amrex::max(Real(0.0), amrex::min(Real(1.0), fxq));
                            Real const rq = amrex::max(rlo + (Real(i) + fxq) * dx0,
                                                       Real(0.25) * dx0);
                            r_avg += Real(0.5) * rq;
                        }
                        wt *= r_avg;
                    }
#else
                    wt = area;
#endif
                }
            }
            w(i,j,k,0) = wt;
            for (int n = 0; n < eb_bc_ncomp; ++n) {
                wbc(i,j,k,n) = wt * bc(i,j,k,n);
            }
        });
    }

    MultiFab cweight(m_grids[amrlev][cmglev], m_dmap[amrlev][cmglev],
                     1, 0, MFInfo{}, *cfactory);
    MultiFab cweighted_bc(m_grids[amrlev][cmglev], m_dmap[amrlev][cmglev],
                          eb_bc_ncomp, 0, MFInfo{}, *cfactory);
    cweight.setVal(Real(0.0));
    cweighted_bc.setVal(Real(0.0));

    IntVect const ratio = (amrlev > 0) ? IntVect(2) : mg_coarsen_ratio_vec[fmglev];
    amrex::average_down(fweight, cweight, 0, 1, ratio);
    amrex::average_down(fweighted_bc, cweighted_bc, 0, eb_bc_ncomp, ratio);

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(*cbc_ptr, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        Box bx = mfi.tilebox();
        bx &= m_geom[amrlev][cmglev].Domain();
        auto const& cbc = cbc_ptr->array(mfi);
        auto const& cw = cweight.const_array(mfi);
        auto const& cwb = cweighted_bc.const_array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real const wt = cw(i,j,k,0);
            if (wt > Real(0.0)) {
                Real const inv_wt = Real(1.0) / wt;
                for (int n = 0; n < eb_bc_ncomp; ++n) {
                    cbc(i,j,k,n) = cwb(i,j,k,n) * inv_wt;
                }
            } else {
                cbc(i,j,k,eb_bc_a_comp) = Real(0.0);
                cbc(i,j,k,eb_bc_b_comp) = Real(1.0);
                cbc(i,j,k,eb_bc_f_comp) = Real(0.0);
            }
        });
    }

    cbc_ptr->FillBoundary(m_geom[amrlev][cmglev].periodicity());
    m_eb_bc_user_provided[amrlev][cmglev] = 0;
    if (amrlev < static_cast<int>(m_eb_flux_records.size()) &&
        cmglev < static_cast<int>(m_eb_flux_records[amrlev].size()))
    {
        m_eb_flux_records[amrlev][cmglev].reset();
    }
}

void
MLEBNodeFVLaplacian::buildEBFVMFluxGeomRecords (int amrlev, int mglev)
{
    BL_PROFILE("MLEBNodeFVLaplacian::buildEBFVMFluxGeomRecords()");

    AMREX_ASSERT(amrlev >= 0 && amrlev < m_num_amr_levels);
    AMREX_ASSERT(mglev >= 0 && mglev < m_num_mg_levels[amrlev]);
    AMREX_ASSERT(useEBFVM(amrlev, mglev));
    AMREX_ASSERT(amrlev < static_cast<int>(m_eb_node_geom.size()) &&
                 mglev < static_cast<int>(m_eb_node_geom[amrlev].size()) &&
                 m_eb_node_geom[amrlev][mglev] != nullptr);

    auto const* factory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][mglev].get());
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(factory != nullptr,
                                     "buildEBFVMFluxGeomRecords requires an EB factory");

    MultiFab& records = defineEBFVMFluxGeomRecords(amrlev, mglev);

#if (AMREX_SPACEDIM == 2)
    build_eb_fvm_flux_geom_records_2d(
        records,
        factory->getBndryArea(),
        factory->getBndryCent(),
        factory->getBndryNormal(),
        factory->getMultiEBCellFlagFab(),
        *m_dirichlet_mask[amrlev][mglev],
        *m_eb_node_geom[amrlev][mglev],
        m_geom[amrlev][mglev],
        m_sigma[0],
        m_eb_inhomog_neumann_length_mode,
        m_eb_inhomog_neumann_flux_scale,
        m_eb_inhomog_neumann_redist_mode,
        m_rz);
    records.FillBoundary(m_geom[amrlev][mglev].periodicity());
#else
    records.setVal(Real(0.0));
#endif
}

void
MLEBNodeFVLaplacian::buildEBFVMOpRecords (int amrlev, int mglev)
{
    BL_PROFILE("MLEBNodeFVLaplacian::buildEBFVMOpRecords()");

    AMREX_ASSERT(amrlev >= 0 && amrlev < m_num_amr_levels);
    AMREX_ASSERT(mglev >= 0 && mglev < m_num_mg_levels[amrlev]);
    AMREX_ASSERT(useEBFVM(amrlev, mglev));
    AMREX_ASSERT(amrlev < static_cast<int>(m_eb_node_geom.size()) &&
                 mglev < static_cast<int>(m_eb_node_geom[amrlev].size()) &&
                 m_eb_node_geom[amrlev][mglev] != nullptr);

    auto const* factory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][mglev].get());
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(factory != nullptr,
                                     "buildEBFVMOpRecords requires an EB factory");

    MultiFab& records = defineEBFVMOpRecords(amrlev, mglev);

#if (AMREX_SPACEDIM == 2)
    build_eb_fvm_op_records_2d(
        records,
        *m_dirichlet_mask[amrlev][mglev],
        *m_eb_node_geom[amrlev][mglev],
        factory->getLevelSet(),
        m_geom[amrlev][mglev],
        m_sigma[0],
        m_sigma[1],
        m_rz);
#else
    records.setVal(Real(0.0));
#endif
}

void
MLEBNodeFVLaplacian::buildEBFVMFluxRecords (int amrlev, int mglev)
{
    BL_PROFILE("MLEBNodeFVLaplacian::buildEBFVMFluxRecords()");

    AMREX_ASSERT(amrlev >= 0 && amrlev < m_num_amr_levels);
    AMREX_ASSERT(mglev >= 0 && mglev < m_num_mg_levels[amrlev]);
    AMREX_ASSERT(useEBFVM(amrlev, mglev));
    AMREX_ASSERT(amrlev < static_cast<int>(m_eb_bc_cc.size()) &&
                 mglev < static_cast<int>(m_eb_bc_cc[amrlev].size()) &&
                 m_eb_bc_cc[amrlev][mglev] != nullptr);

    auto const* factory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][mglev].get());
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(factory != nullptr,
                                     "buildEBFVMFluxRecords requires an EB factory");

    bool const need_geom_record =
        (amrlev >= static_cast<int>(m_eb_flux_geom_records.size()) ||
         mglev >= static_cast<int>(m_eb_flux_geom_records[amrlev].size()) ||
         m_eb_flux_geom_records[amrlev][mglev] == nullptr);
    if (need_geom_record) {
        buildEBFVMFluxGeomRecords(amrlev, mglev);
    }

    MultiFab& records = defineEBFVMFluxRecords(amrlev, mglev);

#if (AMREX_SPACEDIM == 2)
    auto const& eb_bc = *m_eb_bc_cc[amrlev][mglev];
    auto const& geom_records = *m_eb_flux_geom_records[amrlev][mglev];

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(records, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        Box ccbx = mfi.validbox();
        ccbx &= m_geom[amrlev][mglev].Domain();

        auto const& rec = records.array(mfi);
        auto const& grec = geom_records.const_array(mfi);
        auto const& bc = eb_bc.const_array(mfi);

        amrex::ParallelFor(ccbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            mlebndfvlap_eb_refresh_flux_record_from_geom_2d(i, j, k, rec, grec, bc);
        });
    }
    records.FillBoundary(m_geom[amrlev][mglev].periodicity());
#else
    records.setVal(Real(0.0));
#endif
}

void
MLEBNodeFVLaplacian::refreshEBFVMData ()
{
    for (int amrlev = 0; amrlev < m_num_amr_levels; ++amrlev) {
        auto const* eb_factory =
            dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][0].get());
        if (eb_factory == nullptr) {
            continue;
        }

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
        if (amrlev >= static_cast<int>(m_eb_fvm_op_records.size())) {
            m_eb_fvm_op_records.resize(m_num_amr_levels);
        }
        if (m_eb_fvm_op_records[amrlev].size() !=
            static_cast<std::size_t>(m_num_mg_levels[amrlev])) {
            m_eb_fvm_op_records[amrlev].resize(m_num_mg_levels[amrlev]);
        }
        for (int mglev = 0; mglev < m_num_mg_levels[amrlev]; ++mglev) {
            if (useEBFVM(amrlev, mglev) &&
                m_eb_node_geom[amrlev][mglev] != nullptr &&
                m_eb_fvm_op_records[amrlev][mglev] == nullptr)
            {
                buildEBFVMOpRecords(amrlev, mglev);
            }
        }

        if (amrlev < static_cast<int>(m_eb_bc_cc.size()) &&
            !m_eb_bc_cc[amrlev].empty() &&
            m_eb_bc_cc[amrlev][0] != nullptr)
        {
            if (amrlev >= static_cast<int>(m_eb_bc_user_provided.size())) {
                m_eb_bc_user_provided.resize(m_num_amr_levels);
            }
            if (m_eb_bc_user_provided[amrlev].size() !=
                static_cast<std::size_t>(m_num_mg_levels[amrlev])) {
                m_eb_bc_user_provided[amrlev].resize(m_num_mg_levels[amrlev], 0);
            }
            for (int mglev = 1; mglev < m_num_mg_levels[amrlev]; ++mglev) {
                bool const user_provided =
                    (m_eb_bc_user_provided[amrlev][mglev] != 0);
                if (m_eb_bc_cc[amrlev][mglev] == nullptr && !user_provided) {
                    coarsenEBBoundaryData(amrlev, mglev-1, mglev);
                }
            }
            for (int mglev = 0; mglev < m_num_mg_levels[amrlev]; ++mglev) {
                if (useEBFVM(amrlev, mglev) &&
                    m_eb_bc_cc[amrlev][mglev] != nullptr &&
                    m_eb_flux_records[amrlev][mglev] == nullptr)
                {
                    buildEBFVMFluxRecords(amrlev, mglev);
                }
            }
        }
    }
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
    bool has_eb_fvm_records = (amrlev < static_cast<int>(m_eb_flux_records.size()) &&
                               !m_eb_flux_records[amrlev].empty() &&
                               m_eb_flux_records[amrlev][0] != nullptr);
#else
    bool has_eb_inhomog_neumann = false;
    bool has_eb_fvm_records = false;
#endif
    if (!has_inhomog_neumann && !has_robin &&
        !has_eb_inhomog_neumann && !has_eb_fvm_records) { return; }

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
    AMREX_D_TERM(const Real sigma0 = m_sigma[0];,
                 const Real sigma1 = m_sigma[1];,
                 const Real sigma2 = m_sigma[2];)
    AMREX_D_TERM(const Real sx = sigma0*dxi[0];,
                 const Real sy = sigma1*dxi[1];,
                 const Real sz = sigma2*dxi[2];)
    const Box& domain = m_geom[amrlev][0].Domain();
    const Box& nd_domain = amrex::surroundingNodes(domain);

    // RZ-specific values (used only in 2D RZ paths). Keep defaults for 3D build.
    bool is_rz = false;
    Real dr = Real(0.0);
    Real rlo = Real(0.0);
    int i_r_axis = -1;
#if (AMREX_SPACEDIM == 2)
    is_rz = static_cast<bool>(m_rz);
    dr = m_geom[amrlev][0].CellSize(0);
    rlo = m_geom[amrlev][0].ProbLo(0);
    i_r_axis = (rlo == Real(0.0)) ? nd_domain.smallEnd(0) : -1;
#endif

    MultiFab* neumann_data_mf = has_inhomog_neumann ? m_inhomog_neumann_bcval[amrlev].get() : nullptr;
    MultiFab* robin_data_mf = has_robin ? m_robin_bcval[amrlev].get() : nullptr;
    const Real eta_dirichlet = m_robin_eta_dirichlet;
#ifdef AMREX_USE_EB
    auto const* eb_factory = (has_eb_inhomog_neumann || has_eb_fvm_records)
        ? dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][0].get()) : nullptr;
    if (eb_factory == nullptr) {
        has_eb_inhomog_neumann = false;
        has_eb_fvm_records = false;
    }
    MultiFab eb_rhs_inc;
    if (has_eb_inhomog_neumann || has_eb_fvm_records) {
        // EB flux redistribution can target nodes owned by an adjacent FAB.
        // Accumulate into one ghost layer first, then SumBoundary() below
        // folds ghost contributions onto owner nodes.
        eb_rhs_inc.define(rhs.boxArray(), rhs.DistributionMap(), 1, 1, MFInfo{}, rhs.Factory());
        eb_rhs_inc.setVal(Real(0.0));
    }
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
                            (1, 0, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, sigma0,
                             static_cast<int>(is_rz),
                             rlo, dr, nd_domain.smallEnd(0));
#else
                        Real coef = mlebndfvlap_physbc_rhscoef_3d_ebfvm
                            (1, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, sigma0);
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
                            (2, 0, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, sigma0,
                             static_cast<int>(is_rz),
                             rlo, dr, nd_domain.smallEnd(0));
#else
                        Real coef = mlebndfvlap_physbc_rhscoef_3d_ebfvm
                            (2, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, sigma0);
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
                            (3, 1, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, sigma1,
                             static_cast<int>(is_rz),
                             rlo, dr, nd_domain.smallEnd(0));
#else
                        Real coef = mlebndfvlap_physbc_rhscoef_3d_ebfvm
                            (3, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, sigma1);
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
                            (4, 1, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, sigma1,
                             static_cast<int>(is_rz),
                             rlo, dr, nd_domain.smallEnd(0));
#else
                        Real coef = mlebndfvlap_physbc_rhscoef_3d_ebfvm
                            (4, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, sigma1);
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
                            (5, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, sigma2);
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
                            (6, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, sigma2);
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
                                        (1, 0, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, sigma0,
                                        static_cast<int>(is_rz),
                                         rlo, dr, nd_domain.smallEnd(0));
                                    rhs_arr(ii,jj,kk) += coef * (f/b);
                                } else if (is_rz) {
                                    Real r_i = rlo + Real(ii) * dr;
                                    Real factor = r_i / (r_i + Real(0.25) * dr);
                                    rhs_arr(ii,jj,kk) += Real(2.0) * sx * (f/b) * factor;
                                } else
#endif
                                {
#if (AMREX_SPACEDIM == 3)
                                    if (do_physbc_eb_fvm) {
                                        Real coef = mlebndfvlap_physbc_rhscoef_3d_ebfvm
                                            (1, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, sigma0);
                                        rhs_arr(ii,jj,kk) += coef * (f/b);
                                    } else
#endif
                                rhs_arr(ii,jj,kk) += Real(2.0) * sx * (f/b);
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
                                        (2, 0, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, sigma0,
                                        static_cast<int>(is_rz),
                                         rlo, dr, nd_domain.smallEnd(0));
                                    rhs_arr(ii,jj,kk) -= coef * (f/b);
                                } else if (is_rz) {
                                    Real r_i = rlo + Real(ii) * dr;
                                    Real factor = r_i / (r_i - Real(0.25) * dr);
                                    rhs_arr(ii,jj,kk) -= Real(2.0) * sx * (f/b) * factor;
                                } else
#endif
                                {
#if (AMREX_SPACEDIM == 3)
                                    if (do_physbc_eb_fvm) {
                                        Real coef = mlebndfvlap_physbc_rhscoef_3d_ebfvm
                                            (2, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, sigma0);
                                        rhs_arr(ii,jj,kk) -= coef * (f/b);
                                    } else
#endif
                                rhs_arr(ii,jj,kk) -= Real(2.0) * sx * (f/b);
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
                                        (3, 1, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, sigma1,
                                        static_cast<int>(is_rz),
                                         rlo, dr, nd_domain.smallEnd(0));
#else
                                    Real coef = mlebndfvlap_physbc_rhscoef_3d_ebfvm
                                        (3, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, sigma1);
#endif
                                    rhs_arr(ii,jj,kk) += coef * (f/b);
                                } else {
                                    rhs_arr(ii,jj,kk) += Real(2.0) * sy * (f/b);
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
                                        (4, 1, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, sigma1,
                                        static_cast<int>(is_rz),
                                         rlo, dr, nd_domain.smallEnd(0));
#else
                                    Real coef = mlebndfvlap_physbc_rhscoef_3d_ebfvm
                                        (4, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, sigma1);
#endif
                                    rhs_arr(ii,jj,kk) -= coef * (f/b);
                                } else {
                                    rhs_arr(ii,jj,kk) -= Real(2.0) * sy * (f/b);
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
                                        (5, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, sigma2);
                                    rhs_arr(ii,jj,kk) += coef * (f/b);
                                } else {
                                    rhs_arr(ii,jj,kk) += Real(2.0) * sz * (f/b);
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
                                        (6, ii, jj, kk, eb_dmsk, eb_levset, eb_geom, sigma2);
                                    rhs_arr(ii,jj,kk) -= coef * (f/b);
                                } else {
                                    rhs_arr(ii,jj,kk) -= Real(2.0) * sz * (f/b);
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
        if (has_eb_fvm_records) {
            Array4<Real const> const& rec_arr = m_eb_flux_records[amrlev][0]->const_array(mfi);
            Array4<int const> const& dmsk_arr = m_dirichlet_mask[amrlev][0]->const_array(mfi);
            Array4<Real const> geom_arr;
            bool const have_geom = (amrlev < static_cast<int>(m_eb_node_geom.size()) &&
                                    0 < static_cast<int>(m_eb_node_geom[amrlev].size()) &&
                                    m_eb_node_geom[amrlev][0] != nullptr);
            if (have_geom) {
                geom_arr = m_eb_node_geom[amrlev][0]->const_array(mfi);
            }
            Array4<Real> const& ebinc_arr = eb_rhs_inc.array(mfi);

            Box ccbx = m_eb_flux_records[amrlev][0]->boxArray()[mfi.index()];
            ccbx &= m_geom[amrlev][0].Domain();

            Box const ndfab = eb_rhs_inc[mfi].box();
            int const ndfab_lo_x = ndfab.smallEnd(0);
            int const ndfab_hi_x = ndfab.bigEnd(0);
            int const ndfab_lo_y = ndfab.smallEnd(1);
            int const ndfab_hi_y = ndfab.bigEnd(1);
            Real const dx2 = m_geom[amrlev][0].CellSize(0);
            Real const dy2 = m_geom[amrlev][0].CellSize(1);
            Real const node_vol = Real(0.25) * dx2 * dy2;

            amrex::ParallelFor(ccbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                mlebndfvlap_eb_flux_record_apply_rhs_2d(
                    i, j, k,
                    ebinc_arr, rec_arr, dmsk_arr,
                    geom_arr, static_cast<int>(have_geom),
                    static_cast<int>(is_rz),
                    rlo, dx2,
                    node_vol,
                    nd_domain.smallEnd(0), nd_domain.bigEnd(0),
                    nd_domain.smallEnd(1), nd_domain.bigEnd(1),
                    ndfab_lo_x, ndfab_hi_x, ndfab_lo_y, ndfab_hi_y);
            });
        } else if (has_eb_inhomog_neumann && eb_factory->getBndryArea().ok(mfi)) {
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
            Real const sigma_eb = sigma0;
            int const len_mode = m_eb_inhomog_neumann_length_mode;
            Real const flux_scale = m_eb_inhomog_neumann_flux_scale;
            int const redist_mode = m_eb_inhomog_neumann_redist_mode;

            amrex::ParallelFor(ccbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                mlebndfvlap_eb_inhom_neu_inject_2d(
                    i, j, k,
                    ebinc_arr,
                    gn_arr, ba_arr, bc_arr, bn_arr, flg_arr, dmsk_arr,
                    geom_arr, static_cast<int>(have_geom),
                    static_cast<int>(is_rz),
                    rlo, dx2, dy2,
                    node_vol,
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
            Real const sigma_eb = sigma0;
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
    if (has_eb_inhomog_neumann || has_eb_fvm_records) {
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

    bool const eb_limit_coarsening = !a_info.do_semicoarsening;
    m_coarsening_strategy = CoarseningStrategy::Sigma; // This will fill nodes outside Neumann BC
    MLNodeLinOp::define(a_geom, cc_grids, a_dmap, a_info, _factory, eb_limit_coarsening);

    m_sigma_mf.resize(this->m_num_amr_levels);
    for (int ilev = 0; ilev < this->m_num_amr_levels; ++ilev) {
        m_sigma_mf[ilev].resize(this->m_num_mg_levels[ilev]);
    }
    m_eb_inhomog_neumann_cc.resize(this->m_num_amr_levels);
    m_has_eb_inhomog_neumann.resize(this->m_num_amr_levels, 0);
    m_eb_bc_cc.resize(this->m_num_amr_levels);
    m_eb_bc_user_provided.resize(this->m_num_amr_levels);
    m_eb_flux_records.resize(this->m_num_amr_levels);
    m_eb_flux_geom_records.resize(this->m_num_amr_levels);
    m_eb_fvm_op_records.resize(this->m_num_amr_levels);
    m_eb_node_geom.resize(this->m_num_amr_levels);
    m_eb_node_geom_user_provided.resize(this->m_num_amr_levels);
    for (int ilev = 0; ilev < this->m_num_amr_levels; ++ilev) {
        m_eb_bc_cc[ilev].resize(this->m_num_mg_levels[ilev]);
        m_eb_bc_user_provided[ilev].resize(this->m_num_mg_levels[ilev], 0);
        m_eb_flux_records[ilev].resize(this->m_num_mg_levels[ilev]);
        m_eb_flux_geom_records[ilev].resize(this->m_num_mg_levels[ilev]);
        m_eb_fvm_op_records[ilev].resize(this->m_num_mg_levels[ilev]);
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
    int semicoarsening_dir = semi_coarsening_dir(ratio, info.semicoarsening_direction);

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
    int use_integral_residual = 0;
#ifdef AMREX_USE_EB
    use_integral_residual = (do_eb_fvm && m_rz) ? 1 : 0;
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
                                                use_integral_residual);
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
                                                     semicoarsening_dir,use_integral_residual);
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
    int semicoarsening_dir = semi_coarsening_dir(ratio, info.semicoarsening_direction);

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
                    mlebndfvlap_fvm_interpadd(i,j,k,ffab,cfab,mfab,gfab,cmfab);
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
                                                   semicoarsening_dir);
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
                bool const do_eb_fvm_mask = useEBFVM(amrlev, mglev) ||
                    useEBFVM(amrlev, 0);
                amrex::ParallelFor(dmask_mf,
                [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k) noexcept
                {
                    Real const ls = levset_ar[box_no](i,j,k);
                    // In EB-FVM Neumann mode we keep ls==0 boundary nodes as active unknowns.
                    // Covered region remains ls>0. Legacy EB path keeps ls>=0 covered.
                    if (do_eb_fvm_mask ? (ls > Real(0.0)) : (ls >= Real(0.0))) {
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
    refreshEBFVMData();

#if (AMREX_SPACEDIM == 2)
    struct EBFVMCutStats {
        Real min_ratio = Real(0.0);
        Long active_count = 0;
        Long warn_count = 0;
    };

    auto cut_stats = [this] (int amrlev, int mglev, Real warn_tau) -> EBFVMCutStats
    {
        auto const& geom_mf = *m_eb_node_geom[amrlev][mglev];
        auto const dx = m_geom[amrlev][mglev].CellSizeArray();
        Box const nd = amrex::surroundingNodes(m_geom[amrlev][mglev].Domain());
        int const ilo = nd.smallEnd(0);
        int const ihi = nd.bigEnd(0);
        int const jlo = nd.smallEnd(1);
        int const jhi = nd.bigEnd(1);
        EBFVMCutStats stats;
        stats.min_ratio = std::numeric_limits<Real>::max();
        for (MFIter mfi(geom_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.tilebox();
            auto const& gg = geom_mf.const_array(mfi);
            ReduceOps<ReduceOpMin, ReduceOpSum, ReduceOpSum> reduce_op;
            ReduceData<Real, Long, Long> reduce_data(reduce_op);
            using ReduceTuple = typename decltype(reduce_data)::Type;
            reduce_op.eval(bx, reduce_data,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTuple
            {
                Real const V = gg(i,j,k,0);
                if (V <= Real(0.0)) {
                    return {std::numeric_limits<Real>::max(), Long(0), Long(0)};
                }
                Real const lx = (i == ilo || i == ihi) ? Real(0.5)*dx[0] : dx[0];
                Real const lz = (j == jlo || j == jhi) ? Real(0.5)*dx[1] : dx[1];
                Real const Vreg = lx * lz;
                Real const ratio = (Vreg > Real(0.0)) ? (V/Vreg) : Real(0.0);
                return {ratio, Long(1), Long(ratio < warn_tau ? 1 : 0)};
            });
            auto hv = reduce_data.value();
            stats.min_ratio = amrex::min(stats.min_ratio, amrex::get<0>(hv));
            stats.active_count += amrex::get<1>(hv);
            stats.warn_count += amrex::get<2>(hv);
        }
        ParallelDescriptor::ReduceRealMin(stats.min_ratio);
        ParallelDescriptor::ReduceLongSum(stats.active_count);
        ParallelDescriptor::ReduceLongSum(stats.warn_count);
        if (stats.min_ratio == std::numeric_limits<Real>::max()) {
            stats.min_ratio = Real(0.0);
        }
        return stats;
    };

    {
        Real rz_cut_stop_tau = Real(1.e-3);
        Real cut2d_stop_tau = Real(0.0);
        Real const warn_tau = Real(1.e-2);
        ParmParse pp;
        pp.query("eb_fvm_rz_cut_coarsen_stop_tau", rz_cut_stop_tau);
        pp.query("eb_fvm_2d_cut_coarsen_stop_tau", cut2d_stop_tau);
        Real const cut_stop_tau = m_rz ? rz_cut_stop_tau : cut2d_stop_tau;
        if (cut_stop_tau > Real(0.0) && m_num_amr_levels == 1)
        {
            int new_size = m_num_mg_levels[0];
            Real trigger_ratio = Real(0.0);
            int trigger_mglev = -1;
            Long trigger_warn_count = 0;
            Long trigger_active_count = 0;
            for (int mglev = 1; mglev < m_num_mg_levels[0]; ++mglev) {
                if (!useEBFVM(0, mglev)) { continue; }
                EBFVMCutStats const stats = cut_stats(0, mglev, warn_tau);
                amrex::Print() << (m_rz ? "eb_fvm_rz_coarsen_check: "
                                         : "eb_fvm_2d_coarsen_check: ")
                               << "mglev=" << mglev
                               << ", min_Vratio=" << stats.min_ratio
                               << ", warn_count_Vratio_lt_1e-2=" << stats.warn_count
                               << ", active_count=" << stats.active_count << "\n";
                if (stats.active_count > 0 && stats.min_ratio < cut_stop_tau) {
                    new_size = mglev;
                    trigger_ratio = stats.min_ratio;
                    trigger_mglev = mglev;
                    trigger_warn_count = stats.warn_count;
                    trigger_active_count = stats.active_count;
                    break;
                }
            }
            if (new_size < m_num_mg_levels[0]) {
                amrex::Print() << (m_rz ? "eb_fvm_rz_coarsen_stop: tau="
                                         : "eb_fvm_2d_coarsen_stop: tau=") << cut_stop_tau
                               << ", old_mg_levels=" << m_num_mg_levels[0]
                               << ", new_mg_levels=" << new_size
                               << ", trigger_min_Vratio=" << trigger_ratio
                               << ", trigger_mglev=" << trigger_mglev
                               << ", trigger_warn_count_Vratio_lt_1e-2=" << trigger_warn_count
                               << ", trigger_active_count=" << trigger_active_count
                               << "\n";
                resizeMultiGrid(new_size);
            } else {
                amrex::Print() << (m_rz ? "eb_fvm_rz_coarsen_stop: tau="
                                         : "eb_fvm_2d_coarsen_stop: tau=") << cut_stop_tau
                               << ", old_mg_levels=" << m_num_mg_levels[0]
                               << ", new_mg_levels=" << new_size
                               << ", trigger_min_Vratio=none\n";
            }
        }
    }
#endif
#endif
    m_needs_update = false;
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
            bool const do_rz_metric_rhs = m_rz;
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
#if (AMREX_SPACEDIM == 2)
                bool const have_eb_flux_records =
                    (amrlev < static_cast<int>(m_eb_flux_records.size()) &&
                     !m_eb_flux_records[amrlev].empty() &&
                     m_eb_flux_records[amrlev][0] != nullptr);
                Array4<Real const> eb_flux_records_arr;
                int ebrec_lo_x = 0;
                int ebrec_hi_x = -1;
                int ebrec_lo_y = 0;
                int ebrec_hi_y = -1;
                if (have_eb_flux_records) {
                    eb_flux_records_arr = m_eb_flux_records[amrlev][0]->const_array(mfi);
                    Box ebrec_box = (*m_eb_flux_records[amrlev][0])[mfi].box();
                    ebrec_box &= m_geom[amrlev][0].Domain();
                    ebrec_lo_x = ebrec_box.smallEnd(0);
                    ebrec_hi_x = ebrec_box.bigEnd(0);
                    ebrec_lo_y = ebrec_box.smallEnd(1);
                    ebrec_hi_y = ebrec_box.bigEnd(1);
                }
#endif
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
                        has_conn = mlebndfvlap_eb_flux_record_has_operator_2d(
                            i, j, k, eb_flux_records_arr,
                            static_cast<int>(have_eb_flux_records),
                            ebrec_lo_x, ebrec_hi_x, ebrec_lo_y, ebrec_hi_y);
                    }
                    if (!has_conn) {
                        r(i,j,k) = Real(0.0);
                        return;
                    }
                    if (do_rz_metric_rhs) {
                        Real const rnode = rlo_rz + Real(i) * dr_rz;
                        Real rcv;
                        if (rlo_rz == Real(0.0) && i == ilo_rz) {
                            rcv = Real(0.25) * dr_rz;
                        } else {
                            rcv = amrex::max(rnode, Real(0.25) * dr_rz);
                        }
                        r(i,j,k) *= ng(i,j,k,0) * rcv;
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
    AMREX_D_TERM(const Real sigma0 = m_sigma[0];,
                 const Real sigma1 = m_sigma[1];,
                 const Real sigma2 = m_sigma[2];)
#if (AMREX_SPACEDIM == 2)
    const auto sig0 = sigma0;
    const auto dx0 = m_geom[amrlev][mglev].CellSize(0);
    const auto dx1 = m_geom[amrlev][mglev].CellSize(1)/std::sqrt(sigma1);
    const auto xlo = m_geom[amrlev][mglev].ProbLo(0);
    const int  ilo = m_geom[amrlev][mglev].Domain().smallEnd(0);
    const auto alpha = m_rz_alpha;
#ifdef AMREX_USE_EB
    bool const is_rz = m_rz;
#endif
#endif
    AMREX_D_TERM(const Real bx = sigma0*dxinv[0]*dxinv[0];,
                 const Real by = sigma1*dxinv[1]*dxinv[1];,
                 const Real bz = sigma2*dxinv[2]*dxinv[2];)

    auto const& dmask = *m_dirichlet_mask[amrlev][mglev];
    bool const do_eb_fvm = useEBFVM(amrlev, mglev);

#ifdef AMREX_USE_EB
    const auto phieb = (m_in_solution_mode && !this->m_precond_mode) ? m_s_phi_eb : Real(0.0);
    const auto *factory = dynamic_cast<EBFArrayBoxFactory const*>(m_factory[amrlev][mglev].get());
    Array<const MultiCutFab*,AMREX_SPACEDIM> edgecent {AMREX_D_DECL(nullptr,nullptr,nullptr)};
    if (factory) {
        edgecent = factory->getEdgeCent();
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
                    bool const have_eb_fvm_op_records =
                        (amrlev < static_cast<int>(m_eb_fvm_op_records.size()) &&
                         mglev < static_cast<int>(m_eb_fvm_op_records[amrlev].size()) &&
                         m_eb_fvm_op_records[amrlev][mglev] != nullptr);
                    Array4<Real const> eb_fvm_op_records_arr;
                    if (have_eb_fvm_op_records) {
                        eb_fvm_op_records_arr = m_eb_fvm_op_records[amrlev][mglev]->const_array(mfi);
                    }
                    bool const have_eb_flux_records =
                        (amrlev < static_cast<int>(m_eb_flux_records.size()) &&
                         mglev < static_cast<int>(m_eb_flux_records[amrlev].size()) &&
                         m_eb_flux_records[amrlev][mglev] != nullptr);
                    Array4<Real const> eb_flux_records_arr;
                    int ebrec_lo_x = 0;
                    int ebrec_hi_x = -1;
                    int ebrec_lo_y = 0;
                    int ebrec_hi_y = -1;
                    if (have_eb_flux_records) {
                        eb_flux_records_arr = m_eb_flux_records[amrlev][mglev]->const_array(mfi);
                        Box ebrec_box = (*m_eb_flux_records[amrlev][mglev])[mfi].box();
                        ebrec_box &= m_geom[amrlev][mglev].Domain();
                        ebrec_lo_x = ebrec_box.smallEnd(0);
                        ebrec_hi_x = ebrec_box.bigEnd(0);
                        ebrec_lo_y = ebrec_box.smallEnd(1);
                        ebrec_hi_y = ebrec_box.bigEnd(1);
                    }
                    Real const node_vol = Real(0.25) * dx[0] * dx[1];
                    int const rz_fvm_integral_mode = is_rz ? 1 : 0;
                    int const ilo_nd = nd_domain.smallEnd(0);
                    int const ihi_nd = nd_domain.bigEnd(0);
                    int const jlo_nd = nd_domain.smallEnd(1);
                    int const jhi_nd = nd_domain.bigEnd(1);
                    AMREX_HOST_DEVICE_FOR_3D(box, i, j, k,
                    {
                        if (is_rz) {
                            mlebndfvlap_fvm_adotx_rz_eb(i,j,k,yarr,xarr,levset,dmarr,geomarr,
                                                        eb_fvm_op_records_arr,
                                                        static_cast<int>(have_eb_fvm_op_records),
                                                        robin_data_arr, robin_active_arr,
                                                        static_cast<int>(do_robin_fvm_linear),
                                                        eb_flux_records_arr,
                                                        static_cast<int>(have_eb_flux_records),
                                                        ebrec_lo_x, ebrec_hi_x,
                                                        ebrec_lo_y, ebrec_hi_y,
                                                        node_vol,
                                                        ilo_nd, ihi_nd, jlo_nd, jhi_nd,
                                                        sigma0, sigma1,
                                                        dx[0], dx[1], xlo, ilo,
                                                        alpha);
                        } else {
                            mlebndfvlap_fvm_adotx_eb(i,j,k,yarr,xarr,levset,dmarr,geomarr,
                                                     eb_fvm_op_records_arr,
                                                     static_cast<int>(have_eb_fvm_op_records),
                                                     robin_data_arr, robin_active_arr,
                                                     static_cast<int>(do_robin_fvm_linear),
                                                     eb_flux_records_arr,
                                                     static_cast<int>(have_eb_flux_records),
                                                     ebrec_lo_x, ebrec_hi_x,
                                                     ebrec_lo_y, ebrec_hi_y,
                                                     static_cast<int>(is_rz), rz_fvm_integral_mode,
                                                     xlo, dx[0],
                                                     node_vol,
                                                     ilo_nd, ihi_nd, jlo_nd, jhi_nd,
                                                     sigma0, sigma1, dx[0], dx[1]);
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
                                                 sigma0, sigma1, sigma2,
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
}

void
MLEBNodeFVLaplacian::Fsmooth (int amrlev, int mglev, MultiFab& sol, const MultiFab& rhs) const
{
    BL_PROFILE("MLEBNodeFVLaplacian::Fsmooth()");

    const Box& nd_domain = amrex::surroundingNodes(m_geom[amrlev][mglev].Domain());
    const auto dxinv = m_geom[amrlev][mglev].InvCellSizeArray();
    AMREX_D_TERM(const Real sigma0 = m_sigma[0];,
                 const Real sigma1 = m_sigma[1];,
                 const Real sigma2 = m_sigma[2];)
#if (AMREX_SPACEDIM == 2)
    const auto sig0 = sigma0;
    const auto dx0 = m_geom[amrlev][mglev].CellSize(0);
    const auto dx1 = m_geom[amrlev][mglev].CellSize(1)/std::sqrt(sigma1);
    const auto xlo = m_geom[amrlev][mglev].ProbLo(0);
    const int  ilo = m_geom[amrlev][mglev].Domain().smallEnd(0);
    const auto alpha = m_rz_alpha;
#ifdef AMREX_USE_EB
    bool const is_rz_2d = m_rz;
#endif
#endif
    AMREX_D_TERM(const Real bx = sigma0*dxinv[0]*dxinv[0];,
                 const Real by = sigma1*dxinv[1]*dxinv[1];,
                 const Real bz = sigma2*dxinv[2]*dxinv[2];)

    auto const& dmask = *m_dirichlet_mask[amrlev][mglev];
    bool const do_eb_fvm = useEBFVM(amrlev, mglev);

    for (int redblack = 0; redblack < 2; ++redblack) {
        if ((do_eb_fvm && m_rz) || redblack > 0) {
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
                    bool const have_eb_fvm_op_records =
                        (amrlev < static_cast<int>(m_eb_fvm_op_records.size()) &&
                         mglev < static_cast<int>(m_eb_fvm_op_records[amrlev].size()) &&
                         m_eb_fvm_op_records[amrlev][mglev] != nullptr);
                    Array4<Real const> eb_fvm_op_records_arr;
                    if (have_eb_fvm_op_records) {
                        eb_fvm_op_records_arr = m_eb_fvm_op_records[amrlev][mglev]->const_array(mfi);
                    }
                    bool const have_eb_flux_records =
                        (amrlev < static_cast<int>(m_eb_flux_records.size()) &&
                         mglev < static_cast<int>(m_eb_flux_records[amrlev].size()) &&
                         m_eb_flux_records[amrlev][mglev] != nullptr);
                    Array4<Real const> eb_flux_records_arr;
                    int ebrec_lo_x = 0;
                    int ebrec_hi_x = -1;
                    int ebrec_lo_y = 0;
                    int ebrec_hi_y = -1;
                    if (have_eb_flux_records) {
                        eb_flux_records_arr = m_eb_flux_records[amrlev][mglev]->const_array(mfi);
                        Box ebrec_box = (*m_eb_flux_records[amrlev][mglev])[mfi].box();
                        ebrec_box &= m_geom[amrlev][mglev].Domain();
                        ebrec_lo_x = ebrec_box.smallEnd(0);
                        ebrec_hi_x = ebrec_box.bigEnd(0);
                        ebrec_lo_y = ebrec_box.smallEnd(1);
                        ebrec_hi_y = ebrec_box.bigEnd(1);
                    }
                    Real const node_vol = Real(0.25) * dx[0] * dx[1];
                    int const rz_fvm_integral_mode = is_rz_2d ? 1 : 0;
                    int const ilo_nd = nd_domain.smallEnd(0);
                    int const ihi_nd = nd_domain.bigEnd(0);
                    int const jlo_nd = nd_domain.smallEnd(1);
                    int const jhi_nd = nd_domain.bigEnd(1);
                    AMREX_HOST_DEVICE_FOR_3D(box, i, j, k,
                    {
                        if (is_rz_2d) {
                            mlebndfvlap_fvm_gsrb_rz_eb(i,j,k,solarr,rhsarr,levset,dmskarr,geomarr,
                                                       eb_fvm_op_records_arr,
                                                       static_cast<int>(have_eb_fvm_op_records),
                                                       robin_data_arr, robin_active_arr,
                                                       static_cast<int>(do_robin_fvm_linear),
                                                       eb_flux_records_arr,
                                                       static_cast<int>(have_eb_flux_records),
                                                       ebrec_lo_x, ebrec_hi_x,
                                                       ebrec_lo_y, ebrec_hi_y,
                                                       node_vol,
                                                       ilo_nd, ihi_nd, jlo_nd, jhi_nd,
                                                       sigma0, sigma1,
                                                       dx[0], dx[1], xlo, ilo, redblack,
                                                       alpha);
                        } else {
                            mlebndfvlap_fvm_gsrb_eb(i,j,k,solarr,rhsarr,levset,dmskarr,geomarr,
                                                    eb_fvm_op_records_arr,
                                                    static_cast<int>(have_eb_fvm_op_records),
                                                    robin_data_arr, robin_active_arr,
                                                    static_cast<int>(do_robin_fvm_linear),
                                                    eb_flux_records_arr,
                                                    static_cast<int>(have_eb_flux_records),
                                                    ebrec_lo_x, ebrec_hi_x,
                                                    ebrec_lo_y, ebrec_hi_y,
                                                    static_cast<int>(is_rz_2d), rz_fvm_integral_mode,
                                                    xlo, dx[0],
                                                    node_vol,
                                                    ilo_nd, ihi_nd, jlo_nd, jhi_nd,
                                                    sigma0, sigma1, dx[0], dx[1],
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
                                                sigma0, sigma1, sigma2,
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

    nodalSync(amrlev, mglev, sol);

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
#ifdef AMREX_USE_EB
    if (m_needs_update) {
        refreshEBFVMData();
    }
#endif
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
