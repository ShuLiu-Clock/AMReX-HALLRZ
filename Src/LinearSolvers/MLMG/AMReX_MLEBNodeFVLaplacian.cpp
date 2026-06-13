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
#include <cctype>
#include <string>
#include <utility>
#include <limits>
#include <map>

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

std::string
eb_fvm_mg_profile_name (char const* op, int amrlev, int mglev)
{
    return std::string("MLEBNodeFVLaplacian::") + op
        + "(amrlev=" + std::to_string(amrlev)
        + ",mglev=" + std::to_string(mglev) + ")";
}

#if defined(AMREX_USE_EB) && (AMREX_SPACEDIM == 2)

MultiFab&
eb_fvm_rz_agg_scratch (Vector<Vector<std::unique_ptr<MultiFab>>>& scratch,
                       int amrlev, int mglev, BoxArray const& ba,
                       DistributionMapping const& dm, int ncomp, IntVect const& ng)
{
    if (scratch.size() <= static_cast<std::size_t>(amrlev)) {
        scratch.resize(amrlev + 1);
    }
    if (scratch[amrlev].size() <= static_cast<std::size_t>(mglev)) {
        scratch[amrlev].resize(mglev + 1);
    }

    auto& mf = scratch[amrlev][mglev];
    if (mf == nullptr ||
        mf->boxArray() != ba ||
        mf->DistributionMap() != dm ||
        mf->nComp() != ncomp ||
        mf->nGrowVect() != ng)
    {
        mf = std::make_unique<MultiFab>(ba, dm, ncomp, ng);
    }
    return *mf;
}

iMultiFab&
eb_fvm_rz_agg_owner_scratch (Vector<Vector<std::unique_ptr<iMultiFab>>>& scratch,
                             int amrlev, int mglev, BoxArray const& ba,
                             DistributionMapping const& dm, Geometry const& geom)
{
    if (scratch.size() <= static_cast<std::size_t>(amrlev)) {
        scratch.resize(amrlev + 1);
    }
    if (scratch[amrlev].size() <= static_cast<std::size_t>(mglev)) {
        scratch[amrlev].resize(mglev + 1);
    }

    auto& mf = scratch[amrlev][mglev];
    if (mf == nullptr ||
        mf->boxArray() != ba ||
        mf->DistributionMap() != dm)
    {
        mf = MLNodeLinOp::makeOwnerMask(ba, dm, geom);
    }
    return *mf;
}

Long
eb_fvm_tail_node_index (Box const& ndom, int i, int j) noexcept
{
    return Long(i - ndom.smallEnd(0)) +
           Long(ndom.length(0)) * Long(j - ndom.smallEnd(1));
}

bool
eb_fvm_tail_needs_aligned_imf (iMultiFab const& mf, MultiFab const& ref)
{
    return mf.boxArray() != ref.boxArray() ||
           mf.DistributionMap() != ref.DistributionMap() ||
           !mf.nGrowVect().allGE(ref.nGrowVect());
}

std::unique_ptr<iMultiFab>
eb_fvm_tail_make_aligned_imf (iMultiFab const& src, MultiFab const& ref,
                              int initial_value, Periodicity const& period)
{
    auto aligned = std::make_unique<iMultiFab>(
        ref.boxArray(), ref.DistributionMap(), src.nComp(), ref.nGrowVect(),
        MFInfo().SetArena(The_Managed_Arena()));
    aligned->setVal(initial_value);
    aligned->ParallelCopy(src, 0, 0, src.nComp(), IntVect(0),
                          ref.nGrowVect(), period);
    return aligned;
}

bool
eb_fvm_tail_dense_lu_factor (Vector<Real>& a, Vector<Long>& pivots, Long n,
                             Long* fail_step = nullptr,
                             Real* fail_pivot_abs = nullptr,
                             Real* pivot_tol_out = nullptr)
{
    pivots.assign(static_cast<std::size_t>(n), Long(0));
    Real max_abs = Real(0.0);
    for (Real const v : a) {
        max_abs = amrex::max(max_abs, std::abs(v));
    }
    Real const pivot_tol = amrex::max(Real(1.e-300), Real(1.e-14)*max_abs);
    if (fail_step != nullptr) { *fail_step = Long(-1); }
    if (fail_pivot_abs != nullptr) { *fail_pivot_abs = Real(0.0); }
    if (pivot_tol_out != nullptr) { *pivot_tol_out = pivot_tol; }
    for (Long k = 0; k < n; ++k) {
        Long piv = k;
        Real piv_abs = std::abs(a[static_cast<std::size_t>(k*n+k)]);
        for (Long i = k+1; i < n; ++i) {
            Real const cand = std::abs(a[static_cast<std::size_t>(i*n+k)]);
            if (cand > piv_abs) {
                piv_abs = cand;
                piv = i;
            }
        }
        if (!(piv_abs > pivot_tol) || !std::isfinite(piv_abs)) {
            if (fail_step != nullptr) { *fail_step = k; }
            if (fail_pivot_abs != nullptr) { *fail_pivot_abs = piv_abs; }
            return false;
        }
        pivots[static_cast<std::size_t>(k)] = piv;
        if (piv != k) {
            for (Long j = 0; j < n; ++j) {
                std::swap(a[static_cast<std::size_t>(k*n+j)],
                          a[static_cast<std::size_t>(piv*n+j)]);
            }
        }
        Real const akk = a[static_cast<std::size_t>(k*n+k)];
        for (Long i = k+1; i < n; ++i) {
            Real const factor = a[static_cast<std::size_t>(i*n+k)] / akk;
            a[static_cast<std::size_t>(i*n+k)] = factor;
            for (Long j = k+1; j < n; ++j) {
                a[static_cast<std::size_t>(i*n+j)] -=
                    factor * a[static_cast<std::size_t>(k*n+j)];
            }
        }
    }
    return true;
}

bool
eb_fvm_tail_dense_lu_solve (Vector<Real> const& lu, Vector<Long> const& pivots,
                            Vector<Real>& x, Long n)
{
    if (static_cast<Long>(x.size()) != n) { return false; }
    for (Long k = 0; k < n; ++k) {
        Long const piv = pivots[static_cast<std::size_t>(k)];
        if (piv != k) {
            std::swap(x[static_cast<std::size_t>(k)],
                      x[static_cast<std::size_t>(piv)]);
        }
        for (Long i = k+1; i < n; ++i) {
            x[static_cast<std::size_t>(i)] -=
                lu[static_cast<std::size_t>(i*n+k)] *
                x[static_cast<std::size_t>(k)];
        }
    }
    for (Long kk = 0; kk < n; ++kk) {
        Long const i = n-1-kk;
        Real sum = x[static_cast<std::size_t>(i)];
        for (Long j = i+1; j < n; ++j) {
            sum -= lu[static_cast<std::size_t>(i*n+j)] *
                   x[static_cast<std::size_t>(j)];
        }
        Real const aii = lu[static_cast<std::size_t>(i*n+i)];
        if (!(std::abs(aii) > Real(1.e-300)) || !std::isfinite(aii)) {
            return false;
        }
        x[static_cast<std::size_t>(i)] = sum / aii;
    }
    return true;
}

Long
eb_fvm_tail_count_nnz (Vector<Real> const& a, Real tol = Real(0.0))
{
    Long n = 0;
    for (Real const v : a) {
        if (std::abs(v) > tol) { ++n; }
    }
    return n;
}

using EBFVMTailSparseRow = Vector<std::pair<Long,Real>>;

void
eb_fvm_tail_sparse_add_entry (Vector<EBFVMTailSparseRow>& rows,
                              Long r, Long c, Real v)
{
    if (r < 0 || c < 0 || r >= static_cast<Long>(rows.size())) { return; }
    auto& row = rows[static_cast<std::size_t>(r)];
    for (auto& cv : row) {
        if (cv.first == c) {
            cv.second += v;
            return;
        }
    }
    row.push_back(std::make_pair(c, v));
}

Vector<Real>
eb_fvm_tail_sparse_apply_rows (Vector<EBFVMTailSparseRow> const& rows,
                               Vector<Real> const& x)
{
    Vector<Real> y(rows.size(), Real(0.0));
    for (Long r = 0; r < static_cast<Long>(rows.size()); ++r) {
        Real v = Real(0.0);
        for (auto const& cv : rows[static_cast<std::size_t>(r)]) {
            if (cv.first >= 0 && cv.first < static_cast<Long>(x.size())) {
                v += cv.second * x[static_cast<std::size_t>(cv.first)];
            }
        }
        y[static_cast<std::size_t>(r)] = v;
    }
    return y;
}

bool
eb_fvm_tail_sparse_reduce_rows (Vector<EBFVMTailSparseRow>& rows, Long ncols)
{
    if (ncols <= 0 || rows.empty()) { return true; }
    Long const nrows = static_cast<Long>(rows.size());
    Long min_nrows = nrows;
    Long max_nrows = nrows;
    Long min_ncols = ncols;
    Long max_ncols = ncols;
    ParallelDescriptor::ReduceLongMin(min_nrows);
    ParallelDescriptor::ReduceLongMax(max_nrows);
    ParallelDescriptor::ReduceLongMin(min_ncols);
    ParallelDescriptor::ReduceLongMax(max_ncols);
    if (min_nrows != max_nrows || min_ncols != max_ncols) {
        return false;
    }
    Long const total = nrows*ncols;
    if (total > static_cast<Long>(std::numeric_limits<int>::max())) {
        return false;
    }
    Vector<Real> values(static_cast<std::size_t>(total), Real(0.0));
    for (Long r = 0; r < nrows; ++r) {
        for (auto const& cv : rows[static_cast<std::size_t>(r)]) {
            if (cv.first >= 0 && cv.first < ncols) {
                values[static_cast<std::size_t>(r*ncols+cv.first)] += cv.second;
            }
        }
    }

    ParallelDescriptor::ReduceRealSum(values.data(), static_cast<int>(values.size()));

    rows.assign(static_cast<std::size_t>(nrows), EBFVMTailSparseRow{});
    for (Long r = 0; r < nrows; ++r) {
        auto& row = rows[static_cast<std::size_t>(r)];
        for (Long c = 0; c < ncols; ++c) {
            Real const v = values[static_cast<std::size_t>(r*ncols+c)];
            if (v != Real(0.0)) {
                row.push_back(std::make_pair(c, v));
            }
        }
    }
    return true;
}

void
eb_fvm_tail_sparse_sort_rows (Vector<EBFVMTailSparseRow>& rows)
{
    for (auto& row : rows) {
        std::sort(row.begin(), row.end(),
                  [] (auto const& a, auto const& b) {
                      return a.first < b.first;
                  });
    }
}

void
eb_fvm_tail_sparse_build_support_pattern (
    Vector<EBFVMTailSparseRow>& rows,
    Vector<Vector<Long>> const& support,
    Vector<Long> const& row_dofs,
    Vector<Long> const& col_dofs,
    Vector<Long> const& full_to_eff,
    Box const& ndom)
{
    rows.assign(row_dofs.size(), EBFVMTailSparseRow{});
    Long max_eff = Long(-1);
    for (Long e : col_dofs) { max_eff = amrex::max(max_eff, e); }
    Vector<Long> col_local(static_cast<std::size_t>(max_eff+1), Long(-1));
    for (Long lc = 0; lc < static_cast<Long>(col_dofs.size()); ++lc) {
        Long const e = col_dofs[static_cast<std::size_t>(lc)];
        if (e >= 0) { col_local[static_cast<std::size_t>(e)] = lc; }
    }

    int const nx = ndom.length(0);
    auto node_index = [&] (int i, int j) noexcept -> Long {
        return Long(i - ndom.smallEnd(0)) + Long(nx)*Long(j - ndom.smallEnd(1));
    };
    auto valid_node = [&] (int i, int j) noexcept {
        return i >= ndom.smallEnd(0) && i <= ndom.bigEnd(0) &&
               j >= ndom.smallEnd(1) && j <= ndom.bigEnd(1);
    };
    int const di[5] = {0, -1, 1, 0, 0};
    int const dj[5] = {0, 0, 0, -1, 1};
    for (Long lr = 0; lr < static_cast<Long>(row_dofs.size()); ++lr) {
        Long const row_eff = row_dofs[static_cast<std::size_t>(lr)];
        if (row_eff < 0 || row_eff >= static_cast<Long>(support.size())) { continue; }
        for (Long const node_id : support[static_cast<std::size_t>(row_eff)]) {
            int const i = ndom.smallEnd(0) + static_cast<int>(node_id % nx);
            int const j = ndom.smallEnd(1) + static_cast<int>(node_id / nx);
            for (int m = 0; m < 5; ++m) {
                int const ii = i + di[m];
                int const jj = j + dj[m];
                if (!valid_node(ii,jj)) { continue; }
                Long const col_eff = full_to_eff[static_cast<std::size_t>(
                    node_index(ii,jj))];
                if (col_eff >= 0 &&
                    col_eff < static_cast<Long>(col_local.size()))
                {
                    Long const lc = col_local[static_cast<std::size_t>(col_eff)];
                    if (lc >= 0) {
                        eb_fvm_tail_sparse_add_entry(rows, lr, lc, Real(0.0));
                    }
                }
            }
        }
    }
    eb_fvm_tail_sparse_sort_rows(rows);
}

Vector<Real>
eb_fvm_tail_sparse_schur_apply (
    Vector<EBFVMTailSparseRow> const& aff,
    Vector<EBFVMTailSparseRow> const& afc,
    Vector<EBFVMTailSparseRow> const& acf,
    Vector<EBFVMTailSparseRow> const& acc,
    Vector<EBFVMTailSparseRow> const& h_rows,
    Vector<EBFVMTailSparseRow> const& h_cols,
    Vector<Real> const& xc)
{
    Vector<Real> hf = eb_fvm_tail_sparse_apply_rows(h_rows, xc);
    Vector<Real> yf = eb_fvm_tail_sparse_apply_rows(aff, hf);
    Vector<Real> afcx = eb_fvm_tail_sparse_apply_rows(afc, xc);
    for (Long i = 0; i < static_cast<Long>(yf.size()); ++i) {
        yf[static_cast<std::size_t>(i)] += afcx[static_cast<std::size_t>(i)];
    }
    Vector<Real> yc = eb_fvm_tail_sparse_apply_rows(acf, hf);
    Vector<Real> accx = eb_fvm_tail_sparse_apply_rows(acc, xc);
    for (Long c = 0; c < static_cast<Long>(yc.size()); ++c) {
        yc[static_cast<std::size_t>(c)] += accx[static_cast<std::size_t>(c)];
    }
    Vector<Real> hty = eb_fvm_tail_sparse_apply_rows(h_cols, yf);
    for (Long c = 0; c < static_cast<Long>(yc.size()); ++c) {
        yc[static_cast<std::size_t>(c)] += hty[static_cast<std::size_t>(c)];
    }
    return yc;
}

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

void
MLEBNodeFVLaplacian::clearEBFVMAggregation () noexcept
{
    m_eb_fvm_rz_aggregated_bottom_amrlev = -1;
    m_eb_fvm_rz_aggregated_bottom_mglev = -1;
    m_eb_fvm_rz_aggregated_bottom_valid = false;
    for (auto& lev : m_eb_fvm_agg_level_valid) {
        std::fill(lev.begin(), lev.end(), 0);
    }
    for (auto& lev : m_eb_fvm_agg_class) {
        for (auto& mf : lev) {
            mf.reset();
        }
    }
    for (auto& lev : m_eb_fvm_agg_master) {
        for (auto& mf : lev) {
            mf.reset();
        }
    }
    for (auto& lev : m_eb_fvm_agg_owner_mask) {
        for (auto& mf : lev) {
            mf.reset();
        }
    }
    for (auto& lev : m_eb_fvm_agg_apply_in_full) {
        for (auto& mf : lev) {
            mf.reset();
        }
    }
    for (auto& lev : m_eb_fvm_agg_apply_out_full) {
        for (auto& mf : lev) {
            mf.reset();
        }
    }
    for (auto& lev : m_eb_fvm_agg_fold_sliver_inc) {
        for (auto& mf : lev) {
            mf.reset();
        }
    }
}

void
MLEBNodeFVLaplacian::readEBFVMAggregationParameters ()
{
    int agg_enabled = 1;
    std::string agg_mode = "all";
    ParmParse pp;
    pp.query("eb_fvm_rz_small_cell_aggregation", agg_enabled);
    pp.query("eb_fvm_rz_aggregation_mode", agg_mode);
    pp.query("eb_fvm_rz_aggregation_theta_target",
             m_eb_fvm_rz_aggregation_theta_target);
    pp.query("eb_fvm_rz_aggregation_geom_trigger_tau",
             m_eb_fvm_rz_aggregation_geom_trigger_tau);
    pp.query("eb_fvm_rz_aggregation_geom_guard_tau",
             m_eb_fvm_rz_aggregation_geom_guard_tau);
    pp.query("eb_fvm_rz_aggregation_max_hops",
             m_eb_fvm_rz_aggregation_max_hops);
    pp.query("eb_fvm_rz_aggregation_verbose",
             m_eb_fvm_rz_aggregation_verbose);
    pp.query("eb_fvm_rz_aggregation_max_bottom_active_count",
             m_eb_fvm_rz_aggregation_max_level_active_count);
    pp.query("eb_fvm_rz_aggregation_max_level_active_count",
             m_eb_fvm_rz_aggregation_max_level_active_count);
    pp.query("eb_fvm_rz_aggregation_max_sliver_count",
             m_eb_fvm_rz_aggregation_max_sliver_count);

    m_eb_fvm_rz_aggregation_enabled = (agg_enabled != 0);
    std::transform(agg_mode.begin(), agg_mode.end(), agg_mode.begin(),
                   [] (unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (agg_mode == "bottom" || agg_mode == "bottom-only" || agg_mode == "0") {
        m_eb_fvm_rz_aggregation_mode = 0;
    } else if (agg_mode == "all" || agg_mode == "all-level" || agg_mode == "1") {
        m_eb_fvm_rz_aggregation_mode = 1;
    } else {
        amrex::Abort("Unknown eb_fvm_rz_aggregation_mode; expected all or bottom");
    }
    m_eb_fvm_rz_aggregation_theta_target =
        amrex::max(Real(0.0), m_eb_fvm_rz_aggregation_theta_target);
    m_eb_fvm_rz_aggregation_geom_trigger_tau =
        amrex::max(Real(0.0), m_eb_fvm_rz_aggregation_geom_trigger_tau);
    m_eb_fvm_rz_aggregation_geom_guard_tau =
        amrex::max(Real(0.0), m_eb_fvm_rz_aggregation_geom_guard_tau);
    m_eb_fvm_rz_aggregation_max_hops =
        amrex::max(1, m_eb_fvm_rz_aggregation_max_hops);
    m_eb_fvm_rz_aggregation_max_level_active_count =
        amrex::max(Long(1), m_eb_fvm_rz_aggregation_max_level_active_count);
    m_eb_fvm_rz_aggregation_max_sliver_count =
        amrex::max(Long(1), m_eb_fvm_rz_aggregation_max_sliver_count);
}

void
MLEBNodeFVLaplacian::clearEBFVMGalerkinTail () noexcept
{
    m_eb_fvm_rz_galerkin_tail_amrlev = -1;
    m_eb_fvm_rz_galerkin_tail_mglev = -1;
    m_eb_fvm_rz_galerkin_tail_valid = false;
    m_eb_fvm_tail_class.reset();
    m_eb_fvm_tail_master.reset();
    m_eb_fvm_tail_agg_size.reset();
    m_eb_fvm_tail_index.reset();
    m_eb_fvm_tail_owner_mask.reset();
    m_eb_fvm_tail_level_weight_mask.reset();
    m_eb_fvm_tail_apply_in_eff.reset();
    m_eb_fvm_tail_apply_out_eff.reset();
    m_eb_fvm_tail_fold_inc.reset();
    m_eb_fvm_tail_dense_cache.clear();
    m_eb_fvm_tail_sparse_cache.clear();
}

void
MLEBNodeFVLaplacian::readEBFVMGalerkinTailParameters ()
{
    int tail_enabled = 0;
    ParmParse pp;
    pp.query("eb_fvm_rz_galerkin_tail", tail_enabled);
    pp.query("eb_fvm_rz_galerkin_tail_production",
             m_eb_fvm_rz_galerkin_tail_production);
    pp.query("eb_fvm_rz_galerkin_tail_direct_bottom",
             m_eb_fvm_rz_galerkin_tail_direct_bottom);
    pp.query("eb_fvm_rz_galerkin_tail_vcycle_bottom",
             m_eb_fvm_rz_galerkin_tail_vcycle_bottom);
    pp.query("eb_fvm_rz_galerkin_tail_backend",
             m_eb_fvm_rz_galerkin_tail_backend);
    pp.query("eb_fvm_rz_galerkin_tail_restriction_mode",
             m_eb_fvm_rz_galerkin_tail_restriction_mode);
    pp.query("eb_fvm_rz_galerkin_tail_verbose",
             m_eb_fvm_rz_galerkin_tail_verbose);
    pp.query("eb_fvm_rz_galerkin_tail_tile_size",
             m_eb_fvm_rz_galerkin_tail_tile_size);
    pp.query("eb_fvm_rz_galerkin_tail_max_dof",
             m_eb_fvm_rz_galerkin_tail_max_dof);
    pp.query("eb_fvm_rz_galerkin_tail_boundary_width",
             m_eb_fvm_rz_galerkin_tail_boundary_width);
    pp.query("eb_fvm_rz_galerkin_tail_protect_eb",
             m_eb_fvm_rz_galerkin_tail_protect_eb);
    pp.query("eb_fvm_rz_galerkin_tail_protect_sliver",
             m_eb_fvm_rz_galerkin_tail_protect_sliver);
    pp.query("eb_fvm_rz_galerkin_tail_sliver_theta",
             m_eb_fvm_rz_galerkin_tail_sliver_theta);
    pp.query("eb_fvm_rz_galerkin_tail_damping",
             m_eb_fvm_rz_galerkin_tail_damping);
    m_eb_fvm_rz_galerkin_tail_enabled = (tail_enabled != 0);
    m_eb_fvm_rz_galerkin_tail_production =
        (m_eb_fvm_rz_galerkin_tail_production != 0) ? 1 : 0;
    m_eb_fvm_rz_galerkin_tail_direct_bottom =
        (m_eb_fvm_rz_galerkin_tail_direct_bottom != 0) ? 1 : 0;
    m_eb_fvm_rz_galerkin_tail_vcycle_bottom =
        (m_eb_fvm_rz_galerkin_tail_vcycle_bottom != 0) ? 1 : 0;
    m_eb_fvm_rz_galerkin_tail_backend =
        (m_eb_fvm_rz_galerkin_tail_backend == 0) ? 0 : 1;
    m_eb_fvm_rz_galerkin_tail_restriction_mode =
        (m_eb_fvm_rz_galerkin_tail_restriction_mode == 0) ? 0 : 1;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_eb_fvm_rz_galerkin_tail_tile_size == 2,
        "eb_fvm_rz_galerkin_tail_tile_size: v1 only supports tile_size=2");
    m_eb_fvm_rz_galerkin_tail_verbose =
        amrex::max(0, m_eb_fvm_rz_galerkin_tail_verbose);
    m_eb_fvm_rz_galerkin_tail_max_dof =
        amrex::max(Long(1), m_eb_fvm_rz_galerkin_tail_max_dof);
    m_eb_fvm_rz_galerkin_tail_boundary_width =
        amrex::max(0, m_eb_fvm_rz_galerkin_tail_boundary_width);
    m_eb_fvm_rz_galerkin_tail_protect_eb =
        (m_eb_fvm_rz_galerkin_tail_protect_eb != 0) ? 1 : 0;
    m_eb_fvm_rz_galerkin_tail_protect_sliver =
        (m_eb_fvm_rz_galerkin_tail_protect_sliver != 0) ? 1 : 0;
    m_eb_fvm_rz_galerkin_tail_sliver_theta =
        amrex::max(Real(0.0), m_eb_fvm_rz_galerkin_tail_sliver_theta);
    m_eb_fvm_rz_galerkin_tail_damping =
        amrex::min(Real(1.0), amrex::max(Real(0.0),
                                         m_eb_fvm_rz_galerkin_tail_damping));
}

BottomSolver
MLEBNodeFVLaplacian::getDefaultBottomSolver () const
{
#ifdef AMREX_USE_EB
    int tail_enabled = m_eb_fvm_rz_galerkin_tail_enabled ? 1 : 0;
    int tail_production = m_eb_fvm_rz_galerkin_tail_production;
    int tail_direct = m_eb_fvm_rz_galerkin_tail_direct_bottom;
    int tail_vcycle = m_eb_fvm_rz_galerkin_tail_vcycle_bottom;
    int tail_backend = m_eb_fvm_rz_galerkin_tail_backend;
    ParmParse pp;
    pp.query("eb_fvm_rz_galerkin_tail", tail_enabled);
    pp.query("eb_fvm_rz_galerkin_tail_production", tail_production);
    pp.query("eb_fvm_rz_galerkin_tail_direct_bottom", tail_direct);
    pp.query("eb_fvm_rz_galerkin_tail_vcycle_bottom", tail_vcycle);
    pp.query("eb_fvm_rz_galerkin_tail_backend", tail_backend);
    if (tail_enabled != 0 && tail_production != 0 && tail_direct != 0 &&
        tail_vcycle != 0 &&
        (tail_backend == 0 || tail_backend == 1))
    {
        return BottomSolver::smoother;
    }
#endif
    return BottomSolver::bicgstab;
}

bool
MLEBNodeFVLaplacian::isAggregatedLevel (int amrlev, int mglev) const noexcept
{
    return amrlev >= 0 && amrlev < static_cast<int>(m_eb_fvm_agg_level_valid.size()) &&
           mglev >= 0 && mglev < static_cast<int>(m_eb_fvm_agg_level_valid[amrlev].size()) &&
           m_eb_fvm_agg_level_valid[amrlev][mglev] != 0;
}

bool
MLEBNodeFVLaplacian::isAggregatedBottom (int amrlev, int mglev) const noexcept
{
    return isAggregatedLevel(amrlev, mglev) &&
           amrlev == 0 &&
           mglev + 1 == m_num_mg_levels[0];
}

bool
MLEBNodeFVLaplacian::isGalerkinTailBottom (int amrlev, int mglev) const noexcept
{
    return m_eb_fvm_rz_galerkin_tail_valid &&
           amrlev == m_eb_fvm_rz_galerkin_tail_amrlev &&
           mglev == m_eb_fvm_rz_galerkin_tail_mglev &&
           amrlev == 0 &&
           mglev + 1 == m_num_mg_levels[0];
}

void
MLEBNodeFVLaplacian::buildEBFVMGalerkinTailBottom ()
{
#if (AMREX_SPACEDIM == 2)
    clearEBFVMGalerkinTail();
    if (!m_eb_fvm_rz_galerkin_tail_enabled ||
        m_eb_fvm_rz_galerkin_tail_production == 0 ||
        m_eb_fvm_rz_galerkin_tail_direct_bottom == 0 ||
        m_eb_fvm_rz_galerkin_tail_vcycle_bottom == 0 ||
        !m_rz ||
        m_num_amr_levels != 1)
    {
        return;
    }

    int const amrlev = 0;
    int const mglev = m_num_mg_levels[amrlev] - 1;
    if (mglev < 0 || !useEBFVM(amrlev, mglev)) { return; }

    bool built = false;
    if (m_eb_fvm_rz_galerkin_tail_backend == 0) {
        built = buildEBFVMGalerkinTailDenseCache();
    } else {
        built = buildEBFVMGalerkinTailSparseCache();
    }
    if (built) {
        return;
    }

    int const requested_backend = m_eb_fvm_rz_galerkin_tail_backend;
    clearEBFVMGalerkinTail();
    if (m_eb_fvm_rz_galerkin_tail_verbose > 0) {
        amrex::Print() << "eb_fvm_rz_galerkin_tail_skip: mglev=" << mglev
                       << ", backend="
                       << (requested_backend == 0 ? "dense_schur" : "sparse_local")
                       << ", reason="
                       << (requested_backend == 0 ?
                           "dense_schur_cache_build_failed" :
                           "sparse_local_cache_build_failed")
                       << "\n";
    }
#endif
}

bool
MLEBNodeFVLaplacian::buildEBFVMGalerkinTailDenseCache ()
{
#if (AMREX_SPACEDIM == 2)
    Real const build_t0 = amrex::second();
    int const amrlev = 0;
    int const mglev = m_num_mg_levels[amrlev] - 1;
    if (!m_rz || m_num_amr_levels != 1 || mglev < 0 || !useEBFVM(amrlev, mglev)) {
        return false;
    }

    auto& cache = m_eb_fvm_tail_dense_cache;
    cache.clear();

    Geometry const& geom = m_geom[amrlev][mglev];
    Box const ndom = amrex::surroundingNodes(geom.Domain());
    Box const ccdom = geom.Domain();
    BoxArray const ba = amrex::convert(m_grids[amrlev][mglev], IntVect(1));
    DistributionMapping const& dm = m_dmap[amrlev][mglev];
    Periodicity const& period = geom.periodicity();

    m_eb_fvm_tail_class = std::make_unique<iMultiFab>(
        ba, dm, 1, 0, MFInfo().SetArena(The_Managed_Arena()));
    m_eb_fvm_tail_master = std::make_unique<iMultiFab>(
        ba, dm, 3, 0, MFInfo().SetArena(The_Managed_Arena()));
    m_eb_fvm_tail_agg_size = std::make_unique<iMultiFab>(
        ba, dm, 1, 0, MFInfo().SetArena(The_Managed_Arena()));
    m_eb_fvm_tail_index = std::make_unique<iMultiFab>(
        ba, dm, 2, 0, MFInfo().SetArena(The_Managed_Arena()));

    auto owner_raw = MLNodeLinOp::makeOwnerMask(ba, dm, geom);
    m_eb_fvm_tail_owner_mask = std::make_unique<iMultiFab>(
        ba, dm, 1, 0, MFInfo().SetArena(The_Managed_Arena()));
    m_eb_fvm_tail_owner_mask->setVal(0);
    m_eb_fvm_tail_owner_mask->ParallelCopy(
        *owner_raw, 0, 0, 1, IntVect(0), IntVect(0), period);

    m_eb_fvm_tail_class->setVal(-1);
    m_eb_fvm_tail_master->setVal(0);
    m_eb_fvm_tail_agg_size->setVal(0);
    m_eb_fvm_tail_index->setVal(-1);

    auto make_managed_mf = [&] (MultiFab const* src) -> std::unique_ptr<MultiFab>
    {
        if (src == nullptr) { return nullptr; }
        auto dst = std::make_unique<MultiFab>(
            src->boxArray(), src->DistributionMap(), src->nComp(), src->nGrowVect(),
            MFInfo().SetArena(The_Managed_Arena()));
        dst->setVal(Real(0.0));
        dst->ParallelCopy(*src, 0, 0, src->nComp(),
                          src->nGrowVect(), src->nGrowVect(), period);
        return dst;
    };
    auto make_managed_imf = [&] (iMultiFab const* src) -> std::unique_ptr<iMultiFab>
    {
        if (src == nullptr) { return nullptr; }
        auto dst = std::make_unique<iMultiFab>(
            src->boxArray(), src->DistributionMap(), src->nComp(), src->nGrowVect(),
            MFInfo().SetArena(The_Managed_Arena()));
        dst->setVal(0);
        dst->ParallelCopy(*src, 0, 0, src->nComp(),
                          src->nGrowVect(), src->nGrowVect(), period);
        return dst;
    };

    auto geom_mf = make_managed_mf(m_eb_node_geom[amrlev][mglev].get());
    auto op_mf = make_managed_mf(m_eb_fvm_op_records[amrlev][mglev].get());
    auto flux_mf = make_managed_mf(m_eb_flux_records[amrlev][mglev].get());
    auto robin_mf = make_managed_mf(m_robin_bcval_mg[amrlev][mglev].get());
    auto robin_active_mf = make_managed_imf(m_robin_active_mask[amrlev][mglev].get());
    auto dmask_mf = make_managed_imf(m_dirichlet_mask[amrlev][mglev].get());
    if (geom_mf == nullptr || op_mf == nullptr || dmask_mf == nullptr) {
        return false;
    }

    bool const has_agg = isAggregatedLevel(amrlev, mglev);
    std::unique_ptr<iMultiFab> agg_cls_mf;
    std::unique_ptr<iMultiFab> agg_master_mf;
    if (has_agg) {
        agg_cls_mf = make_managed_imf(m_eb_fvm_agg_class[amrlev][mglev].get());
        agg_master_mf = make_managed_imf(m_eb_fvm_agg_master[amrlev][mglev].get());
        if (agg_cls_mf == nullptr || agg_master_mf == nullptr) {
            return false;
        }
    }
    Gpu::streamSynchronize();

    int const nx_node = ndom.length(0);
    int const nx_cell = ccdom.length(0);
    auto node_index = [&] (int i, int j) noexcept -> Long {
        return eb_fvm_tail_node_index(ndom, i, j);
    };
    auto cell_index = [&] (int i, int j) noexcept -> Long {
        return Long(i - ccdom.smallEnd(0)) +
               Long(nx_cell) * Long(j - ccdom.smallEnd(1));
    };
    auto valid_node = [&] (int i, int j) noexcept {
        return i >= ndom.smallEnd(0) && i <= ndom.bigEnd(0) &&
               j >= ndom.smallEnd(1) && j <= ndom.bigEnd(1);
    };
    auto valid_cell = [&] (int i, int j) noexcept {
        return i >= ccdom.smallEnd(0) && i <= ccdom.bigEnd(0) &&
               j >= ccdom.smallEnd(1) && j <= ccdom.bigEnd(1);
    };

    Long const nnode = ndom.numPts();
    Long const ncell = ccdom.numPts();
    int const geom_ncomp = geom_mf->nComp();
    int const op_ncomp = op_mf->nComp();
    int const flux_ncomp = (flux_mf != nullptr) ? flux_mf->nComp() : 0;
    int const robin_ncomp = (robin_mf != nullptr) ? robin_mf->nComp() : 0;
    int const robin_active_ncomp =
        (robin_active_mf != nullptr) ? robin_active_mf->nComp() : 0;
    Vector<Real> geom_flat(static_cast<std::size_t>(nnode*geom_ncomp), Real(0.0));
    Vector<Real> op_flat(static_cast<std::size_t>(nnode*op_ncomp), Real(0.0));
    Vector<Real> flux_flat(static_cast<std::size_t>(ncell*amrex::max(1, flux_ncomp)),
                           Real(0.0));
    Vector<Real> robin_flat(static_cast<std::size_t>(nnode*amrex::max(1, robin_ncomp)),
                            Real(0.0));
    Vector<int> robin_active_flat(
        static_cast<std::size_t>(nnode*amrex::max(1, robin_active_ncomp)), 0);
    Vector<int> dmask_flat(static_cast<std::size_t>(nnode), 1);
    Vector<int> owner_flat(static_cast<std::size_t>(nnode), 0);
    Vector<int> agg_cls_flat(static_cast<std::size_t>(nnode), -1);
    Vector<int> agg_mi_flat(static_cast<std::size_t>(nnode), 0);
    Vector<int> agg_mj_flat(static_cast<std::size_t>(nnode), 0);
    Vector<int> agg_has_master_flat(static_cast<std::size_t>(nnode), 0);

    auto fill_node_real = [&] (MultiFab const& mf, Vector<Real>& flat, int ncomp)
    {
        for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
            Box bx = mf[mfi].box();
            bx &= ndom;
            auto const& a = mf.const_array(mfi);
            auto const& ow = m_eb_fvm_tail_owner_mask->const_array(mfi);
            for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                    if (ow(i,j,0) == 0) { continue; }
                    Long const p = node_index(i,j);
                    for (int n = 0; n < amrex::min(ncomp, mf.nComp()); ++n) {
                        flat[static_cast<std::size_t>(p*ncomp+n)] = a(i,j,0,n);
                    }
                }
            }
        }
    };
    auto fill_cell_real = [&] (MultiFab const& mf, Vector<Real>& flat, int ncomp)
    {
        for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
            Box bx = mf[mfi].box();
            bx &= ccdom;
            auto const& a = mf.const_array(mfi);
            for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                    Long const p = cell_index(i,j);
                    for (int n = 0; n < amrex::min(ncomp, mf.nComp()); ++n) {
                        flat[static_cast<std::size_t>(p*ncomp+n)] = a(i,j,0,n);
                    }
                }
            }
        }
    };
    fill_node_real(*geom_mf, geom_flat, geom_ncomp);
    fill_node_real(*op_mf, op_flat, op_ncomp);
    if (flux_mf != nullptr) { fill_cell_real(*flux_mf, flux_flat, flux_ncomp); }
    if (robin_mf != nullptr) { fill_node_real(*robin_mf, robin_flat, robin_ncomp); }

    for (MFIter mfi(*dmask_mf); mfi.isValid(); ++mfi) {
        Box bx = (*dmask_mf)[mfi].box();
        bx &= ndom;
        auto const& a = dmask_mf->const_array(mfi);
        auto const& ow = m_eb_fvm_tail_owner_mask->const_array(mfi);
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                if (ow(i,j,0) == 0) { continue; }
                dmask_flat[static_cast<std::size_t>(node_index(i,j))] = a(i,j,0);
            }
        }
    }
    for (MFIter mfi(*m_eb_fvm_tail_owner_mask); mfi.isValid(); ++mfi) {
        Box bx = (*m_eb_fvm_tail_owner_mask)[mfi].box();
        bx &= ndom;
        auto const& a = m_eb_fvm_tail_owner_mask->const_array(mfi);
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                auto& owner = owner_flat[static_cast<std::size_t>(node_index(i,j))];
                owner = amrex::max(owner, a(i,j,0));
            }
        }
    }
    if (robin_active_mf != nullptr) {
        for (MFIter mfi(*robin_active_mf); mfi.isValid(); ++mfi) {
            Box bx = (*robin_active_mf)[mfi].box();
            bx &= ndom;
            auto const& a = robin_active_mf->const_array(mfi);
            auto const& ow = m_eb_fvm_tail_owner_mask->const_array(mfi);
            for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                    if (ow(i,j,0) == 0) { continue; }
                    Long const p = node_index(i,j);
                    for (int n = 0; n < amrex::min(robin_active_ncomp,
                                                   robin_active_mf->nComp()); ++n)
                    {
                        robin_active_flat[static_cast<std::size_t>(
                            p*robin_active_ncomp+n)] = a(i,j,0,n);
                    }
                }
            }
        }
    }
    if (has_agg) {
        for (MFIter mfi(*agg_cls_mf); mfi.isValid(); ++mfi) {
            Box bx = (*agg_cls_mf)[mfi].box();
            bx &= ndom;
            auto const& c = agg_cls_mf->const_array(mfi);
            auto const& m = agg_master_mf->const_array(mfi);
            for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                    Long const p = node_index(i,j);
                    agg_cls_flat[static_cast<std::size_t>(p)] = c(i,j,0);
                    agg_mi_flat[static_cast<std::size_t>(p)] = m(i,j,0,0);
                    agg_mj_flat[static_cast<std::size_t>(p)] = m(i,j,0,1);
                    agg_has_master_flat[static_cast<std::size_t>(p)] = m(i,j,0,2);
                }
            }
        }
    }
    auto reduce_real_sum = [] (Vector<Real>& v)
    {
        if (!v.empty()) {
            ParallelDescriptor::ReduceRealSum(v.data(), static_cast<int>(v.size()));
        }
    };
    auto reduce_int_max = [] (Vector<int>& v)
    {
        if (!v.empty()) {
            ParallelDescriptor::ReduceIntMax(v.data(), static_cast<int>(v.size()));
        }
    };
    auto reduce_int_min = [] (Vector<int>& v)
    {
        if (!v.empty()) {
            ParallelDescriptor::ReduceIntMin(v.data(), static_cast<int>(v.size()));
        }
    };
    reduce_real_sum(geom_flat);
    reduce_real_sum(op_flat);
    if (flux_mf != nullptr) { reduce_real_sum(flux_flat); }
    if (robin_mf != nullptr) { reduce_real_sum(robin_flat); }
    reduce_int_min(dmask_flat);
    if (robin_active_mf != nullptr) { reduce_int_max(robin_active_flat); }

    auto geom_val = [&] (int i, int j, int n) noexcept -> Real {
        if (!valid_node(i,j) || n < 0 || n >= geom_ncomp) { return Real(0.0); }
        return geom_flat[static_cast<std::size_t>(node_index(i,j)*geom_ncomp+n)];
    };
    auto op_val = [&] (int i, int j, int n) noexcept -> Real {
        if (!valid_node(i,j) || n < 0 || n >= op_ncomp) { return Real(0.0); }
        return op_flat[static_cast<std::size_t>(node_index(i,j)*op_ncomp+n)];
    };
    auto flux_val = [&] (int i, int j, int n) noexcept -> Real {
        if (flux_ncomp <= 0 || !valid_cell(i,j) || n < 0 || n >= flux_ncomp) {
            return Real(0.0);
        }
        return flux_flat[static_cast<std::size_t>(cell_index(i,j)*flux_ncomp+n)];
    };
    auto robin_val = [&] (int i, int j, int n) noexcept -> Real {
        if (robin_ncomp <= 0 || !valid_node(i,j) || n < 0 || n >= robin_ncomp) {
            return Real(0.0);
        }
        return robin_flat[static_cast<std::size_t>(node_index(i,j)*robin_ncomp+n)];
    };
    auto robin_active = [&] (int i, int j, int n) noexcept -> int {
        if (robin_active_ncomp <= 0 || !valid_node(i,j) ||
            n < 0 || n >= robin_active_ncomp)
        {
            return 0;
        }
        return robin_active_flat[static_cast<std::size_t>(
            node_index(i,j)*robin_active_ncomp+n)];
    };

    Vector<Real> present(static_cast<std::size_t>(nnode), Real(0.0));
    if (has_agg) {
        MultiFab marker_src(ba, dm, 1, 4, MFInfo().SetArena(The_Managed_Arena()));
        MultiFab marker(ba, dm, 1, 0, MFInfo().SetArena(The_Managed_Arena()));
        marker_src.setVal(Real(1.0));
        marker.setVal(Real(0.0));
        foldAggregatedLevel(amrlev, mglev, marker, marker_src);
        Gpu::streamSynchronize();
        for (MFIter mfi(marker); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.validbox();
            auto const& ma = marker.const_array(mfi);
            auto const& oa = m_eb_fvm_tail_owner_mask->const_array(mfi);
            for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                    if (oa(i,j,0) != 0) {
                        present[static_cast<std::size_t>(node_index(i,j))] +=
                            ma(i,j,0);
                    }
                }
            }
        }
        if (!present.empty()) {
            ParallelDescriptor::ReduceRealSum(present.data(),
                                              static_cast<int>(present.size()));
        }
    } else {
        for (int j = ndom.smallEnd(1); j <= ndom.bigEnd(1); ++j) {
            for (int i = ndom.smallEnd(0); i <= ndom.bigEnd(0); ++i) {
                Long const p = node_index(i,j);
                if (owner_flat[static_cast<std::size_t>(p)] != 0 &&
                    geom_val(i,j,0) > Real(0.0))
                {
                    present[static_cast<std::size_t>(p)] = Real(1.0);
                }
            }
        }
        if (!present.empty()) {
            ParallelDescriptor::ReduceRealSum(present.data(),
                                              static_cast<int>(present.size()));
        }
    }
    for (int j = ndom.smallEnd(1); j <= ndom.bigEnd(1); ++j) {
        for (int i = ndom.smallEnd(0); i <= ndom.bigEnd(0); ++i) {
            if (present[static_cast<std::size_t>(node_index(i,j))] > Real(0.5)) {
                cache.level_nodes.push_back(EBFVMGalerkinTailNode{i,j,0});
            }
        }
    }
    cache.nlev = static_cast<Long>(cache.level_nodes.size());
    if (cache.nlev <= 0 || cache.nlev > m_eb_fvm_rz_galerkin_tail_max_dof) {
        return false;
    }

    Vector<Long> full_to_eff(static_cast<std::size_t>(nnode), Long(-1));
    for (Long n = 0; n < cache.nlev; ++n) {
        auto const& node = cache.level_nodes[static_cast<std::size_t>(n)];
        full_to_eff[static_cast<std::size_t>(node_index(node.i,node.j))] = n;
    }
    if (has_agg) {
        for (int j = ndom.smallEnd(1); j <= ndom.bigEnd(1); ++j) {
            for (int i = ndom.smallEnd(0); i <= ndom.bigEnd(0); ++i) {
                Long const p = node_index(i,j);
                if (owner_flat[static_cast<std::size_t>(p)] == 0) { continue; }
                int const c = agg_cls_flat[static_cast<std::size_t>(p)];
                if (c == 0) {
                    continue;
                } else if (c == 1 && agg_has_master_flat[static_cast<std::size_t>(p)] != 0) {
                    int const mi = i + agg_mi_flat[static_cast<std::size_t>(p)];
                    int const mj = j + agg_mj_flat[static_cast<std::size_t>(p)];
                    if (valid_node(mi,mj)) {
                        full_to_eff[static_cast<std::size_t>(p)] =
                            full_to_eff[static_cast<std::size_t>(node_index(mi,mj))];
                    }
                }
            }
        }
        ParallelDescriptor::ReduceLongMax(full_to_eff.data(),
                                          static_cast<int>(full_to_eff.size()));
    }

    Vector<Long> eff_to_f(static_cast<std::size_t>(cache.nlev), Long(-1));
    Vector<Long> eff_to_c(static_cast<std::size_t>(cache.nlev), Long(-1));
    Vector<int> protect_eff(static_cast<std::size_t>(cache.nlev), 0);
    auto regular_area = [&] (int i, int j) noexcept -> Real {
        Real const wx = (i == ndom.smallEnd(0) || i == ndom.bigEnd(0))
            ? Real(0.5)*geom.CellSize(0) : geom.CellSize(0);
        Real const wy = (j == ndom.smallEnd(1) || j == ndom.bigEnd(1))
            ? Real(0.5)*geom.CellSize(1) : geom.CellSize(1);
        return wx*wy;
    };
    auto eb_near = [&] (int i, int j) noexcept {
        for (int jj = amrex::max(ndom.smallEnd(1), j-1);
             jj <= amrex::min(ndom.bigEnd(1), j+1); ++jj)
        {
            for (int ii = amrex::max(ndom.smallEnd(0), i-1);
                 ii <= amrex::min(ndom.bigEnd(0), i+1); ++ii)
            {
                if (geom_val(ii,jj,5) > Real(0.0)) { return true; }
            }
        }
        return false;
    };
    auto sliver_near = [&] (int i, int j) noexcept {
        for (int jj = amrex::max(ndom.smallEnd(1), j-1);
             jj <= amrex::min(ndom.bigEnd(1), j+1); ++jj)
        {
            for (int ii = amrex::max(ndom.smallEnd(0), i-1);
                 ii <= amrex::min(ndom.bigEnd(0), i+1); ++ii)
            {
                Real const v = geom_val(ii,jj,0);
                Real const vreg = regular_area(ii,jj);
                if (v > Real(0.0) && vreg > Real(0.0) &&
                    v/vreg < m_eb_fvm_rz_galerkin_tail_sliver_theta)
                {
                    return true;
                }
            }
        }
        return false;
    };
    int const bw = m_eb_fvm_rz_galerkin_tail_boundary_width;
    for (Long e = 0; e < cache.nlev; ++e) {
        auto const& node = cache.level_nodes[static_cast<std::size_t>(e)];
        bool const bndry =
            node.i <= ndom.smallEnd(0) + bw ||
            node.i >= ndom.bigEnd(0) - bw ||
            node.j <= ndom.smallEnd(1) + bw ||
            node.j >= ndom.bigEnd(1) - bw;
        bool const protect =
            bndry ||
            (m_eb_fvm_rz_galerkin_tail_protect_eb != 0 && eb_near(node.i,node.j)) ||
            (m_eb_fvm_rz_galerkin_tail_protect_sliver != 0 && sliver_near(node.i,node.j));
        protect_eff[static_cast<std::size_t>(e)] = protect ? 1 : 0;
    }

    Vector<int> force_core(static_cast<std::size_t>(cache.nlev), 0);
    Vector<int> seen_protect(static_cast<std::size_t>(cache.nlev), 0);
    int const ndi[4] = {-1, 1, 0, 0};
    int const ndj[4] = {0, 0, -1, 1};
    Long anchor_count = 0;
    for (Long e0 = 0; e0 < cache.nlev; ++e0) {
        if (protect_eff[static_cast<std::size_t>(e0)] == 0 ||
            seen_protect[static_cast<std::size_t>(e0)] != 0)
        {
            continue;
        }
        Vector<Long> stack;
        Vector<Long> component;
        stack.push_back(e0);
        seen_protect[static_cast<std::size_t>(e0)] = 1;
        while (!stack.empty()) {
            Long const e = stack.back();
            stack.pop_back();
            component.push_back(e);
            auto const& node = cache.level_nodes[static_cast<std::size_t>(e)];
            for (int n = 0; n < 4; ++n) {
                int const ii = node.i + ndi[n];
                int const jj = node.j + ndj[n];
                if (!valid_node(ii,jj)) { continue; }
                Long const ep = full_to_eff[static_cast<std::size_t>(
                    node_index(ii,jj))];
                if (ep >= 0 &&
                    protect_eff[static_cast<std::size_t>(ep)] != 0 &&
                    seen_protect[static_cast<std::size_t>(ep)] == 0)
                {
                    seen_protect[static_cast<std::size_t>(ep)] = 1;
                    stack.push_back(ep);
                }
            }
        }
        if (!component.empty()) {
            force_core[static_cast<std::size_t>(component.front())] = 1;
            ++anchor_count;
        }
    }

    for (Long e = 0; e < cache.nlev; ++e) {
        bool const protect =
            protect_eff[static_cast<std::size_t>(e)] != 0 &&
            force_core[static_cast<std::size_t>(e)] == 0;
        if (protect) {
            eff_to_f[static_cast<std::size_t>(e)] =
                static_cast<Long>(cache.f_dofs.size());
            cache.f_dofs.push_back(e);
        } else {
            eff_to_c[static_cast<std::size_t>(e)] =
                static_cast<Long>(cache.c_dofs.size());
            cache.c_dofs.push_back(e);
        }
    }
    cache.nf = static_cast<Long>(cache.f_dofs.size());
    cache.nc = static_cast<Long>(cache.c_dofs.size());
    if (cache.nf <= 0 || cache.nc <= 0) {
        return false;
    }

    for (MFIter mfi(*m_eb_fvm_tail_class); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& cls = m_eb_fvm_tail_class->array(mfi);
        auto const& master = m_eb_fvm_tail_master->array(mfi);
        auto const& asize = m_eb_fvm_tail_agg_size->array(mfi);
        auto const& idx = m_eb_fvm_tail_index->array(mfi);
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                Long const p = node_index(i,j);
                Long const e = (present[static_cast<std::size_t>(p)] > Real(0.5))
                    ? full_to_eff[static_cast<std::size_t>(p)] : Long(-1);
                cls(i,j,0) = -1;
                master(i,j,0,0) = 0;
                master(i,j,0,1) = 0;
                master(i,j,0,2) = 0;
                asize(i,j,0) = 0;
                idx(i,j,0,0) = -1;
                idx(i,j,0,1) = -1;
                if (e >= 0) {
                    Long const lf = eff_to_f[static_cast<std::size_t>(e)];
                    Long const lc = eff_to_c[static_cast<std::size_t>(e)];
                    if (lc >= 0) {
                        cls(i,j,0) = 0;
                        idx(i,j,0,1) = static_cast<int>(lc);
                    } else if (lf >= 0) {
                        cls(i,j,0) = 1;
                        idx(i,j,0,0) = static_cast<int>(lf);
                    }
                    asize(i,j,0) = 1;
                }
            }
        }
    }

    Vector<Real> aeff(static_cast<std::size_t>(cache.nlev*cache.nlev), Real(0.0));
    auto add_col = [&] (Long row_eff, int ci, int cj, Real v)
    {
        if (v == Real(0.0) || !valid_node(ci,cj)) { return; }
        Long const col_eff = full_to_eff[static_cast<std::size_t>(node_index(ci,cj))];
        if (col_eff >= 0) {
            aeff[static_cast<std::size_t>(row_eff*cache.nlev + col_eff)] += v;
        }
    };
    auto r_node = [&] (int i) noexcept -> Real {
        return geom.ProbLo(0) + Real(i)*geom.CellSize(0);
    };
    auto rz_node_measure = [&] (int i) noexcept -> Real {
        Real const r = r_node(i);
        return (geom.ProbLo(0) == Real(0.0) && i == geom.Domain().smallEnd(0))
            ? Real(0.25)*geom.CellSize(0)
            : amrex::max(r, Real(0.25)*geom.CellSize(0));
    };

    bool const has_robin = robin_mf != nullptr && robin_active_mf != nullptr;
    bool const has_flux = flux_mf != nullptr;
    for (int j = ndom.smallEnd(1); j <= ndom.bigEnd(1); ++j) {
        for (int i = ndom.smallEnd(0); i <= ndom.bigEnd(0); ++i) {
            Long const p = node_index(i,j);
            if (owner_flat[static_cast<std::size_t>(p)] == 0) { continue; }
            Long const row_eff = full_to_eff[static_cast<std::size_t>(p)];
            if (row_eff < 0) { continue; }

            Real diag = Real(0.0);
            Real const cxm = op_val(i,j,mlebndfvlap_eb_fvm_op_xm_comp);
            Real const cxp = op_val(i,j,mlebndfvlap_eb_fvm_op_xp_comp);
            Real const cym = op_val(i,j,mlebndfvlap_eb_fvm_op_ym_comp);
            Real const cyp = op_val(i,j,mlebndfvlap_eb_fvm_op_yp_comp);
            if (cxm != Real(0.0)) { diag -= cxm; add_col(row_eff, i-1, j, cxm); }
            if (cxp != Real(0.0)) { diag -= cxp; add_col(row_eff, i+1, j, cxp); }
            if (cym != Real(0.0)) { diag -= cym; add_col(row_eff, i, j-1, cym); }
            if (cyp != Real(0.0)) { diag -= cyp; add_col(row_eff, i, j+1, cyp); }

            Real const V = geom_val(i,j,0);
            Real const rnode = r_node(i);
            Real const rcv = rz_node_measure(i);
            if (rnode != Real(0.0) && m_rz_alpha != Real(0.0) && V > Real(0.0)) {
                diag -= m_rz_alpha / (rnode*rnode) * V * rcv;
            }
            if (has_robin && V > Real(0.0)) {
                if (i == ndom.smallEnd(0) && robin_active(i,j,0) > 0) {
                    Real const b = robin_val(i,j,1);
                    if (b != Real(0.0)) {
                        diag += m_sigma[0] * geom_val(i,j,1) * rnode *
                                (robin_val(i,j,0)/b);
                    }
                }
                if (i == ndom.bigEnd(0) && robin_active(i,j,1) > 0) {
                    Real const b = robin_val(i,j,4);
                    if (b != Real(0.0)) {
                        diag -= m_sigma[0] * geom_val(i,j,2) * rnode *
                                (robin_val(i,j,3)/b);
                    }
                }
                if (j == ndom.smallEnd(1) && robin_active(i,j,2) > 0) {
                    Real const b = robin_val(i,j,7);
                    if (b != Real(0.0)) {
                        diag += m_sigma[1] * geom_val(i,j,3) * rcv *
                                (robin_val(i,j,6)/b);
                    }
                }
                if (j == ndom.bigEnd(1) && robin_active(i,j,3) > 0) {
                    Real const b = robin_val(i,j,10);
                    if (b != Real(0.0)) {
                        diag -= m_sigma[1] * geom_val(i,j,4) * rcv *
                                (robin_val(i,j,9)/b);
                    }
                }
            }
            if (has_flux) {
                int const ci[4] = {i, i-1, i,   i-1};
                int const cj[4] = {j, j,   j-1, j-1};
                int const tn[4] = {0, 1, 2, 3};
                int const ni[4] = {0, 1, 0, 1};
                int const nj[4] = {0, 0, 1, 1};
                for (int m = 0; m < 4; ++m) {
                    if (!valid_cell(ci[m], cj[m])) { continue; }
                    Real const active_count =
                        flux_val(ci[m], cj[m], mlebndfvlap_eb_flux_active_comp);
                    if (active_count <= Real(0.0)) { continue; }
                    Real const mg = flux_val(ci[m], cj[m], mlebndfvlap_eb_flux_mg_comp);
                    Real const tau_i =
                        flux_val(ci[m], cj[m], mlebndfvlap_eb_flux_tau_comp+tn[m]);
                    if (mg == Real(0.0) || tau_i <= Real(0.0)) { continue; }
                    Real const row_factor = -mg * tau_i;
                    if (active_count <= Real(1.0)) {
                        diag += row_factor * tau_i;
                    } else {
                        for (int n = 0; n < 4; ++n) {
                            Real const tau_n =
                                flux_val(ci[m], cj[m], mlebndfvlap_eb_flux_tau_comp+n);
                            if (tau_n > Real(0.0)) {
                                add_col(row_eff, ci[m]+ni[n], cj[m]+nj[n],
                                        row_factor * tau_n);
                            }
                        }
                    }
                }
            }
            add_col(row_eff, i, j, diag);
        }
    }
    if (!aeff.empty()) {
        ParallelDescriptor::ReduceRealSum(aeff.data(), static_cast<int>(aeff.size()));
    }

    cache.aff.assign(static_cast<std::size_t>(cache.nf*cache.nf), Real(0.0));
    Vector<Real> afc(static_cast<std::size_t>(cache.nf*cache.nc), Real(0.0));
    cache.acf.assign(static_cast<std::size_t>(cache.nc*cache.nf), Real(0.0));
    Vector<Real> acc(static_cast<std::size_t>(cache.nc*cache.nc), Real(0.0));
    for (Long i = 0; i < cache.nf; ++i) {
        Long const oi = cache.f_dofs[static_cast<std::size_t>(i)];
        for (Long j = 0; j < cache.nf; ++j) {
            Long const oj = cache.f_dofs[static_cast<std::size_t>(j)];
            cache.aff[static_cast<std::size_t>(i*cache.nf+j)] =
                aeff[static_cast<std::size_t>(oi*cache.nlev+oj)];
        }
        for (Long c = 0; c < cache.nc; ++c) {
            Long const oc = cache.c_dofs[static_cast<std::size_t>(c)];
            afc[static_cast<std::size_t>(i*cache.nc+c)] =
                aeff[static_cast<std::size_t>(oi*cache.nlev+oc)];
        }
    }
    for (Long c = 0; c < cache.nc; ++c) {
        Long const oc = cache.c_dofs[static_cast<std::size_t>(c)];
        for (Long i = 0; i < cache.nf; ++i) {
            Long const oi = cache.f_dofs[static_cast<std::size_t>(i)];
            cache.acf[static_cast<std::size_t>(c*cache.nf+i)] =
                aeff[static_cast<std::size_t>(oc*cache.nlev+oi)];
        }
        for (Long d = 0; d < cache.nc; ++d) {
            Long const od = cache.c_dofs[static_cast<std::size_t>(d)];
            acc[static_cast<std::size_t>(c*cache.nc+d)] =
                aeff[static_cast<std::size_t>(oc*cache.nlev+od)];
        }
    }

    cache.aff_lu = cache.aff;
    if (!eb_fvm_tail_dense_lu_factor(cache.aff_lu, cache.aff_pivots, cache.nf)) {
        return false;
    }

    cache.h.assign(static_cast<std::size_t>(cache.nf*cache.nc), Real(0.0));
    for (Long c = 0; c < cache.nc; ++c) {
        Vector<Real> rhs_col(static_cast<std::size_t>(cache.nf), Real(0.0));
        for (Long i = 0; i < cache.nf; ++i) {
            rhs_col[static_cast<std::size_t>(i)] =
                -afc[static_cast<std::size_t>(i*cache.nc+c)];
        }
        if (!eb_fvm_tail_dense_lu_solve(cache.aff_lu, cache.aff_pivots,
                                        rhs_col, cache.nf))
        {
            return false;
        }
        for (Long i = 0; i < cache.nf; ++i) {
            cache.h[static_cast<std::size_t>(i*cache.nc+c)] =
                rhs_col[static_cast<std::size_t>(i)];
        }
    }

    Vector<Real> affh(static_cast<std::size_t>(cache.nf*cache.nc), Real(0.0));
    for (Long i = 0; i < cache.nf; ++i) {
        for (Long c = 0; c < cache.nc; ++c) {
            Real v = Real(0.0);
            for (Long j = 0; j < cache.nf; ++j) {
                v += cache.aff[static_cast<std::size_t>(i*cache.nf+j)] *
                     cache.h[static_cast<std::size_t>(j*cache.nc+c)];
            }
            affh[static_cast<std::size_t>(i*cache.nc+c)] = v;
        }
    }
    cache.s.assign(static_cast<std::size_t>(cache.nc*cache.nc), Real(0.0));
    for (Long c = 0; c < cache.nc; ++c) {
        for (Long d = 0; d < cache.nc; ++d) {
            Real v = acc[static_cast<std::size_t>(c*cache.nc+d)];
            for (Long i = 0; i < cache.nf; ++i) {
                v += cache.acf[static_cast<std::size_t>(c*cache.nf+i)] *
                     cache.h[static_cast<std::size_t>(i*cache.nc+d)];
                v += cache.h[static_cast<std::size_t>(i*cache.nc+c)] *
                     afc[static_cast<std::size_t>(i*cache.nc+d)];
                v += cache.h[static_cast<std::size_t>(i*cache.nc+c)] *
                     affh[static_cast<std::size_t>(i*cache.nc+d)];
            }
            cache.s[static_cast<std::size_t>(c*cache.nc+d)] = v;
        }
    }
    cache.s_lu = cache.s;
    if (!eb_fvm_tail_dense_lu_factor(cache.s_lu, cache.s_pivots, cache.nc)) {
        return false;
    }

    cache.nnz_s = eb_fvm_tail_count_nnz(cache.s);
    cache.nnz_h = eb_fvm_tail_count_nnz(cache.h);
    cache.d_s.resize(cache.s.size());
    cache.d_h.resize(cache.h.size());
    cache.d_xc.resize(static_cast<std::size_t>(cache.nc));
    cache.d_yc.resize(static_cast<std::size_t>(cache.nc));
    cache.d_rf.resize(static_cast<std::size_t>(cache.nf));
    cache.d_rc.resize(static_cast<std::size_t>(cache.nc));
    cache.d_gf.resize(static_cast<std::size_t>(cache.nf));
    cache.d_ef.resize(static_cast<std::size_t>(cache.nf));
    Gpu::copy(Gpu::hostToDevice, cache.s.begin(), cache.s.end(), cache.d_s.begin());
    Gpu::copy(Gpu::hostToDevice, cache.h.begin(), cache.h.end(), cache.d_h.begin());
    Gpu::streamSynchronize();

    cache.valid = true;
    cache.build_seconds = amrex::second() - build_t0;
    m_eb_fvm_rz_galerkin_tail_amrlev = amrlev;
    m_eb_fvm_rz_galerkin_tail_mglev = mglev;
    m_eb_fvm_rz_galerkin_tail_valid = true;

    if (m_eb_fvm_rz_galerkin_tail_verbose > 0) {
        amrex::Print() << "eb_fvm_rz_galerkin_tail_build: backend=dense_schur"
                       << ", mglev=" << mglev
                       << ", nlev=" << cache.nlev
                       << ", nf=" << cache.nf
                       << ", nc=" << cache.nc
                       << ", nnz_s=" << cache.nnz_s
                       << ", nnz_h=" << cache.nnz_h
                       << ", build_seconds=" << cache.build_seconds
                       << ", max_dof=" << m_eb_fvm_rz_galerkin_tail_max_dof
                       << ", damping=" << m_eb_fvm_rz_galerkin_tail_damping
                       << "\n";
    }
    return true;
#else
    return false;
#endif
}

bool
MLEBNodeFVLaplacian::buildEBFVMGalerkinTailSparseCache ()
{
#if (AMREX_SPACEDIM == 2)
    Real const build_t0 = amrex::second();
    int const amrlev = 0;
    int const mglev = m_num_mg_levels[amrlev] - 1;
    if (!m_rz || m_num_amr_levels != 1 || mglev < 0 || !useEBFVM(amrlev, mglev)) {
        return false;
    }

    auto& cache = m_eb_fvm_tail_sparse_cache;
    cache.clear();
    auto fail = [&] (char const* reason) {
        if (m_eb_fvm_rz_galerkin_tail_verbose > 0) {
            amrex::Print() << "eb_fvm_rz_galerkin_tail_build_failed: backend=sparse_local"
                           << ", mglev=" << mglev
                           << ", reason=" << reason
                           << ", nlev=" << cache.nlev
                           << ", nf=" << cache.nf
                           << ", nc=" << cache.nc
                           << "\n";
        }
        return false;
    };

    Geometry const& geom = m_geom[amrlev][mglev];
    Box const ndom = amrex::surroundingNodes(geom.Domain());
    Box const ccdom = geom.Domain();
    BoxArray const ba = amrex::convert(m_grids[amrlev][mglev], IntVect(1));
    DistributionMapping const& dm = m_dmap[amrlev][mglev];
    Periodicity const& period = geom.periodicity();

    m_eb_fvm_tail_class = std::make_unique<iMultiFab>(
        ba, dm, 1, 0, MFInfo().SetArena(The_Managed_Arena()));
    m_eb_fvm_tail_master = std::make_unique<iMultiFab>(
        ba, dm, 3, 0, MFInfo().SetArena(The_Managed_Arena()));
    m_eb_fvm_tail_agg_size = std::make_unique<iMultiFab>(
        ba, dm, 1, 0, MFInfo().SetArena(The_Managed_Arena()));
    m_eb_fvm_tail_index = std::make_unique<iMultiFab>(
        ba, dm, 2, 0, MFInfo().SetArena(The_Managed_Arena()));

    auto owner_raw = MLNodeLinOp::makeOwnerMask(ba, dm, geom);
    m_eb_fvm_tail_owner_mask = std::make_unique<iMultiFab>(
        ba, dm, 1, 0, MFInfo().SetArena(The_Managed_Arena()));
    m_eb_fvm_tail_owner_mask->setVal(0);
    m_eb_fvm_tail_owner_mask->ParallelCopy(
        *owner_raw, 0, 0, 1, IntVect(0), IntVect(0), period);

    m_eb_fvm_tail_class->setVal(-1);
    m_eb_fvm_tail_master->setVal(0);
    m_eb_fvm_tail_agg_size->setVal(0);
    m_eb_fvm_tail_index->setVal(-1);

    auto make_managed_mf = [&] (MultiFab const* src) -> std::unique_ptr<MultiFab>
    {
        if (src == nullptr) { return nullptr; }
        auto dst = std::make_unique<MultiFab>(
            src->boxArray(), src->DistributionMap(), src->nComp(), src->nGrowVect(),
            MFInfo().SetArena(The_Managed_Arena()));
        dst->setVal(Real(0.0));
        dst->ParallelCopy(*src, 0, 0, src->nComp(),
                          src->nGrowVect(), src->nGrowVect(), period);
        return dst;
    };
    auto make_managed_imf = [&] (iMultiFab const* src) -> std::unique_ptr<iMultiFab>
    {
        if (src == nullptr) { return nullptr; }
        auto dst = std::make_unique<iMultiFab>(
            src->boxArray(), src->DistributionMap(), src->nComp(), src->nGrowVect(),
            MFInfo().SetArena(The_Managed_Arena()));
        dst->setVal(0);
        dst->ParallelCopy(*src, 0, 0, src->nComp(),
                          src->nGrowVect(), src->nGrowVect(), period);
        return dst;
    };

    auto geom_mf = make_managed_mf(m_eb_node_geom[amrlev][mglev].get());
    auto op_mf = make_managed_mf(m_eb_fvm_op_records[amrlev][mglev].get());
    auto flux_mf = make_managed_mf(m_eb_flux_records[amrlev][mglev].get());
    auto robin_mf = make_managed_mf(m_robin_bcval_mg[amrlev][mglev].get());
    auto dot_mf = make_managed_mf(&m_bottom_dot_mask);
    auto robin_active_mf = make_managed_imf(m_robin_active_mask[amrlev][mglev].get());
    auto dmask_mf = make_managed_imf(m_dirichlet_mask[amrlev][mglev].get());
    if (geom_mf == nullptr || op_mf == nullptr || dot_mf == nullptr ||
        dmask_mf == nullptr)
    {
        return fail("missing_required_geometry_or_operator_data");
    }

    bool const has_agg = isAggregatedLevel(amrlev, mglev);
    std::unique_ptr<iMultiFab> agg_cls_mf;
    std::unique_ptr<iMultiFab> agg_master_mf;
    if (has_agg) {
        agg_cls_mf = make_managed_imf(m_eb_fvm_agg_class[amrlev][mglev].get());
        agg_master_mf = make_managed_imf(m_eb_fvm_agg_master[amrlev][mglev].get());
        if (agg_cls_mf == nullptr || agg_master_mf == nullptr) {
            return fail("missing_aggregation_metadata");
        }
    }
    Gpu::streamSynchronize();

    int const nx_node = ndom.length(0);
    int const nx_cell = ccdom.length(0);
    auto node_index = [&] (int i, int j) noexcept -> Long {
        return eb_fvm_tail_node_index(ndom, i, j);
    };
    auto cell_index = [&] (int i, int j) noexcept -> Long {
        return Long(i - ccdom.smallEnd(0)) +
               Long(nx_cell)*Long(j - ccdom.smallEnd(1));
    };
    auto valid_node = [&] (int i, int j) noexcept {
        return i >= ndom.smallEnd(0) && i <= ndom.bigEnd(0) &&
               j >= ndom.smallEnd(1) && j <= ndom.bigEnd(1);
    };
    auto valid_cell = [&] (int i, int j) noexcept {
        return i >= ccdom.smallEnd(0) && i <= ccdom.bigEnd(0) &&
               j >= ccdom.smallEnd(1) && j <= ccdom.bigEnd(1);
    };

    Long const nnode = ndom.numPts();
    Long const ncell = ccdom.numPts();
    int const geom_ncomp = geom_mf->nComp();
    int const op_ncomp = op_mf->nComp();
    int const flux_ncomp = (flux_mf != nullptr) ? flux_mf->nComp() : 0;
    int const robin_ncomp = (robin_mf != nullptr) ? robin_mf->nComp() : 0;
    int const robin_active_ncomp =
        (robin_active_mf != nullptr) ? robin_active_mf->nComp() : 0;
    Vector<Real> geom_flat(static_cast<std::size_t>(nnode*geom_ncomp), Real(0.0));
    Vector<Real> op_flat(static_cast<std::size_t>(nnode*op_ncomp), Real(0.0));
    Vector<Real> dot_flat(static_cast<std::size_t>(nnode), Real(0.0));
    Vector<Real> flux_flat(static_cast<std::size_t>(ncell*amrex::max(1, flux_ncomp)),
                           Real(0.0));
    Vector<Real> robin_flat(static_cast<std::size_t>(nnode*amrex::max(1, robin_ncomp)),
                            Real(0.0));
    Vector<int> robin_active_flat(
        static_cast<std::size_t>(nnode*amrex::max(1, robin_active_ncomp)), 0);
    Vector<int> dmask_flat(static_cast<std::size_t>(nnode), 1);
    Vector<int> owner_flat(static_cast<std::size_t>(nnode), 0);
    Vector<int> agg_cls_flat(static_cast<std::size_t>(nnode), -1);
    Vector<int> agg_mi_flat(static_cast<std::size_t>(nnode), 0);
    Vector<int> agg_mj_flat(static_cast<std::size_t>(nnode), 0);
    Vector<int> agg_has_master_flat(static_cast<std::size_t>(nnode), 0);

    auto fill_node_real = [&] (MultiFab const& mf, Vector<Real>& flat, int ncomp)
    {
        for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
            Box bx = mf[mfi].box();
            bx &= ndom;
            auto const& a = mf.const_array(mfi);
            auto const& ow = m_eb_fvm_tail_owner_mask->const_array(mfi);
            for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                    if (ow(i,j,0) == 0) { continue; }
                    Long const p = node_index(i,j);
                    for (int n = 0; n < amrex::min(ncomp, mf.nComp()); ++n) {
                        flat[static_cast<std::size_t>(p*ncomp+n)] = a(i,j,0,n);
                    }
                }
            }
        }
    };
    auto fill_cell_real = [&] (MultiFab const& mf, Vector<Real>& flat, int ncomp)
    {
        for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
            Box bx = mf[mfi].box();
            bx &= ccdom;
            auto const& a = mf.const_array(mfi);
            for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                    Long const p = cell_index(i,j);
                    for (int n = 0; n < amrex::min(ncomp, mf.nComp()); ++n) {
                        flat[static_cast<std::size_t>(p*ncomp+n)] = a(i,j,0,n);
                    }
                }
            }
        }
    };
    fill_node_real(*geom_mf, geom_flat, geom_ncomp);
    fill_node_real(*op_mf, op_flat, op_ncomp);
    fill_node_real(*dot_mf, dot_flat, 1);
    if (flux_mf != nullptr) { fill_cell_real(*flux_mf, flux_flat, flux_ncomp); }
    if (robin_mf != nullptr) { fill_node_real(*robin_mf, robin_flat, robin_ncomp); }
    for (MFIter mfi(*dmask_mf); mfi.isValid(); ++mfi) {
        Box bx = (*dmask_mf)[mfi].box();
        bx &= ndom;
        auto const& a = dmask_mf->const_array(mfi);
        auto const& ow = m_eb_fvm_tail_owner_mask->const_array(mfi);
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                if (ow(i,j,0) == 0) { continue; }
                dmask_flat[static_cast<std::size_t>(node_index(i,j))] = a(i,j,0);
            }
        }
    }
    for (MFIter mfi(*m_eb_fvm_tail_owner_mask); mfi.isValid(); ++mfi) {
        Box bx = (*m_eb_fvm_tail_owner_mask)[mfi].box();
        bx &= ndom;
        auto const& a = m_eb_fvm_tail_owner_mask->const_array(mfi);
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                auto& owner = owner_flat[static_cast<std::size_t>(node_index(i,j))];
                owner = amrex::max(owner, a(i,j,0));
            }
        }
    }
    if (robin_active_mf != nullptr) {
        for (MFIter mfi(*robin_active_mf); mfi.isValid(); ++mfi) {
            Box bx = (*robin_active_mf)[mfi].box();
            bx &= ndom;
            auto const& a = robin_active_mf->const_array(mfi);
            auto const& ow = m_eb_fvm_tail_owner_mask->const_array(mfi);
            for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                    if (ow(i,j,0) == 0) { continue; }
                    Long const p = node_index(i,j);
                    for (int n = 0; n < amrex::min(robin_active_ncomp,
                                                   robin_active_mf->nComp()); ++n)
                    {
                        robin_active_flat[static_cast<std::size_t>(
                            p*robin_active_ncomp+n)] = a(i,j,0,n);
                    }
                }
            }
        }
    }
    if (has_agg) {
        for (MFIter mfi(*agg_cls_mf); mfi.isValid(); ++mfi) {
            Box bx = (*agg_cls_mf)[mfi].box();
            bx &= ndom;
            auto const& c = agg_cls_mf->const_array(mfi);
            auto const& m = agg_master_mf->const_array(mfi);
            for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                    Long const p = node_index(i,j);
                    agg_cls_flat[static_cast<std::size_t>(p)] = c(i,j,0);
                    agg_mi_flat[static_cast<std::size_t>(p)] = m(i,j,0,0);
                    agg_mj_flat[static_cast<std::size_t>(p)] = m(i,j,0,1);
                    agg_has_master_flat[static_cast<std::size_t>(p)] = m(i,j,0,2);
                }
            }
        }
    }
    auto reduce_real_sum_sparse = [] (Vector<Real>& v)
    {
        if (!v.empty()) {
            ParallelDescriptor::ReduceRealSum(v.data(), static_cast<int>(v.size()));
        }
    };
    auto reduce_int_max_sparse = [] (Vector<int>& v)
    {
        if (!v.empty()) {
            ParallelDescriptor::ReduceIntMax(v.data(), static_cast<int>(v.size()));
        }
    };
    auto reduce_int_min_sparse = [] (Vector<int>& v)
    {
        if (!v.empty()) {
            ParallelDescriptor::ReduceIntMin(v.data(), static_cast<int>(v.size()));
        }
    };
    reduce_real_sum_sparse(geom_flat);
    reduce_real_sum_sparse(op_flat);
    reduce_real_sum_sparse(dot_flat);
    if (flux_mf != nullptr) { reduce_real_sum_sparse(flux_flat); }
    if (robin_mf != nullptr) { reduce_real_sum_sparse(robin_flat); }
    reduce_int_min_sparse(dmask_flat);
    if (robin_active_mf != nullptr) { reduce_int_max_sparse(robin_active_flat); }

    auto geom_val = [&] (int i, int j, int n) noexcept -> Real {
        if (!valid_node(i,j) || n < 0 || n >= geom_ncomp) { return Real(0.0); }
        return geom_flat[static_cast<std::size_t>(node_index(i,j)*geom_ncomp+n)];
    };
    auto op_val = [&] (int i, int j, int n) noexcept -> Real {
        if (!valid_node(i,j) || n < 0 || n >= op_ncomp) { return Real(0.0); }
        return op_flat[static_cast<std::size_t>(node_index(i,j)*op_ncomp+n)];
    };
    auto flux_val = [&] (int i, int j, int n) noexcept -> Real {
        if (flux_ncomp <= 0 || !valid_cell(i,j) || n < 0 || n >= flux_ncomp) {
            return Real(0.0);
        }
        return flux_flat[static_cast<std::size_t>(cell_index(i,j)*flux_ncomp+n)];
    };
    auto dot_val = [&] (int i, int j) noexcept -> Real {
        if (!valid_node(i,j)) { return Real(0.0); }
        return dot_flat[static_cast<std::size_t>(node_index(i,j))];
    };
    auto robin_val = [&] (int i, int j, int n) noexcept -> Real {
        if (robin_ncomp <= 0 || !valid_node(i,j) || n < 0 || n >= robin_ncomp) {
            return Real(0.0);
        }
        return robin_flat[static_cast<std::size_t>(node_index(i,j)*robin_ncomp+n)];
    };
    auto robin_active = [&] (int i, int j, int n) noexcept -> int {
        if (robin_active_ncomp <= 0 || !valid_node(i,j) ||
            n < 0 || n >= robin_active_ncomp)
        {
            return 0;
        }
        return robin_active_flat[static_cast<std::size_t>(
            node_index(i,j)*robin_active_ncomp+n)];
    };

    Vector<Real> present(static_cast<std::size_t>(nnode), Real(0.0));
    if (has_agg) {
        MultiFab marker_src(ba, dm, 1, 4, MFInfo().SetArena(The_Managed_Arena()));
        MultiFab marker(ba, dm, 1, 0, MFInfo().SetArena(The_Managed_Arena()));
        marker_src.setVal(Real(1.0));
        marker.setVal(Real(0.0));
        foldAggregatedLevel(amrlev, mglev, marker, marker_src);
        Gpu::streamSynchronize();
        for (MFIter mfi(marker); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.validbox();
            auto const& ma = marker.const_array(mfi);
            auto const& oa = m_eb_fvm_tail_owner_mask->const_array(mfi);
            for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                    if (oa(i,j,0) != 0) {
                        present[static_cast<std::size_t>(node_index(i,j))] +=
                            ma(i,j,0);
                    }
                }
            }
        }
        if (!present.empty()) {
            ParallelDescriptor::ReduceRealSum(present.data(),
                                              static_cast<int>(present.size()));
        }
    } else {
        for (int j = ndom.smallEnd(1); j <= ndom.bigEnd(1); ++j) {
            for (int i = ndom.smallEnd(0); i <= ndom.bigEnd(0); ++i) {
                Long const p = node_index(i,j);
                if (owner_flat[static_cast<std::size_t>(p)] != 0 &&
                    geom_val(i,j,0) > Real(0.0))
                {
                    present[static_cast<std::size_t>(p)] = Real(1.0);
                }
            }
        }
        if (!present.empty()) {
            ParallelDescriptor::ReduceRealSum(present.data(),
                                              static_cast<int>(present.size()));
        }
    }
    for (int j = ndom.smallEnd(1); j <= ndom.bigEnd(1); ++j) {
        for (int i = ndom.smallEnd(0); i <= ndom.bigEnd(0); ++i) {
            if (present[static_cast<std::size_t>(node_index(i,j))] > Real(0.5)) {
                cache.level_nodes.push_back(EBFVMGalerkinTailNode{i,j,0});
            }
        }
    }
    cache.nlev = static_cast<Long>(cache.level_nodes.size());
    if (cache.nlev <= 0 || cache.nlev > m_eb_fvm_rz_galerkin_tail_max_dof) {
        return fail("tail_level_dof_out_of_range");
    }

    Vector<Long> full_to_eff(static_cast<std::size_t>(nnode), Long(-1));
    for (Long n = 0; n < cache.nlev; ++n) {
        auto const& node = cache.level_nodes[static_cast<std::size_t>(n)];
        full_to_eff[static_cast<std::size_t>(node_index(node.i,node.j))] = n;
    }
    if (has_agg) {
        for (int j = ndom.smallEnd(1); j <= ndom.bigEnd(1); ++j) {
            for (int i = ndom.smallEnd(0); i <= ndom.bigEnd(0); ++i) {
                Long const p = node_index(i,j);
                if (owner_flat[static_cast<std::size_t>(p)] == 0) { continue; }
                int const c = agg_cls_flat[static_cast<std::size_t>(p)];
                if (c == 1 && agg_has_master_flat[static_cast<std::size_t>(p)] != 0) {
                    int const mi = i + agg_mi_flat[static_cast<std::size_t>(p)];
                    int const mj = j + agg_mj_flat[static_cast<std::size_t>(p)];
                    if (valid_node(mi,mj)) {
                        full_to_eff[static_cast<std::size_t>(p)] =
                            full_to_eff[static_cast<std::size_t>(node_index(mi,mj))];
                    }
                }
            }
        }
        ParallelDescriptor::ReduceLongMax(full_to_eff.data(),
                                          static_cast<int>(full_to_eff.size()));
    }

    Vector<Long> eff_to_f(static_cast<std::size_t>(cache.nlev), Long(-1));
    Vector<Long> eff_to_c(static_cast<std::size_t>(cache.nlev), Long(-1));
    auto regular_area = [&] (int i, int j) noexcept -> Real {
        Real const wx = (i == ndom.smallEnd(0) || i == ndom.bigEnd(0))
            ? Real(0.5)*geom.CellSize(0) : geom.CellSize(0);
        Real const wy = (j == ndom.smallEnd(1) || j == ndom.bigEnd(1))
            ? Real(0.5)*geom.CellSize(1) : geom.CellSize(1);
        return wx*wy;
    };
    auto eb_near = [&] (int i, int j) noexcept {
        for (int jj = amrex::max(ndom.smallEnd(1), j-1);
             jj <= amrex::min(ndom.bigEnd(1), j+1); ++jj)
        {
            for (int ii = amrex::max(ndom.smallEnd(0), i-1);
                 ii <= amrex::min(ndom.bigEnd(0), i+1); ++ii)
            {
                if (geom_val(ii,jj,5) > Real(0.0)) { return true; }
            }
        }
        return false;
    };
    auto sliver_near = [&] (int i, int j) noexcept {
        for (int jj = amrex::max(ndom.smallEnd(1), j-1);
             jj <= amrex::min(ndom.bigEnd(1), j+1); ++jj)
        {
            for (int ii = amrex::max(ndom.smallEnd(0), i-1);
                 ii <= amrex::min(ndom.bigEnd(0), i+1); ++ii)
            {
                Real const v = geom_val(ii,jj,0);
                Real const vreg = regular_area(ii,jj);
                if (v > Real(0.0) && vreg > Real(0.0) &&
                    v/vreg < m_eb_fvm_rz_galerkin_tail_sliver_theta)
                {
                    return true;
                }
            }
        }
        return false;
    };
    int const bw = m_eb_fvm_rz_galerkin_tail_boundary_width;
    Vector<int> protect_eff(static_cast<std::size_t>(cache.nlev), 0);
    for (Long e = 0; e < cache.nlev; ++e) {
        auto const& node = cache.level_nodes[static_cast<std::size_t>(e)];
        bool const bndry =
            node.i <= ndom.smallEnd(0) + bw ||
            node.i >= ndom.bigEnd(0) - bw ||
            node.j <= ndom.smallEnd(1) + bw ||
            node.j >= ndom.bigEnd(1) - bw;
        bool const protect =
            bndry ||
            (m_eb_fvm_rz_galerkin_tail_protect_eb != 0 && eb_near(node.i,node.j)) ||
            (m_eb_fvm_rz_galerkin_tail_protect_sliver != 0 && sliver_near(node.i,node.j));
        protect_eff[static_cast<std::size_t>(e)] = protect ? 1 : 0;
    }

    Long anchor_count = 0;
    Vector<Long> core_size;
    int const tile_size = m_eb_fvm_rz_galerkin_tail_tile_size;
    int const nx_tile = (ndom.length(0) + tile_size - 1) / tile_size;
    std::map<Long, Long> tile_to_core;
    for (Long e = 0; e < cache.nlev; ++e) {
        bool const protect = protect_eff[static_cast<std::size_t>(e)] != 0;
        if (protect) {
            eff_to_f[static_cast<std::size_t>(e)] =
                static_cast<Long>(cache.f_dofs.size());
            cache.f_dofs.push_back(e);
        } else {
            auto const& node = cache.level_nodes[static_cast<std::size_t>(e)];
            int const ti = (node.i - ndom.smallEnd(0)) / tile_size;
            int const tj = (node.j - ndom.smallEnd(1)) / tile_size;
            Long const key = Long(ti) + Long(nx_tile)*Long(tj);
            auto it = tile_to_core.find(key);
            Long c = Long(-1);
            if (it == tile_to_core.end()) {
                c = static_cast<Long>(cache.c_dofs.size());
                tile_to_core.emplace(key, c);
                cache.c_dofs.push_back(e);
                core_size.push_back(Long(0));
            } else {
                c = it->second;
            }
            eff_to_c[static_cast<std::size_t>(e)] = c;
            ++core_size[static_cast<std::size_t>(c)];
        }
    }
    cache.nf = static_cast<Long>(cache.f_dofs.size());
    cache.nc = static_cast<Long>(cache.c_dofs.size());
    if (cache.nf <= 0 || cache.nc <= 0) { return fail("empty_protected_or_core_space"); }

    for (MFIter mfi(*m_eb_fvm_tail_class); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& cls = m_eb_fvm_tail_class->array(mfi);
        auto const& master = m_eb_fvm_tail_master->array(mfi);
        auto const& asize = m_eb_fvm_tail_agg_size->array(mfi);
        auto const& idx = m_eb_fvm_tail_index->array(mfi);
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                Long const p = node_index(i,j);
                Long const e = (present[static_cast<std::size_t>(p)] > Real(0.5))
                    ? full_to_eff[static_cast<std::size_t>(p)] : Long(-1);
                cls(i,j,0) = -1;
                master(i,j,0,0) = 0;
                master(i,j,0,1) = 0;
                master(i,j,0,2) = 0;
                asize(i,j,0) = 0;
                idx(i,j,0,0) = -1;
                idx(i,j,0,1) = -1;
                if (e >= 0) {
                    Long const lf = eff_to_f[static_cast<std::size_t>(e)];
                    Long const lc = eff_to_c[static_cast<std::size_t>(e)];
                    if (lc >= 0) {
                        Long const rep_e = cache.c_dofs[static_cast<std::size_t>(lc)];
                        auto const& rep =
                            cache.level_nodes[static_cast<std::size_t>(rep_e)];
                        bool const is_rep = (rep.i == i && rep.j == j);
                        cls(i,j,0) = is_rep ? 0 : 2;
                        master(i,j,0,0) = rep.i - i;
                        master(i,j,0,1) = rep.j - j;
                        master(i,j,0,2) = 1;
                        idx(i,j,0,1) = static_cast<int>(lc);
                        asize(i,j,0) = static_cast<int>(
                            core_size[static_cast<std::size_t>(lc)]);
                    } else if (lf >= 0) {
                        cls(i,j,0) = 1;
                        idx(i,j,0,0) = static_cast<int>(lf);
                        asize(i,j,0) = 1;
                    }
                }
            }
        }
    }

    Vector<Vector<Long>> support(static_cast<std::size_t>(cache.nlev));
    for (int j = ndom.smallEnd(1); j <= ndom.bigEnd(1); ++j) {
        for (int i = ndom.smallEnd(0); i <= ndom.bigEnd(0); ++i) {
            Long const nid = node_index(i,j);
            Long const e = full_to_eff[static_cast<std::size_t>(nid)];
            if (e >= 0) {
                support[static_cast<std::size_t>(e)].push_back(nid);
            }
        }
    }

    Vector<EBFVMTailSparseRow> aff_rows;
    Vector<EBFVMTailSparseRow> afc_rows;
    Vector<EBFVMTailSparseRow> acf_rows;
    Vector<EBFVMTailSparseRow> acc_rows;
    eb_fvm_tail_sparse_build_support_pattern(
        aff_rows, support, cache.f_dofs, cache.f_dofs, full_to_eff, ndom);
    eb_fvm_tail_sparse_build_support_pattern(
        afc_rows, support, cache.f_dofs, cache.c_dofs, full_to_eff, ndom);
    eb_fvm_tail_sparse_build_support_pattern(
        acf_rows, support, cache.c_dofs, cache.f_dofs, full_to_eff, ndom);
    eb_fvm_tail_sparse_build_support_pattern(
        acc_rows, support, cache.c_dofs, cache.c_dofs, full_to_eff, ndom);

    auto add_eff = [&] (Long row_eff, Long col_eff, Real v)
    {
        if (v == Real(0.0) || row_eff < 0 || col_eff < 0) { return; }
        Long const rf = eff_to_f[static_cast<std::size_t>(row_eff)];
        Long const rc = eff_to_c[static_cast<std::size_t>(row_eff)];
        Long const cf = eff_to_f[static_cast<std::size_t>(col_eff)];
        Long const cc = eff_to_c[static_cast<std::size_t>(col_eff)];
        if (rf >= 0 && cf >= 0) {
            eb_fvm_tail_sparse_add_entry(aff_rows, rf, cf, v);
        } else if (rf >= 0 && cc >= 0) {
            eb_fvm_tail_sparse_add_entry(afc_rows, rf, cc, v);
        } else if (rc >= 0 && cf >= 0) {
            eb_fvm_tail_sparse_add_entry(acf_rows, rc, cf, v);
        } else if (rc >= 0 && cc >= 0) {
            eb_fvm_tail_sparse_add_entry(acc_rows, rc, cc, v);
        }
    };
    auto add_col = [&] (Long row_eff, int ci, int cj, Real v)
    {
        if (v == Real(0.0) || !valid_node(ci,cj)) { return; }
        Long const col_eff = full_to_eff[static_cast<std::size_t>(node_index(ci,cj))];
        add_eff(row_eff, col_eff, v);
    };
    auto r_node = [&] (int i) noexcept -> Real {
        return geom.ProbLo(0) + Real(i)*geom.CellSize(0);
    };
    auto rz_node_measure = [&] (int i) noexcept -> Real {
        Real const r = r_node(i);
        return (geom.ProbLo(0) == Real(0.0) && i == geom.Domain().smallEnd(0))
            ? Real(0.25)*geom.CellSize(0)
            : amrex::max(r, Real(0.25)*geom.CellSize(0));
    };

    bool const has_robin = robin_mf != nullptr && robin_active_mf != nullptr;
    bool const has_flux = flux_mf != nullptr;
    Long local_owned_rows = 0;
    Long local_stencil_terms = 0;
    Real const value_t0 = amrex::second();
    for (int j = ndom.smallEnd(1); j <= ndom.bigEnd(1); ++j) {
        for (int i = ndom.smallEnd(0); i <= ndom.bigEnd(0); ++i) {
            Long const p = node_index(i,j);
            if (owner_flat[static_cast<std::size_t>(p)] == 0) { continue; }
            Long const row_eff = full_to_eff[static_cast<std::size_t>(p)];
            if (row_eff < 0) { continue; }
            Long const row_c = eff_to_c[static_cast<std::size_t>(row_eff)];
            if (m_eb_fvm_rz_galerkin_tail_restriction_mode == 1 && row_c >= 0 &&
                cache.c_dofs[static_cast<std::size_t>(row_c)] != row_eff)
            {
                continue;
            }
            Real const row_weight =
                (m_eb_fvm_rz_galerkin_tail_restriction_mode == 0)
                ? dot_val(i,j) : Real(1.0);
            if (row_weight <= Real(0.0)) { continue; }
            ++local_owned_rows;

            Real diag = Real(0.0);
            auto add_col_row = [&] (int ci, int cj, Real v)
            {
                add_col(row_eff, ci, cj, row_weight*v);
            };
            Real const cxm = op_val(i,j,mlebndfvlap_eb_fvm_op_xm_comp);
            Real const cxp = op_val(i,j,mlebndfvlap_eb_fvm_op_xp_comp);
            Real const cym = op_val(i,j,mlebndfvlap_eb_fvm_op_ym_comp);
            Real const cyp = op_val(i,j,mlebndfvlap_eb_fvm_op_yp_comp);
            if (cxm != Real(0.0)) { diag -= cxm; add_col_row(i-1, j, cxm); ++local_stencil_terms; }
            if (cxp != Real(0.0)) { diag -= cxp; add_col_row(i+1, j, cxp); ++local_stencil_terms; }
            if (cym != Real(0.0)) { diag -= cym; add_col_row(i, j-1, cym); ++local_stencil_terms; }
            if (cyp != Real(0.0)) { diag -= cyp; add_col_row(i, j+1, cyp); ++local_stencil_terms; }

            Real const V = geom_val(i,j,0);
            Real const rnode = r_node(i);
            Real const rcv = rz_node_measure(i);
            if (rnode != Real(0.0) && m_rz_alpha != Real(0.0) && V > Real(0.0)) {
                diag -= m_rz_alpha / (rnode*rnode) * V * rcv;
            }
            if (has_robin && V > Real(0.0)) {
                if (i == ndom.smallEnd(0) && robin_active(i,j,0) > 0) {
                    Real const b = robin_val(i,j,1);
                    if (b != Real(0.0)) {
                        diag += m_sigma[0] * geom_val(i,j,1) * rnode *
                                (robin_val(i,j,0)/b);
                    }
                }
                if (i == ndom.bigEnd(0) && robin_active(i,j,1) > 0) {
                    Real const b = robin_val(i,j,4);
                    if (b != Real(0.0)) {
                        diag -= m_sigma[0] * geom_val(i,j,2) * rnode *
                                (robin_val(i,j,3)/b);
                    }
                }
                if (j == ndom.smallEnd(1) && robin_active(i,j,2) > 0) {
                    Real const b = robin_val(i,j,7);
                    if (b != Real(0.0)) {
                        diag += m_sigma[1] * geom_val(i,j,3) * rcv *
                                (robin_val(i,j,6)/b);
                    }
                }
                if (j == ndom.bigEnd(1) && robin_active(i,j,3) > 0) {
                    Real const b = robin_val(i,j,10);
                    if (b != Real(0.0)) {
                        diag -= m_sigma[1] * geom_val(i,j,4) * rcv *
                                (robin_val(i,j,9)/b);
                    }
                }
            }
            if (has_flux) {
                int const ci[4] = {i, i-1, i,   i-1};
                int const cj[4] = {j, j,   j-1, j-1};
                int const tn[4] = {0, 1, 2, 3};
                int const ni[4] = {0, 1, 0, 1};
                int const nj[4] = {0, 0, 1, 1};
                for (int m = 0; m < 4; ++m) {
                    if (!valid_cell(ci[m], cj[m])) { continue; }
                    Real const active_count =
                        flux_val(ci[m], cj[m], mlebndfvlap_eb_flux_active_comp);
                    if (active_count <= Real(0.0)) { continue; }
                    Real const mg = flux_val(ci[m], cj[m], mlebndfvlap_eb_flux_mg_comp);
                    Real const tau_i =
                        flux_val(ci[m], cj[m], mlebndfvlap_eb_flux_tau_comp+tn[m]);
                    if (mg == Real(0.0) || tau_i <= Real(0.0)) { continue; }
                    Real const row_factor = -mg * tau_i;
                    if (active_count <= Real(1.0)) {
                        diag += row_factor * tau_i;
                    } else {
                        for (int n = 0; n < 4; ++n) {
                            Real const tau_n =
                                flux_val(ci[m], cj[m], mlebndfvlap_eb_flux_tau_comp+n);
                            if (tau_n > Real(0.0)) {
                                add_col_row(ci[m]+ni[n], cj[m]+nj[n],
                                            row_factor * tau_n);
                                ++local_stencil_terms;
                            }
                        }
                    }
                }
            }
            add_col_row(i, j, diag);
            ++local_stencil_terms;
        }
    }
    Real const value_seconds = amrex::second() - value_t0;
    bool const reduced_blocks =
        eb_fvm_tail_sparse_reduce_rows(aff_rows, cache.nf) &&
        eb_fvm_tail_sparse_reduce_rows(afc_rows, cache.nc) &&
        eb_fvm_tail_sparse_reduce_rows(acf_rows, cache.nf) &&
        eb_fvm_tail_sparse_reduce_rows(acc_rows, cache.nc);
    if (!reduced_blocks) {
        if (m_eb_fvm_rz_galerkin_tail_verbose > 0) {
            amrex::Print() << "eb_fvm_rz_galerkin_tail_build_failed: backend=sparse_local"
                           << ", mglev=" << mglev
                           << ", reason=sparse_block_reduce_failed"
                           << ", nf=" << cache.nf
                           << ", nc=" << cache.nc
                           << "\n";
        }
        return false;
    }
    ParallelDescriptor::ReduceLongSum(local_owned_rows);
    ParallelDescriptor::ReduceLongSum(local_stencil_terms);

    cache.aff_lu.assign(static_cast<std::size_t>(cache.nf*cache.nf), Real(0.0));
    for (Long r = 0; r < static_cast<Long>(aff_rows.size()); ++r) {
        for (auto const& cv : aff_rows[static_cast<std::size_t>(r)]) {
            if (cv.first >= 0 && cv.first < cache.nf) {
                cache.aff_lu[static_cast<std::size_t>(r*cache.nf+cv.first)] =
                    cv.second;
            }
        }
    }

    Long aff_empty_rows = 0;
    Long aff_missing_diag_rows = 0;
    Long aff_rows_with_core_coupling = 0;
    Real aff_min_diag_abs = std::numeric_limits<Real>::max();
    Real aff_min_row_abs_sum = std::numeric_limits<Real>::max();
    Vector<int> aff_has_core_coupling(static_cast<std::size_t>(cache.nf), 0);
    Vector<Vector<Long>> aff_graph(static_cast<std::size_t>(cache.nf));
    for (Long r = 0; r < cache.nf; ++r) {
        bool has_diag = false;
        Real diag_abs = Real(0.0);
        Real row_abs = Real(0.0);
        for (auto const& cv : aff_rows[static_cast<std::size_t>(r)]) {
            if (cv.first < 0 || cv.first >= cache.nf) { continue; }
            Real const av = std::abs(cv.second);
            row_abs += av;
            if (cv.first == r) {
                has_diag = true;
                diag_abs = av;
            } else if (av > Real(0.0)) {
                aff_graph[static_cast<std::size_t>(r)].push_back(cv.first);
                aff_graph[static_cast<std::size_t>(cv.first)].push_back(r);
            }
        }
        if (aff_rows[static_cast<std::size_t>(r)].empty()) { ++aff_empty_rows; }
        if (!has_diag) { ++aff_missing_diag_rows; }
        aff_min_diag_abs = amrex::min(aff_min_diag_abs, diag_abs);
        aff_min_row_abs_sum = amrex::min(aff_min_row_abs_sum, row_abs);
        for (auto const& cv : afc_rows[static_cast<std::size_t>(r)]) {
            if (cv.first >= 0 && cv.first < cache.nc && std::abs(cv.second) > Real(0.0)) {
                aff_has_core_coupling[static_cast<std::size_t>(r)] = 1;
                break;
            }
        }
        if (aff_has_core_coupling[static_cast<std::size_t>(r)] != 0) {
            ++aff_rows_with_core_coupling;
        }
    }
    if (cache.nf <= 0) {
        aff_min_diag_abs = Real(0.0);
        aff_min_row_abs_sum = Real(0.0);
    }
    Vector<int> aff_seen(static_cast<std::size_t>(cache.nf), 0);
    Long aff_components = 0;
    Long aff_components_without_core_coupling = 0;
    Long aff_singleton_components_without_core_coupling = 0;
    for (Long r0 = 0; r0 < cache.nf; ++r0) {
        if (aff_seen[static_cast<std::size_t>(r0)] != 0) { continue; }
        ++aff_components;
        bool has_core = false;
        Long comp_size = 0;
        Vector<Long> stack;
        stack.push_back(r0);
        aff_seen[static_cast<std::size_t>(r0)] = 1;
        while (!stack.empty()) {
            Long const r = stack.back();
            stack.pop_back();
            ++comp_size;
            has_core = has_core ||
                aff_has_core_coupling[static_cast<std::size_t>(r)] != 0;
            for (Long const c : aff_graph[static_cast<std::size_t>(r)]) {
                if (c >= 0 && c < cache.nf &&
                    aff_seen[static_cast<std::size_t>(c)] == 0)
                {
                    aff_seen[static_cast<std::size_t>(c)] = 1;
                    stack.push_back(c);
                }
            }
        }
        if (!has_core) {
            ++aff_components_without_core_coupling;
            if (comp_size == 1) {
                ++aff_singleton_components_without_core_coupling;
            }
        }
    }

    Long aff_lu_fail_step = Long(-1);
    Real aff_lu_fail_pivot = Real(0.0);
    Real aff_lu_pivot_tol = Real(0.0);
    if (!eb_fvm_tail_dense_lu_factor(cache.aff_lu, cache.aff_pivots, cache.nf,
                                     &aff_lu_fail_step, &aff_lu_fail_pivot,
                                     &aff_lu_pivot_tol))
    {
        if (m_eb_fvm_rz_galerkin_tail_verbose > 0) {
            amrex::Print() << "eb_fvm_rz_galerkin_tail_aff_lu_stats:"
                           << " nf=" << cache.nf
                           << ", nc=" << cache.nc
                           << ", fail_step=" << aff_lu_fail_step
                           << ", fail_pivot_abs=" << aff_lu_fail_pivot
                           << ", pivot_tol=" << aff_lu_pivot_tol
                           << ", empty_rows=" << aff_empty_rows
                           << ", missing_diag_rows=" << aff_missing_diag_rows
                           << ", min_diag_abs=" << aff_min_diag_abs
                           << ", min_row_abs_sum=" << aff_min_row_abs_sum
                           << ", rows_with_core_coupling="
                           << aff_rows_with_core_coupling
                           << ", components=" << aff_components
                           << ", components_without_core_coupling="
                           << aff_components_without_core_coupling
                           << ", singleton_components_without_core_coupling="
                           << aff_singleton_components_without_core_coupling
                           << ", protected_anchor_count=" << anchor_count
                           << "\n";
            Long printed = 0;
            for (Long r = 0; r < cache.nf && printed < 8; ++r) {
                bool has_diag = false;
                for (auto const& cv : aff_rows[static_cast<std::size_t>(r)]) {
                    if (cv.first == r && std::abs(cv.second) > Real(0.0)) {
                        has_diag = true;
                        break;
                    }
                }
                if (!aff_rows[static_cast<std::size_t>(r)].empty() && has_diag) {
                    continue;
                }
                Long const eff = cache.f_dofs[static_cast<std::size_t>(r)];
                auto const& node = cache.level_nodes[static_cast<std::size_t>(eff)];
                Long const nid = node_index(node.i,node.j);
                Long afc_nnz = 0;
                for (auto const& cv : afc_rows[static_cast<std::size_t>(r)]) {
                    if (cv.first >= 0 && cv.first < cache.nc &&
                        std::abs(cv.second) > Real(0.0))
                    {
                        ++afc_nnz;
                    }
                }
                amrex::Print() << "eb_fvm_rz_galerkin_tail_aff_bad_row:"
                               << " frow=" << r
                               << ", eff=" << eff
                               << ", i=" << node.i
                               << ", j=" << node.j
                               << ", dmask="
                               << dmask_flat[static_cast<std::size_t>(nid)]
                               << ", owner="
                               << owner_flat[static_cast<std::size_t>(nid)]
                               << ", present="
                               << present[static_cast<std::size_t>(nid)]
                               << ", V=" << geom_val(node.i,node.j,0)
                               << ", Aeb=" << geom_val(node.i,node.j,5)
                               << ", cxm=" << op_val(node.i,node.j,
                                      mlebndfvlap_eb_fvm_op_xm_comp)
                               << ", cxp=" << op_val(node.i,node.j,
                                      mlebndfvlap_eb_fvm_op_xp_comp)
                               << ", cym=" << op_val(node.i,node.j,
                                      mlebndfvlap_eb_fvm_op_ym_comp)
                               << ", cyp=" << op_val(node.i,node.j,
                                      mlebndfvlap_eb_fvm_op_yp_comp)
                               << ", aff_nnz="
                               << aff_rows[static_cast<std::size_t>(r)].size()
                               << ", afc_nnz=" << afc_nnz
                               << "\n";
                ++printed;
            }
        }
        return fail("aff_lu_factor_failed");
    }

    Vector<EBFVMTailSparseRow> h_rows(static_cast<std::size_t>(cache.nf));
    Vector<EBFVMTailSparseRow> h_cols(static_cast<std::size_t>(cache.nc));
    Vector<Real> rhs_col(static_cast<std::size_t>(cache.nf), Real(0.0));
    for (Long c = 0; c < cache.nc; ++c) {
        std::fill(rhs_col.begin(), rhs_col.end(), Real(0.0));
        for (Long i = 0; i < cache.nf; ++i) {
            for (auto const& cv : afc_rows[static_cast<std::size_t>(i)]) {
                if (cv.first == c) {
                    rhs_col[static_cast<std::size_t>(i)] = -cv.second;
                    break;
                }
            }
        }
        if (!eb_fvm_tail_dense_lu_solve(cache.aff_lu, cache.aff_pivots,
                                        rhs_col, cache.nf))
        {
            return fail("harmonic_basis_aff_solve_failed");
        }
        for (Long i = 0; i < cache.nf; ++i) {
            Real const v = rhs_col[static_cast<std::size_t>(i)];
            if (std::abs(v) > Real(1.e-15)) {
                eb_fvm_tail_sparse_add_entry(h_rows, i, c, v);
                eb_fvm_tail_sparse_add_entry(h_cols, c, i, v);
            }
        }
    }
    eb_fvm_tail_sparse_sort_rows(h_rows);
    eb_fvm_tail_sparse_sort_rows(h_cols);

    Vector<EBFVMTailSparseRow> s_rows(static_cast<std::size_t>(cache.nc));
    Vector<Real> xc(static_cast<std::size_t>(cache.nc), Real(0.0));
    for (Long c = 0; c < cache.nc; ++c) {
        std::fill(xc.begin(), xc.end(), Real(0.0));
        xc[static_cast<std::size_t>(c)] = Real(1.0);
        Vector<Real> sx = eb_fvm_tail_sparse_schur_apply(
            aff_rows, afc_rows, acf_rows, acc_rows, h_rows, h_cols, xc);
        Real row_scale = Real(0.0);
        for (Real v : sx) { row_scale = amrex::max(row_scale, std::abs(v)); }
        Real const tol = amrex::max(Real(1.e-300), Real(1.e-14)*row_scale);
        for (Long r = 0; r < cache.nc; ++r) {
            Real const v = sx[static_cast<std::size_t>(r)];
            if (std::abs(v) > tol) {
                eb_fvm_tail_sparse_add_entry(s_rows, r, c, v);
            }
        }
    }
    eb_fvm_tail_sparse_sort_rows(s_rows);

    cache.s_lu.assign(static_cast<std::size_t>(cache.nc*cache.nc), Real(0.0));
    for (Long r = 0; r < static_cast<Long>(s_rows.size()); ++r) {
        for (auto const& cv : s_rows[static_cast<std::size_t>(r)]) {
            if (cv.first >= 0 && cv.first < cache.nc) {
                cache.s_lu[static_cast<std::size_t>(r*cache.nc+cv.first)] =
                    cv.second;
            }
        }
    }
    Long s_lu_fail_step = Long(-1);
    Real s_lu_fail_pivot = Real(0.0);
    Real s_lu_pivot_tol = Real(0.0);
    if (!eb_fvm_tail_dense_lu_factor(cache.s_lu, cache.s_pivots, cache.nc,
                                     &s_lu_fail_step, &s_lu_fail_pivot,
                                     &s_lu_pivot_tol))
    {
        if (m_eb_fvm_rz_galerkin_tail_verbose > 0) {
            amrex::Print() << "eb_fvm_rz_galerkin_tail_s_lu_stats:"
                           << " nc=" << cache.nc
                           << ", fail_step=" << s_lu_fail_step
                           << ", fail_pivot_abs=" << s_lu_fail_pivot
                           << ", pivot_tol=" << s_lu_pivot_tol
                           << "\n";
        }
        return fail("s_lu_factor_failed");
    }

    auto fill_csr = [] (Vector<EBFVMTailSparseRow> const& rows,
                        EBFVMGalerkinTailCSR& csr)
    {
        csr.clear();
        csr.offsets.resize(rows.size()+1, Long(0));
        Long nnz = 0;
        for (Long r = 0; r < static_cast<Long>(rows.size()); ++r) {
            csr.offsets[static_cast<std::size_t>(r)] = nnz;
            for (auto const& cv : rows[static_cast<std::size_t>(r)]) {
                if (std::abs(cv.second) > Real(0.0)) {
                    csr.cols.push_back(cv.first);
                    csr.vals.push_back(cv.second);
                    ++nnz;
                }
            }
        }
        csr.offsets[rows.size()] = nnz;
        csr.copyToDevice();
    };
    fill_csr(aff_rows, cache.aff);
    fill_csr(afc_rows, cache.afc);
    fill_csr(acf_rows, cache.acf);
    fill_csr(acc_rows, cache.acc);
    fill_csr(h_rows, cache.h_rows);
    fill_csr(h_cols, cache.h_cols);
    fill_csr(s_rows, cache.s);
    Gpu::streamSynchronize();

    cache.nnz_s = cache.s.nnz();
    cache.nnz_h = cache.h_rows.nnz();
    cache.estimated_bytes =
        cache.aff.estimatedBytes() + cache.afc.estimatedBytes() +
        cache.acf.estimatedBytes() + cache.acc.estimatedBytes() +
        cache.h_rows.estimatedBytes() + cache.h_cols.estimatedBytes() +
        cache.s.estimatedBytes() +
        static_cast<Long>(cache.aff_lu.size())*static_cast<Long>(sizeof(Real)) +
        static_cast<Long>(cache.s_lu.size())*static_cast<Long>(sizeof(Real));
    cache.d_xc.resize(static_cast<std::size_t>(cache.nc));
    cache.d_yc.resize(static_cast<std::size_t>(cache.nc));
    cache.d_rf.resize(static_cast<std::size_t>(cache.nf));
    cache.d_rc.resize(static_cast<std::size_t>(cache.nc));
    cache.d_gf.resize(static_cast<std::size_t>(cache.nf));
    cache.d_ef.resize(static_cast<std::size_t>(cache.nf));
    Vector<Real> zero_c(static_cast<std::size_t>(cache.nc), Real(0.0));
    Vector<Real> zero_f(static_cast<std::size_t>(cache.nf), Real(0.0));
    Gpu::copy(Gpu::hostToDevice, zero_c.begin(), zero_c.end(), cache.d_xc.begin());
    Gpu::copy(Gpu::hostToDevice, zero_c.begin(), zero_c.end(), cache.d_yc.begin());
    Gpu::copy(Gpu::hostToDevice, zero_c.begin(), zero_c.end(), cache.d_rc.begin());
    Gpu::copy(Gpu::hostToDevice, zero_f.begin(), zero_f.end(), cache.d_rf.begin());
    Gpu::copy(Gpu::hostToDevice, zero_f.begin(), zero_f.end(), cache.d_gf.begin());
    Gpu::copy(Gpu::hostToDevice, zero_f.begin(), zero_f.end(), cache.d_ef.begin());

    cache.valid = true;
    cache.build_seconds = amrex::second() - build_t0;
    m_eb_fvm_rz_galerkin_tail_amrlev = amrlev;
    m_eb_fvm_rz_galerkin_tail_mglev = mglev;
    m_eb_fvm_rz_galerkin_tail_valid = true;

    if (m_eb_fvm_rz_galerkin_tail_verbose > 0) {
        amrex::Print() << "eb_fvm_rz_galerkin_tail_build: backend=sparse_local"
                       << ", mglev=" << mglev
                       << ", nlev=" << cache.nlev
                       << ", nf=" << cache.nf
                       << ", nc=" << cache.nc
                       << ", nnz_s=" << cache.nnz_s
                       << ", nnz_h=" << cache.nnz_h
                       << ", block_nnz="
                       << (cache.aff.nnz()+cache.afc.nnz()+
                           cache.acf.nnz()+cache.acc.nnz())
                       << ", estimated_bytes=" << cache.estimated_bytes
                       << ", build_seconds=" << cache.build_seconds
                       << ", value_seconds=" << value_seconds
                       << ", owned_full_rows=" << local_owned_rows
                       << ", stencil_terms=" << local_stencil_terms
                       << ", protected_anchor_count=" << anchor_count
                       << ", max_dof=" << m_eb_fvm_rz_galerkin_tail_max_dof
                       << ", restriction_mode="
                       << (m_eb_fvm_rz_galerkin_tail_restriction_mode == 0 ?
                           "weighted_galerkin" : "sampled_core")
                       << ", damping=" << m_eb_fvm_rz_galerkin_tail_damping
                       << "\n";
    }
    return true;
#else
    return false;
#endif
}

MLEBNodeFVLaplacian::EBFVMGalerkinTailStats
MLEBNodeFVLaplacian::summarizeEBFVMGalerkinTailBottom () const
{
    EBFVMGalerkinTailStats stats;
#if (AMREX_SPACEDIM == 2)
    if (!m_eb_fvm_rz_galerkin_tail_valid ||
        m_eb_fvm_tail_class == nullptr ||
        m_eb_fvm_tail_master == nullptr ||
        m_eb_fvm_tail_agg_size == nullptr ||
        m_eb_fvm_tail_owner_mask == nullptr)
    {
        return stats;
    }

    int const amrlev = m_eb_fvm_rz_galerkin_tail_amrlev;
    int const mglev = m_eb_fvm_rz_galerkin_tail_mglev;
    auto const& cls_mf = *m_eb_fvm_tail_class;
    auto const& master_mf = *m_eb_fvm_tail_master;
    auto const& size_mf = *m_eb_fvm_tail_agg_size;
    auto const& owner_mf = *m_eb_fvm_tail_owner_mask;
    auto const& geom_mf = *m_eb_node_geom[amrlev][mglev];
    auto const nd = amrex::surroundingNodes(m_geom[amrlev][mglev].Domain());

    stats.min_aggregate_size = std::numeric_limits<Long>::max();
    for (MFIter mfi(cls_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& cls = cls_mf.const_array(mfi);
        auto const& master = master_mf.const_array(mfi);
        auto const& asize = size_mf.const_array(mfi);
        auto const& owner = owner_mf.const_array(mfi);
        auto const& gg = geom_mf.const_array(mfi);
        ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum,
                  ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum,
                  ReduceOpMin, ReduceOpMax, ReduceOpMax> reduce_op;
        ReduceData<Long, Long, Long, Long, Long, Long, Long, Long,
                   Long, Long, Real> reduce_data(reduce_op);
        using ReduceTuple = typename decltype(reduce_data)::Type;
        reduce_op.eval(bx, reduce_data,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTuple
        {
            int const c = cls(i,j,k);
            Long const active = (c >= 0) ? Long(1) : Long(0);
            Long const master_node = (c == 0) ? Long(1) : Long(0);
            Long const member = (c == 1) ? Long(1) : Long(0);
            Long const duplicate = (c == 2) ? Long(1) : Long(0);
            Long const inactive = (c < 0) ? Long(1) : Long(0);
            Long const agg_count = master_node;
            Long const illegal = (c == 1 && master(i,j,k,2) == 0) ? Long(1) : Long(0);
            Long const touches_eb = (master_node && gg(i,j,k,5) > Real(0.0)) ? Long(1) : Long(0);
            Long const touches_phys =
                (master_node && (i == nd.smallEnd(0) || i == nd.bigEnd(0) ||
                                 j == nd.smallEnd(1) || j == nd.bigEnd(1)))
                ? Long(1) : Long(0);
            Long const min_size = master_node ? Long(asize(i,j,k))
                                              : std::numeric_limits<Long>::max();
            Long const max_size = master_node ? Long(asize(i,j,k)) : Long(0);
            Real const p1err = (c == 1 && master(i,j,k,2) == 0) ? Real(1.0) : Real(0.0);
            return {active, master_node, member, duplicate, inactive, agg_count,
                    illegal, touches_eb + touches_phys - touches_phys,
                    min_size, max_size, p1err};
        });
        auto hv = reduce_data.value();
        stats.active_count += amrex::get<0>(hv);
        stats.master_count += amrex::get<1>(hv);
        stats.member_count += amrex::get<2>(hv);
        stats.duplicate_count += amrex::get<3>(hv);
        stats.inactive_count += amrex::get<4>(hv);
        stats.aggregate_count += amrex::get<5>(hv);
        stats.illegal_count += amrex::get<6>(hv);
        stats.eb_touch_count += amrex::get<7>(hv);
        stats.min_aggregate_size = amrex::min(stats.min_aggregate_size, amrex::get<8>(hv));
        stats.max_aggregate_size = amrex::max(stats.max_aggregate_size, amrex::get<9>(hv));
        stats.max_p_one_error = amrex::max(stats.max_p_one_error, amrex::get<10>(hv));

        ReduceOps<ReduceOpSum> phys_op;
        ReduceData<Long> phys_data(phys_op);
        phys_op.eval(bx, phys_data,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) -> GpuTuple<Long>
        {
            bool const is_master = (cls(i,j,k) == 0);
            bool const touches_phys =
                i == nd.smallEnd(0) || i == nd.bigEnd(0) ||
                j == nd.smallEnd(1) || j == nd.bigEnd(1);
            return {Long(is_master && touches_phys ? 1 : 0)};
        });
        stats.phys_bndry_touch_count += amrex::get<0>(phys_data.value());
    }

    ParallelDescriptor::ReduceLongSum(stats.active_count);
    ParallelDescriptor::ReduceLongSum(stats.master_count);
    ParallelDescriptor::ReduceLongSum(stats.member_count);
    ParallelDescriptor::ReduceLongSum(stats.duplicate_count);
    ParallelDescriptor::ReduceLongSum(stats.inactive_count);
    ParallelDescriptor::ReduceLongSum(stats.aggregate_count);
    ParallelDescriptor::ReduceLongSum(stats.illegal_count);
    ParallelDescriptor::ReduceLongSum(stats.eb_touch_count);
    ParallelDescriptor::ReduceLongSum(stats.phys_bndry_touch_count);
    ParallelDescriptor::ReduceLongMin(stats.min_aggregate_size);
    ParallelDescriptor::ReduceLongMax(stats.max_aggregate_size);
    ParallelDescriptor::ReduceRealMax(stats.max_p_one_error);
    if (m_eb_fvm_tail_dense_cache.valid) {
        stats.cache_backend = 1;
        stats.nlev = m_eb_fvm_tail_dense_cache.nlev;
        stats.nf = m_eb_fvm_tail_dense_cache.nf;
        stats.nc = m_eb_fvm_tail_dense_cache.nc;
        stats.nnz_s = m_eb_fvm_tail_dense_cache.nnz_s;
        stats.nnz_h = m_eb_fvm_tail_dense_cache.nnz_h;
        stats.estimated_bytes =
            (m_eb_fvm_tail_dense_cache.nnz_s +
             m_eb_fvm_tail_dense_cache.nnz_h) *
            static_cast<Long>(sizeof(Real));
        stats.cache_build_seconds = m_eb_fvm_tail_dense_cache.build_seconds;
    } else if (m_eb_fvm_tail_sparse_cache.valid) {
        stats.cache_backend = 2;
        stats.nlev = m_eb_fvm_tail_sparse_cache.nlev;
        stats.nf = m_eb_fvm_tail_sparse_cache.nf;
        stats.nc = m_eb_fvm_tail_sparse_cache.nc;
        stats.nnz_s = m_eb_fvm_tail_sparse_cache.nnz_s;
        stats.nnz_h = m_eb_fvm_tail_sparse_cache.nnz_h;
        stats.estimated_bytes = m_eb_fvm_tail_sparse_cache.estimated_bytes;
        stats.cache_build_seconds = m_eb_fvm_tail_sparse_cache.build_seconds;
        stats.bottom_iterations =
            m_eb_fvm_tail_sparse_cache.last_bottom_iterations;
        stats.bottom_relative_residual =
            m_eb_fvm_tail_sparse_cache.last_bottom_relative_residual;
    }
#endif
    return stats;
}

void
MLEBNodeFVLaplacian::applyEBFVMGalerkinTailBottomDotMask ()
{
#if (AMREX_SPACEDIM == 2)
    if (!isGalerkinTailBottom(0, m_num_mg_levels[0]-1)) { return; }
    if (m_eb_fvm_tail_level_weight_mask == nullptr ||
        m_eb_fvm_tail_level_weight_mask->boxArray() != m_bottom_dot_mask.boxArray() ||
        m_eb_fvm_tail_level_weight_mask->DistributionMap() !=
            m_bottom_dot_mask.DistributionMap())
    {
        m_eb_fvm_tail_level_weight_mask = std::make_unique<MultiFab>(
            m_bottom_dot_mask.boxArray(), m_bottom_dot_mask.DistributionMap(), 1, 0);
    }
    MultiFab::Copy(*m_eb_fvm_tail_level_weight_mask, m_bottom_dot_mask, 0, 0, 1, 0);

    auto const& cls_ma = m_eb_fvm_tail_class->const_arrays();
    auto const& dot_ma = m_bottom_dot_mask.arrays();
    amrex::ParallelFor(m_bottom_dot_mask,
    [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k) noexcept
    {
        if (cls_ma[box_no](i,j,k) != 0) {
            dot_ma[box_no](i,j,k) = Real(0.0);
        }
    });
#endif
}

MLEBNodeFVLaplacian::EBFVMAggregationStats
MLEBNodeFVLaplacian::summarizeEBFVMAggregationLevel (int amrlev, int mglev) const
{
    EBFVMAggregationStats stats;
#if (AMREX_SPACEDIM == 2)
    if (!useEBFVM(amrlev, mglev) ||
        amrlev >= static_cast<int>(m_eb_fvm_agg_class.size()) ||
        mglev >= static_cast<int>(m_eb_fvm_agg_class[amrlev].size()) ||
        m_eb_fvm_agg_class[amrlev][mglev] == nullptr ||
        m_eb_fvm_agg_master[amrlev][mglev] == nullptr)
    {
        return stats;
    }

    auto const& cls_mf = *m_eb_fvm_agg_class[amrlev][mglev];
    auto const& master_mf = *m_eb_fvm_agg_master[amrlev][mglev];
    stats.min_theta = std::numeric_limits<Real>::max();
    stats.min_chi = std::numeric_limits<Real>::max();
    stats.min_diag = std::numeric_limits<Real>::max();
    stats.max_diag = Real(0.0);

    auto const& geom_mf = *m_eb_node_geom[amrlev][mglev];
    auto const& op_mf = *m_eb_fvm_op_records[amrlev][mglev];
    auto const dx = m_geom[amrlev][mglev].CellSizeArray();
    Box const nd = amrex::surroundingNodes(m_geom[amrlev][mglev].Domain());
    int const ilo = nd.smallEnd(0);
    int const ihi = nd.bigEnd(0);
    int const jlo = nd.smallEnd(1);
    int const jhi = nd.bigEnd(1);
    Real const rlo = m_geom[amrlev][mglev].ProbLo(0);
    int const ilo_dom = m_geom[amrlev][mglev].Domain().smallEnd(0);
    Real const sigma0 = m_sigma[0];
    Real const sigma1 = m_sigma[1];

    for (MFIter mfi(cls_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& cls = cls_mf.const_array(mfi);
        auto const& master = master_mf.const_array(mfi);
        auto const& gg = geom_mf.const_array(mfi);
        auto const& op = op_mf.const_array(mfi);

        ReduceOps<ReduceOpMin, ReduceOpMin, ReduceOpMin, ReduceOpMax,
                  ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum,
                  ReduceOpSum, ReduceOpMax> reduce_op;
        ReduceData<Real, Real, Real, Real,
                   Long, Long, Long, Long, Long, Long, Real> reduce_data(reduce_op);
        using ReduceTuple = typename decltype(reduce_data)::Type;
        reduce_op.eval(bx, reduce_data,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) -> ReduceTuple
        {
            int const c = cls(i,j,k);
            if (c < 0) {
                return {std::numeric_limits<Real>::max(),
                        std::numeric_limits<Real>::max(),
                        std::numeric_limits<Real>::max(), Real(0.0),
                        Long(0), Long(0), Long(0), Long(0), Long(1), Long(0),
                        Real(0.0)};
            }

            Real const lx = (i == ilo || i == ihi) ? Real(0.5)*dx[0] : dx[0];
            Real const lz = (j == jlo || j == jhi) ? Real(0.5)*dx[1] : dx[1];
            Real const vreg = lx * lz;
            Real const theta = (vreg > Real(0.0)) ? gg(i,j,k,0) / vreg : Real(0.0);

            Real const rnode = rlo + Real(i)*dx[0];
            Real const rcv = (rlo == Real(0.0) && i == ilo_dom)
                ? Real(0.25) * dx[0]
                : amrex::max(rnode, Real(0.25) * dx[0]);
            Real const rm = amrex::max(rnode - Real(0.5)*dx[0], Real(0.0));
            Real const rp = amrex::max(rnode + Real(0.5)*dx[0], Real(0.0));
            Real reg_open = Real(0.0);
            if (i > ilo) { reg_open += sigma0 * lz * rm / dx[0]; }
            if (i < ihi) { reg_open += sigma0 * lz * rp / dx[0]; }
            if (j > jlo) { reg_open += sigma1 * lx * rcv / dx[1]; }
            if (j < jhi) { reg_open += sigma1 * lx * rcv / dx[1]; }
            Real const open =
                op(i,j,k,mlebndfvlap_eb_fvm_op_xm_comp) +
                op(i,j,k,mlebndfvlap_eb_fvm_op_xp_comp) +
                op(i,j,k,mlebndfvlap_eb_fvm_op_ym_comp) +
                op(i,j,k,mlebndfvlap_eb_fvm_op_yp_comp);
            Real const chi = (reg_open > Real(0.0)) ? open / reg_open : Real(0.0);
            Real const diag = amrex::Math::abs(open);

            Long const is_active = (c == 0 || c == 1) ? Long(1) : Long(0);
            Long const is_healthy = (c == 0) ? Long(1) : Long(0);
            Long const is_sliver = (c == 1) ? Long(1) : Long(0);
            Long const is_dirichlet = (c == 2) ? Long(1) : Long(0);
            Long const orphan = (c == 1 && master(i,j,k,2) == 0) ? Long(1) : Long(0);
            Real const eerr = (orphan != 0) ? Real(1.0) : Real(0.0);

            return {theta, chi, diag > Real(0.0) ? diag : std::numeric_limits<Real>::max(),
                    diag, is_active, is_healthy, is_sliver, is_dirichlet, Long(0),
                    orphan, eerr};
        });
        auto hv = reduce_data.value();
        stats.min_theta = amrex::min(stats.min_theta, amrex::get<0>(hv));
        stats.min_chi = amrex::min(stats.min_chi, amrex::get<1>(hv));
        stats.min_diag = amrex::min(stats.min_diag, amrex::get<2>(hv));
        stats.max_diag = amrex::max(stats.max_diag, amrex::get<3>(hv));
        stats.active_count += amrex::get<4>(hv);
        stats.healthy_count += amrex::get<5>(hv);
        stats.sliver_count += amrex::get<6>(hv);
        stats.dirichlet_count += amrex::get<7>(hv);
        stats.covered_count += amrex::get<8>(hv);
        stats.orphan_sliver_count += amrex::get<9>(hv);
        stats.max_e_one_error = amrex::max(stats.max_e_one_error, amrex::get<10>(hv));

        ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum,
                  ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum,
                  ReduceOpSum, ReduceOpSum, ReduceOpSum> count_op;
        ReduceData<Long, Long, Long, Long, Long, Long, Long, Long, Long,
                   Long, Long>
            count_data(count_op);
        using CountTuple = typename decltype(count_data)::Type;
        count_op.eval(bx, count_data,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) -> CountTuple
        {
            int const c = cls(i,j,k);
            if (c < 0) {
                return {Long(0), Long(0), Long(0), Long(0),
                        Long(0), Long(0), Long(0), Long(0),
                        Long(0), Long(0), Long(0)};
            }
            Real const lx = (i == ilo || i == ihi) ? Real(0.5)*dx[0] : dx[0];
            Real const lz = (j == jlo || j == jhi) ? Real(0.5)*dx[1] : dx[1];
            Real const vreg = lx * lz;
            Real const theta = (vreg > Real(0.0)) ? gg(i,j,k,0) / vreg : Real(0.0);
            Real const rnode = rlo + Real(i)*dx[0];
            Real const rcv = (rlo == Real(0.0) && i == ilo_dom)
                ? Real(0.25) * dx[0]
                : amrex::max(rnode, Real(0.25) * dx[0]);
            Real const rm = amrex::max(rnode - Real(0.5)*dx[0], Real(0.0));
            Real const rp = amrex::max(rnode + Real(0.5)*dx[0], Real(0.0));
            Real reg_open = Real(0.0);
            if (i > ilo) { reg_open += sigma0 * lz * rm / dx[0]; }
            if (i < ihi) { reg_open += sigma0 * lz * rp / dx[0]; }
            if (j > jlo) { reg_open += sigma1 * lx * rcv / dx[1]; }
            if (j < jhi) { reg_open += sigma1 * lx * rcv / dx[1]; }
            Real const open =
                op(i,j,k,mlebndfvlap_eb_fvm_op_xm_comp) +
                op(i,j,k,mlebndfvlap_eb_fvm_op_xp_comp) +
                op(i,j,k,mlebndfvlap_eb_fvm_op_ym_comp) +
                op(i,j,k,mlebndfvlap_eb_fvm_op_yp_comp);
            Real const chi = (reg_open > Real(0.0)) ? open / reg_open : Real(0.0);
            Long illegal = Long(0);
            if (c == 1 && master(i,j,k,2) != 0) {
                int const mi = i + master(i,j,k,0);
                int const mj = j + master(i,j,k,1);
                if (cls(mi,mj,k) != 0) {
                    illegal = Long(1);
                }
            }
            Long const is_active = (c == 0 || c == 1) ? Long(1) : Long(0);
            return {theta < Real(0.5) ? Long(1) : Long(0),
                    theta < Real(0.1) ? Long(1) : Long(0),
                    theta < Real(1.e-2) ? Long(1) : Long(0),
                    theta < Real(1.e-3) ? Long(1) : Long(0),
                    chi < Real(0.5) ? Long(1) : Long(0),
                    chi < Real(0.1) ? Long(1) : Long(0),
                    chi < Real(1.e-2) ? Long(1) : Long(0),
                    illegal,
                    (is_active != 0 && chi < Real(0.5)) ? Long(1) : Long(0),
                    (is_active != 0 && chi < Real(0.1)) ? Long(1) : Long(0),
                    (is_active != 0 && chi < Real(1.e-2)) ? Long(1) : Long(0)};
        });
        auto cv = count_data.value();
        stats.theta_lt_0p5_count += amrex::get<0>(cv);
        stats.theta_lt_0p1_count += amrex::get<1>(cv);
        stats.theta_lt_1e_2_count += amrex::get<2>(cv);
        stats.theta_lt_1e_3_count += amrex::get<3>(cv);
        stats.chi_lt_0p5_count += amrex::get<4>(cv);
        stats.chi_lt_0p1_count += amrex::get<5>(cv);
        stats.chi_lt_1e_2_count += amrex::get<6>(cv);
        stats.illegal_master_count += amrex::get<7>(cv);
        stats.active_chi_lt_0p5_count += amrex::get<8>(cv);
        stats.active_chi_lt_0p1_count += amrex::get<9>(cv);
        stats.active_chi_lt_1e_2_count += amrex::get<10>(cv);
    }

    ParallelDescriptor::ReduceRealMin(stats.min_theta);
    ParallelDescriptor::ReduceRealMin(stats.min_chi);
    ParallelDescriptor::ReduceRealMin(stats.min_diag);
    ParallelDescriptor::ReduceRealMax(stats.max_diag);
    ParallelDescriptor::ReduceLongSum(stats.active_count);
    ParallelDescriptor::ReduceLongSum(stats.healthy_count);
    ParallelDescriptor::ReduceLongSum(stats.sliver_count);
    ParallelDescriptor::ReduceLongSum(stats.dirichlet_count);
    ParallelDescriptor::ReduceLongSum(stats.covered_count);
    ParallelDescriptor::ReduceLongSum(stats.theta_lt_0p5_count);
    ParallelDescriptor::ReduceLongSum(stats.theta_lt_0p1_count);
    ParallelDescriptor::ReduceLongSum(stats.theta_lt_1e_2_count);
    ParallelDescriptor::ReduceLongSum(stats.theta_lt_1e_3_count);
    ParallelDescriptor::ReduceLongSum(stats.chi_lt_0p5_count);
    ParallelDescriptor::ReduceLongSum(stats.chi_lt_0p1_count);
    ParallelDescriptor::ReduceLongSum(stats.chi_lt_1e_2_count);
    ParallelDescriptor::ReduceLongSum(stats.active_chi_lt_0p5_count);
    ParallelDescriptor::ReduceLongSum(stats.active_chi_lt_0p1_count);
    ParallelDescriptor::ReduceLongSum(stats.active_chi_lt_1e_2_count);
    ParallelDescriptor::ReduceLongSum(stats.orphan_sliver_count);
    ParallelDescriptor::ReduceLongSum(stats.illegal_master_count);
    ParallelDescriptor::ReduceRealMax(stats.max_e_one_error);

    if (stats.min_theta == std::numeric_limits<Real>::max()) {
        stats.min_theta = Real(0.0);
    }
    if (stats.min_chi == std::numeric_limits<Real>::max()) {
        stats.min_chi = Real(0.0);
    }
    if (stats.min_diag == std::numeric_limits<Real>::max()) {
        stats.min_diag = Real(0.0);
    }
#else
    amrex::ignore_unused(amrlev, mglev);
#endif
    return stats;
}

MLEBNodeFVLaplacian::EBFVMAggregationStats
MLEBNodeFVLaplacian::analyzeEBFVMAggregationLevel (int amrlev, int mglev,
                                                   bool build_relation)
{
    EBFVMAggregationStats stats;
#if (AMREX_SPACEDIM == 2)
    if (!useEBFVM(amrlev, mglev)) { return stats; }

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_eb_fvm_op_records[amrlev][mglev] != nullptr,
        "EB-FVM aggregation requires EB-FVM op records");

    if (m_eb_fvm_agg_level_valid.size() != static_cast<std::size_t>(m_num_amr_levels)) {
        m_eb_fvm_agg_level_valid.resize(m_num_amr_levels);
    }
    if (m_eb_fvm_agg_class.size() != static_cast<std::size_t>(m_num_amr_levels)) {
        m_eb_fvm_agg_class.resize(m_num_amr_levels);
        m_eb_fvm_agg_master.resize(m_num_amr_levels);
    }
    if (m_eb_fvm_agg_level_valid[amrlev].size() !=
        static_cast<std::size_t>(m_num_mg_levels[amrlev])) {
        m_eb_fvm_agg_level_valid[amrlev].resize(m_num_mg_levels[amrlev], 0);
    }
    if (m_eb_fvm_agg_class[amrlev].size() !=
        static_cast<std::size_t>(m_num_mg_levels[amrlev])) {
        m_eb_fvm_agg_class[amrlev].resize(m_num_mg_levels[amrlev]);
        m_eb_fvm_agg_master[amrlev].resize(m_num_mg_levels[amrlev]);
    }

    auto const* factory = dynamic_cast<EBFArrayBoxFactory const*>(
        m_factory[amrlev][mglev].get());
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(factory != nullptr,
                                     "EB-FVM aggregation requires an EB factory");

    BoxArray const ba = amrex::convert(m_grids[amrlev][mglev], IntVect(1));
    auto& cls_ptr = m_eb_fvm_agg_class[amrlev][mglev];
    auto& master_ptr = m_eb_fvm_agg_master[amrlev][mglev];
    IntVect const agg_ng(m_eb_fvm_rz_aggregation_max_hops);
    cls_ptr = std::make_unique<iMultiFab>(ba, m_dmap[amrlev][mglev], 1, agg_ng);
    master_ptr = std::make_unique<iMultiFab>(ba, m_dmap[amrlev][mglev], 3, agg_ng);
    auto& cls_mf = *cls_ptr;
    auto& master_mf = *master_ptr;
    cls_mf.setVal(-1);
    master_mf.setVal(0);

    auto const& geom_mf = *m_eb_node_geom[amrlev][mglev];
    auto const& dmask_mf = *m_dirichlet_mask[amrlev][mglev];
    auto const& op_mf = *m_eb_fvm_op_records[amrlev][mglev];
    auto const dx = m_geom[amrlev][mglev].CellSizeArray();
    Box const nd = amrex::surroundingNodes(m_geom[amrlev][mglev].Domain());
    int const ilo = nd.smallEnd(0);
    int const ihi = nd.bigEnd(0);
    int const jlo = nd.smallEnd(1);
    int const jhi = nd.bigEnd(1);
    Real const rlo = m_geom[amrlev][mglev].ProbLo(0);
    int const ilo_dom = m_geom[amrlev][mglev].Domain().smallEnd(0);
    Real const sigma0 = m_sigma[0];
    Real const sigma1 = m_sigma[1];
    Real const theta_target = m_eb_fvm_rz_aggregation_theta_target;

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(cls_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.tilebox();
        auto const& cls = cls_mf.array(mfi);
        auto const& master = master_mf.array(mfi);
        auto const& gg = geom_mf.const_array(mfi);
        auto const& dm = dmask_mf.const_array(mfi);
        auto const& op = op_mf.const_array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Real const V = gg(i,j,k,0);
            if (V <= Real(0.0) || dm(i,j,k) < 0) {
                cls(i,j,k) = -1;
                master(i,j,k,0) = 0;
                master(i,j,k,1) = 0;
                master(i,j,k,2) = 0;
                return;
            }
            if (dm(i,j,k) > 0) {
                cls(i,j,k) = 2;
                master(i,j,k,0) = 0;
                master(i,j,k,1) = 0;
                master(i,j,k,2) = 0;
                return;
            }
            Real const lx = (i == ilo || i == ihi) ? Real(0.5)*dx[0] : dx[0];
            Real const lz = (j == jlo || j == jhi) ? Real(0.5)*dx[1] : dx[1];
            Real const vreg = lx * lz;
            Real const theta = (vreg > Real(0.0)) ? V / vreg : Real(0.0);
            if (theta < theta_target) {
                cls(i,j,k) = 1;
                master(i,j,k,0) = 0;
                master(i,j,k,1) = 0;
                master(i,j,k,2) = 0;
            } else {
                cls(i,j,k) = 0;
                master(i,j,k,0) = 0;
                master(i,j,k,1) = 0;
                master(i,j,k,2) = 1;
            }
            amrex::ignore_unused(op, rlo, ilo_dom, sigma0, sigma1);
        });
    }
    cls_mf.FillBoundary(m_geom[amrlev][mglev].periodicity());
    master_mf.FillBoundary(m_geom[amrlev][mglev].periodicity());

    iMultiFab prev(ba, m_dmap[amrlev][mglev], 3, 1);
    iMultiFab curr(ba, m_dmap[amrlev][mglev], 3, 1);
    iMultiFab::Copy(prev, master_mf, 0, 0, 3, 1);
    prev.FillBoundary(m_geom[amrlev][mglev].periodicity());

    int const max_hops = m_eb_fvm_rz_aggregation_max_hops;
    for (int hop = 0; hop < max_hops; ++hop) {
        iMultiFab::Copy(curr, prev, 0, 0, 3, 1);
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(curr, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.tilebox();
            auto const& cls = cls_mf.const_array(mfi);
            auto const& op = op_mf.const_array(mfi);
            auto const& oldm = prev.const_array(mfi);
            auto const& newm = curr.array(mfi);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                if (cls(i,j,k) != 1 || oldm(i,j,k,2) != 0) {
                    return;
                }
                Real best = Real(0.0);
                int best_di = 0;
                int best_dj = 0;
                auto try_neighbor = [&] AMREX_GPU_DEVICE
                    (int oi, int oj, Real c) noexcept
                {
                    if (c <= best) { return; }
                    int const ni = i + oi;
                    int const nj = j + oj;
                    if (oldm(ni,nj,k,2) == 0) { return; }
                    int const mdi = oi + oldm(ni,nj,k,0);
                    int const mdj = oj + oldm(ni,nj,k,1);
                    if (amrex::Math::abs(mdi) > max_hops ||
                        amrex::Math::abs(mdj) > max_hops)
                    {
                        return;
                    }
                    if (cls(i+mdi,j+mdj,k) != 0) { return; }
                    best = c;
                    best_di = mdi;
                    best_dj = mdj;
                };
                try_neighbor(-1,  0, op(i,j,k,mlebndfvlap_eb_fvm_op_xm_comp));
                try_neighbor( 1,  0, op(i,j,k,mlebndfvlap_eb_fvm_op_xp_comp));
                try_neighbor( 0, -1, op(i,j,k,mlebndfvlap_eb_fvm_op_ym_comp));
                try_neighbor( 0,  1, op(i,j,k,mlebndfvlap_eb_fvm_op_yp_comp));
                if (best > Real(0.0)) {
                    newm(i,j,k,0) = best_di;
                    newm(i,j,k,1) = best_dj;
                    newm(i,j,k,2) = 1;
                }
            });
        }
        curr.FillBoundary(m_geom[amrlev][mglev].periodicity());
        iMultiFab::Copy(prev, curr, 0, 0, 3, 1);
        prev.FillBoundary(m_geom[amrlev][mglev].periodicity());
    }
    iMultiFab::Copy(master_mf, prev, 0, 0, 3, 1);
    master_mf.FillBoundary(m_geom[amrlev][mglev].periodicity());

    stats = summarizeEBFVMAggregationLevel(amrlev, mglev);
    if (!build_relation) {
        cls_ptr.reset();
        master_ptr.reset();
    }
#else
    amrex::ignore_unused(amrlev, mglev, build_relation);
#endif
    return stats;
}

void
MLEBNodeFVLaplacian::applyEBFVMAggregationBottomDotMask ()
{
#if (AMREX_SPACEDIM == 2)
    int const amrlev = 0;
    int const mglev = m_num_mg_levels[amrlev]-1;
    if (!isAggregatedBottom(amrlev, mglev)) { return; }

    auto const& cls_mf = *m_eb_fvm_agg_class[amrlev][mglev];
    auto const& cls_ma = cls_mf.const_arrays();
    auto const& dot_ma = m_bottom_dot_mask.arrays();
    amrex::ParallelFor(m_bottom_dot_mask,
    [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k) noexcept
    {
        if (cls_ma[box_no](i,j,k) != 0) {
            dot_ma[box_no](i,j,k) = Real(0.0);
        }
    });
#endif
}

void
MLEBNodeFVLaplacian::foldAggregatedLevel (int amrlev, int mglev, MultiFab& dst,
                                          MultiFab const& src) const
{
#if (AMREX_SPACEDIM == 2)
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(isAggregatedLevel(amrlev, mglev),
                                     "foldAggregatedLevel requires an aggregated level");
    AMREX_ASSERT(dst.boxArray() == src.boxArray());
    AMREX_ASSERT(dst.DistributionMap() == src.DistributionMap());
    int const ncomp = src.nComp();
    int const ng = m_eb_fvm_rz_aggregation_max_hops;
    MultiFab& sliver_inc = eb_fvm_rz_agg_scratch(
        m_eb_fvm_agg_fold_sliver_inc, amrlev, mglev,
        src.boxArray(), src.DistributionMap(), ncomp, IntVect(ng));
    sliver_inc.setVal(Real(0.0));

    iMultiFab const* cls_mf = m_eb_fvm_agg_class[amrlev][mglev].get();
    iMultiFab const* master_mf = m_eb_fvm_agg_master[amrlev][mglev].get();
    iMultiFab const* owner_mf = &eb_fvm_rz_agg_owner_scratch(
        m_eb_fvm_agg_owner_mask, amrlev, mglev,
        src.boxArray(), src.DistributionMap(), m_geom[amrlev][mglev]);
    std::unique_ptr<iMultiFab> cls_aligned;
    std::unique_ptr<iMultiFab> master_aligned;
    if (cls_mf->boxArray() != src.boxArray() ||
        cls_mf->DistributionMap() != src.DistributionMap())
    {
        cls_aligned = std::make_unique<iMultiFab>(src.boxArray(), src.DistributionMap(), 1, 1);
        master_aligned = std::make_unique<iMultiFab>(src.boxArray(), src.DistributionMap(), 3, 1);
        cls_aligned->setVal(-1);
        master_aligned->setVal(0);
        cls_aligned->ParallelCopy(*cls_mf, 0, 0, 1, IntVect(1), IntVect(1),
                                  m_geom[amrlev][mglev].periodicity());
        master_aligned->ParallelCopy(*master_mf, 0, 0, 3, IntVect(1), IntVect(1),
                                     m_geom[amrlev][mglev].periodicity());
        cls_mf = cls_aligned.get();
        master_mf = master_aligned.get();
    }
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(src, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& x = src.const_array(mfi);
        auto const& y = sliver_inc.array(mfi);
        auto const& cls = cls_mf->const_array(mfi);
        auto const& master = master_mf->const_array(mfi);
        auto const& owner = owner_mf->const_array(mfi);
        amrex::ParallelFor(bx, ncomp,
        [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            int const c = cls(i,j,k);
            if (c == 1 && owner(i,j,k) != 0 && master(i,j,k,2) != 0) {
                int const mi = i + master(i,j,k,0);
                int const mj = j + master(i,j,k,1);
                Gpu::Atomic::AddNoRet(&y(mi,mj,k,n), x(i,j,k,n));
            }
        });
    }
    sliver_inc.SumBoundary(0, ncomp, IntVect(ng), m_geom[amrlev][mglev].periodicity());

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& y = dst.array(mfi);
        auto const& x = src.const_array(mfi);
        auto const& inc = sliver_inc.const_array(mfi);
        auto const& cls = cls_mf->const_array(mfi);
        amrex::ParallelFor(bx, ncomp,
        [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            y(i,j,k,n) = (cls(i,j,k) == 0) ? (x(i,j,k,n) + inc(i,j,k,n)) : Real(0.0);
        });
    }
#else
    amrex::ignore_unused(amrlev, mglev, dst, src);
#endif
}

void
MLEBNodeFVLaplacian::foldAggregatedBottom (MultiFab& dst, MultiFab const& src) const
{
#if (AMREX_SPACEDIM == 2)
    int const amrlev = 0;
    int const mglev = m_num_mg_levels[amrlev]-1;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(isAggregatedBottom(amrlev, mglev),
                                     "foldAggregatedBottom requires an aggregated bottom level");
    foldAggregatedLevel(amrlev, mglev, dst, src);
#else
    amrex::ignore_unused(dst, src);
#endif
}

void
MLEBNodeFVLaplacian::expandAggregatedLevel (int amrlev, int mglev, MultiFab& dst,
                                            MultiFab const& src) const
{
#if (AMREX_SPACEDIM == 2)
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(isAggregatedLevel(amrlev, mglev),
                                     "expandAggregatedLevel requires an aggregated level");
    AMREX_ASSERT(dst.boxArray() == src.boxArray());
    AMREX_ASSERT(dst.DistributionMap() == src.DistributionMap());
    int const ncomp = src.nComp();
    dst.setVal(Real(0.0));
    dst.ParallelCopy(src, 0, 0, ncomp, src.nGrowVect(), dst.nGrowVect(),
                     m_geom[amrlev][mglev].periodicity());

    iMultiFab const* cls_mf = m_eb_fvm_agg_class[amrlev][mglev].get();
    iMultiFab const* master_mf = m_eb_fvm_agg_master[amrlev][mglev].get();
    std::unique_ptr<iMultiFab> cls_aligned;
    std::unique_ptr<iMultiFab> master_aligned;
    if (cls_mf->boxArray() != dst.boxArray() ||
        cls_mf->DistributionMap() != dst.DistributionMap())
    {
        cls_aligned = std::make_unique<iMultiFab>(dst.boxArray(), dst.DistributionMap(), 1, 1);
        master_aligned = std::make_unique<iMultiFab>(dst.boxArray(), dst.DistributionMap(), 3, 1);
        cls_aligned->setVal(-1);
        master_aligned->setVal(0);
        cls_aligned->ParallelCopy(*cls_mf, 0, 0, 1, IntVect(1), IntVect(1),
                                  m_geom[amrlev][mglev].periodicity());
        master_aligned->ParallelCopy(*master_mf, 0, 0, 3, IntVect(1), IntVect(1),
                                     m_geom[amrlev][mglev].periodicity());
        cls_mf = cls_aligned.get();
        master_mf = master_aligned.get();
    }
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& y = dst.array(mfi);
        auto const& cls = cls_mf->const_array(mfi);
        auto const& master = master_mf->const_array(mfi);
        amrex::ParallelFor(bx, ncomp,
        [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            int const c = cls(i,j,k);
            if (c == 1 && master(i,j,k,2) != 0) {
                int const mi = i + master(i,j,k,0);
                int const mj = j + master(i,j,k,1);
                y(i,j,k,n) = y(mi,mj,k,n);
            } else if (c != 0) {
                y(i,j,k,n) = Real(0.0);
            }
        });
    }
    dst.FillBoundary(m_geom[amrlev][mglev].periodicity());
#else
    amrex::ignore_unused(amrlev, mglev, dst, src);
#endif
}

void
MLEBNodeFVLaplacian::expandAggregatedBottom (MultiFab& dst, MultiFab const& src) const
{
#if (AMREX_SPACEDIM == 2)
    int const amrlev = 0;
    int const mglev = m_num_mg_levels[amrlev]-1;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(isAggregatedBottom(amrlev, mglev),
                                     "expandAggregatedBottom requires an aggregated bottom level");
    expandAggregatedLevel(amrlev, mglev, dst, src);
#else
    amrex::ignore_unused(dst, src);
#endif
}

Real
MLEBNodeFVLaplacian::dotAggregatedLevel (int amrlev, int mglev,
                                         MultiFab const& x, MultiFab const& y,
                                         bool local) const
{
    Real result = Real(0.0);
#if (AMREX_SPACEDIM == 2)
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(isAggregatedLevel(amrlev, mglev),
                                     "dotAggregatedLevel requires an aggregated level");
    AMREX_ASSERT(x.boxArray() == y.boxArray());
    AMREX_ASSERT(x.DistributionMap() == y.DistributionMap());

    iMultiFab const* cls_mf = m_eb_fvm_agg_class[amrlev][mglev].get();
    iMultiFab const* owner_mf = &eb_fvm_rz_agg_owner_scratch(
        m_eb_fvm_agg_owner_mask, amrlev, mglev,
        x.boxArray(), x.DistributionMap(), m_geom[amrlev][mglev]);
    std::unique_ptr<iMultiFab> cls_aligned;
    if (cls_mf->boxArray() != x.boxArray() ||
        cls_mf->DistributionMap() != x.DistributionMap())
    {
        cls_aligned = std::make_unique<iMultiFab>(x.boxArray(), x.DistributionMap(), 1, 1);
        cls_aligned->setVal(-1);
        cls_aligned->ParallelCopy(*cls_mf, 0, 0, 1, IntVect(1), IntVect(1),
                                  m_geom[amrlev][mglev].periodicity());
        cls_mf = cls_aligned.get();
    }

    int const ncomp = x.nComp();
    auto const& cls_ma = cls_mf->const_arrays();
    auto const& owner_ma = owner_mf->const_arrays();
    auto const& x_ma = x.const_arrays();
    auto const& y_ma = y.const_arrays();
    auto r = ParReduce(TypeList<ReduceOpSum>{}, TypeList<Real>{},
                       x, IntVect(0),
                       [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k) noexcept
                           -> GpuTuple<Real>
                       {
                           Real sum = Real(0.0);
                           if (owner_ma[box_no](i,j,k) != 0 &&
                               cls_ma[box_no](i,j,k) == 0)
                           {
                               for (int n = 0; n < ncomp; ++n) {
                                   sum += x_ma[box_no](i,j,k,n) * y_ma[box_no](i,j,k,n);
                               }
                           }
                           return {sum};
                       });
    result = r;
    if (!local) {
        ParallelAllReduce::Sum(result, ParallelContext::CommunicatorSub());
    }
#else
    amrex::ignore_unused(amrlev, mglev, x, y, local);
#endif
    return result;
}

void
MLEBNodeFVLaplacian::expandGalerkinTailBottom (MultiFab& dst, MultiFab const& src) const
{
#if (AMREX_SPACEDIM == 2)
    int const amrlev = 0;
    int const mglev = m_num_mg_levels[amrlev]-1;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(isGalerkinTailBottom(amrlev, mglev),
                                     "expandGalerkinTailBottom requires a Galerkin tail bottom");
    if (m_eb_fvm_tail_dense_cache.valid) {
        expandGalerkinTailDenseBottom(dst, src);
        return;
    }
    if (m_eb_fvm_tail_sparse_cache.valid) {
        expandGalerkinTailSparseBottom(dst, src);
        return;
    }

    AMREX_ASSERT(dst.boxArray() == src.boxArray());
    AMREX_ASSERT(dst.DistributionMap() == src.DistributionMap());
    int const ncomp = src.nComp();
    dst.setVal(Real(0.0));

    iMultiFab const* cls_mf = m_eb_fvm_tail_class.get();
    iMultiFab const* master_mf = m_eb_fvm_tail_master.get();
    std::unique_ptr<iMultiFab> cls_aligned;
    std::unique_ptr<iMultiFab> master_aligned;
    if (cls_mf->boxArray() != dst.boxArray() ||
        cls_mf->DistributionMap() != dst.DistributionMap())
    {
        cls_aligned = std::make_unique<iMultiFab>(dst.boxArray(), dst.DistributionMap(), 1, 0);
        master_aligned = std::make_unique<iMultiFab>(dst.boxArray(), dst.DistributionMap(), 3, 0);
        cls_aligned->setVal(-1);
        master_aligned->setVal(0);
        cls_aligned->ParallelCopy(*cls_mf, 0, 0, 1, IntVect(0), IntVect(0),
                                  m_geom[amrlev][mglev].periodicity());
        master_aligned->ParallelCopy(*master_mf, 0, 0, 3, IntVect(0), IntVect(0),
                                     m_geom[amrlev][mglev].periodicity());
        cls_mf = cls_aligned.get();
        master_mf = master_aligned.get();
    }
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& y = dst.array(mfi);
        auto const& x = src.const_array(mfi);
        auto const& cls = cls_mf->const_array(mfi);
        auto const& master = master_mf->const_array(mfi);
        amrex::ParallelFor(bx, ncomp,
        [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            int const c = cls(i,j,k);
            if (c == 0) {
                y(i,j,k,n) = x(i,j,k,n);
            } else if (c == 1 && master(i,j,k,2) != 0) {
                int const mi = i + master(i,j,k,0);
                int const mj = j + master(i,j,k,1);
                y(i,j,k,n) = x(mi,mj,k,n);
            } else {
                y(i,j,k,n) = Real(0.0);
            }
        });
    }
    dst.FillBoundary(m_geom[amrlev][mglev].periodicity());
    nodalSync(amrlev, mglev, dst);
#else
    amrex::ignore_unused(dst, src);
#endif
}

void
MLEBNodeFVLaplacian::expandGalerkinTailDenseBottom (MultiFab& dst,
                                                    MultiFab const& src) const
{
#if defined(AMREX_USE_CUDA)
    amrex::ignore_unused(dst, src);
    amrex::Abort("Galerkin tail dense bottom is not available in CUDA builds");
#elif (AMREX_SPACEDIM == 2)
    auto& cache = m_eb_fvm_tail_dense_cache;
    int const amrlev = 0;
    int const mglev = m_num_mg_levels[amrlev]-1;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(cache.valid,
                                     "Galerkin tail dense cache is not valid");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(src.nComp() == 1 && dst.nComp() == 1,
                                     "Galerkin tail dense backend supports one component");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_eb_fvm_tail_index != nullptr &&
                                     m_eb_fvm_tail_owner_mask != nullptr,
                                     "Galerkin tail dense backend missing index/owner mask");
    dst.setVal(Real(0.0));
    Gpu::fillAsync(cache.d_xc.begin(), cache.d_xc.end(),
                   [] AMREX_GPU_DEVICE (Real& v, Long) noexcept { v = Real(0.0); });
    Gpu::fillAsync(cache.d_ef.begin(), cache.d_ef.end(),
                   [] AMREX_GPU_DEVICE (Real& v, Long) noexcept { v = Real(0.0); });

    Real* AMREX_RESTRICT xc = cache.d_xc.data();
    Real* AMREX_RESTRICT ef = cache.d_ef.data();
    Real const* AMREX_RESTRICT gf = cache.d_gf.data();
    Real const* AMREX_RESTRICT h = cache.d_h.data();
    Long const nf = cache.nf;
    Long const nc = cache.nc;
    Real const damping = m_eb_fvm_rz_galerkin_tail_damping;
    iMultiFab const* idx_mf = m_eb_fvm_tail_index.get();
    iMultiFab const* owner_mf = m_eb_fvm_tail_owner_mask.get();
    iMultiFab const* cls_mf = m_eb_fvm_tail_class.get();
    std::unique_ptr<iMultiFab> idx_aligned;
    std::unique_ptr<iMultiFab> owner_aligned;
    std::unique_ptr<iMultiFab> cls_aligned;
    if (eb_fvm_tail_needs_aligned_imf(*idx_mf, src)) {
        idx_aligned = eb_fvm_tail_make_aligned_imf(
            *idx_mf, src, -1, m_geom[amrlev][mglev].periodicity());
        idx_mf = idx_aligned.get();
    }
    if (eb_fvm_tail_needs_aligned_imf(*owner_mf, src)) {
        owner_aligned = eb_fvm_tail_make_aligned_imf(
            *owner_mf, src, 0, m_geom[amrlev][mglev].periodicity());
        owner_mf = owner_aligned.get();
    }
    auto const& idx_ma = idx_mf->const_arrays();
    auto const& owner_ma = owner_mf->const_arrays();
    auto const& cls_ma = m_eb_fvm_tail_class->const_arrays();
    auto const& src_ma = src.const_arrays();
    amrex::ParallelFor(src, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
    {
        int const c = idx_ma[b](i,j,k,1);
        if (c >= 0 && cls_ma[b](i,j,k) == 0 && owner_ma[b](i,j,k) != 0) {
            xc[c] = src_ma[b](i,j,k);
        }
    });
    amrex::ParallelFor(nf, [=] AMREX_GPU_DEVICE (Long f) noexcept
    {
        Real v = gf[f];
        for (Long c = 0; c < nc; ++c) {
            v += h[f*nc+c] * xc[c];
        }
        ef[f] = damping * v;
    });
    auto const& dst_ma = dst.arrays();
    amrex::ParallelFor(dst, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
    {
        int const f = idx_ma[b](i,j,k,0);
        int const c = idx_ma[b](i,j,k,1);
        if (c >= 0) {
            dst_ma[b](i,j,k) = damping * xc[c];
        } else if (f >= 0) {
            dst_ma[b](i,j,k) = ef[f];
        } else {
            dst_ma[b](i,j,k) = Real(0.0);
        }
    });
    dst.FillBoundary(m_geom[amrlev][mglev].periodicity());
    nodalSync(amrlev, mglev, dst);
#else
    amrex::ignore_unused(dst, src);
#endif
}

void
MLEBNodeFVLaplacian::expandGalerkinTailSparseBottom (MultiFab& dst,
                                                     MultiFab const& src) const
{
#if (AMREX_SPACEDIM == 2)
    auto& cache = m_eb_fvm_tail_sparse_cache;
    int const amrlev = 0;
    int const mglev = m_num_mg_levels[amrlev]-1;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(cache.valid,
                                     "Galerkin tail sparse cache is not valid");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(src.nComp() == 1 && dst.nComp() == 1,
                                     "Galerkin tail sparse backend supports one component");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_eb_fvm_tail_index != nullptr &&
                                     m_eb_fvm_tail_owner_mask != nullptr,
                                     "Galerkin tail sparse backend missing index/owner mask");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(dst.boxArray() == src.boxArray() &&
                                     dst.DistributionMap() == src.DistributionMap(),
                                     "Galerkin tail sparse expand expects matching source/destination layout");

    ++cache.diagnostic_expand_calls;
    if (m_eb_fvm_rz_galerkin_tail_verbose > 1 &&
        cache.diagnostic_expand_calls <= 8)
    {
        amrex::Print() << "eb_fvm_rz_galerkin_tail_diag: event=expand_sparse"
                       << ", call=" << cache.diagnostic_expand_calls
                       << ", nc=" << cache.nc
                       << ", nf=" << cache.nf
                       << "\n";
    }

    dst.setVal(Real(0.0));
    Gpu::fillAsync(cache.d_xc.begin(), cache.d_xc.end(),
                   [] AMREX_GPU_DEVICE (Real& v, Long) noexcept { v = Real(0.0); });
    Gpu::fillAsync(cache.d_ef.begin(), cache.d_ef.end(),
                   [] AMREX_GPU_DEVICE (Real& v, Long) noexcept { v = Real(0.0); });

    Real* AMREX_RESTRICT xc = cache.d_xc.data();
    Real* AMREX_RESTRICT ef = cache.d_ef.data();
    Real const* AMREX_RESTRICT gf = cache.d_gf.data();
    Long const* AMREX_RESTRICT hoff = cache.h_rows.d_offsets.data();
    Long const* AMREX_RESTRICT hcol = cache.h_rows.d_cols.data();
    Real const* AMREX_RESTRICT hval = cache.h_rows.d_vals.data();
    Long const nf = cache.nf;
    Long const nc = cache.nc;
    Real const damping = m_eb_fvm_rz_galerkin_tail_damping;
    iMultiFab const* idx_mf = m_eb_fvm_tail_index.get();
    iMultiFab const* owner_mf = m_eb_fvm_tail_owner_mask.get();
    iMultiFab const* cls_mf = m_eb_fvm_tail_class.get();
    std::unique_ptr<iMultiFab> idx_aligned;
    std::unique_ptr<iMultiFab> owner_aligned;
    std::unique_ptr<iMultiFab> cls_aligned;
    if (eb_fvm_tail_needs_aligned_imf(*idx_mf, src)) {
        idx_aligned = eb_fvm_tail_make_aligned_imf(
            *idx_mf, src, -1, m_geom[amrlev][mglev].periodicity());
        idx_mf = idx_aligned.get();
    }
    if (eb_fvm_tail_needs_aligned_imf(*owner_mf, src)) {
        owner_aligned = eb_fvm_tail_make_aligned_imf(
            *owner_mf, src, 0, m_geom[amrlev][mglev].periodicity());
        owner_mf = owner_aligned.get();
    }
    if (eb_fvm_tail_needs_aligned_imf(*cls_mf, src)) {
        cls_aligned = eb_fvm_tail_make_aligned_imf(
            *cls_mf, src, -1, m_geom[amrlev][mglev].periodicity());
        cls_mf = cls_aligned.get();
    }
    auto const& idx_ma = idx_mf->const_arrays();
    auto const& owner_ma = owner_mf->const_arrays();
    auto const& cls_ma = cls_mf->const_arrays();
    auto const& src_ma = src.const_arrays();
    amrex::ParallelFor(src, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
    {
        int const c = idx_ma[b](i,j,k,1);
        if (c >= 0 && cls_ma[b](i,j,k) == 0 && owner_ma[b](i,j,k) != 0) {
            xc[c] = src_ma[b](i,j,k);
        }
    });
    Vector<Real> xc_host(static_cast<std::size_t>(nc), Real(0.0));
    Gpu::copy(Gpu::deviceToHost, cache.d_xc.begin(), cache.d_xc.end(),
              xc_host.begin());
    Gpu::streamSynchronize();
    if (!xc_host.empty()) {
        ParallelDescriptor::ReduceRealSum(xc_host.data(),
                                          static_cast<int>(xc_host.size()));
    }
    Gpu::copy(Gpu::hostToDevice, xc_host.begin(), xc_host.end(),
              cache.d_xc.begin());
    amrex::ParallelFor(nf, [=] AMREX_GPU_DEVICE (Long f) noexcept
    {
        Real v = gf[f];
        for (Long p = hoff[f]; p < hoff[f+1]; ++p) {
            v += hval[p] * xc[hcol[p]];
        }
        ef[f] = damping * v;
    });
    auto const& dst_ma = dst.arrays();
    amrex::ParallelFor(dst, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
    {
        int const f = idx_ma[b](i,j,k,0);
        int const c = idx_ma[b](i,j,k,1);
        if (c >= 0) {
            dst_ma[b](i,j,k) = damping * xc[c];
        } else if (f >= 0) {
            dst_ma[b](i,j,k) = ef[f];
        } else {
            dst_ma[b](i,j,k) = Real(0.0);
        }
    });
    dst.FillBoundary(m_geom[amrlev][mglev].periodicity());
    nodalSync(amrlev, mglev, dst);
#else
    amrex::ignore_unused(dst, src);
#endif
}

void
MLEBNodeFVLaplacian::foldGalerkinTailBottom (MultiFab& dst, MultiFab const& src) const
{
#if (AMREX_SPACEDIM == 2)
    int const amrlev = 0;
    int const mglev = m_num_mg_levels[amrlev]-1;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(isGalerkinTailBottom(amrlev, mglev),
                                     "foldGalerkinTailBottom requires a Galerkin tail bottom");
    if (m_eb_fvm_tail_dense_cache.valid) {
        foldGalerkinTailDenseBottom(dst, src);
        return;
    }
    if (m_eb_fvm_tail_sparse_cache.valid) {
        foldGalerkinTailSparseBottom(dst, src);
        return;
    }

    AMREX_ASSERT(dst.boxArray() == src.boxArray());
    AMREX_ASSERT(dst.DistributionMap() == src.DistributionMap());
    int const ncomp = src.nComp();

    if (m_eb_fvm_tail_fold_inc == nullptr ||
        m_eb_fvm_tail_fold_inc->boxArray() != src.boxArray() ||
        m_eb_fvm_tail_fold_inc->DistributionMap() != src.DistributionMap() ||
        m_eb_fvm_tail_fold_inc->nComp() != ncomp)
    {
        m_eb_fvm_tail_fold_inc = std::make_unique<MultiFab>(
            src.boxArray(), src.DistributionMap(), ncomp, IntVect(0));
    }
    MultiFab& inc = *m_eb_fvm_tail_fold_inc;
    inc.setVal(Real(0.0));

    iMultiFab const* cls_mf = m_eb_fvm_tail_class.get();
    iMultiFab const* master_mf = m_eb_fvm_tail_master.get();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_eb_fvm_tail_level_weight_mask != nullptr,
                                     "Galerkin tail fold requires level weight mask");
    MultiFab const* weight_mf = m_eb_fvm_tail_level_weight_mask.get();
    std::unique_ptr<iMultiFab> cls_aligned;
    std::unique_ptr<iMultiFab> master_aligned;
    std::unique_ptr<MultiFab> weight_aligned;
    if (cls_mf->boxArray() != src.boxArray() ||
        cls_mf->DistributionMap() != src.DistributionMap())
    {
        cls_aligned = std::make_unique<iMultiFab>(src.boxArray(), src.DistributionMap(), 1, 0);
        master_aligned = std::make_unique<iMultiFab>(src.boxArray(), src.DistributionMap(), 3, 0);
        weight_aligned = std::make_unique<MultiFab>(
            src.boxArray(), src.DistributionMap(), 1, 0);
        cls_aligned->setVal(-1);
        master_aligned->setVal(0);
        weight_aligned->setVal(Real(0.0));
        cls_aligned->ParallelCopy(*cls_mf, 0, 0, 1, IntVect(0), IntVect(0),
                                  m_geom[amrlev][mglev].periodicity());
        master_aligned->ParallelCopy(*master_mf, 0, 0, 3, IntVect(0), IntVect(0),
                                     m_geom[amrlev][mglev].periodicity());
        weight_aligned->ParallelCopy(*weight_mf, 0, 0, 1, IntVect(0), IntVect(0),
                                     m_geom[amrlev][mglev].periodicity());
        cls_mf = cls_aligned.get();
        master_mf = master_aligned.get();
        weight_mf = weight_aligned.get();
    }
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(src, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& x = src.const_array(mfi);
        auto const& y = inc.array(mfi);
        auto const& cls = cls_mf->const_array(mfi);
        auto const& master = master_mf->const_array(mfi);
        auto const& weight = weight_mf->const_array(mfi);
        amrex::ParallelFor(bx, ncomp,
        [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            int const c = cls(i,j,k);
            Real const w = weight(i,j,k);
            if (c >= 0 && c != 2 && w > Real(0.0) && master(i,j,k,2) != 0) {
                int const mi = i + master(i,j,k,0);
                int const mj = j + master(i,j,k,1);
                Gpu::Atomic::AddNoRet(&y(mi,mj,k,n), w*x(i,j,k,n));
            }
        });
    }

#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(dst, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& y = dst.array(mfi);
        auto const& x = inc.const_array(mfi);
        auto const& cls = cls_mf->const_array(mfi);
        amrex::ParallelFor(bx, ncomp,
        [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            y(i,j,k,n) = (cls(i,j,k) == 0) ? x(i,j,k,n) : Real(0.0);
        });
    }
#else
    amrex::ignore_unused(dst, src);
#endif
}

void
MLEBNodeFVLaplacian::foldGalerkinTailDenseBottom (MultiFab& dst,
                                                  MultiFab const& src) const
{
#if defined(AMREX_USE_CUDA)
    amrex::ignore_unused(dst, src);
    amrex::Abort("Galerkin tail dense bottom is not available in CUDA builds");
#elif (AMREX_SPACEDIM == 2)
    auto& cache = m_eb_fvm_tail_dense_cache;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(cache.valid,
                                     "Galerkin tail dense cache is not valid");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(src.nComp() == 1 && dst.nComp() == 1,
                                     "Galerkin tail dense backend supports one component");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_eb_fvm_tail_index != nullptr &&
                                     m_eb_fvm_tail_owner_mask != nullptr,
                                     "Galerkin tail dense backend missing index/owner mask");

    Gpu::fillAsync(cache.d_rf.begin(), cache.d_rf.end(),
                   [] AMREX_GPU_DEVICE (Real& v, Long) noexcept { v = Real(0.0); });
    Gpu::fillAsync(cache.d_rc.begin(), cache.d_rc.end(),
                   [] AMREX_GPU_DEVICE (Real& v, Long) noexcept { v = Real(0.0); });
    Real* AMREX_RESTRICT rf_d = cache.d_rf.data();
    Real* AMREX_RESTRICT rc_d = cache.d_rc.data();
    int const amrlev = 0;
    int const mglev = m_num_mg_levels[amrlev]-1;
    iMultiFab const* idx_mf = m_eb_fvm_tail_index.get();
    iMultiFab const* owner_mf = m_eb_fvm_tail_owner_mask.get();
    iMultiFab const* cls_mf = m_eb_fvm_tail_class.get();
    std::unique_ptr<iMultiFab> idx_aligned;
    std::unique_ptr<iMultiFab> owner_aligned;
    std::unique_ptr<iMultiFab> cls_aligned;
    if (eb_fvm_tail_needs_aligned_imf(*idx_mf, src)) {
        idx_aligned = eb_fvm_tail_make_aligned_imf(
            *idx_mf, src, -1, m_geom[amrlev][mglev].periodicity());
        idx_mf = idx_aligned.get();
    }
    if (eb_fvm_tail_needs_aligned_imf(*owner_mf, src)) {
        owner_aligned = eb_fvm_tail_make_aligned_imf(
            *owner_mf, src, 0, m_geom[amrlev][mglev].periodicity());
        owner_mf = owner_aligned.get();
    }
    auto const& idx_ma = idx_mf->const_arrays();
    auto const& owner_ma = owner_mf->const_arrays();
    auto const& cls_ma = m_eb_fvm_tail_class->const_arrays();
    auto const& src_ma = src.const_arrays();
    amrex::ParallelFor(src, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
    {
        if (owner_ma[b](i,j,k) == 0) { return; }
        int const f = idx_ma[b](i,j,k,0);
        int const c = idx_ma[b](i,j,k,1);
        if (f >= 0) {
            rf_d[f] = src_ma[b](i,j,k);
        } else if (c >= 0) {
            Gpu::Atomic::AddNoRet(&rc_d[c], src_ma[b](i,j,k));
        }
    });
    Gpu::streamSynchronize();

    Vector<Real> rf(static_cast<std::size_t>(cache.nf), Real(0.0));
    Vector<Real> rc(static_cast<std::size_t>(cache.nc), Real(0.0));
    Gpu::copy(Gpu::deviceToHost, cache.d_rf.begin(), cache.d_rf.end(), rf.begin());
    Gpu::copy(Gpu::deviceToHost, cache.d_rc.begin(), cache.d_rc.end(), rc.begin());
    Gpu::streamSynchronize();
    if (!rf.empty()) {
        ParallelDescriptor::ReduceRealSum(rf.data(), static_cast<int>(rf.size()));
    }
    if (!rc.empty()) {
        ParallelDescriptor::ReduceRealSum(rc.data(), static_cast<int>(rc.size()));
    }

    Vector<Real> gf = rf;
    bool const solved =
        eb_fvm_tail_dense_lu_solve(cache.aff_lu, cache.aff_pivots, gf, cache.nf);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(solved,
                                     "Galerkin tail A_FF solve failed during RHS projection");

    Vector<Real> affg(static_cast<std::size_t>(cache.nf), Real(0.0));
    for (Long i = 0; i < cache.nf; ++i) {
        for (Long j = 0; j < cache.nf; ++j) {
            affg[static_cast<std::size_t>(i)] +=
                cache.aff[static_cast<std::size_t>(i*cache.nf+j)] *
                gf[static_cast<std::size_t>(j)];
        }
    }
    Vector<Real> rhs_c = rc;
    for (Long c = 0; c < cache.nc; ++c) {
        for (Long i = 0; i < cache.nf; ++i) {
            rhs_c[static_cast<std::size_t>(c)] -=
                cache.acf[static_cast<std::size_t>(c*cache.nf+i)] *
                gf[static_cast<std::size_t>(i)];
        }
        for (Long i = 0; i < cache.nf; ++i) {
            rhs_c[static_cast<std::size_t>(c)] +=
                cache.h[static_cast<std::size_t>(i*cache.nc+c)] *
                (rf[static_cast<std::size_t>(i)] -
                 affg[static_cast<std::size_t>(i)]);
        }
    }

    Gpu::copy(Gpu::hostToDevice, gf.begin(), gf.end(), cache.d_gf.begin());
    Gpu::copy(Gpu::hostToDevice, rhs_c.begin(), rhs_c.end(), cache.d_yc.begin());
    dst.setVal(Real(0.0));
    Real const* AMREX_RESTRICT rhs_d = cache.d_yc.data();
    auto const& dst_ma = dst.arrays();
    amrex::ParallelFor(dst, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
    {
        int const c = idx_ma[b](i,j,k,1);
        dst_ma[b](i,j,k) = (c >= 0) ? rhs_d[c] : Real(0.0);
    });
    Gpu::streamSynchronize();
#else
    amrex::ignore_unused(dst, src);
#endif
}

void
MLEBNodeFVLaplacian::foldGalerkinTailSparseBottom (MultiFab& dst,
                                                   MultiFab const& src) const
{
#if (AMREX_SPACEDIM == 2)
    auto& cache = m_eb_fvm_tail_sparse_cache;
    int const amrlev = 0;
    int const mglev = m_num_mg_levels[amrlev]-1;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(cache.valid,
                                     "Galerkin tail sparse cache is not valid");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(src.nComp() == 1 && dst.nComp() == 1,
                                     "Galerkin tail sparse backend supports one component");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_eb_fvm_tail_index != nullptr &&
                                     m_eb_fvm_tail_owner_mask != nullptr,
                                     "Galerkin tail sparse backend missing index/owner mask");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_eb_fvm_tail_level_weight_mask != nullptr,
                                     "Galerkin tail sparse fold requires level weight mask");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(dst.boxArray() == src.boxArray() &&
                                     dst.DistributionMap() == src.DistributionMap(),
                                     "Galerkin tail sparse fold expects matching source/destination layout");

    ++cache.diagnostic_fold_calls;
    if (m_eb_fvm_rz_galerkin_tail_verbose > 1 &&
        cache.diagnostic_fold_calls <= 8)
    {
        amrex::Print() << "eb_fvm_rz_galerkin_tail_diag: event=fold_sparse"
                       << ", call=" << cache.diagnostic_fold_calls
                       << ", nc=" << cache.nc
                       << ", nf=" << cache.nf
                       << "\n";
    }

    auto csr_apply_host = [] (EBFVMGalerkinTailCSR const& a,
                              Vector<Real> const& x)
    {
        Vector<Real> y(static_cast<std::size_t>(a.nrow()), Real(0.0));
        for (Long r = 0; r < a.nrow(); ++r) {
            Real v = Real(0.0);
            for (Long p = a.offsets[static_cast<std::size_t>(r)];
                 p < a.offsets[static_cast<std::size_t>(r+1)]; ++p)
            {
                Long const c = a.cols[static_cast<std::size_t>(p)];
                if (c >= 0 && c < static_cast<Long>(x.size())) {
                    v += a.vals[static_cast<std::size_t>(p)] *
                         x[static_cast<std::size_t>(c)];
                }
            }
            y[static_cast<std::size_t>(r)] = v;
        }
        return y;
    };

    Gpu::fillAsync(cache.d_rf.begin(), cache.d_rf.end(),
                   [] AMREX_GPU_DEVICE (Real& v, Long) noexcept { v = Real(0.0); });
    Gpu::fillAsync(cache.d_rc.begin(), cache.d_rc.end(),
                   [] AMREX_GPU_DEVICE (Real& v, Long) noexcept { v = Real(0.0); });
    Real* AMREX_RESTRICT rf_d = cache.d_rf.data();
    Real* AMREX_RESTRICT rc_d = cache.d_rc.data();
    iMultiFab const* idx_mf = m_eb_fvm_tail_index.get();
    iMultiFab const* owner_mf = m_eb_fvm_tail_owner_mask.get();
    iMultiFab const* cls_mf = m_eb_fvm_tail_class.get();
    MultiFab const* weight_mf = m_eb_fvm_tail_level_weight_mask.get();
    std::unique_ptr<iMultiFab> idx_aligned;
    std::unique_ptr<iMultiFab> owner_aligned;
    std::unique_ptr<iMultiFab> cls_aligned;
    std::unique_ptr<MultiFab> weight_aligned;
    if (eb_fvm_tail_needs_aligned_imf(*idx_mf, src)) {
        idx_aligned = eb_fvm_tail_make_aligned_imf(
            *idx_mf, src, -1, m_geom[amrlev][mglev].periodicity());
        idx_mf = idx_aligned.get();
    }
    if (eb_fvm_tail_needs_aligned_imf(*owner_mf, src)) {
        owner_aligned = eb_fvm_tail_make_aligned_imf(
            *owner_mf, src, 0, m_geom[amrlev][mglev].periodicity());
        owner_mf = owner_aligned.get();
    }
    if (eb_fvm_tail_needs_aligned_imf(*cls_mf, src)) {
        cls_aligned = eb_fvm_tail_make_aligned_imf(
            *cls_mf, src, -1, m_geom[amrlev][mglev].periodicity());
        cls_mf = cls_aligned.get();
    }
    if (weight_mf->boxArray() != src.boxArray() ||
        weight_mf->DistributionMap() != src.DistributionMap())
    {
        weight_aligned = std::make_unique<MultiFab>(
            src.boxArray(), src.DistributionMap(), 1, 0);
        weight_aligned->setVal(Real(0.0));
        weight_aligned->ParallelCopy(*weight_mf, 0, 0, 1, IntVect(0), IntVect(0),
                                     m_geom[amrlev][mglev].periodicity());
        weight_mf = weight_aligned.get();
    }
    auto const& idx_ma = idx_mf->const_arrays();
    auto const& owner_ma = owner_mf->const_arrays();
    auto const& cls_ma = cls_mf->const_arrays();
    auto const& weight_ma = weight_mf->const_arrays();
    auto const& src_ma = src.const_arrays();
    int const restriction_mode = m_eb_fvm_rz_galerkin_tail_restriction_mode;
    amrex::ParallelFor(src, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
    {
        if (owner_ma[b](i,j,k) == 0) { return; }
        int const cls = cls_ma[b](i,j,k);
        Real const w = (restriction_mode == 0) ? weight_ma[b](i,j,k) : Real(1.0);
        if (w <= Real(0.0)) { return; }
        int const f = idx_ma[b](i,j,k,0);
        int const c = idx_ma[b](i,j,k,1);
        if (f >= 0) {
            rf_d[f] = w*src_ma[b](i,j,k);
        } else if (c >= 0 && restriction_mode == 0) {
            Gpu::Atomic::AddNoRet(&rc_d[c], w*src_ma[b](i,j,k));
        } else if (c >= 0 && cls == 0) {
            rc_d[c] = src_ma[b](i,j,k);
        }
    });
    Vector<Real> rf(static_cast<std::size_t>(cache.nf), Real(0.0));
    Vector<Real> rc(static_cast<std::size_t>(cache.nc), Real(0.0));
    Gpu::copy(Gpu::deviceToHost, cache.d_rf.begin(), cache.d_rf.end(), rf.begin());
    Gpu::copy(Gpu::deviceToHost, cache.d_rc.begin(), cache.d_rc.end(), rc.begin());
    Gpu::streamSynchronize();

    Vector<Real> gf = rf;
    bool const solved =
        eb_fvm_tail_dense_lu_solve(cache.aff_lu, cache.aff_pivots, gf, cache.nf);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(solved,
                                     "Galerkin tail sparse A_FF solve failed during RHS projection");

    Vector<Real> affg = csr_apply_host(cache.aff, gf);
    Vector<Real> acfg = csr_apply_host(cache.acf, gf);
    Vector<Real> rhs_f = rf;
    for (Long i = 0; i < cache.nf; ++i) {
        rhs_f[static_cast<std::size_t>(i)] -= affg[static_cast<std::size_t>(i)];
    }
    Vector<Real> htrhs = csr_apply_host(cache.h_cols, rhs_f);
    Vector<Real> rhs_c = rc;
    for (Long c = 0; c < cache.nc; ++c) {
        rhs_c[static_cast<std::size_t>(c)] -= acfg[static_cast<std::size_t>(c)];
        rhs_c[static_cast<std::size_t>(c)] += htrhs[static_cast<std::size_t>(c)];
    }

    Gpu::copy(Gpu::hostToDevice, gf.begin(), gf.end(), cache.d_gf.begin());
    Gpu::copy(Gpu::hostToDevice, rhs_c.begin(), rhs_c.end(), cache.d_yc.begin());
    dst.setVal(Real(0.0));
    Real const* AMREX_RESTRICT rhs_d = cache.d_yc.data();
    auto const& dst_ma = dst.arrays();
    amrex::ParallelFor(dst, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
    {
        int const c = idx_ma[b](i,j,k,1);
        dst_ma[b](i,j,k) = (c >= 0 && cls_ma[b](i,j,k) == 0)
            ? rhs_d[c] : Real(0.0);
    });
    Gpu::streamSynchronize();
#else
    amrex::ignore_unused(dst, src);
#endif
}

void
MLEBNodeFVLaplacian::maskGalerkinTailBottom (MultiFab& mf) const
{
#if (AMREX_SPACEDIM == 2)
    int const amrlev = 0;
    int const mglev = m_num_mg_levels[amrlev]-1;
    if (!isGalerkinTailBottom(amrlev, mglev)) { return; }
    int const ncomp = mf.nComp();
    iMultiFab const* cls_mf = m_eb_fvm_tail_class.get();
    std::unique_ptr<iMultiFab> cls_aligned;
    if (cls_mf->boxArray() != mf.boxArray() ||
        cls_mf->DistributionMap() != mf.DistributionMap())
    {
        cls_aligned = std::make_unique<iMultiFab>(mf.boxArray(), mf.DistributionMap(), 1, 0);
        cls_aligned->setVal(-1);
        cls_aligned->ParallelCopy(*cls_mf, 0, 0, 1, IntVect(0), IntVect(0),
                                  m_geom[amrlev][mglev].periodicity());
        cls_mf = cls_aligned.get();
    }
    auto const& cls_ma = cls_mf->const_arrays();
    auto const& mf_ma = mf.arrays();
    amrex::ParallelFor(mf,
    [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k) noexcept
    {
        if (cls_ma[box_no](i,j,k) != 0) {
            for (int n = 0; n < ncomp; ++n) {
                mf_ma[box_no](i,j,k,n) = Real(0.0);
            }
        }
    });
#else
    amrex::ignore_unused(mf);
#endif
}

Real
MLEBNodeFVLaplacian::dotGalerkinTailExpandedBottom (MultiFab const& x,
                                                    MultiFab const& y,
                                                    bool local) const
{
    Real result = Real(0.0);
#if (AMREX_SPACEDIM == 2)
    int const amrlev = 0;
    int const mglev = m_num_mg_levels[amrlev]-1;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(isGalerkinTailBottom(amrlev, mglev),
                                     "dotGalerkinTailExpandedBottom requires a Galerkin tail bottom");
    AMREX_ASSERT(x.boxArray() == y.boxArray());
    AMREX_ASSERT(x.DistributionMap() == y.DistributionMap());
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_eb_fvm_tail_level_weight_mask != nullptr,
                                     "Galerkin tail expanded dot requires level weight mask");
    int const ncomp = x.nComp();
    iMultiFab const* cls_mf = m_eb_fvm_tail_class.get();
    MultiFab const* weight_mf = m_eb_fvm_tail_level_weight_mask.get();
    std::unique_ptr<iMultiFab> cls_aligned;
    std::unique_ptr<MultiFab> weight_aligned;
    if (cls_mf->boxArray() != x.boxArray() ||
        cls_mf->DistributionMap() != x.DistributionMap())
    {
        cls_aligned = std::make_unique<iMultiFab>(x.boxArray(), x.DistributionMap(), 1, 0);
        weight_aligned = std::make_unique<MultiFab>(x.boxArray(), x.DistributionMap(), 1, 0);
        cls_aligned->setVal(-1);
        weight_aligned->setVal(Real(0.0));
        cls_aligned->ParallelCopy(*cls_mf, 0, 0, 1, IntVect(0), IntVect(0),
                                  m_geom[amrlev][mglev].periodicity());
        weight_aligned->ParallelCopy(*weight_mf, 0, 0, 1, IntVect(0), IntVect(0),
                                     m_geom[amrlev][mglev].periodicity());
        cls_mf = cls_aligned.get();
        weight_mf = weight_aligned.get();
    }
    auto const& cls_ma = cls_mf->const_arrays();
    auto const& weight_ma = weight_mf->const_arrays();
    auto const& x_ma = x.const_arrays();
    auto const& y_ma = y.const_arrays();
    auto r = ParReduce(TypeList<ReduceOpSum>{}, TypeList<Real>{},
                       x, IntVect(0),
                       [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k) noexcept
                           -> GpuTuple<Real>
                       {
                           Real sum = Real(0.0);
                           int const c = cls_ma[box_no](i,j,k);
                           Real const w = weight_ma[box_no](i,j,k);
                           if (w > Real(0.0) && c >= 0 && c != 2) {
                               for (int n = 0; n < ncomp; ++n) {
                                   sum += w * x_ma[box_no](i,j,k,n) * y_ma[box_no](i,j,k,n);
                               }
                           }
                           return {sum};
                       });
    result = r;
    if (!local) {
        ParallelAllReduce::Sum(result, ParallelContext::CommunicatorSub());
    }
#else
    amrex::ignore_unused(x, y, local);
#endif
    return result;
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
    m_eb_fvm_agg_class.resize(this->m_num_amr_levels);
    m_eb_fvm_agg_master.resize(this->m_num_amr_levels);
    for (int ilev = 0; ilev < this->m_num_amr_levels; ++ilev) {
        m_eb_bc_cc[ilev].resize(this->m_num_mg_levels[ilev]);
        m_eb_bc_user_provided[ilev].resize(this->m_num_mg_levels[ilev], 0);
        m_eb_flux_records[ilev].resize(this->m_num_mg_levels[ilev]);
        m_eb_flux_geom_records[ilev].resize(this->m_num_mg_levels[ilev]);
        m_eb_fvm_op_records[ilev].resize(this->m_num_mg_levels[ilev]);
        m_eb_node_geom[ilev].resize(this->m_num_mg_levels[ilev]);
        m_eb_node_geom_user_provided[ilev].resize(this->m_num_mg_levels[ilev], 0);
        m_eb_fvm_agg_class[ilev].resize(this->m_num_mg_levels[ilev]);
        m_eb_fvm_agg_master[ilev].resize(this->m_num_mg_levels[ilev]);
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
    std::string const eb_fvm_profile = eb_fvm_mg_profile_name("restriction", amrlev, cmglev);
    BL_PROFILE_VAR(eb_fvm_profile.c_str(), eb_fvm_restriction_mglev);

    applyBC(amrlev, cmglev-1, fine, BCMode::Homogeneous, StateMode::Solution);

    IntVect const ratio = (amrlev > 0) ? IntVect(2) : mg_coarsen_ratio_vec[cmglev-1];
    int semicoarsening_dir = semi_coarsening_dir(ratio, info.semicoarsening_direction);

    MultiFab const* src_fine = &fine;
#ifdef AMREX_USE_EB
    std::unique_ptr<MultiFab> expanded_fine;
    if (isAggregatedLevel(amrlev, cmglev-1)) {
        IntVect ng = fine.nGrowVect();
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            ng[idim] = amrex::max(ng[idim], m_eb_fvm_rz_aggregation_max_hops);
        }
        expanded_fine = std::make_unique<MultiFab>(
            fine.boxArray(), fine.DistributionMap(), fine.nComp(), ng);
        expandAggregatedLevel(amrlev, cmglev-1, *expanded_fine, fine);
        src_fine = expanded_fine.get();
    }
#endif

    bool need_parallel_copy = !amrex::isMFIterSafe(crse, *src_fine);
    MultiFab cfine;
    if (need_parallel_copy) {
        const BoxArray& ba = amrex::coarsen(src_fine->boxArray(), ratio);
        cfine.define(ba, src_fine->DistributionMap(), 1, 0);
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
        if (fgeom_mf->boxArray() != src_fine->boxArray() ||
            fgeom_mf->DistributionMap() != src_fine->DistributionMap())
        {
            fgeom_aligned = std::make_unique<MultiFab>(
                src_fine->boxArray(), src_fine->DistributionMap(), fgeom_mf->nComp(),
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
        Array4<Real const> const& ffab = src_fine->const_array(mfi);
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
#ifdef AMREX_USE_EB
    if (isAggregatedLevel(amrlev, cmglev)) {
        foldAggregatedLevel(amrlev, cmglev, crse, crse);
    }
    if (isGalerkinTailBottom(amrlev, cmglev)) {
        foldGalerkinTailBottom(crse, crse);
    }
#endif
}

void
MLEBNodeFVLaplacian::interpolation (int amrlev, int fmglev, MultiFab& fine,
                                    const MultiFab& crse) const
{
    BL_PROFILE("MLEBNodeFVLaplacian::interpolation()");
    std::string const eb_fvm_profile = eb_fvm_mg_profile_name("interpolation", amrlev, fmglev);
    BL_PROFILE_VAR(eb_fvm_profile.c_str(), eb_fvm_interpolation_mglev);

    IntVect const ratio = (amrlev > 0) ? IntVect(2) : mg_coarsen_ratio_vec[fmglev];
    int semicoarsening_dir = semi_coarsening_dir(ratio, info.semicoarsening_direction);

    MultiFab const* src_crse = &crse;
#ifdef AMREX_USE_EB
    std::unique_ptr<MultiFab> tail_expanded_crse;
    if (isGalerkinTailBottom(amrlev, fmglev+1)) {
        IntVect ng = crse.nGrowVect();
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            ng[idim] = amrex::max(ng[idim], 1);
        }
        tail_expanded_crse = std::make_unique<MultiFab>(
            crse.boxArray(), crse.DistributionMap(), crse.nComp(), ng);
        expandGalerkinTailBottom(*tail_expanded_crse, crse);
        src_crse = tail_expanded_crse.get();
    }
    std::unique_ptr<MultiFab> expanded_crse;
    if (isAggregatedLevel(amrlev, fmglev+1)) {
        IntVect ng = src_crse->nGrowVect();
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            ng[idim] = amrex::max(ng[idim], m_eb_fvm_rz_aggregation_max_hops);
        }
        expanded_crse = std::make_unique<MultiFab>(
            src_crse->boxArray(), src_crse->DistributionMap(), src_crse->nComp(), ng);
        expandAggregatedLevel(amrlev, fmglev+1, *expanded_crse, *src_crse);
        src_crse = expanded_crse.get();
    }
#endif

    bool need_parallel_copy = !amrex::isMFIterSafe(*src_crse, fine);
    MultiFab cfine;
    const MultiFab* cmf = src_crse;
    if (need_parallel_copy) {
        const BoxArray& ba = amrex::coarsen(fine.boxArray(), ratio);
        cfine.define(ba, fine.DistributionMap(), 1, 0);
        cfine.ParallelCopy(*src_crse);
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
#ifdef AMREX_USE_EB
    if (isAggregatedLevel(amrlev, fmglev)) {
        foldAggregatedLevel(amrlev, fmglev, fine, fine);
    }
#endif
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
    readEBFVMAggregationParameters();
    readEBFVMGalerkinTailParameters();
    clearEBFVMAggregation();
    clearEBFVMGalerkinTail();
    int const eb_fvm_tail_old_mg_levels =
        (m_num_amr_levels > 0) ? m_num_mg_levels[0] : 0;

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

    Real const warn_tau = Real(1.e-2);

    {
        if (m_eb_fvm_rz_aggregation_enabled && m_rz && m_num_amr_levels == 1)
        {
            int const old_size = m_num_mg_levels[0];
            int new_size = old_size;
            int last_aggregation_mglev = -1;
            int rejected_mglev = -1;
            Long aggregated_level_count = 0;
            std::string reject_reason = "none";
            EBFVMAggregationStats trigger_stats;
            bool const bottom_only = (m_eb_fvm_rz_aggregation_mode == 0);
            for (int mglev = 1; mglev < old_size; ++mglev) {
                if (!useEBFVM(0, mglev)) { continue; }
                EBFVMCutStats const geom_stats =
                    cut_stats(0, mglev, warn_tau);
                EBFVMAggregationStats const stats =
                    analyzeEBFVMAggregationLevel(0, mglev, true);
                if (m_eb_fvm_rz_aggregation_verbose > 0 || stats.sliver_count > 0) {
                    Real const diag_range = (stats.min_diag > Real(0.0))
                        ? (stats.max_diag / stats.min_diag) : Real(0.0);
                    amrex::Print() << "eb_fvm_rz_aggregation_check: mglev=" << mglev
                                   << ", mode=" << (bottom_only ? "bottom" : "all")
                                   << ", theta_target=" << m_eb_fvm_rz_aggregation_theta_target
                                   << ", max_hops=" << m_eb_fvm_rz_aggregation_max_hops
                                   << ", max_level_active_count="
                                   << m_eb_fvm_rz_aggregation_max_level_active_count
                                   << ", max_sliver_count="
                                   << m_eb_fvm_rz_aggregation_max_sliver_count
                                   << ", geom_trigger_tau="
                                   << m_eb_fvm_rz_aggregation_geom_trigger_tau
                                   << ", geom_guard_tau="
                                   << m_eb_fvm_rz_aggregation_geom_guard_tau
                                   << ", geom_min_Vratio="
                                   << geom_stats.min_ratio
                                   << ", geom_warn_count_Vratio_lt_1e-2="
                                   << geom_stats.warn_count
                                   << ", min_theta=" << stats.min_theta
                                   << ", theta_lt_0p5=" << stats.theta_lt_0p5_count
                                   << ", theta_lt_0p1=" << stats.theta_lt_0p1_count
                                   << ", theta_lt_1e-2=" << stats.theta_lt_1e_2_count
                                   << ", theta_lt_1e-3=" << stats.theta_lt_1e_3_count
                                   << ", min_chi=" << stats.min_chi
                                   << ", chi_lt_0p5=" << stats.chi_lt_0p5_count
                                   << ", chi_lt_0p1=" << stats.chi_lt_0p1_count
                                   << ", chi_lt_1e-2=" << stats.chi_lt_1e_2_count
                                   << ", active_chi_lt_0p5="
                                   << stats.active_chi_lt_0p5_count
                                   << ", active_chi_lt_0p1="
                                   << stats.active_chi_lt_0p1_count
                                   << ", active_chi_lt_1e-2="
                                   << stats.active_chi_lt_1e_2_count
                                   << ", diag_dynamic_range=" << diag_range
                                   << ", active_count=" << stats.active_count
                                   << ", healthy_count=" << stats.healthy_count
                                   << ", sliver_count=" << stats.sliver_count
                                   << ", orphan_sliver_count=" << stats.orphan_sliver_count
                                   << ", illegal_master_count=" << stats.illegal_master_count
                                   << ", max_abs_E1_minus_1=" << stats.max_e_one_error
                                   << "\n";
                }
                if (m_eb_fvm_rz_aggregation_geom_guard_tau > Real(0.0) &&
                    geom_stats.active_count > 0 &&
                    geom_stats.min_ratio < m_eb_fvm_rz_aggregation_geom_guard_tau)
                {
                    amrex::Print() << "eb_fvm_rz_aggregation_reject: mglev=" << mglev
                                   << ", mode=" << (bottom_only ? "bottom" : "all")
                                   << ", reason=geom_vratio_below_guard"
                                   << ", geom_min_Vratio=" << geom_stats.min_ratio
                                   << ", geom_guard_tau="
                                   << m_eb_fvm_rz_aggregation_geom_guard_tau
                                   << ", geom_warn_count_Vratio_lt_1e-2="
                                   << geom_stats.warn_count
                                   << ", active_count=" << stats.active_count
                                   << ", sliver_count=" << stats.sliver_count
                                   << "\n";
                    rejected_mglev = mglev;
                    reject_reason = "geom_vratio_below_guard";
                    trigger_stats = stats;
                    new_size = mglev;
                    m_eb_fvm_agg_level_valid[0][mglev] = 0;
                    m_eb_fvm_agg_class[0][mglev].reset();
                    m_eb_fvm_agg_master[0][mglev].reset();
                    break;
                }
                if (m_eb_fvm_rz_aggregation_geom_trigger_tau > Real(0.0) &&
                    geom_stats.active_count > 0 &&
                    geom_stats.min_ratio >= m_eb_fvm_rz_aggregation_geom_trigger_tau)
                {
                    if (m_eb_fvm_rz_aggregation_verbose > 0 || stats.sliver_count > 0) {
                        amrex::Print() << "eb_fvm_rz_aggregation_skip: mglev=" << mglev
                                       << ", mode=" << (bottom_only ? "bottom" : "all")
                                       << ", reason=geom_vratio_not_small"
                                       << ", geom_min_Vratio=" << geom_stats.min_ratio
                                       << ", geom_trigger_tau="
                                       << m_eb_fvm_rz_aggregation_geom_trigger_tau
                                       << ", active_count=" << stats.active_count
                                       << ", sliver_count=" << stats.sliver_count
                                       << "\n";
                    }
                    m_eb_fvm_agg_level_valid[0][mglev] = 0;
                    m_eb_fvm_agg_class[0][mglev].reset();
                    m_eb_fvm_agg_master[0][mglev].reset();
                    continue;
                }
                if (stats.sliver_count == 0) {
                    m_eb_fvm_agg_level_valid[0][mglev] = 0;
                    m_eb_fvm_agg_class[0][mglev].reset();
                    m_eb_fvm_agg_master[0][mglev].reset();
                    continue;
                }

                bool valid_relation =
                    stats.orphan_sliver_count == 0 &&
                    stats.illegal_master_count == 0 &&
                    stats.max_e_one_error <= Real(0.0);
                std::string level_reject_reason = "none";
                if (stats.active_count > m_eb_fvm_rz_aggregation_max_level_active_count) {
                    level_reject_reason = "active_count_exceeds_cap";
                    valid_relation = false;
                } else if (stats.sliver_count > m_eb_fvm_rz_aggregation_max_sliver_count) {
                    level_reject_reason = "sliver_count_exceeds_cap";
                    valid_relation = false;
                } else if (stats.orphan_sliver_count != 0) {
                    level_reject_reason = "orphan_sliver";
                    valid_relation = false;
                } else if (stats.illegal_master_count != 0) {
                    level_reject_reason = "illegal_master";
                    valid_relation = false;
                } else if (stats.max_e_one_error > Real(0.0)) {
                    level_reject_reason = "E_one_check_failed";
                    valid_relation = false;
                }

                if (!valid_relation && bottom_only &&
                    level_reject_reason == "active_count_exceeds_cap")
                {
                    amrex::Print() << "eb_fvm_rz_aggregation_skip: mglev=" << mglev
                                   << ", mode=bottom"
                                   << ", reason=" << level_reject_reason
                                   << ", active_count=" << stats.active_count
                                   << ", max_level_active_count="
                                   << m_eb_fvm_rz_aggregation_max_level_active_count
                                   << ", sliver_count=" << stats.sliver_count << "\n";
                    m_eb_fvm_agg_level_valid[0][mglev] = 0;
                    m_eb_fvm_agg_class[0][mglev].reset();
                    m_eb_fvm_agg_master[0][mglev].reset();
                    continue;
                }

                if (!valid_relation) {
                    amrex::Print() << "eb_fvm_rz_aggregation_reject: mglev=" << mglev
                                   << ", mode=" << (bottom_only ? "bottom" : "all")
                                   << ", reason=" << level_reject_reason
                                   << ", active_count=" << stats.active_count
                                   << ", max_level_active_count="
                                   << m_eb_fvm_rz_aggregation_max_level_active_count
                                   << ", sliver_count=" << stats.sliver_count
                                   << ", max_sliver_count="
                                   << m_eb_fvm_rz_aggregation_max_sliver_count
                                   << ", orphan_sliver_count="
                                   << stats.orphan_sliver_count
                                   << ", illegal_master_count="
                                   << stats.illegal_master_count << "\n";
                    rejected_mglev = mglev;
                    reject_reason = level_reject_reason;
                    trigger_stats = stats;
                    new_size = mglev;
                    m_eb_fvm_agg_level_valid[0][mglev] = 0;
                    m_eb_fvm_agg_class[0][mglev].reset();
                    m_eb_fvm_agg_master[0][mglev].reset();
                    break;
                }

                m_eb_fvm_agg_level_valid[0][mglev] = 1;
                ++aggregated_level_count;
                last_aggregation_mglev = mglev;
                trigger_stats = stats;
                amrex::Print() << "eb_fvm_rz_aggregation_accept: mglev=" << mglev
                               << ", mode=" << (bottom_only ? "bottom" : "all")
                               << ", sliver_count=" << stats.sliver_count
                               << ", active_count=" << stats.active_count
                               << ", min_theta=" << stats.min_theta
                               << ", orphan_sliver_count="
                               << stats.orphan_sliver_count
                               << ", illegal_master_count="
                               << stats.illegal_master_count << "\n";
                if (bottom_only) {
                    new_size = mglev + 1;
                    break;
                }
            }

            if (new_size < old_size) {
                for (int mglev = new_size; mglev < old_size; ++mglev) {
                    if (mglev < static_cast<int>(m_eb_fvm_agg_level_valid[0].size())) {
                        m_eb_fvm_agg_level_valid[0][mglev] = 0;
                    }
                    if (mglev < static_cast<int>(m_eb_fvm_agg_class[0].size())) {
                        m_eb_fvm_agg_class[0][mglev].reset();
                        m_eb_fvm_agg_master[0][mglev].reset();
                    }
                }
            }

            if (last_aggregation_mglev >= 0 || rejected_mglev >= 0) {
                amrex::Print() << "eb_fvm_rz_aggregation_stop: old_mg_levels="
                               << old_size
                               << ", new_mg_levels=" << new_size
                               << ", mode=" << (bottom_only ? "bottom" : "all")
                               << ", aggregated_level_count="
                               << aggregated_level_count
                               << ", last_aggregated_mglev="
                               << (last_aggregation_mglev >= 0
                                   ? std::to_string(last_aggregation_mglev)
                                   : std::string("none"))
                               << ", rejected_mglev="
                               << (rejected_mglev >= 0
                                   ? std::to_string(rejected_mglev)
                                   : std::string("none"))
                               << ", reject_reason=" << reject_reason
                               << ", sliver_count=" << trigger_stats.sliver_count
                               << ", orphan_sliver_count="
                               << trigger_stats.orphan_sliver_count
                               << ", illegal_master_count="
                               << trigger_stats.illegal_master_count
                               << "\n";
                resizeMultiGrid(new_size);
            } else {
                amrex::Print() << "eb_fvm_rz_aggregation_stop: old_mg_levels="
                               << old_size
                               << ", new_mg_levels=" << new_size
                               << ", mode=" << (bottom_only ? "bottom" : "all")
                               << ", candidate_mglev=none\n";
            }

            int const bottom_mglev = m_num_mg_levels[0]-1;
            if (isAggregatedLevel(0, bottom_mglev)) {
                m_eb_fvm_rz_aggregated_bottom_amrlev = 0;
                m_eb_fvm_rz_aggregated_bottom_mglev = bottom_mglev;
                m_eb_fvm_rz_aggregated_bottom_valid = true;
            }
        }
        else
        {
        Real rz_cut_stop_tau = Real(1.e-3);
        Real cut2d_stop_tau = Real(0.0);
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
    }
#endif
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
#ifdef AMREX_USE_EB
    applyEBFVMAggregationBottomDotMask();
#if (AMREX_SPACEDIM == 2)
    if (m_eb_fvm_rz_galerkin_tail_enabled &&
        m_eb_fvm_rz_galerkin_tail_production != 0 &&
        m_eb_fvm_rz_galerkin_tail_direct_bottom != 0 &&
        m_eb_fvm_rz_galerkin_tail_vcycle_bottom != 0 &&
        m_rz &&
        m_num_amr_levels == 1 &&
        m_num_mg_levels[0] < eb_fvm_tail_old_mg_levels)
    {
        buildEBFVMGalerkinTailBottom();
        applyEBFVMGalerkinTailBottomDotMask();
    } else if (m_eb_fvm_rz_galerkin_tail_enabled &&
               m_eb_fvm_rz_galerkin_tail_production != 0 &&
               m_eb_fvm_rz_galerkin_tail_verbose > 0)
    {
        amrex::Print() << "eb_fvm_rz_galerkin_tail_skip: old_mg_levels="
                       << eb_fvm_tail_old_mg_levels
                       << ", new_mg_levels=" << m_num_mg_levels[0]
                       << ", reason="
                       << (m_eb_fvm_rz_galerkin_tail_direct_bottom == 0 ?
                           "direct_bottom_disabled" :
                           (m_eb_fvm_rz_galerkin_tail_vcycle_bottom == 0 ?
                            "vcycle_bottom_disabled" :
                            "no_truncated_rz_eb_fvm_bottom"))
                       << "\n";
    }
#endif
#endif
    Gpu::streamSynchronize();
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
    std::string const eb_fvm_profile = eb_fvm_mg_profile_name("Fapply", amrlev, mglev);
    BL_PROFILE_VAR(eb_fvm_profile.c_str(), eb_fvm_fapply_mglev);

#ifdef AMREX_USE_EB
    if (isGalerkinTailBottom(amrlev, mglev)) {
        FapplyGalerkinTailBottom(amrlev, mglev, out, in);
        return;
    }
    if (isAggregatedLevel(amrlev, mglev)) {
        FapplyAggregatedLevel(amrlev, mglev, out, in);
        return;
    }
#endif

    FapplyFull(amrlev, mglev, out, in);
}

#ifdef AMREX_USE_EB
void
MLEBNodeFVLaplacian::FapplyGalerkinTailBottom (int amrlev, int mglev, MultiFab& out,
                                               MultiFab const& in) const
{
    BL_PROFILE("MLEBNodeFVLaplacian::FapplyGalerkinTailBottom()");
    std::string const eb_fvm_profile =
        eb_fvm_mg_profile_name("FapplyGalerkinTailBottom", amrlev, mglev);
    BL_PROFILE_VAR(eb_fvm_profile.c_str(), eb_fvm_fapply_tail_mglev);

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(isGalerkinTailBottom(amrlev, mglev),
                                     "FapplyGalerkinTailBottom called on non-tail bottom");
    if (m_eb_fvm_tail_dense_cache.valid) {
        FapplyGalerkinTailDenseBottom(out, in);
        return;
    }
    if (m_eb_fvm_tail_sparse_cache.valid) {
        FapplyGalerkinTailSparseBottom(out, in);
        return;
    }

    int const ncomp = in.nComp();
    IntVect ng = in.nGrowVect();
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        ng[idim] = amrex::max(ng[idim], 1);
        if (isAggregatedLevel(amrlev, mglev)) {
            ng[idim] = amrex::max(ng[idim], m_eb_fvm_rz_aggregation_max_hops);
        }
    }

    if (m_eb_fvm_tail_apply_in_eff == nullptr ||
        m_eb_fvm_tail_apply_in_eff->boxArray() != in.boxArray() ||
        m_eb_fvm_tail_apply_in_eff->DistributionMap() != in.DistributionMap() ||
        m_eb_fvm_tail_apply_in_eff->nComp() != ncomp ||
        m_eb_fvm_tail_apply_in_eff->nGrowVect() != ng)
    {
        m_eb_fvm_tail_apply_in_eff = std::make_unique<MultiFab>(
            in.boxArray(), in.DistributionMap(), ncomp, ng);
    }
    MultiFab& in_eff = *m_eb_fvm_tail_apply_in_eff;
    expandGalerkinTailBottom(in_eff, in);

    if (m_eb_fvm_tail_apply_out_eff == nullptr ||
        m_eb_fvm_tail_apply_out_eff->boxArray() != out.boxArray() ||
        m_eb_fvm_tail_apply_out_eff->DistributionMap() != out.DistributionMap() ||
        m_eb_fvm_tail_apply_out_eff->nComp() != out.nComp())
    {
        m_eb_fvm_tail_apply_out_eff = std::make_unique<MultiFab>(
            out.boxArray(), out.DistributionMap(), out.nComp(), IntVect(0));
    }
    MultiFab& out_eff = *m_eb_fvm_tail_apply_out_eff;
    out_eff.setVal(Real(0.0));
    if (isAggregatedLevel(amrlev, mglev)) {
        FapplyAggregatedLevel(amrlev, mglev, out_eff, in_eff);
    } else {
        FapplyFull(amrlev, mglev, out_eff, in_eff);
    }
    foldGalerkinTailBottom(out, out_eff);
}

void
MLEBNodeFVLaplacian::FapplyGalerkinTailDenseBottom (MultiFab& out,
                                                    MultiFab const& in) const
{
#if defined(AMREX_USE_CUDA)
    amrex::ignore_unused(out, in);
    amrex::Abort("Galerkin tail dense bottom is not available in CUDA builds");
#elif (AMREX_SPACEDIM == 2)
    auto& cache = m_eb_fvm_tail_dense_cache;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(cache.valid,
                                     "Galerkin tail dense cache is not valid");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(in.nComp() == 1 && out.nComp() == 1,
                                     "Galerkin tail dense backend supports one component");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_eb_fvm_tail_index != nullptr &&
                                     m_eb_fvm_tail_owner_mask != nullptr,
                                     "Galerkin tail dense backend missing index/owner mask");
    out.setVal(Real(0.0));
    Gpu::fillAsync(cache.d_xc.begin(), cache.d_xc.end(),
                   [] AMREX_GPU_DEVICE (Real& v, Long) noexcept { v = Real(0.0); });
    Gpu::fillAsync(cache.d_yc.begin(), cache.d_yc.end(),
                   [] AMREX_GPU_DEVICE (Real& v, Long) noexcept { v = Real(0.0); });

    Real* AMREX_RESTRICT xc = cache.d_xc.data();
    Real* AMREX_RESTRICT yc = cache.d_yc.data();
    Real const* AMREX_RESTRICT smat = cache.d_s.data();
    Long const nc = cache.nc;
    int const amrlev = 0;
    int const mglev = m_num_mg_levels[amrlev]-1;
    iMultiFab const* idx_mf = m_eb_fvm_tail_index.get();
    iMultiFab const* owner_mf = m_eb_fvm_tail_owner_mask.get();
    iMultiFab const* cls_mf = m_eb_fvm_tail_class.get();
    std::unique_ptr<iMultiFab> idx_aligned;
    std::unique_ptr<iMultiFab> owner_aligned;
    std::unique_ptr<iMultiFab> cls_aligned;
    if (eb_fvm_tail_needs_aligned_imf(*idx_mf, in)) {
        idx_aligned = eb_fvm_tail_make_aligned_imf(
            *idx_mf, in, -1, m_geom[amrlev][mglev].periodicity());
        idx_mf = idx_aligned.get();
    }
    if (eb_fvm_tail_needs_aligned_imf(*owner_mf, in)) {
        owner_aligned = eb_fvm_tail_make_aligned_imf(
            *owner_mf, in, 0, m_geom[amrlev][mglev].periodicity());
        owner_mf = owner_aligned.get();
    }
    auto const& idx_ma = idx_mf->const_arrays();
    auto const& owner_ma = owner_mf->const_arrays();
    auto const& cls_ma = m_eb_fvm_tail_class->const_arrays();
    auto const& in_ma = in.const_arrays();
    amrex::ParallelFor(in, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
    {
        int const c = idx_ma[b](i,j,k,1);
        if (c >= 0 && cls_ma[b](i,j,k) == 0 && owner_ma[b](i,j,k) != 0) {
            xc[c] = in_ma[b](i,j,k);
        }
    });
    amrex::ParallelFor(nc, [=] AMREX_GPU_DEVICE (Long c) noexcept
    {
        Real v = Real(0.0);
        for (Long d = 0; d < nc; ++d) {
            v += smat[c*nc+d] * xc[d];
        }
        yc[c] = v;
    });
    auto const& out_ma = out.arrays();
    amrex::ParallelFor(out, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
    {
        int const c = idx_ma[b](i,j,k,1);
        out_ma[b](i,j,k) = (c >= 0) ? yc[c] : Real(0.0);
    });
    Gpu::streamSynchronize();
#else
    amrex::ignore_unused(out, in);
#endif
}

void
MLEBNodeFVLaplacian::FapplyGalerkinTailSparseBottom (MultiFab& out,
                                                     MultiFab const& in) const
{
#if (AMREX_SPACEDIM == 2)
    auto& cache = m_eb_fvm_tail_sparse_cache;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(cache.valid,
                                     "Galerkin tail sparse cache is not valid");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(in.nComp() == 1 && out.nComp() == 1,
                                     "Galerkin tail sparse backend supports one component");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_eb_fvm_tail_index != nullptr &&
                                     m_eb_fvm_tail_owner_mask != nullptr,
                                     "Galerkin tail sparse backend missing index/owner mask");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(out.boxArray() == in.boxArray() &&
                                     out.DistributionMap() == in.DistributionMap(),
                                     "Galerkin tail sparse Fapply expects matching input/output layout");

    ++cache.diagnostic_apply_calls;
    if (m_eb_fvm_rz_galerkin_tail_verbose > 1 &&
        cache.diagnostic_apply_calls <= 12)
    {
        amrex::Print() << "eb_fvm_rz_galerkin_tail_diag: event=fapply_sparse"
                       << ", call=" << cache.diagnostic_apply_calls
                       << ", nc=" << cache.nc
                       << ", nnz_s=" << cache.nnz_s
                       << "\n";
    }

    out.setVal(Real(0.0));
    Gpu::fillAsync(cache.d_xc.begin(), cache.d_xc.end(),
                   [] AMREX_GPU_DEVICE (Real& v, Long) noexcept { v = Real(0.0); });
    Gpu::fillAsync(cache.d_yc.begin(), cache.d_yc.end(),
                   [] AMREX_GPU_DEVICE (Real& v, Long) noexcept { v = Real(0.0); });

    Real* AMREX_RESTRICT xc = cache.d_xc.data();
    Real* AMREX_RESTRICT yc = cache.d_yc.data();
    Long const* AMREX_RESTRICT soff = cache.s.d_offsets.data();
    Long const* AMREX_RESTRICT scol = cache.s.d_cols.data();
    Real const* AMREX_RESTRICT sval = cache.s.d_vals.data();
    Long const nc = cache.nc;
    int const amrlev = 0;
    int const mglev = m_num_mg_levels[amrlev]-1;
    iMultiFab const* idx_mf = m_eb_fvm_tail_index.get();
    iMultiFab const* owner_mf = m_eb_fvm_tail_owner_mask.get();
    iMultiFab const* cls_mf = m_eb_fvm_tail_class.get();
    std::unique_ptr<iMultiFab> idx_aligned;
    std::unique_ptr<iMultiFab> owner_aligned;
    std::unique_ptr<iMultiFab> cls_aligned;
    if (eb_fvm_tail_needs_aligned_imf(*idx_mf, in)) {
        idx_aligned = eb_fvm_tail_make_aligned_imf(
            *idx_mf, in, -1, m_geom[amrlev][mglev].periodicity());
        idx_mf = idx_aligned.get();
    }
    if (eb_fvm_tail_needs_aligned_imf(*owner_mf, in)) {
        owner_aligned = eb_fvm_tail_make_aligned_imf(
            *owner_mf, in, 0, m_geom[amrlev][mglev].periodicity());
        owner_mf = owner_aligned.get();
    }
    if (eb_fvm_tail_needs_aligned_imf(*cls_mf, in)) {
        cls_aligned = eb_fvm_tail_make_aligned_imf(
            *cls_mf, in, -1, m_geom[amrlev][mglev].periodicity());
        cls_mf = cls_aligned.get();
    }
    auto const& idx_ma = idx_mf->const_arrays();
    auto const& owner_ma = owner_mf->const_arrays();
    auto const& cls_ma = cls_mf->const_arrays();
    auto const& in_ma = in.const_arrays();
    amrex::ParallelFor(in, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
    {
        int const c = idx_ma[b](i,j,k,1);
        if (c >= 0 && cls_ma[b](i,j,k) == 0 && owner_ma[b](i,j,k) != 0) {
            xc[c] = in_ma[b](i,j,k);
        }
    });
    Vector<Real> xc_host(static_cast<std::size_t>(nc), Real(0.0));
    Gpu::copy(Gpu::deviceToHost, cache.d_xc.begin(), cache.d_xc.end(),
              xc_host.begin());
    Gpu::streamSynchronize();
    if (!xc_host.empty()) {
        ParallelDescriptor::ReduceRealSum(xc_host.data(),
                                          static_cast<int>(xc_host.size()));
    }
    Gpu::copy(Gpu::hostToDevice, xc_host.begin(), xc_host.end(),
              cache.d_xc.begin());
    amrex::ParallelFor(nc, [=] AMREX_GPU_DEVICE (Long r) noexcept
    {
        Real v = Real(0.0);
        for (Long p = soff[r]; p < soff[r+1]; ++p) {
            v += sval[p] * xc[scol[p]];
        }
        yc[r] = v;
    });
    auto const& out_ma = out.arrays();
    amrex::ParallelFor(out, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
    {
        int const c = idx_ma[b](i,j,k,1);
        out_ma[b](i,j,k) = (c >= 0 && cls_ma[b](i,j,k) == 0)
            ? yc[c] : Real(0.0);
    });
    Gpu::streamSynchronize();
#else
    amrex::ignore_unused(out, in);
#endif
}

bool
MLEBNodeFVLaplacian::solveGalerkinTailDenseBottom (MultiFab& sol,
                                                   MultiFab const& rhs) const
{
#if defined(AMREX_USE_CUDA)
    amrex::ignore_unused(sol, rhs);
    amrex::Abort("Galerkin tail dense bottom is not available in CUDA builds");
    return false;
#elif (AMREX_SPACEDIM == 2)
    auto& cache = m_eb_fvm_tail_dense_cache;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(cache.valid,
                                     "Galerkin tail dense cache is not valid");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(sol.nComp() == 1 && rhs.nComp() == 1,
                                     "Galerkin tail dense backend supports one component");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_eb_fvm_tail_index != nullptr &&
                                     m_eb_fvm_tail_owner_mask != nullptr,
                                     "Galerkin tail dense backend missing index/owner mask");
    if (cache.s_lu.empty() || cache.s_pivots.empty()) {
        return false;
    }
    int const amrlev = 0;
    int const mglev = m_num_mg_levels[amrlev]-1;
    iMultiFab const* idx_mf = m_eb_fvm_tail_index.get();
    iMultiFab const* owner_mf = m_eb_fvm_tail_owner_mask.get();
    iMultiFab const* cls_mf = m_eb_fvm_tail_class.get();
    std::unique_ptr<iMultiFab> idx_aligned_rhs;
    std::unique_ptr<iMultiFab> owner_aligned_rhs;
    std::unique_ptr<iMultiFab> cls_aligned_rhs;
    if (eb_fvm_tail_needs_aligned_imf(*idx_mf, rhs)) {
        idx_aligned_rhs = eb_fvm_tail_make_aligned_imf(
            *idx_mf, rhs, -1, m_geom[amrlev][mglev].periodicity());
        idx_mf = idx_aligned_rhs.get();
    }
    if (eb_fvm_tail_needs_aligned_imf(*owner_mf, rhs)) {
        owner_aligned_rhs = eb_fvm_tail_make_aligned_imf(
            *owner_mf, rhs, 0, m_geom[amrlev][mglev].periodicity());
        owner_mf = owner_aligned_rhs.get();
    }
    if (eb_fvm_tail_needs_aligned_imf(*cls_mf, rhs)) {
        cls_aligned_rhs = eb_fvm_tail_make_aligned_imf(
            *cls_mf, rhs, -1, m_geom[amrlev][mglev].periodicity());
        cls_mf = cls_aligned_rhs.get();
    }
    Gpu::fillAsync(cache.d_yc.begin(), cache.d_yc.end(),
                   [] AMREX_GPU_DEVICE (Real& v, Long) noexcept {
                       v = Real(0.0);
                   });
    Real* AMREX_RESTRICT rhs_c_d = cache.d_yc.data();
    auto const& idx_rhs_ma = idx_mf->const_arrays();
    auto const& owner_rhs_ma = owner_mf->const_arrays();
    auto const& cls_rhs_ma = m_eb_fvm_tail_class->const_arrays();
    auto const& rhs_ma = rhs.const_arrays();
    amrex::ParallelFor(rhs, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
    {
        int const c = idx_rhs_ma[b](i,j,k,1);
        if (c >= 0 && cls_rhs_ma[b](i,j,k) == 0 &&
            owner_rhs_ma[b](i,j,k) != 0)
        {
            rhs_c_d[c] = rhs_ma[b](i,j,k);
        }
    });
    Vector<Real> xc(static_cast<std::size_t>(cache.nc), Real(0.0));
    Gpu::copy(Gpu::deviceToHost, cache.d_yc.begin(), cache.d_yc.end(), xc.begin());
    Gpu::streamSynchronize();
    if (!eb_fvm_tail_dense_lu_solve(cache.s_lu, cache.s_pivots, xc, cache.nc)) {
        return false;
    }
    Gpu::copy(Gpu::hostToDevice, xc.begin(), xc.end(), cache.d_xc.begin());

    idx_mf = m_eb_fvm_tail_index.get();
    std::unique_ptr<iMultiFab> idx_aligned;
    if (eb_fvm_tail_needs_aligned_imf(*idx_mf, sol)) {
        idx_aligned = eb_fvm_tail_make_aligned_imf(
            *idx_mf, sol, -1, m_geom[amrlev][mglev].periodicity());
        idx_mf = idx_aligned.get();
    }
    auto const& idx_ma = idx_mf->const_arrays();
    auto const& sol_ma = sol.arrays();
    Real const* AMREX_RESTRICT xc_d = cache.d_xc.data();
    sol.setVal(Real(0.0));
    amrex::ParallelFor(sol, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
    {
        int const c = idx_ma[b](i,j,k,1);
        sol_ma[b](i,j,k) = (c >= 0) ? xc_d[c] : Real(0.0);
    });
    Gpu::streamSynchronize();
    return true;
#else
    amrex::ignore_unused(sol, rhs);
    return false;
#endif
}

bool
MLEBNodeFVLaplacian::solveGalerkinTailSparseBottom (MultiFab& sol,
                                                    MultiFab const& rhs) const
{
#if (AMREX_SPACEDIM == 2)
    auto& cache = m_eb_fvm_tail_sparse_cache;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(cache.valid,
                                     "Galerkin tail sparse cache is not valid");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(sol.nComp() == 1 && rhs.nComp() == 1,
                                     "Galerkin tail sparse backend supports one component");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_eb_fvm_tail_index != nullptr,
                                     "Galerkin tail sparse backend missing index mask");
    if (cache.s_lu.empty() || cache.s_pivots.empty()) {
        return false;
    }

    ++cache.diagnostic_direct_solve_calls;

    Vector<Real> xc(static_cast<std::size_t>(cache.nc), Real(0.0));
    int const amrlev = 0;
    int const mglev = m_num_mg_levels[amrlev]-1;
    iMultiFab const* idx_mf = m_eb_fvm_tail_index.get();
    iMultiFab const* owner_mf = m_eb_fvm_tail_owner_mask.get();
    iMultiFab const* cls_mf = m_eb_fvm_tail_class.get();
    std::unique_ptr<iMultiFab> idx_aligned_rhs;
    std::unique_ptr<iMultiFab> owner_aligned_rhs;
    std::unique_ptr<iMultiFab> cls_aligned_rhs;
    if (eb_fvm_tail_needs_aligned_imf(*idx_mf, rhs)) {
        idx_aligned_rhs = eb_fvm_tail_make_aligned_imf(
            *idx_mf, rhs, -1, m_geom[amrlev][mglev].periodicity());
        idx_mf = idx_aligned_rhs.get();
    }
    if (eb_fvm_tail_needs_aligned_imf(*owner_mf, rhs)) {
        owner_aligned_rhs = eb_fvm_tail_make_aligned_imf(
            *owner_mf, rhs, 0, m_geom[amrlev][mglev].periodicity());
        owner_mf = owner_aligned_rhs.get();
    }
    if (eb_fvm_tail_needs_aligned_imf(*cls_mf, rhs)) {
        cls_aligned_rhs = eb_fvm_tail_make_aligned_imf(
            *cls_mf, rhs, -1, m_geom[amrlev][mglev].periodicity());
        cls_mf = cls_aligned_rhs.get();
    }
    Gpu::fillAsync(cache.d_yc.begin(), cache.d_yc.end(),
                   [] AMREX_GPU_DEVICE (Real& v, Long) noexcept {
                       v = Real(0.0);
                   });
    Real* AMREX_RESTRICT rhs_c_d = cache.d_yc.data();
    auto const& idx_rhs_ma = idx_mf->const_arrays();
    auto const& owner_rhs_ma = owner_mf->const_arrays();
    auto const& cls_rhs_ma = cls_mf->const_arrays();
    auto const& rhs_ma = rhs.const_arrays();
    amrex::ParallelFor(rhs, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
    {
        int const c = idx_rhs_ma[b](i,j,k,1);
        if (c >= 0 && cls_rhs_ma[b](i,j,k) == 0 &&
            owner_rhs_ma[b](i,j,k) != 0)
        {
            rhs_c_d[c] = rhs_ma[b](i,j,k);
        }
    });
    Gpu::copy(Gpu::deviceToHost, cache.d_yc.begin(), cache.d_yc.end(), xc.begin());
    Gpu::streamSynchronize();
    if (!xc.empty()) {
        ParallelDescriptor::ReduceRealSum(xc.data(), static_cast<int>(xc.size()));
    }
    Vector<Real> rhs_c = xc;
    if (!eb_fvm_tail_dense_lu_solve(cache.s_lu, cache.s_pivots, xc, cache.nc)) {
        return false;
    }
    Vector<Real> sx(static_cast<std::size_t>(cache.nc), Real(0.0));
    for (Long r = 0; r < cache.s.nrow(); ++r) {
        Real v = Real(0.0);
        for (Long p = cache.s.offsets[static_cast<std::size_t>(r)];
             p < cache.s.offsets[static_cast<std::size_t>(r+1)]; ++p)
        {
            Long const c = cache.s.cols[static_cast<std::size_t>(p)];
            if (c >= 0 && c < cache.nc) {
                v += cache.s.vals[static_cast<std::size_t>(p)] *
                     xc[static_cast<std::size_t>(c)];
            }
        }
        sx[static_cast<std::size_t>(r)] = v;
    }
    Real rhs_norm = Real(0.0);
    Real res_norm = Real(0.0);
    for (Long r = 0; r < cache.nc; ++r) {
        rhs_norm = amrex::max(rhs_norm, std::abs(rhs_c[static_cast<std::size_t>(r)]));
        res_norm = amrex::max(res_norm, std::abs(sx[static_cast<std::size_t>(r)] -
                                                 rhs_c[static_cast<std::size_t>(r)]));
    }
    cache.diagnostic_last_direct_relres =
        res_norm / amrex::max(rhs_norm, Real(1.e-300));
    if (m_eb_fvm_rz_galerkin_tail_verbose > 1 &&
        cache.diagnostic_direct_solve_calls <= 8)
    {
        amrex::Print() << "eb_fvm_rz_galerkin_tail_diag: event=direct_solve_sparse"
                       << ", call=" << cache.diagnostic_direct_solve_calls
                       << ", rhs_inf=" << rhs_norm
                       << ", residual_inf=" << res_norm
                       << ", rel=" << cache.diagnostic_last_direct_relres
                       << "\n";
    }
    Gpu::copy(Gpu::hostToDevice, xc.begin(), xc.end(), cache.d_xc.begin());

    idx_mf = m_eb_fvm_tail_index.get();
    cls_mf = m_eb_fvm_tail_class.get();
    std::unique_ptr<iMultiFab> idx_aligned;
    std::unique_ptr<iMultiFab> cls_aligned;
    if (eb_fvm_tail_needs_aligned_imf(*idx_mf, sol)) {
        idx_aligned = eb_fvm_tail_make_aligned_imf(
            *idx_mf, sol, -1, m_geom[amrlev][mglev].periodicity());
        idx_mf = idx_aligned.get();
    }
    if (eb_fvm_tail_needs_aligned_imf(*cls_mf, sol)) {
        cls_aligned = eb_fvm_tail_make_aligned_imf(
            *cls_mf, sol, -1, m_geom[amrlev][mglev].periodicity());
        cls_mf = cls_aligned.get();
    }
    auto const& idx_ma = idx_mf->const_arrays();
    auto const& cls_ma = cls_mf->const_arrays();
    auto const& sol_ma = sol.arrays();
    Real const* AMREX_RESTRICT xc_d = cache.d_xc.data();
    sol.setVal(Real(0.0));
    amrex::ParallelFor(sol, [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
    {
        int const c = idx_ma[b](i,j,k,1);
        sol_ma[b](i,j,k) = (c >= 0 && cls_ma[b](i,j,k) == 0)
            ? xc_d[c] : Real(0.0);
    });
    Gpu::streamSynchronize();
    return true;
#else
    amrex::ignore_unused(sol, rhs);
    return false;
#endif
}

void
MLEBNodeFVLaplacian::FapplyAggregatedLevel (int amrlev, int mglev, MultiFab& out,
                                            MultiFab const& in) const
{
    BL_PROFILE("MLEBNodeFVLaplacian::FapplyAggregatedLevel()");
    std::string const eb_fvm_profile = eb_fvm_mg_profile_name("FapplyAggregatedLevel", amrlev, mglev);
    BL_PROFILE_VAR(eb_fvm_profile.c_str(), eb_fvm_fapply_aggregated_mglev);

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(isAggregatedLevel(amrlev, mglev),
                                     "FapplyAggregatedLevel called on a non-aggregated level");
    IntVect ng = in.nGrowVect();
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        ng[idim] = amrex::max(ng[idim], m_eb_fvm_rz_aggregation_max_hops);
    }
    MultiFab& in_full = eb_fvm_rz_agg_scratch(
        m_eb_fvm_agg_apply_in_full, amrlev, mglev,
        in.boxArray(), in.DistributionMap(), in.nComp(), ng);
    expandAggregatedLevel(amrlev, mglev, in_full, in);

    MultiFab& out_full = eb_fvm_rz_agg_scratch(
        m_eb_fvm_agg_apply_out_full, amrlev, mglev,
        out.boxArray(), out.DistributionMap(), out.nComp(), IntVect(0));
    out_full.setVal(Real(0.0));
    FapplyFull(amrlev, mglev, out_full, in_full);
    foldAggregatedLevel(amrlev, mglev, out, out_full);
}

void
MLEBNodeFVLaplacian::FapplyAggregatedBottom (int amrlev, int mglev, MultiFab& out,
                                             MultiFab const& in) const
{
    BL_PROFILE("MLEBNodeFVLaplacian::FapplyAggregatedBottom()");

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(isAggregatedBottom(amrlev, mglev),
                                     "FapplyAggregatedBottom called on a non-aggregated bottom level");
    FapplyAggregatedLevel(amrlev, mglev, out, in);
}

void
MLEBNodeFVLaplacian::FsmoothAggregatedLevel (int amrlev, int mglev, MultiFab& sol,
                                             MultiFab const& rhs) const
{
    BL_PROFILE("MLEBNodeFVLaplacian::FsmoothAggregatedLevel()");
    std::string const eb_fvm_profile = eb_fvm_mg_profile_name("FsmoothAggregatedLevel", amrlev, mglev);
    BL_PROFILE_VAR(eb_fvm_profile.c_str(), eb_fvm_fsmooth_aggregated_mglev);

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(isAggregatedLevel(amrlev, mglev),
                                     "FsmoothAggregatedLevel called on a non-aggregated level");

    int const ncomp = sol.nComp();
    IntVect ng = sol.nGrowVect();
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        ng[idim] = amrex::max(ng[idim], m_eb_fvm_rz_aggregation_max_hops);
        ng[idim] = amrex::max(ng[idim], 1);
    }

    MultiFab ax(sol.boxArray(), sol.DistributionMap(), ncomp, 0);
    ax.setVal(Real(0.0));
    FapplyAggregatedLevel(amrlev, mglev, ax, sol);

    MultiFab res(sol.boxArray(), sol.DistributionMap(), ncomp, ng);
    res.setVal(Real(0.0));
    MultiFab::Copy(res, rhs, 0, 0, ncomp, 0);
    MultiFab::Subtract(res, ax, 0, 0, ncomp, 0);
    applyBC(amrlev, mglev, res, BCMode::Homogeneous, StateMode::Correction);

    MultiFab ares(sol.boxArray(), sol.DistributionMap(), ncomp, 0);
    ares.setVal(Real(0.0));
    FapplyAggregatedLevel(amrlev, mglev, ares, res);

    Real const denom = dotAggregatedLevel(amrlev, mglev, ares, ares, false);
    Real const numer = dotAggregatedLevel(amrlev, mglev, ares, res, false);
    if (denom > Real(0.0) && amrex::Math::isfinite(denom) &&
        amrex::Math::isfinite(numer))
    {
        Real const alpha = numer / denom;
        if (alpha != Real(0.0) && amrex::Math::isfinite(alpha)) {
            MultiFab::Saxpy(sol, alpha, res, 0, 0, ncomp, 0);
            nodalSync(amrlev, mglev, sol);
        }
    }
}

void
MLEBNodeFVLaplacian::FsmoothAggregatedBottom (int amrlev, int mglev, MultiFab& sol,
                                              MultiFab const& rhs) const
{
    BL_PROFILE("MLEBNodeFVLaplacian::FsmoothAggregatedBottom()");

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(isAggregatedBottom(amrlev, mglev),
                                     "FsmoothAggregatedBottom called on a non-aggregated bottom level");
    FsmoothAggregatedLevel(amrlev, mglev, sol, rhs);
}
#endif

void
MLEBNodeFVLaplacian::FapplyFull (int amrlev, int mglev, MultiFab& out,
                                 const MultiFab& in) const
{
    BL_PROFILE("MLEBNodeFVLaplacian::FapplyFull()");
    std::string const eb_fvm_profile = eb_fvm_mg_profile_name("FapplyFull", amrlev, mglev);
    BL_PROFILE_VAR(eb_fvm_profile.c_str(), eb_fvm_fapply_full_mglev);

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
    std::string const eb_fvm_profile = eb_fvm_mg_profile_name("Fsmooth", amrlev, mglev);
    BL_PROFILE_VAR(eb_fvm_profile.c_str(), eb_fvm_fsmooth_mglev);

#ifdef AMREX_USE_EB
    if (m_eb_fvm_rz_galerkin_tail_direct_bottom != 0 &&
        isGalerkinTailBottom(amrlev, mglev) &&
        (m_eb_fvm_tail_dense_cache.valid || m_eb_fvm_tail_sparse_cache.valid))
    {
        bool solved = false;
        if (m_eb_fvm_tail_dense_cache.valid) {
            solved = solveGalerkinTailDenseBottom(sol, rhs);
        } else if (m_eb_fvm_tail_sparse_cache.valid) {
            solved = solveGalerkinTailSparseBottom(sol, rhs);
        }
        if (solved)
        {
            if (m_eb_fvm_rz_galerkin_tail_verbose > 1) {
                amrex::Print() << "eb_fvm_rz_galerkin_tail_bottom_direct_solve: mglev="
                               << mglev << "\n";
            }
            return;
        }
#if (AMREX_SPACEDIM == 2)
        if (m_eb_fvm_tail_dense_cache.valid) {
            Gpu::fillAsync(m_eb_fvm_tail_dense_cache.d_gf.begin(),
                           m_eb_fvm_tail_dense_cache.d_gf.end(),
                           [] AMREX_GPU_DEVICE (Real& v, Long) noexcept {
                               v = Real(0.0);
                           });
        }
        if (m_eb_fvm_tail_sparse_cache.valid) {
            Gpu::fillAsync(m_eb_fvm_tail_sparse_cache.d_gf.begin(),
                           m_eb_fvm_tail_sparse_cache.d_gf.end(),
                           [] AMREX_GPU_DEVICE (Real& v, Long) noexcept {
                               v = Real(0.0);
                           });
        }
#endif
        sol.setVal(Real(0.0), sol.nGrowVect());
        return;
    }
    if (isAggregatedLevel(amrlev, mglev)) {
        FsmoothAggregatedLevel(amrlev, mglev, sol, rhs);
        return;
    }
#endif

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
#ifdef AMREX_USE_EB
    if (isGalerkinTailBottom(amrlev, mglev)) {
        maskGalerkinTailBottom(mf);
        return;
    }
#endif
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
