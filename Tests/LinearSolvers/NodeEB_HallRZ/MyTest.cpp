#include "MyTest.H"

#include <AMReX.H>
#include <AMReX_Algorithm.H>
#include <AMReX_Arena.H>
#include <AMReX_BLassert.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_EB2.H>
#include <AMReX_EB2_IF_Box.H>
#include <AMReX_EB2_IF_Union.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_EBCellFlag.H>
#include <AMReX_FabArrayUtility.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_GpuControl.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_Math.H>
#include <AMReX_MLEBNodeFVLap_K.H>
#include <AMReX_MLEBNodeFVLaplacian.H>
#include <AMReX_MLLinOp.H>
#include <AMReX_MLNodeLinOp.H>
#include <AMReX_MLMG.H>
#include <AMReX_MultiCutFab.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <utility>

using namespace amrex;

namespace {

class HallRZDiagnosticLinOp
    : public MLEBNodeFVLaplacian
{
public:
    using MLEBNodeFVLaplacian::MLEBNodeFVLaplacian;
    using MLLinOpT<MultiFab>::getNGrowVectRestriction;
    using MLLinOpT<MultiFab>::make;
};

Real overlap (Real alo, Real ahi, Real blo, Real bhi) noexcept
{
    return amrex::max(Real(0.0), amrex::min(ahi,bhi) - amrex::max(alo,blo));
}

bool contains (Real lo, Real hi, Real x, Real eps) noexcept
{
    return x >= lo-eps && x <= hi+eps;
}

std::string fmt (Real v)
{
    std::ostringstream os;
    os << std::scientific << std::setprecision(12) << v;
    return os.str();
}

struct RAPSplitNorms {
    Real global = 0.0;
    Real eb = 0.0;
    Real sliver = 0.0;
    Real regular = 0.0;
    Long global_count = 0;
    Long eb_count = 0;
    Long sliver_count = 0;
    Long regular_count = 0;
};

struct TailExactNode {
    int i = 0;
    int j = 0;
    int k = 0;
};

struct TailExactMatrixStats {
    Long dof = 0;
    Long nnz = 0;
    Long nan_inf_count = 0;
    Real nnz_row_min = 0.0;
    Real nnz_row_p50 = 0.0;
    Real nnz_row_p95 = 0.0;
    Real nnz_row_max = 0.0;
    Real row_sum_abs_min = 0.0;
    Real row_sum_abs_p50 = 0.0;
    Real row_sum_abs_max = 0.0;
    Real diag_min = 0.0;
    Real diag_p50 = 0.0;
    Real diag_max = 0.0;
    Real off_abs_sum_min = 0.0;
    Real off_abs_sum_p50 = 0.0;
    Real off_abs_sum_max = 0.0;
    Real diag_margin_min = 0.0;
    Real diag_margin_p01 = 0.0;
    Real diag_margin_p05 = 0.0;
    Real diag_margin_p50 = 0.0;
};

struct TailExactSolveResult {
    bool ok = false;
    std::string failure;
    int iterations = 0;
    Real residual_norm = 0.0;
    Real relative_residual = std::numeric_limits<Real>::infinity();
    amrex::Vector<Real> x;
};

struct TailDenseLUFactor {
    bool ok = false;
    std::string failure;
    Long n = 0;
    Real pivot_tol = 0.0;
    amrex::Vector<Real> lu;
    amrex::Vector<Long> pivots;
};

struct TailDenseNullspaceInfo {
    Long n = 0;
    Long rank = 0;
    Long nullity = 0;
    Real max_abs_a = 0.0;
    Real pivot_tol = 0.0;
    Real min_pivot_abs = 0.0;
    Real max_pivot_abs = 0.0;
    amrex::Vector<Long> pivot_cols;
    amrex::Vector<Long> free_cols;
    amrex::Vector<amrex::Vector<Real> > modes;
};

struct TailColumnMetric {
    Long col = 0;
    TailExactNode node;
    Real global = 0.0;
    Real eb = 0.0;
    Real sliver = 0.0;
    Real regular = 0.0;
    Real energy = 0.0;
    Real rhs = 0.0;
    Real coeff = 0.0;
};

using SparseRow = Vector<std::pair<Long,Real> >;

struct HarmonicSparseRowPatternSummary {
    Long rows = 0;
    Long nnz = 0;
    Long empty_rows = 0;
    Long min_row_nnz = 0;
    Long p50_row_nnz = 0;
    Long p95_row_nnz = 0;
    Long max_row_nnz = 0;
};

struct HarmonicSparseRowOps {
    static void addEntry (Vector<SparseRow>& rows, Long r, Long c, Real v)
    {
        if (v != Real(0.0)) {
            rows[static_cast<std::size_t>(r)].push_back(std::make_pair(c, v));
        }
    }

    static Long countNnz (Vector<SparseRow> const& rows)
    {
        Long n = 0;
        for (auto const& row : rows) {
            n += static_cast<Long>(row.size());
        }
        return n;
    }

    static HarmonicSparseRowPatternSummary patternSummary (
        Vector<SparseRow> const& rows)
    {
        Vector<Long> nnz_per_row(rows.size(), 0);
        Long empty = 0;
        Long max_nnz = 0;
        for (Long r = 0; r < static_cast<Long>(rows.size()); ++r) {
            Long const n =
                static_cast<Long>(rows[static_cast<std::size_t>(r)].size());
            nnz_per_row[static_cast<std::size_t>(r)] = n;
            if (n == 0) { ++empty; }
            max_nnz = amrex::max(max_nnz, n);
        }
        if (!nnz_per_row.empty()) {
            std::sort(nnz_per_row.begin(), nnz_per_row.end());
        }
        auto percentile = [&] (Real q) {
            if (nnz_per_row.empty()) { return Long(0); }
            Long const n = static_cast<Long>(nnz_per_row.size());
            Long const idx = amrex::min(
                n-1, amrex::max(Long(0), Long(std::floor(q*Real(n-1)))));
            return nnz_per_row[static_cast<std::size_t>(idx)];
        };
        HarmonicSparseRowPatternSummary s;
        s.rows = static_cast<Long>(rows.size());
        s.empty_rows = empty;
        s.min_row_nnz = percentile(Real(0.0));
        s.p50_row_nnz = percentile(Real(0.5));
        s.p95_row_nnz = percentile(Real(0.95));
        s.max_row_nnz = max_nnz;
        for (auto const n : nnz_per_row) { s.nnz += n; }
        return s;
    }

    static Long patternMismatchCount (Vector<SparseRow> const& xrows,
                                      Vector<SparseRow> const& yrows)
    {
        Long mismatch = 0;
        Long const nrows = static_cast<Long>(xrows.size());
        for (Long r = 0; r < nrows; ++r) {
            SparseRow const& xr = xrows[static_cast<std::size_t>(r)];
            SparseRow const& yr = yrows[static_cast<std::size_t>(r)];
            bool same = (xr.size() == yr.size());
            if (same) {
                for (Long k = 0; k < static_cast<Long>(xr.size()); ++k) {
                    if (xr[static_cast<std::size_t>(k)].first !=
                        yr[static_cast<std::size_t>(k)].first)
                    {
                        same = false;
                        break;
                    }
                }
            }
            if (!same) { ++mismatch; }
        }
        return mismatch;
    }

    static std::pair<Long,Long> patternExtraMissingCount (
        Vector<SparseRow> const& xrows, Vector<SparseRow> const& yrows)
    {
        Long extra = 0;
        Long missing = 0;
        Long const nrows = static_cast<Long>(xrows.size());
        for (Long r = 0; r < nrows; ++r) {
            SparseRow const& xr = xrows[static_cast<std::size_t>(r)];
            SparseRow const& yr = yrows[static_cast<std::size_t>(r)];
            Long ix = 0;
            Long iy = 0;
            while (ix < static_cast<Long>(xr.size()) ||
                   iy < static_cast<Long>(yr.size()))
            {
                if (iy >= static_cast<Long>(yr.size()) ||
                    (ix < static_cast<Long>(xr.size()) &&
                     xr[static_cast<std::size_t>(ix)].first <
                     yr[static_cast<std::size_t>(iy)].first))
                {
                    ++extra;
                    ++ix;
                } else if (ix >= static_cast<Long>(xr.size()) ||
                           yr[static_cast<std::size_t>(iy)].first <
                           xr[static_cast<std::size_t>(ix)].first)
                {
                    ++missing;
                    ++iy;
                } else {
                    ++ix;
                    ++iy;
                }
            }
        }
        return std::make_pair(extra, missing);
    }

    static Vector<Real> applyRows (Vector<SparseRow> const& rows,
                                   Vector<Real> const& x)
    {
        Vector<Real> y(rows.size(), Real(0.0));
        for (Long r = 0; r < static_cast<Long>(rows.size()); ++r) {
            for (auto const& cv : rows[static_cast<std::size_t>(r)]) {
                y[static_cast<std::size_t>(r)] +=
                    cv.second * x[static_cast<std::size_t>(cv.first)];
            }
        }
        return y;
    }

    static Real denseNorm (Vector<Real> const& v)
    {
        Real n2 = Real(0.0);
        for (Real x : v) { n2 += x*x; }
        return std::sqrt(amrex::max(Real(0.0), n2));
    }

    static Real relVecDiff (Vector<Real> const& x, Vector<Real> const& y)
    {
        Real d2 = Real(0.0);
        Real r2 = Real(0.0);
        for (std::size_t i = 0; i < x.size(); ++i) {
            Real const d = x[i] - y[i];
            d2 += d*d;
            r2 += y[i]*y[i];
        }
        return std::sqrt(amrex::max(Real(0.0), d2)) /
            amrex::max(Real(1.e-300),
                       std::sqrt(amrex::max(Real(0.0), r2)));
    }

    static Real rowValue (SparseRow const& row, Long c)
    {
        for (auto const& cv : row) {
            if (cv.first == c) { return cv.second; }
        }
        return Real(0.0);
    }

    static Real rowsRelDiff (Vector<SparseRow> const& xrows,
                             Vector<SparseRow> const& yrows,
                             Long ncols)
    {
        Real d2 = Real(0.0);
        Real r2 = Real(0.0);
        for (Long r = 0; r < static_cast<Long>(xrows.size()); ++r) {
            for (Long c = 0; c < ncols; ++c) {
                Real const x =
                    rowValue(xrows[static_cast<std::size_t>(r)], c);
                Real const y =
                    rowValue(yrows[static_cast<std::size_t>(r)], c);
                Real const d = x-y;
                d2 += d*d;
                r2 += y*y;
            }
        }
        return std::sqrt(amrex::max(Real(0.0), d2)) /
            amrex::max(Real(1.e-300),
                       std::sqrt(amrex::max(Real(0.0), r2)));
    }
};

struct HarmonicLocalStencilCache {
    Long nf = 0;
    Long nc = 0;
    Long owned_full_rows = 0;
    Long stencil_terms = 0;
    Real copy_seconds = Real(0.0);
    Real flatten_seconds = Real(0.0);
    Real map_seconds = Real(0.0);
    Real value_seconds = Real(0.0);
    Real reduce_seconds = Real(0.0);
    Real sparse_seconds = Real(0.0);
    Vector<SparseRow> aff_rows;
    Vector<SparseRow> afc_rows;
    Vector<SparseRow> acf_rows;
    Vector<SparseRow> acc_rows;

    Long nnz () const
    {
        return HarmonicSparseRowOps::countNnz(aff_rows) +
               HarmonicSparseRowOps::countNnz(afc_rows) +
               HarmonicSparseRowOps::countNnz(acf_rows) +
               HarmonicSparseRowOps::countNnz(acc_rows);
    }

    Long estimatedBytes () const
    {
        return nnz() * static_cast<Long>(sizeof(std::pair<Long,Real>));
    }

    std::string statsLine (char const* tag) const
    {
        std::ostringstream os;
        os << tag
           << ": nnz=" << nnz()
           << ", estimated_bytes=" << estimatedBytes()
           << ", aff_nnz=" << HarmonicSparseRowOps::countNnz(aff_rows)
           << ", afc_nnz=" << HarmonicSparseRowOps::countNnz(afc_rows)
           << ", acf_nnz=" << HarmonicSparseRowOps::countNnz(acf_rows)
           << ", acc_nnz=" << HarmonicSparseRowOps::countNnz(acc_rows);
        return os.str();
    }

    std::string pipelineLine (
        char const* tag, Real sx_seconds, Real rhs_seconds, Real total_seconds,
        Long nlev, Long node_count, Long cell_count) const
    {
        std::ostringstream os;
        os << tag << ": "
           << "copy_seconds=" << copy_seconds
           << ", flatten_seconds=" << flatten_seconds
           << ", map_seconds=" << map_seconds
           << ", value_seconds=" << value_seconds
           << ", reduce_seconds=" << reduce_seconds
           << ", sparse_seconds=" << sparse_seconds
           << ", sx_seconds=" << sx_seconds
           << ", rhs_seconds=" << rhs_seconds
           << ", total_seconds=" << total_seconds
           << ", nlev=" << nlev
           << ", nf=" << nf
           << ", nc=" << nc
           << ", node_count=" << node_count
           << ", cell_count=" << cell_count
           << ", owned_full_rows=" << owned_full_rows
           << ", stencil_terms=" << stencil_terms
           << ", output_nnz=" << nnz();
        return os.str();
    }

    void defineFromRows (
        Long nf_in, Long nc_in, Long owned_full_rows_in,
        Long stencil_terms_in, Real copy_seconds_in,
        Real flatten_seconds_in, Real map_seconds_in, Real value_seconds_in,
        Real reduce_seconds_in, Real sparse_seconds_in,
        Vector<SparseRow> const& aff_rows_in,
        Vector<SparseRow> const& afc_rows_in,
        Vector<SparseRow> const& acf_rows_in,
        Vector<SparseRow> const& acc_rows_in)
    {
        nf = nf_in;
        nc = nc_in;
        owned_full_rows = owned_full_rows_in;
        stencil_terms = stencil_terms_in;
        copy_seconds = copy_seconds_in;
        flatten_seconds = flatten_seconds_in;
        map_seconds = map_seconds_in;
        value_seconds = value_seconds_in;
        reduce_seconds = reduce_seconds_in;
        sparse_seconds = sparse_seconds_in;
        aff_rows = aff_rows_in;
        afc_rows = afc_rows_in;
        acf_rows = acf_rows_in;
        acc_rows = acc_rows_in;
    }

    static Vector<Real> applySFromRows (
        Vector<SparseRow> const& aff_in, Vector<SparseRow> const& afc_in,
        Vector<SparseRow> const& acf_in, Vector<SparseRow> const& acc_in,
        Vector<SparseRow> const& h_rows, Vector<SparseRow> const& h_cols,
        Vector<Real> const& xc_in)
    {
        Long const nf_in = static_cast<Long>(aff_in.size());
        Long const nc_in = static_cast<Long>(acc_in.size());
        Vector<Real> hf = HarmonicSparseRowOps::applyRows(h_rows, xc_in);
        Vector<Real> yf = HarmonicSparseRowOps::applyRows(aff_in, hf);
        Vector<Real> afcx = HarmonicSparseRowOps::applyRows(afc_in, xc_in);
        for (Long i = 0; i < nf_in; ++i) {
            yf[static_cast<std::size_t>(i)] += afcx[static_cast<std::size_t>(i)];
        }
        Vector<Real> yc = HarmonicSparseRowOps::applyRows(acf_in, hf);
        Vector<Real> accx = HarmonicSparseRowOps::applyRows(acc_in, xc_in);
        for (Long c = 0; c < nc_in; ++c) {
            yc[static_cast<std::size_t>(c)] += accx[static_cast<std::size_t>(c)];
        }
        Vector<Real> out = yc;
        Vector<Real> hty = HarmonicSparseRowOps::applyRows(h_cols, yf);
        for (Long c = 0; c < nc_in; ++c) {
            out[static_cast<std::size_t>(c)] += hty[static_cast<std::size_t>(c)];
        }
        return out;
    }

    Vector<Real> applyS (Vector<Real> const& xc_in,
                         Vector<SparseRow> const& h_rows,
                         Vector<SparseRow> const& h_cols) const
    {
        return applySFromRows(
            aff_rows, afc_rows, acf_rows, acc_rows, h_rows, h_cols, xc_in);
    }

    static Vector<Real> makeRhsFromRows (
        Vector<SparseRow> const& aff_in, Vector<SparseRow> const& acf_in,
        Vector<Real> const& gf, Vector<Real> const& rhsf,
        Vector<Real> const& rhs_level_in,
        Vector<Long> const& c_dofs_level_in,
        Vector<SparseRow> const& h_cols, bool use_particular)
    {
        Long const nf_in = static_cast<Long>(aff_in.size());
        Long const nc_in = static_cast<Long>(acf_in.size());
        Vector<Real> affg = HarmonicSparseRowOps::applyRows(aff_in, gf);
        Vector<Real> rhsproj_f = rhsf;
        if (use_particular) {
            for (Long i = 0; i < nf_in; ++i) {
                rhsproj_f[static_cast<std::size_t>(i)] -=
                    affg[static_cast<std::size_t>(i)];
            }
        }
        Vector<Real> rhsproj_c(static_cast<std::size_t>(nc_in), Real(0.0));
        for (Long c = 0; c < nc_in; ++c) {
            Long const oc = c_dofs_level_in[static_cast<std::size_t>(c)];
            rhsproj_c[static_cast<std::size_t>(c)] =
                rhs_level_in[static_cast<std::size_t>(oc)];
        }
        if (use_particular) {
            Vector<Real> acfg = HarmonicSparseRowOps::applyRows(acf_in, gf);
            for (Long c = 0; c < nc_in; ++c) {
                rhsproj_c[static_cast<std::size_t>(c)] -=
                    acfg[static_cast<std::size_t>(c)];
            }
        }
        Vector<Real> rhs_out = rhsproj_c;
        Vector<Real> htrhsf = HarmonicSparseRowOps::applyRows(h_cols, rhsproj_f);
        for (Long c = 0; c < nc_in; ++c) {
            rhs_out[static_cast<std::size_t>(c)] +=
                htrhsf[static_cast<std::size_t>(c)];
        }
        return rhs_out;
    }

    Vector<Real> makeRhs (
        Vector<Real> const& gf, Vector<Real> const& rhsf,
        Vector<Real> const& rhs_level_in,
        Vector<Long> const& c_dofs_level_in,
        Vector<SparseRow> const& h_cols, bool use_particular) const
    {
        return makeRhsFromRows(
            aff_rows, acf_rows, gf, rhsf, rhs_level_in, c_dofs_level_in,
            h_cols, use_particular);
    }
};

struct HarmonicSparseBlockAccumulator {
    Vector<SparseRow> aff_rows;
    Vector<SparseRow> afc_rows;
    Vector<SparseRow> acf_rows;
    Vector<SparseRow> acc_rows;
    Long hits = 0;
    Long misses = 0;

    static Vector<SparseRow> zeroLike (Vector<SparseRow> const& pattern_rows)
    {
        Vector<SparseRow> rows(pattern_rows.size());
        for (Long r = 0; r < static_cast<Long>(pattern_rows.size()); ++r) {
            auto const& pattern = pattern_rows[static_cast<std::size_t>(r)];
            auto& row = rows[static_cast<std::size_t>(r)];
            row.reserve(pattern.size());
            for (auto const& cv : pattern) {
                row.push_back(std::make_pair(cv.first, Real(0.0)));
            }
        }
        return rows;
    }

    void define (Vector<SparseRow> const& aff_pattern,
                 Vector<SparseRow> const& afc_pattern,
                 Vector<SparseRow> const& acf_pattern,
                 Vector<SparseRow> const& acc_pattern)
    {
        aff_rows = zeroLike(aff_pattern);
        afc_rows = zeroLike(afc_pattern);
        acf_rows = zeroLike(acf_pattern);
        acc_rows = zeroLike(acc_pattern);
        hits = 0;
        misses = 0;
    }

    void addTo (Vector<SparseRow>& rows, Long r, Long c, Real val)
    {
        if (val == Real(0.0) || r < 0 || r >= static_cast<Long>(rows.size())) {
            return;
        }
        auto& row = rows[static_cast<std::size_t>(r)];
        for (auto& cv : row) {
            if (cv.first == c) {
                cv.second += val;
                ++hits;
                return;
            }
        }
        ++misses;
    }

    void addEff (Long row_eff, Long col_eff, Real val,
                 Vector<Long> const& eff_to_f,
                 Vector<Long> const& eff_to_c)
    {
        if (val == Real(0.0) || row_eff < 0 || col_eff < 0) {
            return;
        }
        Long const rf = eff_to_f[static_cast<std::size_t>(row_eff)];
        Long const rc = eff_to_c[static_cast<std::size_t>(row_eff)];
        Long const cf = eff_to_f[static_cast<std::size_t>(col_eff)];
        Long const cc = eff_to_c[static_cast<std::size_t>(col_eff)];
        if (rf >= 0 && cf >= 0) {
            addTo(aff_rows, rf, cf, val);
        } else if (rf >= 0 && cc >= 0) {
            addTo(afc_rows, rf, cc, val);
        } else if (rc >= 0 && cf >= 0) {
            addTo(acf_rows, rc, cf, val);
        } else if (rc >= 0 && cc >= 0) {
            addTo(acc_rows, rc, cc, val);
        }
    }

    static void reduceRows (Vector<SparseRow>& rows)
    {
        Long total = 0;
        for (auto const& row : rows) {
            total += static_cast<Long>(row.size());
        }
        Vector<Real> values(static_cast<std::size_t>(total), Real(0.0));
        Long k = 0;
        for (auto const& row : rows) {
            for (auto const& cv : row) {
                values[static_cast<std::size_t>(k++)] = cv.second;
            }
        }
        if (!values.empty()) {
            ParallelDescriptor::ReduceRealSum(
                values.data(), static_cast<int>(values.size()));
        }
        k = 0;
        for (auto& row : rows) {
            for (auto& cv : row) {
                cv.second = values[static_cast<std::size_t>(k++)];
            }
        }
    }

    void reduce ()
    {
        reduceRows(aff_rows);
        reduceRows(afc_rows);
        reduceRows(acf_rows);
        reduceRows(acc_rows);
        ParallelDescriptor::ReduceLongSum(hits);
        ParallelDescriptor::ReduceLongSum(misses);
    }

    Long nnz () const
    {
        return HarmonicSparseRowOps::countNnz(aff_rows) +
               HarmonicSparseRowOps::countNnz(afc_rows) +
               HarmonicSparseRowOps::countNnz(acf_rows) +
               HarmonicSparseRowOps::countNnz(acc_rows);
    }

    Long estimatedBytes () const
    {
        return nnz() * static_cast<Long>(sizeof(std::pair<Long,Real>));
    }
};

struct HarmonicLocalStencilValueFillStats {
    Long owned_full_rows = 0;
    Long stencil_terms = 0;
    Real seconds = Real(0.0);
};

struct HarmonicLocalStencilFlatData {
    int geom_ncomp = 5;
    int robin_ncomp = 12;
    int robin_active_ncomp = 4;
    Real copy_seconds = Real(0.0);
    Real flatten_seconds = Real(0.0);
    std::unique_ptr<MultiFab> geom_mf;
    std::unique_ptr<MultiFab> op_mf;
    std::unique_ptr<MultiFab> flux_mf;
    std::unique_ptr<MultiFab> robin_mf;
    std::unique_ptr<iMultiFab> robin_active_mf;
    Vector<Real> geom_flat;
    Vector<Real> op_flat;
    Vector<Real> flux_flat;
    Vector<Real> robin_flat;
    Vector<int> robin_active_flat;

    static std::unique_ptr<MultiFab> makeManagedMFCopy (
        MultiFab const* src, Periodicity const& period)
    {
        if (src == nullptr) {
            return nullptr;
        }
        auto dst = std::make_unique<MultiFab>(
            src->boxArray(), src->DistributionMap(),
            src->nComp(), src->nGrowVect(),
            MFInfo().SetArena(The_Managed_Arena()));
        dst->setVal(Real(0.0));
        dst->ParallelCopy(
            *src, 0, 0, src->nComp(),
            src->nGrowVect(), src->nGrowVect(), period);
        return dst;
    }

    static std::unique_ptr<iMultiFab> makeManagedIMFCopy (
        iMultiFab const* src, Periodicity const& period)
    {
        if (src == nullptr) {
            return nullptr;
        }
        auto dst = std::make_unique<iMultiFab>(
            src->boxArray(), src->DistributionMap(),
            src->nComp(), src->nGrowVect(),
            MFInfo().SetArena(The_Managed_Arena()));
        dst->setVal(0);
        dst->ParallelCopy(
            *src, 0, 0, src->nComp(),
            src->nGrowVect(), src->nGrowVect(), period);
        return dst;
    }

    static Long nodeIndex (Box const& ndom, int nx, int ii, int jj)
    {
        return (ii - ndom.smallEnd(0)) + nx * (jj - ndom.smallEnd(1));
    }

    static Vector<Real> fillNodeMFFlat (
        MultiFab const* mf, Box const& ndom, int ncomp)
    {
        Vector<Real> flat(
            static_cast<std::size_t>(ndom.numPts()) *
            static_cast<std::size_t>(ncomp), Real(0.0));
        if (mf == nullptr) {
            return flat;
        }
        int const nc = amrex::min(ncomp, mf->nComp());
        int const nx = ndom.length(0);
        for (MFIter mfi(*mf); mfi.isValid(); ++mfi) {
            Box bx = (*mf)[mfi].box();
            bx &= ndom;
            auto const& a = mf->const_array(mfi);
            for (int jj = bx.smallEnd(1); jj <= bx.bigEnd(1); ++jj) {
                for (int ii = bx.smallEnd(0); ii <= bx.bigEnd(0); ++ii) {
                    Long const idx = nodeIndex(ndom, nx, ii, jj);
                    for (int n = 0; n < nc; ++n) {
                        flat[static_cast<std::size_t>(idx*ncomp + n)] =
                            a(ii,jj,0,n);
                    }
                }
            }
        }
        return flat;
    }

    static Vector<int> fillNodeIMFFlat (
        iMultiFab const* mf, Box const& ndom, int ncomp)
    {
        Vector<int> flat(
            static_cast<std::size_t>(ndom.numPts()) *
            static_cast<std::size_t>(ncomp), 0);
        if (mf == nullptr) {
            return flat;
        }
        int const nc = amrex::min(ncomp, mf->nComp());
        int const nx = ndom.length(0);
        for (MFIter mfi(*mf); mfi.isValid(); ++mfi) {
            Box bx = (*mf)[mfi].box();
            bx &= ndom;
            auto const& a = mf->const_array(mfi);
            for (int jj = bx.smallEnd(1); jj <= bx.bigEnd(1); ++jj) {
                for (int ii = bx.smallEnd(0); ii <= bx.bigEnd(0); ++ii) {
                    Long const idx = nodeIndex(ndom, nx, ii, jj);
                    for (int n = 0; n < nc; ++n) {
                        flat[static_cast<std::size_t>(idx*ncomp + n)] =
                            a(ii,jj,0,n);
                    }
                }
            }
        }
        return flat;
    }

    static Long cellIndex (Box const& cc_domain, int nx, int ii, int jj)
    {
        return (ii - cc_domain.smallEnd(0)) +
            nx * (jj - cc_domain.smallEnd(1));
    }

    static Vector<Real> fillCellMFFlat (
        MultiFab const* mf, Box const& cc_domain, int ncomp)
    {
        Vector<Real> flat(
            static_cast<std::size_t>(cc_domain.numPts()) *
            static_cast<std::size_t>(ncomp), Real(0.0));
        if (mf == nullptr) {
            return flat;
        }
        int const nc = amrex::min(ncomp, mf->nComp());
        int const nx = cc_domain.length(0);
        for (MFIter mfi(*mf); mfi.isValid(); ++mfi) {
            Box bx = (*mf)[mfi].box();
            bx &= cc_domain;
            auto const& a = mf->const_array(mfi);
            for (int jj = bx.smallEnd(1); jj <= bx.bigEnd(1); ++jj) {
                for (int ii = bx.smallEnd(0); ii <= bx.bigEnd(0); ++ii) {
                    Long const idx = cellIndex(cc_domain, nx, ii, jj);
                    for (int n = 0; n < nc; ++n) {
                        flat[static_cast<std::size_t>(idx*ncomp + n)] =
                            a(ii,jj,0,n);
                    }
                }
            }
        }
        return flat;
    }

    void define (MLEBNodeFVLaplacian& linop, int mglev,
                 Box const& ndom, Box const& cc_domain)
    {
        auto const& geom = linop.Geom(0, mglev);
        Real const copy_t0 = amrex::second();
        geom_mf = makeManagedMFCopy(
            linop.diagnosticGetEBFVMNodalGeometry(0, mglev),
            geom.periodicity());
        op_mf = makeManagedMFCopy(
            linop.diagnosticGetEBFVMOpRecords(0, mglev),
            geom.periodicity());
        flux_mf = makeManagedMFCopy(
            linop.diagnosticGetEBFVMFluxRecords(0, mglev),
            geom.periodicity());
        robin_mf = makeManagedMFCopy(
            linop.diagnosticGetRobinBCDataMG(0, mglev),
            geom.periodicity());
        robin_active_mf = makeManagedIMFCopy(
            linop.diagnosticGetRobinActiveMask(0, mglev),
            geom.periodicity());
        Gpu::streamSynchronize();
        copy_seconds = amrex::second() - copy_t0;

        Real const flatten_t0 = amrex::second();
        geom_flat = fillNodeMFFlat(geom_mf.get(), ndom, geom_ncomp);
        op_flat = fillNodeMFFlat(
            op_mf.get(), ndom, mlebndfvlap_eb_fvm_op_ncomp);
        robin_flat = fillNodeMFFlat(robin_mf.get(), ndom, robin_ncomp);
        robin_active_flat = fillNodeIMFFlat(
            robin_active_mf.get(), ndom, robin_active_ncomp);
        flux_flat = fillCellMFFlat(
            flux_mf.get(), cc_domain, mlebndfvlap_eb_flux_ncomp);
        flatten_seconds = amrex::second() - flatten_t0;
    }
};

struct HarmonicLocalStencilValueFillInput {
    Box ndom;
    Box cc_domain;
    int local_nx_nodes = 0;
    int local_nx_cells = 0;
    int geom_ncomp = 0;
    int robin_ncomp = 0;
    int robin_active_ncomp = 0;
    Real dx0 = Real(0.0);
    Real dx1 = Real(0.0);
    Real rlo = Real(0.0);
    int ilo_dom = 0;
    Real sigma0 = Real(0.0);
    Real sigma1 = Real(0.0);
    Real alpha = Real(0.0);
    bool is_rz = false;
    bool has_robin = false;
    bool has_flux = false;
    Real node_vol = Real(0.0);
    Vector<Real> const* geom_flat = nullptr;
    Vector<Real> const* op_flat = nullptr;
    Vector<Real> const* robin_flat = nullptr;
    Vector<int> const* robin_active_flat = nullptr;
    Vector<Real> const* flux_flat = nullptr;
    Vector<Long> const* full_to_eff = nullptr;

    void define (
        Box const& a_ndom, Box const& a_cc_domain,
        int a_local_nx_nodes, int a_local_nx_cells,
        int a_geom_ncomp, int a_robin_ncomp, int a_robin_active_ncomp,
        Real a_dx0, Real a_dx1, Real a_rlo, int a_ilo_dom,
        Real a_sigma0, Real a_sigma1, Real a_alpha,
        bool a_is_rz, bool a_has_robin, bool a_has_flux,
        Vector<Real> const& a_geom_flat, Vector<Real> const& a_op_flat,
        Vector<Real> const& a_robin_flat,
        Vector<int> const& a_robin_active_flat,
        Vector<Real> const& a_flux_flat,
        Vector<Long> const& a_full_to_eff)
    {
        ndom = a_ndom;
        cc_domain = a_cc_domain;
        local_nx_nodes = a_local_nx_nodes;
        local_nx_cells = a_local_nx_cells;
        geom_ncomp = a_geom_ncomp;
        robin_ncomp = a_robin_ncomp;
        robin_active_ncomp = a_robin_active_ncomp;
        dx0 = a_dx0;
        dx1 = a_dx1;
        rlo = a_rlo;
        ilo_dom = a_ilo_dom;
        sigma0 = a_sigma0;
        sigma1 = a_sigma1;
        alpha = a_alpha;
        is_rz = a_is_rz;
        has_robin = a_has_robin;
        has_flux = a_has_flux;
        node_vol = Real(0.25)*dx0*dx1;
        geom_flat = &a_geom_flat;
        op_flat = &a_op_flat;
        robin_flat = &a_robin_flat;
        robin_active_flat = &a_robin_active_flat;
        flux_flat = &a_flux_flat;
        full_to_eff = &a_full_to_eff;
    }

    bool validNode (int ii, int jj) const
    {
        return ii >= ndom.smallEnd(0) && ii <= ndom.bigEnd(0) &&
               jj >= ndom.smallEnd(1) && jj <= ndom.bigEnd(1);
    }

    bool validCell (int ii, int jj) const
    {
        return ii >= cc_domain.smallEnd(0) && ii <= cc_domain.bigEnd(0) &&
               jj >= cc_domain.smallEnd(1) && jj <= cc_domain.bigEnd(1);
    }

    Long domainNodeIndex (int ii, int jj) const
    {
        return (ii - ndom.smallEnd(0)) +
            local_nx_nodes * (jj - ndom.smallEnd(1));
    }

    Long cellIndex (int ii, int jj) const
    {
        return (ii - cc_domain.smallEnd(0)) +
            local_nx_cells * (jj - cc_domain.smallEnd(1));
    }

    Long fullToEff (int ii, int jj) const
    {
        if (!validNode(ii,jj) || full_to_eff == nullptr) {
            return Long(-1);
        }
        return (*full_to_eff)[static_cast<std::size_t>(domainNodeIndex(ii,jj))];
    }

    Real nodeValue (Vector<Real> const& flat, int ncomp,
                    int ii, int jj, int comp) const
    {
        if (!validNode(ii,jj) || comp < 0 || comp >= ncomp) {
            return Real(0.0);
        }
        Long const idx = domainNodeIndex(ii,jj);
        return flat[static_cast<std::size_t>(idx*ncomp + comp)];
    }

    int nodeIntValue (Vector<int> const& flat, int ncomp,
                      int ii, int jj, int comp) const
    {
        if (!validNode(ii,jj) || comp < 0 || comp >= ncomp) {
            return 0;
        }
        Long const idx = domainNodeIndex(ii,jj);
        return flat[static_cast<std::size_t>(idx*ncomp + comp)];
    }

    Real cellValue (Vector<Real> const& flat, int ncomp,
                    int ii, int jj, int comp) const
    {
        if (!validCell(ii,jj) || comp < 0 || comp >= ncomp) {
            return Real(0.0);
        }
        Long const idx = cellIndex(ii,jj);
        return flat[static_cast<std::size_t>(idx*ncomp + comp)];
    }

    Real geom (int ii, int jj, int comp) const
    {
        return nodeValue(*geom_flat, geom_ncomp, ii, jj, comp);
    }

    Real op (int ii, int jj, int comp) const
    {
        return nodeValue(*op_flat, mlebndfvlap_eb_fvm_op_ncomp, ii, jj, comp);
    }

    Real robin (int ii, int jj, int comp) const
    {
        return nodeValue(*robin_flat, robin_ncomp, ii, jj, comp);
    }

    int robinActive (int ii, int jj, int comp) const
    {
        return nodeIntValue(*robin_active_flat, robin_active_ncomp, ii, jj, comp);
    }

    Real flux (int ii, int jj, int comp) const
    {
        return cellValue(*flux_flat, mlebndfvlap_eb_flux_ncomp, ii, jj, comp);
    }

    Real rNode (int ii) const
    {
        return rlo + Real(ii)*dx0;
    }

    Real rzNodeMeasure (int ii) const
    {
        Real const rnode = rNode(ii);
        return (rlo == Real(0.0) && ii == ilo_dom)
            ? Real(0.25)*dx0 : amrex::max(rnode, Real(0.25)*dx0);
    }

    Real nodeMeasure (int ii, int jj) const
    {
        Real const vfac = is_rz ? rzNodeMeasure(ii) : Real(1.0);
        Real const v = geom(ii, jj, 0);
        return (v > Real(0.0)) ? v*vfac : node_vol*vfac;
    }

    void addFullCol (
        Long row_eff, int qi, int qj, Real val,
        HarmonicLocalStencilValueFillStats& stats,
        HarmonicSparseBlockAccumulator& sparse_accum,
        Vector<Long> const& eff_to_f,
        Vector<Long> const& eff_to_c) const
    {
        Long const col_eff = fullToEff(qi,qj);
        if (col_eff < 0) {
            return;
        }
        ++stats.stencil_terms;
        sparse_accum.addEff(row_eff, col_eff, val, eff_to_f, eff_to_c);
    }

    HarmonicLocalStencilValueFillStats fillValues (
        iMultiFab const& owner,
        HarmonicSparseBlockAccumulator& sparse_accum,
        Vector<Long> const& eff_to_f,
        Vector<Long> const& eff_to_c) const
    {
        HarmonicLocalStencilValueFillStats stats;
        Real const local_formula_t0 = amrex::second();

        for (MFIter mfi(owner); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.validbox();
            auto const& oa = owner.const_array(mfi);
            for (int jj = bx.smallEnd(1); jj <= bx.bigEnd(1); ++jj) {
                for (int ii = bx.smallEnd(0); ii <= bx.bigEnd(0); ++ii) {
                    if (oa(ii,jj,0) == 0) { continue; }
                    Long const row_eff = fullToEff(ii,jj);
                    if (row_eff < 0) { continue; }
                    ++stats.owned_full_rows;

                    Real diag = Real(0.0);
                    Real const cxm = op(ii, jj, mlebndfvlap_eb_fvm_op_xm_comp);
                    Real const cxp = op(ii, jj, mlebndfvlap_eb_fvm_op_xp_comp);
                    Real const cym = op(ii, jj, mlebndfvlap_eb_fvm_op_ym_comp);
                    Real const cyp = op(ii, jj, mlebndfvlap_eb_fvm_op_yp_comp);
                    if (cxm != Real(0.0)) {
                        diag -= cxm;
                        addFullCol(row_eff, ii-1, jj, cxm,
                                   stats, sparse_accum, eff_to_f, eff_to_c);
                    }
                    if (cxp != Real(0.0)) {
                        diag -= cxp;
                        addFullCol(row_eff, ii+1, jj, cxp,
                                   stats, sparse_accum, eff_to_f, eff_to_c);
                    }
                    if (cym != Real(0.0)) {
                        diag -= cym;
                        addFullCol(row_eff, ii, jj-1, cym,
                                   stats, sparse_accum, eff_to_f, eff_to_c);
                    }
                    if (cyp != Real(0.0)) {
                        diag -= cyp;
                        addFullCol(row_eff, ii, jj+1, cyp,
                                   stats, sparse_accum, eff_to_f, eff_to_c);
                    }

                    Real const V = geom(ii, jj, 0);
                    Real const rnode = rNode(ii);
                    Real const rcv = rzNodeMeasure(ii);
                    if (is_rz && rnode != Real(0.0) &&
                        alpha != Real(0.0) && V > Real(0.0))
                    {
                        diag -= alpha / (rnode*rnode) * V * rcv;
                    }

                    if (has_robin && V > Real(0.0) && is_rz) {
                        if (ii == ndom.smallEnd(0) && robinActive(ii, jj, 0) > 0) {
                            Real const a = robin(ii, jj, 0);
                            Real const b = robin(ii, jj, 1);
                            if (b != Real(0.0)) {
                                diag += sigma0 * geom(ii, jj, 1) * rnode * (a/b);
                            }
                        }
                        if (ii == ndom.bigEnd(0) && robinActive(ii, jj, 1) > 0) {
                            Real const a = robin(ii, jj, 3);
                            Real const b = robin(ii, jj, 4);
                            if (b != Real(0.0)) {
                                diag -= sigma0 * geom(ii, jj, 2) * rnode * (a/b);
                            }
                        }
                        if (jj == ndom.smallEnd(1) && robinActive(ii, jj, 2) > 0) {
                            Real const a = robin(ii, jj, 6);
                            Real const b = robin(ii, jj, 7);
                            if (b != Real(0.0)) {
                                diag += sigma1 * geom(ii, jj, 3) * rcv * (a/b);
                            }
                        }
                        if (jj == ndom.bigEnd(1) && robinActive(ii, jj, 3) > 0) {
                            Real const a = robin(ii, jj, 9);
                            Real const b = robin(ii, jj, 10);
                            if (b != Real(0.0)) {
                                diag -= sigma1 * geom(ii, jj, 4) * rcv * (a/b);
                            }
                        }
                    }

                    if (has_flux) {
                        int const ci[4] = {ii, ii-1, ii,   ii-1};
                        int const cj[4] = {jj, jj,   jj-1, jj-1};
                        int const tn[4] = {0, 1, 2, 3};
                        int const ni[4] = {0, 1, 0, 1};
                        int const nj[4] = {0, 0, 1, 1};
                        for (int m = 0; m < 4; ++m) {
                            int const ic = ci[m];
                            int const jc = cj[m];
                            if (!validCell(ic,jc)) {
                                continue;
                            }
                            Real const active_count = flux(
                                ic, jc, mlebndfvlap_eb_flux_active_comp);
                            if (active_count <= Real(0.0)) {
                                continue;
                            }
                            Real const mg = flux(ic, jc, mlebndfvlap_eb_flux_mg_comp);
                            Real const tau_i = flux(
                                ic, jc, mlebndfvlap_eb_flux_tau_comp+tn[m]);
                            if (mg == Real(0.0) || tau_i <= Real(0.0)) {
                                continue;
                            }
                            Real scale = Real(1.0);
                            if (!is_rz) {
                                Real const denom = nodeMeasure(ii, jj);
                                if (denom <= Real(0.0)) {
                                    continue;
                                }
                                scale = Real(1.0) / denom;
                            }
                            Real const row_factor = -scale * mg * tau_i;
                            if (active_count <= Real(1.0)) {
                                diag += row_factor * tau_i;
                            } else {
                                for (int n = 0; n < 4; ++n) {
                                    Real const tau_n = flux(
                                        ic, jc, mlebndfvlap_eb_flux_tau_comp+n);
                                    if (tau_n > Real(0.0)) {
                                        addFullCol(
                                            row_eff, ic+ni[n], jc+nj[n],
                                            row_factor * tau_n,
                                            stats, sparse_accum,
                                            eff_to_f, eff_to_c);
                                    }
                                }
                            }
                        }
                    }
                    addFullCol(row_eff, ii, jj, diag,
                               stats, sparse_accum, eff_to_f, eff_to_c);
                }
            }
        }
        stats.seconds = amrex::second() - local_formula_t0;
        return stats;
    }
};

struct HarmonicOwnershipStats {
    Vector<Long> eff_fanin;
    Vector<Long> fanin_positive;
    Long owner_node_local = 0;
    Long owner_mapped_local = 0;
    Long owner_unmapped_local = 0;
    Long owner_node_min = 0;
    Long owner_node_max = 0;
    Long owner_node_sum = 0;
    Long owner_mapped_min = 0;
    Long owner_mapped_max = 0;
    Long owner_mapped_sum = 0;
    Long owner_unmapped_sum = 0;
    Long eff_fanin_zero = 0;
    Long eff_fanin_sum = 0;
    Long agg_master_owner_sum = 0;
    Long agg_sliver_owner_sum = 0;
    Long agg_folded_sliver_owner_sum = 0;
    Long agg_orphan_sliver_owner_sum = 0;
    Long agg_other_owner_sum = 0;

    void define (Long nlev_dof)
    {
        eff_fanin.assign(static_cast<std::size_t>(nlev_dof), Long(0));
    }

    void addMasterOwner () { ++agg_master_owner_sum; }

    void addFoldedSliverOwner ()
    {
        ++agg_sliver_owner_sum;
        ++agg_folded_sliver_owner_sum;
    }

    void addOrphanSliverOwner ()
    {
        ++agg_sliver_owner_sum;
        ++agg_orphan_sliver_owner_sum;
    }

    void addOtherOwner () { ++agg_other_owner_sum; }

    void countOwnerMapping (iMultiFab const& owner, Box const& ndom,
                            Vector<Long> const& full_to_eff)
    {
        int const nx = ndom.length(0);
        auto domain_node_index = [&] (int ii, int jj) -> Long
        {
            return (ii - ndom.smallEnd(0)) + nx * (jj - ndom.smallEnd(1));
        };
        for (MFIter mfi(owner); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.validbox();
            auto const& oa = owner.const_array(mfi);
            for (int jj = bx.smallEnd(1); jj <= bx.bigEnd(1); ++jj) {
                for (int ii = bx.smallEnd(0); ii <= bx.bigEnd(0); ++ii) {
                    if (oa(ii,jj,0) == 0) { continue; }
                    ++owner_node_local;
                    Long const od = full_to_eff[static_cast<std::size_t>(
                        domain_node_index(ii,jj))];
                    if (od >= 0) {
                        ++owner_mapped_local;
                        eff_fanin[static_cast<std::size_t>(od)] += 1;
                    } else {
                        ++owner_unmapped_local;
                    }
                }
            }
        }
    }

    void reduce ()
    {
        owner_node_min = owner_node_local;
        owner_node_max = owner_node_local;
        owner_node_sum = owner_node_local;
        owner_mapped_min = owner_mapped_local;
        owner_mapped_max = owner_mapped_local;
        owner_mapped_sum = owner_mapped_local;
        owner_unmapped_sum = owner_unmapped_local;
        ParallelDescriptor::ReduceLongMin(owner_node_min);
        ParallelDescriptor::ReduceLongMax(owner_node_max);
        ParallelDescriptor::ReduceLongSum(owner_node_sum);
        ParallelDescriptor::ReduceLongMin(owner_mapped_min);
        ParallelDescriptor::ReduceLongMax(owner_mapped_max);
        ParallelDescriptor::ReduceLongSum(owner_mapped_sum);
        ParallelDescriptor::ReduceLongSum(owner_unmapped_sum);
        ParallelDescriptor::ReduceLongSum(agg_master_owner_sum);
        ParallelDescriptor::ReduceLongSum(agg_sliver_owner_sum);
        ParallelDescriptor::ReduceLongSum(agg_folded_sliver_owner_sum);
        ParallelDescriptor::ReduceLongSum(agg_orphan_sliver_owner_sum);
        ParallelDescriptor::ReduceLongSum(agg_other_owner_sum);
        if (!eff_fanin.empty()) {
            ParallelDescriptor::ReduceLongSum(
                eff_fanin.data(), static_cast<int>(eff_fanin.size()));
        }
        fanin_positive.clear();
        fanin_positive.reserve(eff_fanin.size());
        eff_fanin_zero = 0;
        eff_fanin_sum = 0;
        for (Long const nfan : eff_fanin) {
            eff_fanin_sum += nfan;
            if (nfan > 0) {
                fanin_positive.push_back(nfan);
            } else {
                ++eff_fanin_zero;
            }
        }
        std::sort(fanin_positive.begin(), fanin_positive.end());
    }

    Long faninPercentile (Real q) const
    {
        if (fanin_positive.empty()) { return Long(0); }
        Long const n = static_cast<Long>(fanin_positive.size());
        Long const idx = amrex::min(
            n-1, amrex::max(Long(0), Long(std::floor(q*Real(n-1)))));
        return fanin_positive[static_cast<std::size_t>(idx)];
    }

    std::string report (bool level_is_aggregated) const
    {
        std::ostringstream os;
        os << "diag_hall_level_harmonic_ownership_stats: "
           << "ranks=" << ParallelDescriptor::NProcs()
           << ", level_is_aggregated=" << static_cast<int>(level_is_aggregated)
           << ", local_owner_min=" << owner_node_min
           << ", local_owner_max=" << owner_node_max
           << ", owner_sum=" << owner_node_sum
           << ", local_mapped_min=" << owner_mapped_min
           << ", local_mapped_max=" << owner_mapped_max
           << ", mapped_sum=" << owner_mapped_sum
           << ", unmapped_sum=" << owner_unmapped_sum
           << ", eff_fanin_sum=" << eff_fanin_sum
           << ", eff_fanin_zero=" << eff_fanin_zero
           << ", eff_fanin_pos_count=" << static_cast<Long>(fanin_positive.size())
           << ", eff_fanin_min=" << faninPercentile(Real(0.0))
           << ", eff_fanin_p50=" << faninPercentile(Real(0.5))
           << ", eff_fanin_p95=" << faninPercentile(Real(0.95))
           << ", eff_fanin_max=" << faninPercentile(Real(1.0))
           << ", agg_master_owner_sum=" << agg_master_owner_sum
           << ", agg_sliver_owner_sum=" << agg_sliver_owner_sum
           << ", agg_folded_sliver_owner_sum=" << agg_folded_sliver_owner_sum
           << ", agg_orphan_sliver_owner_sum=" << agg_orphan_sliver_owner_sum
           << ", agg_other_owner_sum=" << agg_other_owner_sum;
        return os.str();
    }
};

struct HarmonicFullToEffMap {
    Box ndom;
    int nx = 0;
    Vector<Long> full_to_eff;

    void define (Box const& a_ndom)
    {
        ndom = a_ndom;
        nx = ndom.length(0);
        full_to_eff.assign(static_cast<std::size_t>(ndom.numPts()), Long(-1));
    }

    Long domainNodeIndex (int ii, int jj) const
    {
        return (ii - ndom.smallEnd(0)) + nx * (jj - ndom.smallEnd(1));
    }

    void set (int ii, int jj, Long od)
    {
        full_to_eff[static_cast<std::size_t>(domainNodeIndex(ii,jj))] = od;
    }

    static Long findLevelDof (Vector<TailExactNode> const& level_nodes,
                              int mi, int mj)
    {
        for (Long od = 0; od < static_cast<Long>(level_nodes.size()); ++od) {
            auto const& node = level_nodes[static_cast<std::size_t>(od)];
            if (node.i == mi && node.j == mj) { return od; }
        }
        return Long(-1);
    }

    void buildUnaggregated (Vector<TailExactNode> const& level_nodes)
    {
        for (Long od = 0; od < static_cast<Long>(level_nodes.size()); ++od) {
            auto const& node = level_nodes[static_cast<std::size_t>(od)];
            set(node.i, node.j, od);
        }
    }

    void buildAggregated (iMultiFab const& owner, iMultiFab const& cls_src,
                          iMultiFab const& master_src, BoxArray const& tail_ba,
                          DistributionMapping const& tail_dm,
                          Geometry const& geom,
                          Vector<TailExactNode> const& level_nodes,
                          HarmonicOwnershipStats& ownership_stats)
    {
        auto cls_aligned = std::make_unique<iMultiFab>(
            tail_ba, tail_dm, 1, 1, MFInfo().SetArena(The_Managed_Arena()));
        auto master_aligned = std::make_unique<iMultiFab>(
            tail_ba, tail_dm, 3, 1, MFInfo().SetArena(The_Managed_Arena()));
        cls_aligned->setVal(-1);
        master_aligned->setVal(0);
        cls_aligned->ParallelCopy(
            cls_src, 0, 0, 1, IntVect(1), IntVect(1), geom.periodicity());
        master_aligned->ParallelCopy(
            master_src, 0, 0, 3, IntVect(1), IntVect(1), geom.periodicity());
        Gpu::streamSynchronize();

        for (MFIter mfi(owner); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.validbox();
            auto const& oa = owner.const_array(mfi);
            auto const& cls = cls_aligned->const_array(mfi);
            auto const& master = master_aligned->const_array(mfi);
            for (int jj = bx.smallEnd(1); jj <= bx.bigEnd(1); ++jj) {
                for (int ii = bx.smallEnd(0); ii <= bx.bigEnd(0); ++ii) {
                    if (oa(ii,jj,0) == 0) { continue; }
                    int const c = cls(ii,jj,0);
                    Long od = Long(-1);
                    if (c == 0) {
                        ownership_stats.addMasterOwner();
                        od = findLevelDof(level_nodes, ii, jj);
                    } else if (c == 1 && master(ii,jj,0,2) != 0) {
                        ownership_stats.addFoldedSliverOwner();
                        od = findLevelDof(
                            level_nodes, ii + master(ii,jj,0,0),
                            jj + master(ii,jj,0,1));
                    } else if (c == 1) {
                        ownership_stats.addOrphanSliverOwner();
                    } else {
                        ownership_stats.addOtherOwner();
                    }
                    if (od >= 0) { set(ii, jj, od); }
                }
            }
        }
    }

    void reduce ()
    {
        if (!full_to_eff.empty()) {
            ParallelDescriptor::ReduceLongMax(
                full_to_eff.data(), static_cast<int>(full_to_eff.size()));
        }
    }
};

struct HarmonicEffRoleMap {
    Vector<Long> eff_to_f;
    Vector<Long> eff_to_c;

    void define (Long nlev_dof, Vector<Long> const& f_dofs_level,
                 Vector<Long> const& c_dofs_level)
    {
        eff_to_f.assign(static_cast<std::size_t>(nlev_dof), Long(-1));
        eff_to_c.assign(static_cast<std::size_t>(nlev_dof), Long(-1));
        for (Long i = 0; i < static_cast<Long>(f_dofs_level.size()); ++i) {
            eff_to_f[static_cast<std::size_t>(
                f_dofs_level[static_cast<std::size_t>(i)])] = i;
        }
        for (Long i = 0; i < static_cast<Long>(c_dofs_level.size()); ++i) {
            eff_to_c[static_cast<std::size_t>(
                c_dofs_level[static_cast<std::size_t>(i)])] = i;
        }
    }
};

struct HarmonicLocalStencilCacheBuildResult {
    HarmonicLocalStencilCache cache;
    HarmonicSparseBlockAccumulator sparse_accum;
    std::string ownership_report;
};

struct HarmonicLocalStencilCacheBuilder {
    static HarmonicLocalStencilCacheBuildResult build (
        MLEBNodeFVLaplacian& linop, int mglev, Box const& ndom,
        Box const& cc_domain, iMultiFab const& owner,
        bool level_is_aggregated, BoxArray const& tail_ba,
        DistributionMapping const& tail_dm, Long nlev_dof,
        Long nf_level, Long nc_level,
        Vector<TailExactNode> const& level_nodes,
        Vector<Long> const& f_dofs_level,
        Vector<Long> const& c_dofs_level,
        Vector<SparseRow> const& aff_pattern,
        Vector<SparseRow> const& afc_pattern,
        Vector<SparseRow> const& acf_pattern,
        Vector<SparseRow> const& acc_pattern)
    {
        HarmonicLocalStencilCacheBuildResult result;

        HarmonicLocalStencilFlatData flat_data;
        flat_data.define(linop, mglev, ndom, cc_domain);
        Real const local_cache_copy_time = flat_data.copy_seconds;
        Real const local_cache_flatten_time = flat_data.flatten_seconds;
        int const local_nx_nodes = ndom.length(0);
        int const local_nx_cells = cc_domain.length(0);

        Real const local_cache_map_t0 = amrex::second();
        HarmonicOwnershipStats ownership_stats;
        ownership_stats.define(nlev_dof);
        HarmonicFullToEffMap full_to_eff_map;
        full_to_eff_map.define(ndom);
        if (level_is_aggregated) {
            iMultiFab const* cls_src =
                linop.diagnosticGetEBFVMAggregationClass(0, mglev);
            iMultiFab const* master_src =
                linop.diagnosticGetEBFVMAggregationMaster(0, mglev);
            if (cls_src != nullptr && master_src != nullptr) {
                full_to_eff_map.buildAggregated(
                    owner, *cls_src, *master_src, tail_ba, tail_dm,
                    linop.Geom(0, mglev), level_nodes, ownership_stats);
            }
        } else {
            full_to_eff_map.buildUnaggregated(level_nodes);
        }
        full_to_eff_map.reduce();
        Vector<Long> const& full_to_eff = full_to_eff_map.full_to_eff;
        ownership_stats.countOwnerMapping(owner, ndom, full_to_eff);
        ownership_stats.reduce();
        result.ownership_report = ownership_stats.report(level_is_aggregated);

        HarmonicEffRoleMap role_map;
        role_map.define(nlev_dof, f_dofs_level, c_dofs_level);
        Real const local_cache_map_time = amrex::second() - local_cache_map_t0;

        result.sparse_accum.define(aff_pattern, afc_pattern,
                                   acf_pattern, acc_pattern);

        auto const dx = linop.Geom(0, mglev).CellSizeArray();
        Real const rlo_level = linop.Geom(0, mglev).ProbLo(0);
        int const ilo_dom = cc_domain.smallEnd(0);
        auto const sigma = linop.diagnosticGetSigma();
        Real const alpha = linop.diagnosticGetRZAlpha();
        bool const is_rz_level = linop.diagnosticIsRZ();
        HarmonicLocalStencilValueFillInput value_fill_input;
        value_fill_input.define(
            ndom, cc_domain, local_nx_nodes, local_nx_cells,
            flat_data.geom_ncomp, flat_data.robin_ncomp,
            flat_data.robin_active_ncomp,
            dx[0], dx[1], rlo_level, ilo_dom,
            sigma[0], sigma[1], alpha, is_rz_level,
            (flat_data.robin_mf != nullptr &&
             flat_data.robin_active_mf != nullptr),
            (flat_data.flux_mf != nullptr),
            flat_data.geom_flat, flat_data.op_flat,
            flat_data.robin_flat, flat_data.robin_active_flat,
            flat_data.flux_flat, full_to_eff);

        HarmonicLocalStencilValueFillStats local_value_stats =
            value_fill_input.fillValues(
                owner, result.sparse_accum,
                role_map.eff_to_f, role_map.eff_to_c);
        Long local_owned_rows = local_value_stats.owned_full_rows;
        Long local_stencil_terms = local_value_stats.stencil_terms;
        Real const local_formula_time = local_value_stats.seconds;

        Real const local_reduce_t0 = amrex::second();
        result.sparse_accum.reduce();
        ParallelDescriptor::ReduceLongSum(local_owned_rows);
        ParallelDescriptor::ReduceLongSum(local_stencil_terms);
        Real const local_cache_reduce_time = amrex::second() - local_reduce_t0;

        Real const local_cache_sparse_t0 = amrex::second();
        result.cache.defineFromRows(
            nf_level, nc_level, local_owned_rows, local_stencil_terms,
            local_cache_copy_time, local_cache_flatten_time,
            local_cache_map_time, local_formula_time,
            local_cache_reduce_time, Real(0.0),
            result.sparse_accum.aff_rows, result.sparse_accum.afc_rows,
            result.sparse_accum.acf_rows, result.sparse_accum.acc_rows);
        result.cache.sparse_seconds = amrex::second() - local_cache_sparse_t0;

        return result;
    }
};

Real masked_norm (iMultiFab const& mask, MultiFab const& mf)
{
    Real const n2 = amrex::Dot(mask, mf, 0, 1, IntVect(0), false);
    return std::sqrt(amrex::max(Real(0.0), n2));
}

Real masked_dot (iMultiFab const& mask, MultiFab const& x, MultiFab const& y)
{
    return amrex::Dot(mask, x, 0, y, 0, 1, IntVect(0), false);
}

void combine_owner_category_mask (iMultiFab& out, iMultiFab const& owner,
                                  iMultiFab const& category)
{
    out.setVal(0);
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(out, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.tilebox();
        Array4<int> const& oa = out.array(mfi);
        Array4<int const> const& ow = owner.const_array(mfi);
        Array4<int const> const& ca = category.const_array(mfi);
        AMREX_HOST_DEVICE_PARALLEL_FOR_3D(bx, i, j, k,
        {
            oa(i,j,k) = (ow(i,j,k) != 0 && ca(i,j,k) != 0) ? 1 : 0;
        });
    }
    Gpu::streamSynchronize();
}

Real percentile (amrex::Vector<Real> values, Real p)
{
    if (values.empty()) {
        return Real(0.0);
    }
    std::sort(values.begin(), values.end());
    Real const q = amrex::min(Real(1.0), amrex::max(Real(0.0), p));
    auto const idx = static_cast<std::size_t>(
        amrex::min<Real>(Real(values.size()-1), std::floor(q*Real(values.size()-1))));
    return values[idx];
}

TailExactMatrixStats tail_exact_matrix_stats (amrex::Vector<Real> const& a, Long n)
{
    TailExactMatrixStats s;
    s.dof = n;
    if (n <= 0) {
        return s;
    }

    amrex::Vector<Real> nnz_rows;
    amrex::Vector<Real> row_sums;
    amrex::Vector<Real> diags;
    amrex::Vector<Real> off_sums;
    amrex::Vector<Real> margins;
    nnz_rows.reserve(static_cast<std::size_t>(n));
    row_sums.reserve(static_cast<std::size_t>(n));
    diags.reserve(static_cast<std::size_t>(n));
    off_sums.reserve(static_cast<std::size_t>(n));
    margins.reserve(static_cast<std::size_t>(n));

    Real constexpr nz_tol = Real(1.e-300);
    for (Long i = 0; i < n; ++i) {
        Long row_nnz = 0;
        Real row_sum = Real(0.0);
        Real off_sum = Real(0.0);
        for (Long j = 0; j < n; ++j) {
            Real const v = a[static_cast<std::size_t>(i*n+j)];
            if (!std::isfinite(v)) {
                ++s.nan_inf_count;
            }
            if (std::abs(v) > nz_tol) {
                ++row_nnz;
                ++s.nnz;
            }
            row_sum += v;
            if (i != j) {
                off_sum += std::abs(v);
            }
        }
        Real const diag = a[static_cast<std::size_t>(i*n+i)];
        nnz_rows.push_back(Real(row_nnz));
        row_sums.push_back(std::abs(row_sum));
        diags.push_back(diag);
        off_sums.push_back(off_sum);
        margins.push_back(std::abs(diag) - off_sum);
    }

    s.nnz_row_min = percentile(nnz_rows, Real(0.0));
    s.nnz_row_p50 = percentile(nnz_rows, Real(0.50));
    s.nnz_row_p95 = percentile(nnz_rows, Real(0.95));
    s.nnz_row_max = percentile(nnz_rows, Real(1.0));
    s.row_sum_abs_min = percentile(row_sums, Real(0.0));
    s.row_sum_abs_p50 = percentile(row_sums, Real(0.50));
    s.row_sum_abs_max = percentile(row_sums, Real(1.0));
    s.diag_min = percentile(diags, Real(0.0));
    s.diag_p50 = percentile(diags, Real(0.50));
    s.diag_max = percentile(diags, Real(1.0));
    s.off_abs_sum_min = percentile(off_sums, Real(0.0));
    s.off_abs_sum_p50 = percentile(off_sums, Real(0.50));
    s.off_abs_sum_max = percentile(off_sums, Real(1.0));
    s.diag_margin_min = percentile(margins, Real(0.0));
    s.diag_margin_p01 = percentile(margins, Real(0.01));
    s.diag_margin_p05 = percentile(margins, Real(0.05));
    s.diag_margin_p50 = percentile(margins, Real(0.50));
    return s;
}

amrex::Vector<Real>
dense_transpose (amrex::Vector<Real> const& a, Long n)
{
    amrex::Vector<Real> at(static_cast<std::size_t>(n*n), Real(0.0));
    for (Long i = 0; i < n; ++i) {
        for (Long j = 0; j < n; ++j) {
            at[static_cast<std::size_t>(j*n+i)] =
                a[static_cast<std::size_t>(i*n+j)];
        }
    }
    return at;
}

TailDenseNullspaceInfo
dense_nullspace_info (amrex::Vector<Real> const& a_in, Long n, Real pivot_tol_scale)
{
    TailDenseNullspaceInfo info;
    info.n = n;
    if (n <= 0) {
        return info;
    }

    amrex::Vector<Real> m = a_in;
    for (Real v : m) {
        info.max_abs_a = amrex::max(info.max_abs_a, std::abs(v));
    }
    info.pivot_tol = amrex::max(Real(1.e-300),
                                amrex::max(pivot_tol_scale, Real(0.0))*info.max_abs_a);

    Long rank = 0;
    for (Long col = 0; col < n && rank < n; ++col) {
        Long piv = -1;
        Real piv_abs = Real(0.0);
        for (Long row = rank; row < n; ++row) {
            Real const cand = std::abs(m[static_cast<std::size_t>(row*n+col)]);
            if (cand > piv_abs) {
                piv_abs = cand;
                piv = row;
            }
        }
        if (!(piv_abs > info.pivot_tol) || !std::isfinite(piv_abs)) {
            continue;
        }
        if (piv != rank) {
            for (Long j = 0; j < n; ++j) {
                std::swap(m[static_cast<std::size_t>(rank*n+j)],
                          m[static_cast<std::size_t>(piv*n+j)]);
            }
        }
        Real const piv_val = m[static_cast<std::size_t>(rank*n+col)];
        for (Long j = 0; j < n; ++j) {
            m[static_cast<std::size_t>(rank*n+j)] /= piv_val;
        }
        for (Long row = 0; row < n; ++row) {
            if (row == rank) { continue; }
            Real const factor = m[static_cast<std::size_t>(row*n+col)];
            if (factor == Real(0.0)) { continue; }
            for (Long j = 0; j < n; ++j) {
                m[static_cast<std::size_t>(row*n+j)] -=
                    factor * m[static_cast<std::size_t>(rank*n+j)];
            }
        }
        info.pivot_cols.push_back(col);
        info.min_pivot_abs = (rank == 0) ? piv_abs : amrex::min(info.min_pivot_abs, piv_abs);
        info.max_pivot_abs = (rank == 0) ? piv_abs : amrex::max(info.max_pivot_abs, piv_abs);
        ++rank;
    }

    info.rank = rank;
    info.nullity = n - rank;
    amrex::Vector<int> is_pivot(static_cast<std::size_t>(n), 0);
    for (Long c : info.pivot_cols) {
        is_pivot[static_cast<std::size_t>(c)] = 1;
    }
    for (Long col = 0; col < n; ++col) {
        if (is_pivot[static_cast<std::size_t>(col)] == 0) {
            info.free_cols.push_back(col);
        }
    }

    for (Long free_col : info.free_cols) {
        amrex::Vector<Real> mode(static_cast<std::size_t>(n), Real(0.0));
        mode[static_cast<std::size_t>(free_col)] = Real(1.0);
        for (Long row = 0; row < rank; ++row) {
            Long const pc = info.pivot_cols[static_cast<std::size_t>(row)];
            mode[static_cast<std::size_t>(pc)] =
                -m[static_cast<std::size_t>(row*n+free_col)];
        }
        Real n2 = Real(0.0);
        for (Real v : mode) {
            n2 += v*v;
        }
        Real const inv_norm = Real(1.0) /
            amrex::max(Real(1.e-300), std::sqrt(amrex::max(Real(0.0), n2)));
        for (Real& v : mode) {
            v *= inv_norm;
        }
        info.modes.push_back(std::move(mode));
    }

    return info;
}

TailExactSolveResult solve_dense_lu (amrex::Vector<Real> const& a_in,
                                     amrex::Vector<Real> const& b_in,
                                     Long n)
{
    TailExactSolveResult result;
    result.x = b_in;
    if (n <= 0) {
        result.ok = true;
        result.relative_residual = Real(0.0);
        return result;
    }
    amrex::Vector<Real> a = a_in;
    Real max_abs_a = Real(0.0);
    for (Real v : a) {
        max_abs_a = amrex::max(max_abs_a, std::abs(v));
    }
    Real const pivot_tol = amrex::max(Real(1.e-300), Real(1.e-14)*max_abs_a);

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
            result.failure = "singular_or_bad_pivot_at_" + std::to_string(k);
            return result;
        }
        if (piv != k) {
            for (Long j = 0; j < n; ++j) {
                std::swap(a[static_cast<std::size_t>(k*n+j)],
                          a[static_cast<std::size_t>(piv*n+j)]);
            }
            std::swap(result.x[static_cast<std::size_t>(k)],
                      result.x[static_cast<std::size_t>(piv)]);
        }
        Real const akk = a[static_cast<std::size_t>(k*n+k)];
        for (Long i = k+1; i < n; ++i) {
            Real const factor = a[static_cast<std::size_t>(i*n+k)] / akk;
            a[static_cast<std::size_t>(i*n+k)] = Real(0.0);
            for (Long j = k+1; j < n; ++j) {
                a[static_cast<std::size_t>(i*n+j)] -=
                    factor * a[static_cast<std::size_t>(k*n+j)];
            }
            result.x[static_cast<std::size_t>(i)] -=
                factor * result.x[static_cast<std::size_t>(k)];
        }
    }

    for (Long ii = 0; ii < n; ++ii) {
        Long const i = n-1-ii;
        Real sum = result.x[static_cast<std::size_t>(i)];
        for (Long j = i+1; j < n; ++j) {
            sum -= a[static_cast<std::size_t>(i*n+j)] *
                   result.x[static_cast<std::size_t>(j)];
        }
        Real const aii = a[static_cast<std::size_t>(i*n+i)];
        if (!(std::abs(aii) > pivot_tol) || !std::isfinite(aii)) {
            result.failure = "singular_or_bad_backsub_pivot_at_" + std::to_string(i);
            return result;
        }
        result.x[static_cast<std::size_t>(i)] = sum / aii;
    }

    Real r2 = Real(0.0);
    Real b2 = Real(0.0);
    for (Long i = 0; i < n; ++i) {
        Real ax = Real(0.0);
        for (Long j = 0; j < n; ++j) {
            ax += a_in[static_cast<std::size_t>(i*n+j)] *
                  result.x[static_cast<std::size_t>(j)];
        }
        Real const r = ax - b_in[static_cast<std::size_t>(i)];
        r2 += r*r;
        b2 += b_in[static_cast<std::size_t>(i)] * b_in[static_cast<std::size_t>(i)];
    }
    result.residual_norm = std::sqrt(amrex::max(Real(0.0), r2));
    result.relative_residual = result.residual_norm /
        amrex::max(Real(1.e-300), std::sqrt(amrex::max(Real(0.0), b2)));
    result.ok = std::isfinite(result.relative_residual);
    if (!result.ok) {
        result.failure = "nonfinite_solve_residual";
    }
    return result;
}

TailExactSolveResult solve_dense_bicgstab (amrex::Vector<Real> const& a,
                                           amrex::Vector<Real> const& b,
                                           Long n, Real tol, int max_iter)
{
    TailExactSolveResult result;
    result.x.assign(static_cast<std::size_t>(amrex::max(Long(0), n)), Real(0.0));
    if (n <= 0) {
        result.ok = true;
        result.relative_residual = Real(0.0);
        return result;
    }

    auto dot = [] (Vector<Real> const& x, Vector<Real> const& y) {
        Real v = Real(0.0);
        for (std::size_t i = 0; i < x.size(); ++i) {
            v += x[i]*y[i];
        }
        return v;
    };
    auto norm = [&] (Vector<Real> const& x) {
        return std::sqrt(amrex::max(Real(0.0), dot(x, x)));
    };
    auto matvec = [&] (Vector<Real> const& x) {
        Vector<Real> y(static_cast<std::size_t>(n), Real(0.0));
        for (Long i = 0; i < n; ++i) {
            for (Long j = 0; j < n; ++j) {
                y[static_cast<std::size_t>(i)] +=
                    a[static_cast<std::size_t>(i*n+j)] *
                    x[static_cast<std::size_t>(j)];
            }
        }
        return y;
    };
    auto residual = [&] (Vector<Real> const& x) {
        Vector<Real> ax = matvec(x);
        Vector<Real> r(static_cast<std::size_t>(n), Real(0.0));
        for (Long i = 0; i < n; ++i) {
            r[static_cast<std::size_t>(i)] =
                b[static_cast<std::size_t>(i)] - ax[static_cast<std::size_t>(i)];
        }
        return r;
    };

    Real const bnorm = amrex::max(Real(1.e-300), norm(b));
    if (bnorm <= Real(1.e-300)) {
        result.ok = true;
        result.residual_norm = Real(0.0);
        result.relative_residual = Real(0.0);
        return result;
    }

    Vector<Real> r = b;
    Vector<Real> rhat = r;
    Vector<Real> p(static_cast<std::size_t>(n), Real(0.0));
    Vector<Real> v(static_cast<std::size_t>(n), Real(0.0));
    Real rho_old = Real(1.0);
    Real alpha = Real(1.0);
    Real omega = Real(1.0);
    Real rnorm = norm(r);
    result.residual_norm = rnorm;
    result.relative_residual = rnorm / bnorm;
    if (result.relative_residual <= tol) {
        result.ok = true;
        return result;
    }

    Real const breakdown_tol = Real(1.e-300);
    for (int iter = 1; iter <= max_iter; ++iter) {
        Real const rho = dot(rhat, r);
        if (!(std::abs(rho) > breakdown_tol) || !std::isfinite(rho)) {
            result.failure = "bicgstab_breakdown_rho";
            result.iterations = iter;
            break;
        }
        Real const beta = (rho/rho_old) * (alpha/omega);
        for (Long i = 0; i < n; ++i) {
            std::size_t const si = static_cast<std::size_t>(i);
            p[si] = r[si] + beta*(p[si] - omega*v[si]);
        }
        v = matvec(p);
        Real const rhatv = dot(rhat, v);
        if (!(std::abs(rhatv) > breakdown_tol) || !std::isfinite(rhatv)) {
            result.failure = "bicgstab_breakdown_alpha";
            result.iterations = iter;
            break;
        }
        alpha = rho / rhatv;
        Vector<Real> s(static_cast<std::size_t>(n), Real(0.0));
        for (Long i = 0; i < n; ++i) {
            std::size_t const si = static_cast<std::size_t>(i);
            s[si] = r[si] - alpha*v[si];
        }
        Real const snorm = norm(s);
        if (snorm / bnorm <= tol) {
            for (Long i = 0; i < n; ++i) {
                std::size_t const si = static_cast<std::size_t>(i);
                result.x[si] += alpha*p[si];
            }
            result.iterations = iter;
            result.residual_norm = snorm;
            result.relative_residual = snorm / bnorm;
            result.ok = std::isfinite(result.relative_residual);
            if (!result.ok) {
                result.failure = "bicgstab_nonfinite_s_residual";
            }
            return result;
        }
        Vector<Real> t = matvec(s);
        Real const tt = dot(t, t);
        if (!(std::abs(tt) > breakdown_tol) || !std::isfinite(tt)) {
            result.failure = "bicgstab_breakdown_omega";
            result.iterations = iter;
            break;
        }
        omega = dot(t, s) / tt;
        if (!(std::abs(omega) > breakdown_tol) || !std::isfinite(omega)) {
            result.failure = "bicgstab_bad_omega";
            result.iterations = iter;
            break;
        }
        for (Long i = 0; i < n; ++i) {
            std::size_t const si = static_cast<std::size_t>(i);
            result.x[si] += alpha*p[si] + omega*s[si];
            r[si] = s[si] - omega*t[si];
        }
        rho_old = rho;
        rnorm = norm(r);
        result.iterations = iter;
        result.residual_norm = rnorm;
        result.relative_residual = rnorm / bnorm;
        if (!std::isfinite(result.relative_residual)) {
            result.failure = "bicgstab_nonfinite_residual";
            break;
        }
        if (result.relative_residual <= tol) {
            result.ok = true;
            break;
        }
    }

    Vector<Real> const r_final = residual(result.x);
    result.residual_norm = norm(r_final);
    result.relative_residual = result.residual_norm / bnorm;
    result.ok = result.ok && std::isfinite(result.relative_residual) &&
        result.relative_residual <= tol;
    if (!result.ok && result.failure.empty()) {
        result.failure = "bicgstab_max_iter";
    }
    return result;
}

template <typename Apply>
TailExactSolveResult solve_apply_bicgstab (Apply&& apply,
                                           amrex::Vector<Real> const& b,
                                           Long n, Real tol, int max_iter)
{
    TailExactSolveResult result;
    result.x.assign(static_cast<std::size_t>(amrex::max(Long(0), n)), Real(0.0));
    if (n <= 0) {
        result.ok = true;
        result.relative_residual = Real(0.0);
        return result;
    }

    auto dot = [] (Vector<Real> const& x, Vector<Real> const& y) {
        Real v = Real(0.0);
        for (std::size_t i = 0; i < x.size(); ++i) {
            v += x[i]*y[i];
        }
        return v;
    };
    auto norm = [&] (Vector<Real> const& x) {
        return std::sqrt(amrex::max(Real(0.0), dot(x, x)));
    };
    auto residual = [&] (Vector<Real> const& x) {
        Vector<Real> ax = apply(x);
        Vector<Real> r(static_cast<std::size_t>(n), Real(0.0));
        for (Long i = 0; i < n; ++i) {
            r[static_cast<std::size_t>(i)] =
                b[static_cast<std::size_t>(i)] - ax[static_cast<std::size_t>(i)];
        }
        return r;
    };

    Real const bnorm = amrex::max(Real(1.e-300), norm(b));
    if (bnorm <= Real(1.e-300)) {
        result.ok = true;
        result.residual_norm = Real(0.0);
        result.relative_residual = Real(0.0);
        return result;
    }

    Vector<Real> r = b;
    Vector<Real> rhat = r;
    Vector<Real> p(static_cast<std::size_t>(n), Real(0.0));
    Vector<Real> v(static_cast<std::size_t>(n), Real(0.0));
    Real rho_old = Real(1.0);
    Real alpha = Real(1.0);
    Real omega = Real(1.0);
    Real rnorm = norm(r);
    result.residual_norm = rnorm;
    result.relative_residual = rnorm / bnorm;
    if (result.relative_residual <= tol) {
        result.ok = true;
        return result;
    }

    Real const breakdown_tol = Real(1.e-300);
    for (int iter = 1; iter <= max_iter; ++iter) {
        Real const rho = dot(rhat, r);
        if (!(std::abs(rho) > breakdown_tol) || !std::isfinite(rho)) {
            result.failure = "bicgstab_breakdown_rho";
            result.iterations = iter;
            break;
        }
        Real const beta = (rho/rho_old) * (alpha/omega);
        for (Long i = 0; i < n; ++i) {
            std::size_t const si = static_cast<std::size_t>(i);
            p[si] = r[si] + beta*(p[si] - omega*v[si]);
        }
        v = apply(p);
        Real const rhatv = dot(rhat, v);
        if (!(std::abs(rhatv) > breakdown_tol) || !std::isfinite(rhatv)) {
            result.failure = "bicgstab_breakdown_alpha";
            result.iterations = iter;
            break;
        }
        alpha = rho / rhatv;
        Vector<Real> s(static_cast<std::size_t>(n), Real(0.0));
        for (Long i = 0; i < n; ++i) {
            std::size_t const si = static_cast<std::size_t>(i);
            s[si] = r[si] - alpha*v[si];
        }
        Real const snorm = norm(s);
        if (snorm / bnorm <= tol) {
            for (Long i = 0; i < n; ++i) {
                std::size_t const si = static_cast<std::size_t>(i);
                result.x[si] += alpha*p[si];
            }
            result.iterations = iter;
            result.residual_norm = snorm;
            result.relative_residual = snorm / bnorm;
            result.ok = std::isfinite(result.relative_residual);
            if (!result.ok) {
                result.failure = "bicgstab_nonfinite_s_residual";
            }
            return result;
        }
        Vector<Real> t = apply(s);
        Real const tt = dot(t, t);
        if (!(std::abs(tt) > breakdown_tol) || !std::isfinite(tt)) {
            result.failure = "bicgstab_breakdown_omega";
            result.iterations = iter;
            break;
        }
        omega = dot(t, s) / tt;
        if (!(std::abs(omega) > breakdown_tol) || !std::isfinite(omega)) {
            result.failure = "bicgstab_bad_omega";
            result.iterations = iter;
            break;
        }
        for (Long i = 0; i < n; ++i) {
            std::size_t const si = static_cast<std::size_t>(i);
            result.x[si] += alpha*p[si] + omega*s[si];
            r[si] = s[si] - omega*t[si];
        }
        rho_old = rho;
        rnorm = norm(r);
        result.iterations = iter;
        result.residual_norm = rnorm;
        result.relative_residual = rnorm / bnorm;
        if (!std::isfinite(result.relative_residual)) {
            result.failure = "bicgstab_nonfinite_residual";
            break;
        }
        if (result.relative_residual <= tol) {
            result.ok = true;
            break;
        }
    }

    Vector<Real> const r_final = residual(result.x);
    result.residual_norm = norm(r_final);
    result.relative_residual = result.residual_norm / bnorm;
    result.ok = result.ok && std::isfinite(result.relative_residual) &&
        result.relative_residual <= tol;
    if (!result.ok && result.failure.empty()) {
        result.failure = "bicgstab_max_iter";
    }
    return result;
}

TailDenseLUFactor factor_dense_lu (amrex::Vector<Real> const& a_in, Long n)
{
    TailDenseLUFactor factor;
    factor.n = n;
    factor.lu = a_in;
    factor.pivots.resize(static_cast<std::size_t>(n));
    if (n <= 0) {
        factor.ok = true;
        return factor;
    }

    Real max_abs_a = Real(0.0);
    for (Real v : factor.lu) {
        max_abs_a = amrex::max(max_abs_a, std::abs(v));
    }
    factor.pivot_tol = amrex::max(Real(1.e-300), Real(1.e-14)*max_abs_a);

    for (Long k = 0; k < n; ++k) {
        Long piv = k;
        Real piv_abs = std::abs(factor.lu[static_cast<std::size_t>(k*n+k)]);
        for (Long i = k+1; i < n; ++i) {
            Real const cand = std::abs(factor.lu[static_cast<std::size_t>(i*n+k)]);
            if (cand > piv_abs) {
                piv_abs = cand;
                piv = i;
            }
        }
        if (!(piv_abs > factor.pivot_tol) || !std::isfinite(piv_abs)) {
            factor.failure = "singular_or_bad_pivot_at_" + std::to_string(k);
            return factor;
        }
        factor.pivots[static_cast<std::size_t>(k)] = piv;
        if (piv != k) {
            for (Long j = 0; j < n; ++j) {
                std::swap(factor.lu[static_cast<std::size_t>(k*n+j)],
                          factor.lu[static_cast<std::size_t>(piv*n+j)]);
            }
        }
        Real const akk = factor.lu[static_cast<std::size_t>(k*n+k)];
        for (Long i = k+1; i < n; ++i) {
            Real const lij = factor.lu[static_cast<std::size_t>(i*n+k)] / akk;
            factor.lu[static_cast<std::size_t>(i*n+k)] = lij;
            for (Long j = k+1; j < n; ++j) {
                factor.lu[static_cast<std::size_t>(i*n+j)] -=
                    lij * factor.lu[static_cast<std::size_t>(k*n+j)];
            }
        }
    }
    factor.ok = true;
    return factor;
}

TailExactSolveResult solve_dense_lu_factored (TailDenseLUFactor const& factor,
                                              amrex::Vector<Real> const& a_orig,
                                              amrex::Vector<Real> const& b_in)
{
    TailExactSolveResult result;
    Long const n = factor.n;
    result.x = b_in;
    if (!factor.ok) {
        result.failure = factor.failure;
        return result;
    }
    if (n <= 0) {
        result.ok = true;
        result.relative_residual = Real(0.0);
        return result;
    }

    for (Long k = 0; k < n; ++k) {
        Long const piv = factor.pivots[static_cast<std::size_t>(k)];
        if (piv != k) {
            std::swap(result.x[static_cast<std::size_t>(k)],
                      result.x[static_cast<std::size_t>(piv)]);
        }
        for (Long i = k+1; i < n; ++i) {
            result.x[static_cast<std::size_t>(i)] -=
                factor.lu[static_cast<std::size_t>(i*n+k)] *
                result.x[static_cast<std::size_t>(k)];
        }
    }

    for (Long ii = 0; ii < n; ++ii) {
        Long const i = n-1-ii;
        Real sum = result.x[static_cast<std::size_t>(i)];
        for (Long j = i+1; j < n; ++j) {
            sum -= factor.lu[static_cast<std::size_t>(i*n+j)] *
                   result.x[static_cast<std::size_t>(j)];
        }
        Real const aii = factor.lu[static_cast<std::size_t>(i*n+i)];
        if (!(std::abs(aii) > factor.pivot_tol) || !std::isfinite(aii)) {
            result.failure = "singular_or_bad_backsub_pivot_at_" + std::to_string(i);
            return result;
        }
        result.x[static_cast<std::size_t>(i)] = sum / aii;
    }

    Real r2 = Real(0.0);
    Real b2 = Real(0.0);
    for (Long i = 0; i < n; ++i) {
        Real ax = Real(0.0);
        for (Long j = 0; j < n; ++j) {
            ax += a_orig[static_cast<std::size_t>(i*n+j)] *
                  result.x[static_cast<std::size_t>(j)];
        }
        Real const r = ax - b_in[static_cast<std::size_t>(i)];
        r2 += r*r;
        b2 += b_in[static_cast<std::size_t>(i)] * b_in[static_cast<std::size_t>(i)];
    }
    result.residual_norm = std::sqrt(amrex::max(Real(0.0), r2));
    result.relative_residual = result.residual_norm /
        amrex::max(Real(1.e-300), std::sqrt(amrex::max(Real(0.0), b2)));
    result.ok = std::isfinite(result.relative_residual);
    if (!result.ok) {
        result.failure = "nonfinite_solve_residual";
    }
    return result;
}

TailExactSolveResult solve_dense_rank_revealing (amrex::Vector<Real> const& a_in,
                                                 amrex::Vector<Real> const& b_in,
                                                 Long n)
{
    TailExactSolveResult result;
    result.x.assign(static_cast<std::size_t>(n), Real(0.0));
    if (n <= 0) {
        result.ok = true;
        result.relative_residual = Real(0.0);
        return result;
    }

    Long const naug = n + 1;
    amrex::Vector<Real> m(static_cast<std::size_t>(n*naug), Real(0.0));
    Real max_abs_a = Real(0.0);
    Real b2 = Real(0.0);
    for (Long i = 0; i < n; ++i) {
        for (Long j = 0; j < n; ++j) {
            Real const v = a_in[static_cast<std::size_t>(i*n+j)];
            m[static_cast<std::size_t>(i*naug+j)] = v;
            max_abs_a = amrex::max(max_abs_a, std::abs(v));
        }
        m[static_cast<std::size_t>(i*naug+n)] = b_in[static_cast<std::size_t>(i)];
        b2 += b_in[static_cast<std::size_t>(i)] * b_in[static_cast<std::size_t>(i)];
    }
    Real const pivot_tol = amrex::max(Real(1.e-300), Real(1.e-13)*max_abs_a);
    amrex::Vector<Long> pivot_cols;
    pivot_cols.reserve(static_cast<std::size_t>(n));

    Long rank = 0;
    for (Long col = 0; col < n && rank < n; ++col) {
        Long piv = -1;
        Real piv_abs = Real(0.0);
        for (Long row = rank; row < n; ++row) {
            Real const cand = std::abs(m[static_cast<std::size_t>(row*naug+col)]);
            if (cand > piv_abs) {
                piv_abs = cand;
                piv = row;
            }
        }
        if (!(piv_abs > pivot_tol) || !std::isfinite(piv_abs)) {
            continue;
        }
        if (piv != rank) {
            for (Long j = col; j <= n; ++j) {
                std::swap(m[static_cast<std::size_t>(rank*naug+j)],
                          m[static_cast<std::size_t>(piv*naug+j)]);
            }
        }
        Real const inv_piv = Real(1.0) / m[static_cast<std::size_t>(rank*naug+col)];
        for (Long j = col; j <= n; ++j) {
            m[static_cast<std::size_t>(rank*naug+j)] *= inv_piv;
        }
        for (Long row = 0; row < n; ++row) {
            if (row == rank) { continue; }
            Real const factor = m[static_cast<std::size_t>(row*naug+col)];
            if (factor == Real(0.0)) { continue; }
            for (Long j = col; j <= n; ++j) {
                m[static_cast<std::size_t>(row*naug+j)] -=
                    factor * m[static_cast<std::size_t>(rank*naug+j)];
            }
        }
        pivot_cols.push_back(col);
        ++rank;
    }

    Real const rhs_norm = std::sqrt(amrex::max(Real(0.0), b2));
    for (Long row = rank; row < n; ++row) {
        Real row_max = Real(0.0);
        for (Long col = 0; col < n; ++col) {
            row_max = amrex::max(row_max,
                                 std::abs(m[static_cast<std::size_t>(row*naug+col)]));
        }
        Real const rhs_abs = std::abs(m[static_cast<std::size_t>(row*naug+n)]);
        if (row_max <= pivot_tol &&
            rhs_abs > Real(1.e-10)*amrex::max(rhs_norm, Real(1.0)))
        {
            result.failure = "rank_revealing_inconsistent_row_" + std::to_string(row) +
                             "_rank_" + std::to_string(rank);
            return result;
        }
    }

    for (Long r = 0; r < rank; ++r) {
        result.x[static_cast<std::size_t>(pivot_cols[static_cast<std::size_t>(r)])] =
            m[static_cast<std::size_t>(r*naug+n)];
    }

    Real r2 = Real(0.0);
    for (Long i = 0; i < n; ++i) {
        Real ax = Real(0.0);
        for (Long j = 0; j < n; ++j) {
            ax += a_in[static_cast<std::size_t>(i*n+j)] *
                  result.x[static_cast<std::size_t>(j)];
        }
        Real const r = ax - b_in[static_cast<std::size_t>(i)];
        r2 += r*r;
    }
    result.residual_norm = std::sqrt(amrex::max(Real(0.0), r2));
    result.relative_residual = result.residual_norm /
        amrex::max(Real(1.e-300), rhs_norm);
    result.ok = std::isfinite(result.relative_residual);
    if (!result.ok) {
        result.failure = "rank_revealing_nonfinite_solve_residual";
    } else {
        result.failure = "rank_" + std::to_string(rank) + "_of_" + std::to_string(n);
    }
    return result;
}

void fill_deterministic_vector (MultiFab& mf, Geometry const& geom_l, int mode)
{
    auto const dx = geom_l.CellSizeArray();
    auto const plo = geom_l.ProbLoArray();
    auto const phi = geom_l.ProbHiArray();
    Real const Lr = amrex::max(phi[0]-plo[0], Real(1.e-100));
    Real const Lz = amrex::max(phi[1]-plo[1], Real(1.e-100));
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(mf, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.tilebox();
        Array4<Real> const& a = mf.array(mfi);
        AMREX_HOST_DEVICE_PARALLEL_FOR_3D(bx, i, j, k,
        {
            Real const r = plo[0] + Real(i)*dx[0];
            Real const z = plo[1] + Real(j)*dx[1];
            if (mode == 0) {
                a(i,j,k) = Real(1.0);
            } else {
                Real const sr = Math::sinpi(Real(2.0)*(r-plo[0])/Lr);
                Real const cz = Math::cospi((z-plo[1])/Lz);
                a(i,j,k) = Real(0.75)*sr + Real(0.25)*cz + Real(0.1)*r/Lr;
            }
        });
    }
    Gpu::streamSynchronize();
}

} // namespace

void
MyTest::run ()
{
    readParameters();
    checkInputs();
    buildGeometry();
    if (hall_verbosity >= 2) {
        printSummary();
    }
    if (check_eb2 || hall_verbosity >= 2) {
        checkEB2CutCells();
    }
    if (hall_diag_coarse) {
        printCoarseDiagnostics();
    }
    if (hall_diag_mg_chain) {
        printMGChainDiagnostics();
    }
    if (print_geometry) {
        printMaps();
    }
    if (do_solve) {
        solveMMS();
    }
}

void
MyTest::readParameters ()
{
    ParmParse pp;
    pp.query("n_cell_r", nr);
    pp.query("n_cell_z", nz);
    pp.query("r_lo", rlo);
    pp.query("r_hi", rhi);
    pp.query("z_lo", zlo);
    pp.query("z_hi", zhi);
    pp.query("hall_out", out);
    pp.query("hall_lob", lob);
    pp.query("hall_hib", hib);
    pp.query("hall_print_geometry", print_geometry);
    pp.query("hall_check_eb2", check_eb2);
    pp.query("hall_align_tol", align_tol);
    pp.query("do_solve", do_solve);
    pp.query("max_grid_size", max_grid_size);
    pp.query("max_coarsening_level", max_coarsening_level);
    pp.query("do_semicoarsening", do_semicoarsening);
    pp.query("max_semicoarsening_level", max_semicoarsening_level);
    pp.query("semicoarsening_direction", semicoarsening_direction);
    pp.query("verbose", verbose);
    pp.query("bottom_verbose", bottom_verbose);
    pp.query("bottom_solver_type", bottom_solver_type);
    pp.query("bottom_max_iter", bottom_max_iter);
    pp.query("bottom_smooth", bottom_smooth);
    pp.query("final_smooth", final_smooth);
    pp.query("hall_verbosity", hall_verbosity);
    pp.query("max_iter", max_iter);
    pp.query("rel_tol", rel_tol);
    pp.query("abs_tol", abs_tol);
    pp.query("bottom_rel_tol", bottom_rel_tol);
    pp.query("bottom_abs_tol", bottom_abs_tol);
    pp.query("sigma", sigma);
    pp.query("eb_gn_scale", eb_gn_scale);
    pp.query("eb_len_mode", eb_len_mode);
    pp.query("eb_flux_scale", eb_flux_scale);
    pp.query("hall_eb_bc_type", hall_eb_bc_type);
    pp.query("hall_eb_robin_a0", hall_eb_robin_a0);
    pp.query("hall_eb_robin_a1", hall_eb_robin_a1);
    pp.query("hall_eb_robin_b0", hall_eb_robin_b0);
    pp.query("hall_eb_robin_b1", hall_eb_robin_b1);
    pp.query("diag_eb_flux_balance", diag_eb_flux_balance);
    pp.query("hall_diag_coarse", hall_diag_coarse);
    pp.query("hall_diag_coarse_max_level", hall_diag_coarse_max_level);
    pp.query("hall_diag_mg_chain", hall_diag_mg_chain);
    pp.query("hall_diag_mg_chain_max_level", hall_diag_mg_chain_max_level);
    pp.query("hall_diag_mg_chain_topn", hall_diag_mg_chain_topn);
    pp.query("hall_diag_mg_chain_warn_vratio", hall_diag_mg_chain_warn_vratio);
    pp.query("hall_diag_mg_chain_tiny_vratio", hall_diag_mg_chain_tiny_vratio);
    pp.query("hall_use_analytic_coarse_geom", hall_use_analytic_coarse_geom);
    pp.query("hall_robin_zhi", hall_robin_zhi);
    pp.query("hall_robin_rhi", hall_robin_rhi);
    pp.query("hall_robin_a_zhi", hall_robin_a_zhi);
    pp.query("hall_robin_b_zhi", hall_robin_b_zhi);
    pp.query("hall_robin_a_rhi", hall_robin_a_rhi);
    pp.query("hall_robin_b_rhi", hall_robin_b_rhi);
    pp.query("hall_mms_case", hall_mms_case);
    pp.query("hall_mms_phi_c", hall_mms_phi_c);
    pp.query("hall_mms_A_r", hall_mms_A_r);
    pp.query("hall_mms_A_z", hall_mms_A_z);
    pp.query("hall_mms_A_rz", hall_mms_A_rz);
    pp.query("hall_mms_A_s", hall_mms_A_s);
    pp.query("hall_mms_A_e", hall_mms_A_e);
    pp.query("hall_mms_w_e", hall_mms_w_e);
    pp.query("hall_mms_A_p", hall_mms_A_p);
    pp.query("hall_mms_z_c", hall_mms_z_c);
    pp.query("hall_mms_rho_c", hall_mms_rho_c);
    pp.query("hall_mms_lambda_z", hall_mms_lambda_z);
    pp.query("hall_mms_lambda_r", hall_mms_lambda_r);
    pp.query("hall_mms_A_c", hall_mms_A_c);
    pp.query("hall_mms_delta_r", hall_mms_delta_r);
    pp.query("hall_mms_delta_z", hall_mms_delta_z);
    pp.query("hall_pic_source_smoke", hall_pic_source_smoke);
    pp.query("hall_warpx_repro", hall_warpx_repro);
    pp.query("hall_inlet_phi", hall_inlet_phi);
    pp.query("hall_phi_inf", hall_phi_inf);
    pp.query("hall_cathode_rmin", hall_cathode_rmin);
    pp.query("hall_cathode_rmax", hall_cathode_rmax);
    pp.query("hall_cathode_potential", hall_cathode_potential);
    pp.query("hall_source_mode", hall_source_mode);
    pp.query("hall_source_amp", hall_source_amp);
    pp.query("hall_source_lambda_r", hall_source_lambda_r);
    pp.query("hall_source_lambda_z", hall_source_lambda_z);
    pp.query("hall_source_exit_lambda", hall_source_exit_lambda);
    pp.query("hall_repeat_solve", hall_repeat_solve);
    pp.query("hall_repeat_count", hall_repeat_count);
    pp.query("hall_vary_source", hall_vary_source);
    pp.query("hall_source_alpha", hall_source_alpha);
    pp.query("hall_source_period", hall_source_period);
    pp.query("hall_vary_eb_robin", hall_vary_eb_robin);
    pp.query("hall_eb_robin_vary_a_amp", hall_eb_robin_vary_a_amp);
    pp.query("hall_eb_robin_vary_b_amp", hall_eb_robin_vary_b_amp);
    pp.query("hall_eb_robin_vary_period", hall_eb_robin_vary_period);
    pp.query("hall_apply_exact_diag", hall_apply_exact_diag);
    pp.query("hall_apply_exact_diag_only", hall_apply_exact_diag_only);
    pp.query("hall_diag_rap", hall_diag_rap);
    pp.query("hall_diag_rap_only", hall_diag_rap_only);
    pp.query("hall_diag_rap_fmglev", hall_diag_rap_fmglev);
    pp.query("hall_diag_rap_smooth_iters", hall_diag_rap_smooth_iters);
    pp.query("hall_diag_tail", hall_diag_tail);
    pp.query("hall_diag_tail_only", hall_diag_tail_only);
    pp.query("hall_diag_tail_exact", hall_diag_tail_exact);
    pp.query("hall_diag_tail_exact_only", hall_diag_tail_exact_only);
    pp.query("hall_diag_tail_exact_level_L", hall_diag_tail_exact_level_L);
    pp.query("hall_diag_tail_exact_build_matrix", hall_diag_tail_exact_build_matrix);
    pp.query("hall_diag_tail_exact_solve", hall_diag_tail_exact_solve);
    pp.query("hall_diag_tail_exact_tol", hall_diag_tail_exact_tol);
    pp.query("hall_diag_tail_exact_max_dof_dense", hall_diag_tail_exact_max_dof_dense);
    pp.query("hall_diag_tail_exact_max_iter", hall_diag_tail_exact_max_iter);
    pp.query("hall_diag_tail_exact_report", hall_diag_tail_exact_report);
    pp.query("hall_diag_tail_exact_dump_matrix_stats",
             hall_diag_tail_exact_dump_matrix_stats);
    pp.query("hall_diag_tail_exact_dump_residual_split",
             hall_diag_tail_exact_dump_residual_split);
    pp.query("hall_diag_tail_exact_dump_nullspace",
             hall_diag_tail_exact_dump_nullspace);
    pp.query("hall_diag_tail_exact_dump_column_influence",
             hall_diag_tail_exact_dump_column_influence);
    pp.query("hall_diag_tail_harmonic", hall_diag_tail_harmonic);
    pp.query("hall_diag_tail_harmonic_protect_topn",
             hall_diag_tail_harmonic_protect_topn);
    pp.query("hall_diag_tail_harmonic_boundary_width",
             hall_diag_tail_harmonic_boundary_width);
    pp.query("hall_diag_tail_harmonic_nullspace_support_topn",
             hall_diag_tail_harmonic_nullspace_support_topn);
    pp.query("hall_diag_tail_harmonic_normalize_p1",
             hall_diag_tail_harmonic_normalize_p1);
    pp.query("hall_diag_tail_harmonic_metric_floor",
             hall_diag_tail_harmonic_metric_floor);
    pp.query("hall_diag_tail_harmonic_null_support_rel",
             hall_diag_tail_harmonic_null_support_rel);
    pp.query("hall_diag_level_harmonic", hall_diag_level_harmonic);
    pp.query("hall_diag_level_harmonic_boundary_width",
             hall_diag_level_harmonic_boundary_width);
    pp.query("hall_diag_level_harmonic_protect_eb",
             hall_diag_level_harmonic_protect_eb);
    pp.query("hall_diag_level_harmonic_protect_sliver",
             hall_diag_level_harmonic_protect_sliver);
    pp.query("hall_diag_level_harmonic_normalize_p1",
             hall_diag_level_harmonic_normalize_p1);
    pp.query("hall_diag_level_harmonic_particular",
             hall_diag_level_harmonic_particular);
    pp.query("hall_diag_level_harmonic_krylov",
             hall_diag_level_harmonic_krylov);
    pp.query("hall_diag_level_harmonic_mf_krylov",
             hall_diag_level_harmonic_mf_krylov);
    pp.query("hall_diag_level_harmonic_construct_blocks",
             hall_diag_level_harmonic_construct_blocks);
    pp.query("hall_diag_level_harmonic_krylov_max_iter",
             hall_diag_level_harmonic_krylov_max_iter);
    pp.query("hall_diag_level_harmonic_krylov_tol",
             hall_diag_level_harmonic_krylov_tol);
    pp.query("hall_diag_tail_exact_disable_mg_solve",
             hall_diag_tail_exact_disable_mg_solve);
    pp.query("hall_diag_tail_exact_topn", hall_diag_tail_exact_topn);
    pp.query("hall_diag_tail_exact_nullspace_max_modes",
             hall_diag_tail_exact_nullspace_max_modes);
    pp.query("hall_diag_tail_exact_pivot_tol_scale",
             hall_diag_tail_exact_pivot_tol_scale);
    pp.query("hall_tol_ref_diag", hall_tol_ref_diag);
    pp.query("hall_ref_tol", hall_ref_tol);
}

void
MyTest::checkInputs ()
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(nr > 0 && nz > 0, "n_cell_r/n_cell_z must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(rlo == Real(0.0), "Hall RZ geometry expects r_lo = 0 in this stage");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(rhi > rlo && zhi > zlo, "Invalid domain bounds");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(zlo < out && out < zhi, "hall_out must be inside z domain");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(rlo < lob && lob < hib && hib < rhi,
                                     "Require 0=r_lo < hall_lob < hall_hib < r_hi");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_mms_case >= 0 && hall_mms_case <= 3,
                                     "hall_mms_case must be in [0,3]");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_source_mode >= 0 && hall_source_mode <= 3,
                                     "hall_source_mode must be in [0,3]");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_mms_w_e > Real(0.0) &&
                                     hall_mms_lambda_z > Real(0.0) &&
                                     hall_mms_lambda_r > Real(0.0) &&
                                     hall_mms_delta_r > Real(0.0) &&
                                     hall_mms_delta_z > Real(0.0),
                                     "Hall MMS widths must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_source_lambda_r > Real(0.0) &&
                                     hall_source_lambda_z > Real(0.0) &&
                                     hall_source_exit_lambda > Real(0.0),
                                     "Hall source widths must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_repeat_count > 0,
                                     "hall_repeat_count must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_source_period > 0,
                                     "hall_source_period must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_diag_mg_chain_max_level >= 0,
                                     "hall_diag_mg_chain_max_level must be non-negative");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_diag_mg_chain_topn >= 0,
                                     "hall_diag_mg_chain_topn must be non-negative");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_diag_mg_chain_warn_vratio > Real(0.0) &&
                                     hall_diag_mg_chain_tiny_vratio > Real(0.0),
                                     "hall_diag_mg_chain Vratio thresholds must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_eb_robin_vary_period > 0,
                                     "hall_eb_robin_vary_period must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(hall_eb_robin_vary_a_amp) < Real(1.0) &&
                                     std::abs(hall_eb_robin_vary_b_amp) < Real(1.0),
                                     "Hall EB Robin vary amplitudes must satisfy |amp|<1");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_ref_tol > Real(0.0),
                                     "hall_ref_tol must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_diag_rap_fmglev >= 0,
                                     "hall_diag_rap_fmglev must be non-negative");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_diag_rap_smooth_iters > 0,
                                     "hall_diag_rap_smooth_iters must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_diag_level_harmonic_boundary_width >= 0,
                                     "hall_diag_level_harmonic_boundary_width must be non-negative");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_diag_level_harmonic_krylov_max_iter >= 0,
                                     "hall_diag_level_harmonic_krylov_max_iter must be non-negative");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_diag_level_harmonic_krylov_tol > Real(0.0),
                                     "hall_diag_level_harmonic_krylov_tol must be positive");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_eb_bc_type >= 0 && hall_eb_bc_type <= 2,
                                     "hall_eb_bc_type must be 0, 1, or 2");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!hall_pic_source_smoke || hall_eb_bc_type == 0 || hall_warpx_repro,
                                     "hall_pic_source_smoke with EB Robin requires hall_warpx_repro=1");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!hall_vary_eb_robin || hall_eb_bc_type == 2,
                                     "hall_vary_eb_robin requires hall_eb_bc_type=2");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(hall_vary_eb_robin && hall_pic_source_smoke),
                                     "hall_vary_eb_robin uses the MMS exact solution, not PIC smoke mode");
    if (hall_eb_bc_type == 2) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_eb_robin_a0 > Real(0.0) &&
                                         std::abs(hall_eb_robin_a1) < Real(1.0),
                                         "Hall EB Robin requires a0>0 and |a1|<1");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_eb_robin_b0 > Real(0.0) &&
                                         std::abs(hall_eb_robin_b1) < Real(1.0),
                                         "Hall EB Robin requires b0>0 and |b1|<1");
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(max_semicoarsening_level >= 0,
                                     "max_semicoarsening_level must be non-negative");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(semicoarsening_direction >= -1 &&
                                     semicoarsening_direction < AMREX_SPACEDIM,
                                     "semicoarsening_direction must be -1 or a valid AMReX direction");

    dr = (rhi-rlo)/Real(nr);
    dz = (zhi-zlo)/Real(nz);

    auto integer_index = [this] (Real x, Real x0, Real dx, char const* name) -> int {
        Real idx = (x-x0)/dx;
        Real ridx = std::round(idx);
        Real err = std::abs(idx-ridx);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(err < align_tol,
            std::string(name) + " is not aligned with cell faces: index=" + fmt(idx));
        return static_cast<int>(ridx);
    };

    ilob = integer_index(lob, rlo, dr, "hall_lob");
    ihib = integer_index(hib, rlo, dr, "hall_hib");
    jout = integer_index(out, zlo, dz, "hall_out");

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(0 < ilob && ilob < ihib && ihib < nr,
                                     "Invalid aligned lob/hib cell-face indices");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(0 < jout && jout < nz,
                                     "Invalid aligned out cell-face index");

    if (hall_warpx_repro) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_pic_source_smoke,
                                         "hall_warpx_repro is a PIC-like smoke solve");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_eb_bc_type == 2,
                                         "hall_warpx_repro requires EB Robin data");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_robin_rhi && hall_robin_zhi,
                                         "hall_warpx_repro requires rhi/zhi Robin faces");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hall_cathode_rmin >= hib &&
                                         hall_cathode_rmin < hall_cathode_rmax &&
                                         hall_cathode_rmax < rhi,
                                         "Require hib <= cathode_rmin < cathode_rmax < r_hi");
        ignore_unused(integer_index(hall_cathode_rmin, rlo, dr, "hall_cathode_rmin"));
        ignore_unused(integer_index(hall_cathode_rmax, rlo, dr, "hall_cathode_rmax"));
    }
}

void
MyTest::buildGeometry ()
{
    nodes.assign((nr+1)*(nz+1), NodeGeom{});
    cell_type.assign(nr*nz, 'X');

    buildCellMap();
    for (int j = 0; j <= nz; ++j) {
        for (int i = 0; i <= nr; ++i) {
            computeNode(i,j);
        }
    }
    computeSegments();
}

int
MyTest::classifyEBSegment (Real r, Real z) const noexcept
{
    Real eps = Real(32.0) * std::numeric_limits<Real>::epsilon();
    eps = amrex::max(eps, Real(1.e-9)*amrex::max(dr,dz));
    if (std::abs(r-lob) < eps && z >= zlo-eps && z <= out+eps) { return 0; }
    if (std::abs(r-hib) < eps && z >= zlo-eps && z <= out+eps) { return 1; }
    if (std::abs(z-out) < eps && r >= rlo-eps && r <= lob+eps) { return 2; }
    if (std::abs(z-out) < eps && r >= hib-eps && r <= rhi+eps) { return 3; }
    return -1;
}

int
MyTest::classifyPhysicalBoundaryEB (Real r, Real z) const noexcept
{
    Real eps = Real(32.0) * std::numeric_limits<Real>::epsilon();
    eps = amrex::max(eps, Real(1.e-9)*amrex::max(dr,dz));
    if (std::abs(r-rlo) < eps) { return 0; }
    if (std::abs(r-rhi) < eps) { return 1; }
    if (std::abs(z-zlo) < eps) { return 2; }
    if (std::abs(z-zhi) < eps) { return 3; }
    return -1;
}

Real
MyTest::expectedNormalDot (int seg, Real nr_in, Real nz_in) const noexcept
{
    if (seg == 0) { return -nr_in; }
    if (seg == 1) { return  nr_in; }
    if (seg == 2 || seg == 3) { return -nz_in; }
    return Real(0.0);
}

Real
MyTest::eb2BoxGrow () const noexcept
{
    return amrex::max(rhi-rlo, zhi-zlo);
}

void
MyTest::buildEB2IndexSpace () const
{
    Real const grow = eb2BoxGrow();
    EB2::BoxIF low({AMREX_D_DECL(rlo-grow,zlo-grow,-1.0)},
                   {AMREX_D_DECL(lob,out,1.0)}, false);
    EB2::BoxIF high({AMREX_D_DECL(hib,zlo-grow,-1.0)},
                    {AMREX_D_DECL(rhi+grow,out,1.0)}, false);
    auto body = EB2::makeUnion(low, high);
    auto gshop = EB2::makeShop(body);
    if (do_semicoarsening == 0) {
        EB2::Build(gshop, geom, 0, max_coarsening_level);
    } else {
        Vector<Geometry> mg_geoms;
        mg_geoms.push_back(geom);

        Geometry cgeom = geom;
        Box cdom = geom.Domain();
        IntVect const full_ratio(AMREX_D_DECL(2, 2, 2));
        IntVect const min_width(AMREX_D_DECL(4, 4, 4));
        int const nsc_max = (max_semicoarsening_level > 0)
            ? max_semicoarsening_level : max_coarsening_level;
        int numsclevs = 0;
        for (int lev = 0; lev < max_coarsening_level; ++lev) {
            IntVect rr_level = full_ratio;
            bool const do_semicoarsening_level = numsclevs < nsc_max;
            if (do_semicoarsening_level && semicoarsening_direction != -1) {
                rr_level[semicoarsening_direction] = 1;
            }

            IntVect is_coarsenable(AMREX_D_DECL(0, 0, 0));
            for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                IntVect rr_dir(AMREX_D_DECL(1, 1, 1));
                rr_dir[idim] = rr_level[idim];
                is_coarsenable[idim] = cdom.coarsenable(rr_dir, min_width) ? 1 : 0;
                if (!is_coarsenable[idim] && do_semicoarsening_level &&
                    semicoarsening_direction == -1)
                {
                    is_coarsenable[idim] = 1;
                    rr_level[idim] = 1;
                }
            }
            if (is_coarsenable != IntVect(AMREX_D_DECL(1, 1, 1)) ||
                rr_level == IntVect(AMREX_D_DECL(1, 1, 1)))
            {
                break;
            }
            if (do_semicoarsening_level && semicoarsening_direction == -1) {
                int n_ones = 0;
                for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                    if (rr_level[idim] == 1) { ++n_ones; }
                }
                if (n_ones > 1) { break; }
            }
            if (rr_level != full_ratio) {
                ++numsclevs;
            }

            cgeom = amrex::coarsen(cgeom, rr_level);
            cdom = cgeom.Domain();
            mg_geoms.push_back(cgeom);
        }
        if (hall_verbosity >= 1) {
            Print() << "diag_hall_eb2_semicoarsening_geoms: nlevels="
                    << mg_geoms.size() << "\n";
        }
        EB2::Build(gshop, mg_geoms);
    }
}

void
MyTest::checkEB2CutCells () const
{
    if (!check_eb2) { return; }
#ifdef AMREX_USE_GPU
    if (Gpu::inLaunchRegion()) {
        Print() << "\n[EB2 cut-cell check]\n"
                << "skipped in GPU launch region; HallRZ tests use analytic geometry checks on GPU\n";
        return;
    }
#endif

    RealBox rb({AMREX_D_DECL(rlo,zlo,0.0)}, {AMREX_D_DECL(rhi,zhi,1.0)});
    std::array<int,AMREX_SPACEDIM> is_per {{AMREX_D_DECL(0,0,0)}};
    Geometry geom;
    Geometry::Setup(&rb, 0, is_per.data());
    Box domain(IntVect{AMREX_D_DECL(0,0,0)}, IntVect{AMREX_D_DECL(nr-1,nz-1,0)});
    geom.define(domain);

    Real const grow = eb2BoxGrow();
    EB2::BoxIF low({AMREX_D_DECL(rlo-grow,zlo-grow,-1.0)}, {AMREX_D_DECL(lob,out,1.0)}, false);
    EB2::BoxIF high({AMREX_D_DECL(hib,zlo-grow,-1.0)}, {AMREX_D_DECL(rhi+grow,out,1.0)}, false);
    auto body = EB2::makeUnion(low, high);
    auto gshop = EB2::makeShop(body);
    EB2::Build(gshop, geom, 0, 0, 16);

    BoxArray ba(domain);
    ba.maxSize(amrex::max(nr,nz));
    DistributionMapping dm(ba);
    EBFArrayBoxFactory factory(EB2::IndexSpace::top().getLevel(geom), geom, ba, dm,
                               Vector<int>{2,2,2}, EBSupport::full);

    auto const& flags = factory.getMultiEBCellFlagFab();
    auto const& vfrac = factory.getVolFrac();
    auto const& barea = factory.getBndryArea();
    auto const& bcent = factory.getBndryCent();
    auto const& bnorm = factory.getBndryNormal();
    auto dx = geom.CellSizeArray();
    auto plo = geom.ProbLoArray();

    Vector<char> eb2_map(nr*nz, '?');
    int n_regular = 0, n_covered = 0, n_single = 0, n_multi = 0;
    std::array<Real,4> a2d{{0.0,0.0,0.0,0.0}};
    std::array<Real,4> arz{{0.0,0.0,0.0,0.0}};
    std::array<Real,4> mindot{{1.0,1.0,1.0,1.0}};
    std::array<int,4> nseg{{0,0,0,0}};
    std::array<Real,4> phys_eb_area{{0.0,0.0,0.0,0.0}};
    int n_sv_vf1_area = 0;

    Print() << "\n[EB2 cut-cell check]\n";
    Print() << "covered boxes are grown outside physical domain by delta_box=" << grow << "\n";
    Print() << "singleValued cells: i j volfrac bndryArea bndryCent(x,y) bndryNormal(x,y) seg dot(expected)\n";

    for (MFIter mfi(vfrac); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& flg = flags.const_array(mfi);
        auto const& vf = vfrac.const_array(mfi);
        auto const& ba_arr = barea.const_array(mfi);
        auto const& bc_arr = bcent.const_array(mfi);
        auto const& bn_arr = bnorm.const_array(mfi);
        auto lo = lbound(bx);
        auto hi = ubound(bx);
        for (int j = lo.y; j <= hi.y; ++j) {
            for (int i = lo.x; i <= hi.x; ++i) {
                auto const f = flg(i,j,0);
                char t = '?';
                if (f.isRegular()) { t = 'R'; ++n_regular; }
                else if (f.isCovered()) { t = 'X'; ++n_covered; }
                else if (f.isSingleValued()) { t = 'S'; ++n_single; }
                else if (f.isMultiValued()) { t = 'M'; ++n_multi; }
                eb2_map[cidx(i,j)] = t;

                if (!f.isSingleValued()) { continue; }
                Real area_frac = ba_arr(i,j,0);
                Real area_phys = area_frac * amrex::min(dx[0], dx[1]);
                Real fx = amrex::max(Real(0.0), amrex::min(Real(1.0), Real(0.5)+bc_arr(i,j,0,0)));
                Real fy = amrex::max(Real(0.0), amrex::min(Real(1.0), Real(0.5)+bc_arr(i,j,0,1)));
                Real rb = plo[0] + (Real(i)+fx)*dx[0];
                Real zb = plo[1] + (Real(j)+fy)*dx[1];
                int seg = classifyEBSegment(rb, zb);
                Real dot = expectedNormalDot(seg, bn_arr(i,j,0,0), bn_arr(i,j,0,1));
                if (seg >= 0) {
                    a2d[seg] += area_phys;
                    arz[seg] += rb * area_phys;
                    mindot[seg] = amrex::min(mindot[seg], dot);
                    ++nseg[seg];
                } else {
                    int pseg = classifyPhysicalBoundaryEB(rb, zb);
                    if (pseg >= 0) { phys_eb_area[pseg] += area_phys; }
                }
                if (std::abs(vf(i,j,0)-Real(1.0)) < Real(1.e-12) && area_phys > Real(0.0)) {
                    ++n_sv_vf1_area;
                }
                Print() << "  " << i << " " << j
                        << " " << vf(i,j,0)
                        << " " << area_phys
                        << " (" << bc_arr(i,j,0,0) << "," << bc_arr(i,j,0,1) << ")"
                        << " (" << bn_arr(i,j,0,0) << "," << bn_arr(i,j,0,1) << ")"
                        << " " << seg << " " << dot << "\n";
            }
        }
    }

    Print() << "EB2 flag counts: regular=" << n_regular << ", covered=" << n_covered
            << ", singleValued=" << n_single << ", multiValued=" << n_multi << "\n";
    Print() << "singleValued with volfrac~1 and bndryArea>0: " << n_sv_vf1_area << "\n";

    printEB2FlagMap(eb2_map);

    Print() << "\n[EB2 physical-boundary EB contamination check]\n";
    Print() << "AEB on r=0      = " << phys_eb_area[0] << "\n";
    Print() << "AEB on r=rmax   = " << phys_eb_area[1] << "\n";
    Print() << "AEB on z=zmin   = " << phys_eb_area[2] << "\n";
    Print() << "AEB on z=zmax   = " << phys_eb_area[3] << "\n";

    Print() << "\n[EB2 segment bndryArea/normal check]\n";
    Print() << "seg name                 count        A2D_EB2        A2D_exact        diff"
            << "        ARZ_EB2        ARZ_exact        diff      min_dot\n";
    for (int s = 0; s < 4; ++s) {
        Print() << std::setw(3) << s << " " << std::left << std::setw(20) << segments[s].name << std::right
                << std::setw(6) << nseg[s]
                << " " << std::setw(15) << a2d[s]
                << " " << std::setw(15) << segments[s].a2d_exact
                << " " << std::setw(12) << a2d[s]-segments[s].a2d_exact
                << " " << std::setw(15) << arz[s]
                << " " << std::setw(15) << segments[s].arz_exact
                << " " << std::setw(12) << arz[s]-segments[s].arz_exact
                << " " << std::setw(12) << mindot[s] << "\n";
    }
}

void
MyTest::compareLevelGeometry (int lev, int nr_l, int nz_l,
                              Vector<std::array<Real,6> > const& geom_l) const
{
    auto exact = analyticLevelGeometry(nr_l, nz_l);
    Real linf[6] = {Real(0.0), Real(0.0), Real(0.0), Real(0.0), Real(0.0), Real(0.0)};
    Real l2[6] = {Real(0.0), Real(0.0), Real(0.0), Real(0.0), Real(0.0), Real(0.0)};
    int maxi[6] = {0,0,0,0,0,0};
    int maxj[6] = {0,0,0,0,0,0};
    auto idx = [nr_l] (int i, int j) noexcept { return i + (nr_l+1)*j; };
    Long active_mismatch_1 = 0;
    Long active_mismatch_2 = 0;

    for (int j = 0; j <= nz_l; ++j) {
        for (int i = 0; i <= nr_l; ++i) {
            auto const k = idx(i,j);
            bool const active_coarsened = geom_l[k][0] > Real(0.0);
            bool const active_exact = exact[k][0] > Real(0.0);
            if (active_coarsened && !active_exact) { ++active_mismatch_1; }
            if (!active_coarsened && active_exact) { ++active_mismatch_2; }
            for (int n = 0; n < 6; ++n) {
                Real const e = geom_l[k][n] - exact[k][n];
                l2[n] += e*e;
                if (std::abs(e) > linf[n]) {
                    linf[n] = std::abs(e);
                    maxi[n] = i;
                    maxj[n] = j;
                }
            }
        }
    }
    static char const* names[6] = {"V", "Ar-", "Ar+", "Az-", "Az+", "AEB"};
    Print() << "diag_hall_geom_compare: lev=" << lev
            << " nr=" << nr_l << " nz=" << nz_l
            << " active_extra=" << active_mismatch_1
            << " active_missing=" << active_mismatch_2 << "\n";
    for (int n = 0; n < 6; ++n) {
        Print() << "  " << names[n]
                << " linf=" << linf[n]
                << " l2=" << std::sqrt(l2[n])
                << " max_at=(" << maxi[n] << "," << maxj[n] << ")\n";
    }
}

void
MyTest::printCoarseEB2Flags (int lev, int nr_l, int nz_l) const
{
#ifdef AMREX_USE_GPU
    if (Gpu::inLaunchRegion()) {
        Print() << "diag_hall_coarse_eb2: lev=" << lev
                << " skipped in GPU launch region\n";
        return;
    }
#endif

    RealBox rb({AMREX_D_DECL(rlo,zlo,0.0)}, {AMREX_D_DECL(rhi,zhi,1.0)});
    std::array<int,AMREX_SPACEDIM> is_per {{AMREX_D_DECL(0,0,0)}};
    Geometry::Setup(&rb, 0, is_per.data());
    Box domain(IntVect{AMREX_D_DECL(0,0,0)}, IntVect{AMREX_D_DECL(nr_l-1,nz_l-1,0)});
    Geometry geom_l(domain);

    Real const grow = eb2BoxGrow();
    EB2::BoxIF low({AMREX_D_DECL(rlo-grow,zlo-grow,-1.0)}, {AMREX_D_DECL(lob,out,1.0)}, false);
    EB2::BoxIF high({AMREX_D_DECL(hib,zlo-grow,-1.0)}, {AMREX_D_DECL(rhi+grow,out,1.0)}, false);
    auto body = EB2::makeUnion(low, high);
    auto gshop = EB2::makeShop(body);
    EB2::Build(gshop, geom_l, 0, 0, 16);

    BoxArray ba(domain);
    ba.maxSize(amrex::max(nr_l,nz_l));
    DistributionMapping dm(ba);
    EBFArrayBoxFactory fac(EB2::IndexSpace::top().getLevel(geom_l), geom_l, ba, dm,
                           Vector<int>{2,2,2}, EBSupport::full);
    auto const& flags = fac.getMultiEBCellFlagFab();
    auto const& vfrac = fac.getVolFrac();
    auto const& barea = fac.getBndryArea();
    auto const& bcent = fac.getBndryCent();
    auto dx = geom_l.CellSizeArray();
    auto plo = geom_l.ProbLoArray();

    int n_regular = 0, n_covered = 0, n_single = 0, n_multi = 0, n_sv_vf1_area = 0;
    std::array<Real,4> phys_eb_area{{0.0,0.0,0.0,0.0}};
    std::array<Real,4> seg_a2d{{0.0,0.0,0.0,0.0}};
    std::array<Real,4> seg_arz{{0.0,0.0,0.0,0.0}};
    for (MFIter mfi(vfrac); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& flg = flags.const_array(mfi);
        auto const& vf = vfrac.const_array(mfi);
        auto const& ba_arr = barea.const_array(mfi);
        auto const& bc_arr = bcent.const_array(mfi);
        auto lo = lbound(bx);
        auto hi = ubound(bx);
        for (int j = lo.y; j <= hi.y; ++j) {
            for (int i = lo.x; i <= hi.x; ++i) {
                auto const f = flg(i,j,0);
                if (f.isRegular()) { ++n_regular; }
                else if (f.isCovered()) { ++n_covered; }
                else if (f.isSingleValued()) { ++n_single; }
                else if (f.isMultiValued()) { ++n_multi; }
                if (!f.isSingleValued()) { continue; }
                Real const area_phys = ba_arr(i,j,0) * amrex::min(dx[0], dx[1]);
                Real const fx = amrex::max(Real(0.0), amrex::min(Real(1.0), Real(0.5)+bc_arr(i,j,0,0)));
                Real const fy = amrex::max(Real(0.0), amrex::min(Real(1.0), Real(0.5)+bc_arr(i,j,0,1)));
                Real const rb = plo[0] + (Real(i)+fx)*dx[0];
                Real const zb = plo[1] + (Real(j)+fy)*dx[1];
                int const seg = classifyEBSegment(rb, zb);
                if (seg >= 0) {
                    seg_a2d[seg] += area_phys;
                    seg_arz[seg] += rb * area_phys;
                } else {
                    int const pseg = classifyPhysicalBoundaryEB(rb, zb);
                    if (pseg >= 0) { phys_eb_area[pseg] += area_phys; }
                }
                if (std::abs(vf(i,j,0)-Real(1.0)) < Real(1.e-12) && area_phys > Real(0.0)) {
                    ++n_sv_vf1_area;
                }
            }
        }
    }
    Print() << "diag_hall_eb2_flags: lev=" << lev
            << " R=" << n_regular << " S=" << n_single
            << " X=" << n_covered << " M=" << n_multi
            << " SV_vf1_area=" << n_sv_vf1_area << "\n";
    Print() << "  physical_AEB rlo=" << phys_eb_area[0]
            << " rhi=" << phys_eb_area[1]
            << " zlo=" << phys_eb_area[2]
            << " zhi=" << phys_eb_area[3] << "\n";
    for (int s = 0; s < 4; ++s) {
        Print() << "  seg=" << s
                << " A2D=" << seg_a2d[s]
                << " exact=" << segments[s].a2d_exact
                << " diff=" << seg_a2d[s]-segments[s].a2d_exact
                << " ARZ=" << seg_arz[s]
                << " exact=" << segments[s].arz_exact
                << " diff=" << seg_arz[s]-segments[s].arz_exact << "\n";
    }
}

void
MyTest::printCoarseDiagnostics () const
{
    if (!ParallelDescriptor::IOProcessor()) { return; }
    Print() << "\n[HallRZ coarse-level diagnostics]\n";
    Print() << "This is diagnostic only; it does not change MLMG coarsening.\n";

    int const max_possible = static_cast<int>(std::floor(std::log2(Real(amrex::min(nr,nz)))));
    int const maxlev = amrex::min(hall_diag_coarse_max_level, max_possible);
    auto geom_l = analyticLevelGeometry(nr, nz);
    int cur_nr = nr;
    int cur_nz = nz;
    for (int lev = 0; lev <= maxlev; ++lev) {
        Real const dr_l = (rhi-rlo) / Real(cur_nr);
        Real const dz_l = (zhi-zlo) / Real(cur_nz);
        Real const idx_lob = (lob-rlo)/dr_l;
        Real const idx_hib = (hib-rlo)/dr_l;
        Real const idx_out = (out-zlo)/dz_l;
        auto fracdist = [] (Real x) noexcept {
            return std::abs(x - std::round(x));
        };
        bool const aligned = fracdist(idx_lob) < align_tol
                          && fracdist(idx_hib) < align_tol
                          && fracdist(idx_out) < align_tol;
        Print() << "diag_hall_mglev: lev=" << lev
                << " nr=" << cur_nr << " nz=" << cur_nz
                << " dr=" << dr_l << " dz=" << dz_l
                << " idx_lob=" << idx_lob << " frac=" << fracdist(idx_lob)
                << " idx_hib=" << idx_hib << " frac=" << fracdist(idx_hib)
                << " idx_out=" << idx_out << " frac=" << fracdist(idx_out)
                << " aligned=" << (aligned ? 1 : 0) << "\n";
        compareLevelGeometry(lev, cur_nr, cur_nz, geom_l);
        printCoarseEB2Flags(lev, cur_nr, cur_nz);

        if (lev == maxlev || (cur_nr % 2) != 0 || (cur_nz % 2) != 0) {
            break;
        }
        geom_l = coarsenLevelGeometry(geom_l, cur_nr, cur_nz);
        cur_nr /= 2;
        cur_nz /= 2;
    }
}

void
MyTest::printMGChainDiagnostics () const
{
    if (!ParallelDescriptor::IOProcessor()) { return; }

    struct TopNode {
        int lev = 0;
        int i = 0;
        int j = 0;
        Real r = 0.0;
        Real z = 0.0;
        Real v = 0.0;
        Real vratio = 0.0;
        Real open = 0.0;
        Real phys_gamma = 0.0;
        Real eb_gamma = 0.0;
        Real pos_eb_diag = 0.0;
        Real gamma = 0.0;
        int unknown = 0;
        int transfer_valid = 0;
        int eb_records = 0;
        int eb_negative_mg_records = 0;
    };

    auto const max_possible =
        static_cast<int>(std::floor(std::log2(Real(amrex::min(nr,nz)))));
    int const maxlev = amrex::min(hall_diag_mg_chain_max_level, max_possible);

    Print() << "\n[HallRZ MG small-Vratio chain diagnostics]\n";
    Print() << "This diagnostic reconstructs the RZ EB-FVM coarse-level chain in the test driver.\n";
    Print() << "transfer_valid follows current FVM transfer logic: V>0 and dmask>=0.\n";
    Print() << "unknown follows smoother/apply rows: V>0 and dmask==0.\n";
    Print() << "gamma = -open_conductance + physical_robin_gamma + EB_flux_record_gamma.\n";
    Print() << "warn_vratio=" << hall_diag_mg_chain_warn_vratio
            << ", tiny_vratio=" << hall_diag_mg_chain_tiny_vratio
            << ", topn=" << hall_diag_mg_chain_topn << "\n";
    if (do_semicoarsening != 0) {
        Print() << "diag_hall_mg_chain_note: semicoarsening is enabled, but this diagnostic "
                << "only follows full 2x coarsening geometry.\n";
    }

    auto geom_l = analyticLevelGeometry(nr, nz);
    int cur_nr = nr;
    int cur_nz = nz;
    for (int lev = 0; lev <= maxlev; ++lev) {
        Real const dr_l = (rhi-rlo) / Real(cur_nr);
        Real const dz_l = (zhi-zlo) / Real(cur_nz);
        auto idx = [cur_nr] (int i, int j) noexcept {
            return i + (cur_nr+1)*j;
        };
        auto inside_node = [cur_nr,cur_nz] (int i, int j) noexcept {
            return i >= 0 && i <= cur_nr && j >= 0 && j <= cur_nz;
        };
        auto inside_cell = [cur_nr,cur_nz] (int i, int j) noexcept {
            return i >= 0 && i < cur_nr && j >= 0 && j < cur_nz;
        };
        auto regular_area = [&] (int i, int j) noexcept {
            Real const lx = (i == 0 || i == cur_nr) ? Real(0.5)*dr_l : dr_l;
            Real const lz = (j == 0 || j == cur_nz) ? Real(0.5)*dz_l : dz_l;
            return lx * lz;
        };
        auto node_v = [&] (int i, int j) noexcept {
            if (!inside_node(i,j)) { return Real(0.0); }
            return geom_l[idx(i,j)][0];
        };
        auto dirichlet_node = [&] (int i, int j) noexcept {
            if (node_v(i,j) <= Real(0.0)) { return false; }
            if (j == 0) { return true; }
            if (!hall_robin_rhi && i == cur_nr) { return true; }
            if (!hall_robin_zhi && j == cur_nz) { return true; }
            return false;
        };
        auto unknown_node = [&] (int i, int j) noexcept {
            return node_v(i,j) > Real(0.0) && !dirichlet_node(i,j);
        };
        auto transfer_valid_node = [&] (int i, int j) noexcept {
            return node_v(i,j) > Real(0.0);
        };
        auto vratio_of = [&] (int i, int j) noexcept {
            Real const vreg = regular_area(i,j);
            return (vreg > Real(0.0)) ? node_v(i,j)/vreg : Real(0.0);
        };

        auto bilinear_tau = [&] (Real fx, Real fy, int const valid[4],
                                 Real r_cell_lo, Real nxn, Real nyn,
                                 Real length, Real tau[4]) noexcept
        {
            for (int n = 0; n < 4; ++n) { tau[n] = Real(0.0); }
            Real const tx = -nyn;
            Real const ty =  nxn;
            Real const half_len = Real(0.5) * length;
            Real constexpr gauss_absc = Real(0.57735026918962576451);
            Real swacc = Real(0.0);

            auto add_q = [&] (Real fxq, Real fyq, Real qwt) noexcept {
                fxq = amrex::max(Real(0.0), amrex::min(Real(1.0), fxq));
                fyq = amrex::max(Real(0.0), amrex::min(Real(1.0), fyq));
                Real w[4] = {
                    (Real(1.0)-fxq)*(Real(1.0)-fyq),
                    fxq*(Real(1.0)-fyq),
                    (Real(1.0)-fxq)*fyq,
                    fxq*fyq
                };
                Real sw = Real(0.0);
                for (int n = 0; n < 4; ++n) {
                    w[n] = valid[n] ? amrex::max(w[n], Real(0.0)) : Real(0.0);
                    sw += w[n];
                }
                if (sw <= Real(0.0)) { return; }
                Real const rq = amrex::max(r_cell_lo + fxq*dr_l, Real(0.25)*dr_l);
                Real const scaled_qwt = qwt * rq;
                for (int n = 0; n < 4; ++n) {
                    tau[n] += scaled_qwt * w[n] / sw;
                }
                swacc += scaled_qwt;
            };

            Real const s = half_len * gauss_absc;
            add_q(fx - s*tx/dr_l, fy - s*ty/dz_l, Real(0.5));
            add_q(fx + s*tx/dr_l, fy + s*ty/dz_l, Real(0.5));

            if (swacc <= Real(0.0)) {
                add_q(fx, fy, Real(1.0));
            }
            Real tsum = Real(0.0);
            for (int n = 0; n < 4; ++n) {
                tau[n] = amrex::max(tau[n], Real(0.0));
                tsum += tau[n];
            }
            if (tsum > Real(0.0)) {
                Real const inv = Real(1.0) / tsum;
                for (int n = 0; n < 4; ++n) { tau[n] *= inv; }
            }
        };

        auto add_cell_records = [&] (int ci, int cj, int corner,
                                     Real& eb_gamma, Real& pos_eb_diag,
                                     Real& stabilizing_eb_diag, int& eb_records,
                                     int& eb_negative_mg_records,
                                     int& eb_positive_mg_records) noexcept
        {
            if (!inside_cell(ci,cj) || corner < 0 || corner >= 4) { return; }
            int valid[4] = {
                unknown_node(ci,   cj  ) ? 1 : 0,
                unknown_node(ci+1, cj  ) ? 1 : 0,
                unknown_node(ci,   cj+1) ? 1 : 0,
                unknown_node(ci+1, cj+1) ? 1 : 0
            };

            Real const r0c = rlo + Real(ci)*dr_l;
            Real const r1c = r0c + dr_l;
            Real const z0c = zlo + Real(cj)*dz_l;
            Real const z1c = z0c + dz_l;

            auto add_segment = [&] (Real length, Real rb, Real zb,
                                    Real nxn, Real nyn,
                                    Real fx, Real fy) noexcept
            {
                if (length <= Real(0.0)) { return; }

                Real a = Real(0.0);
                Real b = Real(1.0);
                Real f = Real(0.0);
                if (hall_warpx_repro) {
                    warpxEBRobin(rb, zb, a, b, f);
                } else if (hall_eb_bc_type == 0) {
                    a = Real(0.0);
                    b = Real(1.0);
                    f = eb_gn_scale * (dPhiDr(rb,zb)*nxn + dPhiDz(rb,zb)*nyn);
                } else if (hall_eb_bc_type == 1) {
                    a = Real(1.0);
                    b = Real(0.0);
                    f = phiExact(rb,zb);
                } else {
                    a = ebRobinA(rb,zb,0);
                    b = ebRobinB(rb,zb,0);
                    f = a * phiExact(rb,zb)
                      + b * (dPhiDr(rb,zb)*nxn + dPhiDz(rb,zb)*nyn);
                }
                ignore_unused(f);

                Real tau[4];
                bilinear_tau(fx, fy, valid, r0c, nxn, nyn, length, tau);
                Real const tau_i = tau[corner];
                if (tau_i <= Real(0.0)) { return; }

                Real const inv_hn2 = (nxn*nxn)/(dr_l*dr_l) + (nyn*nyn)/(dz_l*dz_l);
                Real const d = (inv_hn2 > Real(0.0))
                    ? Real(0.5) / std::sqrt(inv_hn2)
                    : Real(0.25) * (dr_l + dz_l);
                Real const denom = b + a*d;
                if (denom == Real(0.0) || !std::isfinite(denom)) { return; }

                Real constexpr gauss_absc = Real(0.57735026918962576451);
                Real const tx = -nyn;
                Real const half_len = Real(0.5) * length;
                Real const s = half_len * gauss_absc;
                Real r_avg = Real(0.0);
                for (int iq = 0; iq < 2; ++iq) {
                    Real const sign = (iq == 0) ? Real(-1.0) : Real(1.0);
                    Real fxq = fx + sign * s * tx / dr_l;
                    fxq = amrex::max(Real(0.0), amrex::min(Real(1.0), fxq));
                    r_avg += Real(0.5) * amrex::max(r0c + fxq*dr_l, Real(0.25)*dr_l);
                }
                Real const measure = length * r_avg * eb_flux_scale;
                Real const mg = measure * sigma * a / denom;
                Real const diag = -mg * tau_i * tau_i;
                eb_gamma += diag;
                if (diag > Real(0.0)) {
                    pos_eb_diag += diag;
                } else {
                    stabilizing_eb_diag += -diag;
                }
                if (mg < Real(0.0)) {
                    ++eb_negative_mg_records;
                } else if (mg > Real(0.0)) {
                    ++eb_positive_mg_records;
                }
                ++eb_records;
            };

            if (contains(r0c, r1c, lob, align_tol)) {
                Real const za = amrex::max(z0c, zlo);
                Real const zb = amrex::min(z1c, out);
                Real const len = zb - za;
                if (len > Real(0.0)) {
                    add_segment(len, lob, Real(0.5)*(za+zb),
                                Real(-1.0), Real(0.0),
                                (lob-r0c)/dr_l, (Real(0.5)*(za+zb)-z0c)/dz_l);
                }
            }
            if (contains(r0c, r1c, hib, align_tol)) {
                Real const za = amrex::max(z0c, zlo);
                Real const zb = amrex::min(z1c, out);
                Real const len = zb - za;
                if (len > Real(0.0)) {
                    add_segment(len, hib, Real(0.5)*(za+zb),
                                Real(1.0), Real(0.0),
                                (hib-r0c)/dr_l, (Real(0.5)*(za+zb)-z0c)/dz_l);
                }
            }
            if (contains(z0c, z1c, out, align_tol)) {
                Real ra = amrex::max(r0c, rlo);
                Real rb = amrex::min(r1c, lob);
                if (rb > ra) {
                    add_segment(rb-ra, Real(0.5)*(ra+rb), out,
                                Real(0.0), Real(-1.0),
                                (Real(0.5)*(ra+rb)-r0c)/dr_l, (out-z0c)/dz_l);
                }
                ra = amrex::max(r0c, hib);
                rb = amrex::min(r1c, rhi);
                if (rb > ra) {
                    add_segment(rb-ra, Real(0.5)*(ra+rb), out,
                                Real(0.0), Real(-1.0),
                                (Real(0.5)*(ra+rb)-r0c)/dr_l, (out-z0c)/dz_l);
                }
            }
        };

        Vector<TopNode> top_nodes;
        auto push_top = [&] (TopNode const& node) {
            if (hall_diag_mg_chain_topn == 0) { return; }
            top_nodes.push_back(node);
            std::sort(top_nodes.begin(), top_nodes.end(),
                      [] (TopNode const& a, TopNode const& b) {
                          if (a.vratio != b.vratio) { return a.vratio < b.vratio; }
                          if (a.i != b.i) { return a.i < b.i; }
                          return a.j < b.j;
                      });
            if (static_cast<int>(top_nodes.size()) > hall_diag_mg_chain_topn) {
                top_nodes.resize(hall_diag_mg_chain_topn);
            }
        };

        Long active = 0;
        Long unknown = 0;
        Long transfer_valid = 0;
        Long warn_v = 0;
        Long tiny_v = 0;
        Long tiny_transfer_valid = 0;
        Long tiny_unknown = 0;
        Long no_open_unknown = 0;
        Long pos_eb_nodes = 0;
        Long eb_negative_mg_nodes = 0;
        Long gamma_nonneg = 0;
        Long gamma_weak = 0;
        Real min_ratio = std::numeric_limits<Real>::max();
        Real max_ratio = Real(0.0);
        Real min_unknown_ratio = std::numeric_limits<Real>::max();
        Real min_gamma = std::numeric_limits<Real>::max();
        Real max_gamma = -std::numeric_limits<Real>::max();
        Real max_pos_eb_over_open = Real(0.0);
        Real min_open = std::numeric_limits<Real>::max();
        int min_gamma_i = -1;
        int min_gamma_j = -1;
        int max_gamma_i = -1;
        int max_gamma_j = -1;

        for (int j = 0; j <= cur_nz; ++j) {
            for (int i = 0; i <= cur_nr; ++i) {
                Real const V = node_v(i,j);
                if (V <= Real(0.0)) { continue; }
                ++active;
                Real const vr = vratio_of(i,j);
                min_ratio = amrex::min(min_ratio, vr);
                max_ratio = amrex::max(max_ratio, vr);
                if (vr < hall_diag_mg_chain_warn_vratio) { ++warn_v; }
                if (vr < hall_diag_mg_chain_tiny_vratio) { ++tiny_v; }

                bool const is_transfer_valid = transfer_valid_node(i,j);
                if (is_transfer_valid) {
                    ++transfer_valid;
                    if (vr < hall_diag_mg_chain_tiny_vratio) { ++tiny_transfer_valid; }
                }
                bool const is_unknown = unknown_node(i,j);
                if (is_unknown) {
                    ++unknown;
                    min_unknown_ratio = amrex::min(min_unknown_ratio, vr);
                    if (vr < hall_diag_mg_chain_tiny_vratio) { ++tiny_unknown; }
                }

                Real open = Real(0.0);
                Real phys_gamma = Real(0.0);
                Real eb_gamma = Real(0.0);
                Real pos_eb_diag = Real(0.0);
                Real stabilizing_eb_diag = Real(0.0);
                int eb_records = 0;
                int eb_negative_mg_records = 0;
                int eb_positive_mg_records = 0;

                if (is_unknown) {
                    auto const& g = geom_l[idx(i,j)];
                    Real const rnode = rlo + Real(i)*dr_l;
                    Real const rcv = (i == 0)
                        ? Real(0.25)*dr_l : amrex::max(rnode, Real(0.25)*dr_l);
                    Real const rm = amrex::max(rnode - Real(0.5)*dr_l, Real(0.0));
                    Real const rp = amrex::max(rnode + Real(0.5)*dr_l, Real(0.0));
                    if (i > 0 && transfer_valid_node(i-1,j)) { open += sigma * g[1] * rm / dr_l; }
                    if (i < cur_nr && transfer_valid_node(i+1,j)) { open += sigma * g[2] * rp / dr_l; }
                    if (j > 0 && transfer_valid_node(i,j-1)) { open += sigma * g[3] * rcv / dz_l; }
                    if (j < cur_nz && transfer_valid_node(i,j+1)) { open += sigma * g[4] * rcv / dz_l; }
                    if (open <= Real(0.0)) { ++no_open_unknown; }
                    min_open = amrex::min(min_open, open);

                    if (hall_robin_rhi && i == cur_nr && g[2] > Real(0.0)) {
                        Real const z = zlo + Real(j)*dz_l;
                        Real const a = hall_warpx_repro
                            ? warpxDomainRobinA(1, rnode, z) : hall_robin_a_rhi;
                        Real const b = hall_warpx_repro ? Real(1.0) : hall_robin_b_rhi;
                        if (b != Real(0.0)) {
                            phys_gamma -= sigma * g[2] * rnode * (a/b);
                        }
                    }
                    if (hall_robin_zhi && j == cur_nz && g[4] > Real(0.0)) {
                        Real const a = hall_warpx_repro
                            ? warpxDomainRobinA(3, rnode, zhi) : hall_robin_a_zhi;
                        Real const b = hall_warpx_repro ? Real(1.0) : hall_robin_b_zhi;
                        if (b != Real(0.0)) {
                            phys_gamma -= sigma * g[4] * rcv * (a/b);
                        }
                    }

                    add_cell_records(i,   j,   0, eb_gamma, pos_eb_diag,
                                     stabilizing_eb_diag, eb_records,
                                     eb_negative_mg_records, eb_positive_mg_records);
                    add_cell_records(i-1, j,   1, eb_gamma, pos_eb_diag,
                                     stabilizing_eb_diag, eb_records,
                                     eb_negative_mg_records, eb_positive_mg_records);
                    add_cell_records(i,   j-1, 2, eb_gamma, pos_eb_diag,
                                     stabilizing_eb_diag, eb_records,
                                     eb_negative_mg_records, eb_positive_mg_records);
                    add_cell_records(i-1, j-1, 3, eb_gamma, pos_eb_diag,
                                     stabilizing_eb_diag, eb_records,
                                     eb_negative_mg_records, eb_positive_mg_records);

                    if (pos_eb_diag > Real(0.0)) { ++pos_eb_nodes; }
                    if (eb_negative_mg_records > 0) { ++eb_negative_mg_nodes; }

                    Real const gamma = -open + phys_gamma + eb_gamma;
                    if (gamma >= Real(0.0) || !std::isfinite(gamma)) { ++gamma_nonneg; }
                    if (open > Real(0.0) && (-gamma/open) < Real(1.e-2)) { ++gamma_weak; }
                    if (open > Real(0.0)) {
                        max_pos_eb_over_open = amrex::max(max_pos_eb_over_open,
                                                          pos_eb_diag/open);
                    }
                    if (gamma < min_gamma) {
                        min_gamma = gamma;
                        min_gamma_i = i;
                        min_gamma_j = j;
                    }
                    if (gamma > max_gamma) {
                        max_gamma = gamma;
                        max_gamma_i = i;
                        max_gamma_j = j;
                    }
                    ignore_unused(stabilizing_eb_diag, eb_positive_mg_records);
                }

                if (vr < hall_diag_mg_chain_warn_vratio) {
                    TopNode tn;
                    tn.lev = lev;
                    tn.i = i;
                    tn.j = j;
                    tn.r = rlo + Real(i)*dr_l;
                    tn.z = zlo + Real(j)*dz_l;
                    tn.v = V;
                    tn.vratio = vr;
                    tn.open = open;
                    tn.phys_gamma = phys_gamma;
                    tn.eb_gamma = eb_gamma;
                    tn.pos_eb_diag = pos_eb_diag;
                    tn.gamma = is_unknown ? (-open + phys_gamma + eb_gamma) : Real(0.0);
                    tn.unknown = is_unknown ? 1 : 0;
                    tn.transfer_valid = is_transfer_valid ? 1 : 0;
                    tn.eb_records = eb_records;
                    tn.eb_negative_mg_records = eb_negative_mg_records;
                    push_top(tn);
                }
            }
        }

        if (min_ratio == std::numeric_limits<Real>::max()) { min_ratio = Real(0.0); }
        if (min_unknown_ratio == std::numeric_limits<Real>::max()) {
            min_unknown_ratio = Real(0.0);
        }
        if (min_open == std::numeric_limits<Real>::max()) { min_open = Real(0.0); }
        if (min_gamma == std::numeric_limits<Real>::max()) { min_gamma = Real(0.0); }
        if (max_gamma == -std::numeric_limits<Real>::max()) { max_gamma = Real(0.0); }

        Print() << "diag_hall_mg_chain: lev=" << lev
                << " nr=" << cur_nr
                << " nz=" << cur_nz
                << " dr=" << dr_l
                << " dz=" << dz_l
                << " active=" << active
                << " unknown=" << unknown
                << " transfer_valid=" << transfer_valid
                << " min_Vratio=" << min_ratio
                << " max_Vratio=" << max_ratio
                << " min_unknown_Vratio=" << min_unknown_ratio
                << " warn_count_Vratio_lt_" << hall_diag_mg_chain_warn_vratio
                << "=" << warn_v
                << " tiny_count_Vratio_lt_" << hall_diag_mg_chain_tiny_vratio
                << "=" << tiny_v
                << " tiny_transfer_valid=" << tiny_transfer_valid
                << " tiny_unknown=" << tiny_unknown
                << " no_open_unknown=" << no_open_unknown
                << " pos_eb_diag_nodes=" << pos_eb_nodes
                << " eb_negative_mg_nodes=" << eb_negative_mg_nodes
                << " gamma_nonneg=" << gamma_nonneg
                << " gamma_weak_margin=" << gamma_weak
                << " min_open=" << min_open
                << " max_posEB_over_open=" << max_pos_eb_over_open
                << " min_gamma=" << min_gamma
                << " min_gamma_at=(" << min_gamma_i << "," << min_gamma_j << ")"
                << " max_gamma=" << max_gamma
                << " max_gamma_at=(" << max_gamma_i << "," << max_gamma_j << ")"
                << "\n";

        for (int n = 0; n < static_cast<int>(top_nodes.size()); ++n) {
            auto const& t = top_nodes[n];
            Print() << "diag_hall_mg_chain_tiny_node: lev=" << t.lev
                    << " rank=" << n
                    << " i=" << t.i
                    << " j=" << t.j
                    << " r=" << t.r
                    << " z=" << t.z
                    << " V=" << t.v
                    << " Vratio=" << t.vratio
                    << " unknown=" << t.unknown
                    << " transfer_valid=" << t.transfer_valid
                    << " open=" << t.open
                    << " phys_gamma=" << t.phys_gamma
                    << " eb_gamma=" << t.eb_gamma
                    << " pos_eb_diag=" << t.pos_eb_diag
                    << " gamma=" << t.gamma
                    << " eb_records=" << t.eb_records
                    << " eb_negative_mg_records=" << t.eb_negative_mg_records
                    << "\n";
        }

        if (lev == maxlev || (cur_nr % 2) != 0 || (cur_nz % 2) != 0) {
            break;
        }
        geom_l = coarsenLevelGeometry(geom_l, cur_nr, cur_nz);
        cur_nr /= 2;
        cur_nz /= 2;
    }
}

void
MyTest::buildCellMap ()
{
    for (int j = 0; j < nz; ++j) {
        Real zc = zlo + (Real(j)+Real(0.5))*dz;
        for (int i = 0; i < nr; ++i) {
            Real rc = rlo + (Real(i)+Real(0.5))*dr;
            char t = 'X';
            if (zc < out) {
                if (rc < lob) {
                    t = 'L'; // low-r covered block
                } else if (rc > hib) {
                    t = 'H'; // high-r covered block
                } else {
                    t = 'C'; // channel fluid
                }
            } else {
                t = 'P'; // plume fluid
            }
            cell_type[cidx(i,j)] = t;
        }
    }
}

Real
MyTest::rectArea (Rect const& a, Rect const& b) const noexcept
{
    return overlap(a.rlo,a.rhi,b.rlo,b.rhi) * overlap(a.zlo,a.zhi,b.zlo,b.zhi);
}

Real
MyTest::rectRZVolume (Rect const& a, Rect const& b) const noexcept
{
    Real rrlo = amrex::max(a.rlo,b.rlo);
    Real rrhi = amrex::min(a.rhi,b.rhi);
    Real zz = overlap(a.zlo,a.zhi,b.zlo,b.zhi);
    if (rrhi <= rrlo || zz <= Real(0.0)) { return Real(0.0); }
    return Real(0.5)*(rrhi*rrhi - rrlo*rrlo)*zz;
}

Real
MyTest::verticalFluidLength (Real r, Real za, Real zb) const noexcept
{
    Real len = 0.0;
    if (contains(lob, hib, r, align_tol)) {
        len += overlap(za, zb, zlo, out);
    }
    if (contains(rlo, rhi, r, align_tol)) {
        len += overlap(za, zb, out, zhi);
    }
    return len;
}

Real
MyTest::horizontalFluidLength (Real z, Real ra, Real rb) const noexcept
{
    Real len = 0.0;
    if (contains(zlo, out, z, align_tol)) {
        len += overlap(ra, rb, lob, hib);
    }
    if (contains(out, zhi, z, align_tol)) {
        len += overlap(ra, rb, rlo, rhi);
    }
    return len;
}

Real
MyTest::ebLengthInNode (int seg, Rect const& d) const noexcept
{
    if (seg == 0) { // r=lob, zlo..out
        return contains(d.rlo, d.rhi, lob, align_tol) ? overlap(d.zlo,d.zhi,zlo,out) : Real(0.0);
    } else if (seg == 1) { // r=hib, zlo..out
        return contains(d.rlo, d.rhi, hib, align_tol) ? overlap(d.zlo,d.zhi,zlo,out) : Real(0.0);
    } else if (seg == 2) { // z=out, rlo..lob
        return contains(d.zlo, d.zhi, out, align_tol) ? overlap(d.rlo,d.rhi,rlo,lob) : Real(0.0);
    } else { // z=out, hib..rhi
        return contains(d.zlo, d.zhi, out, align_tol) ? overlap(d.rlo,d.rhi,hib,rhi) : Real(0.0);
    }
}

Real
MyTest::ebRZMeasureInNode (int seg, Rect const& d) const noexcept
{
    if (seg == 0) {
        return lob * ebLengthInNode(seg, d);
    } else if (seg == 1) {
        return hib * ebLengthInNode(seg, d);
    } else if (seg == 2) {
        Real a = amrex::max(d.rlo, rlo);
        Real b = amrex::min(d.rhi, lob);
        return (contains(d.zlo,d.zhi,out,align_tol) && b > a) ? Real(0.5)*(b*b-a*a) : Real(0.0);
    } else {
        Real a = amrex::max(d.rlo, hib);
        Real b = amrex::min(d.rhi, rhi);
        return (contains(d.zlo,d.zhi,out,align_tol) && b > a) ? Real(0.5)*(b*b-a*a) : Real(0.0);
    }
}

Real
MyTest::ebBoundaryCellAverage (int i, int j, int quantity, int step) const noexcept
{
    Real const r0 = rlo + Real(i)*dr;
    Real const r1 = r0 + dr;
    Real const z0c = zlo + Real(j)*dz;
    Real const z1c = z0c + dz;

    Real len_sum = Real(0.0);
    Real val_sum = Real(0.0);
    auto add_segment = [&] (Real len, Real rb, Real zb,
                            Real nrn, Real nzn) noexcept
    {
        if (len <= Real(0.0)) { return; }
        Real val = Real(0.0);
        if (hall_warpx_repro) {
            Real a = Real(0.0);
            Real b = Real(1.0);
            Real f = Real(0.0);
            warpxEBRobin(rb, zb, a, b, f);
            if (quantity == 0) {
                val = Real(0.0);
            } else if (quantity == 1) {
                val = (b == Real(0.0)) ? f : Real(0.0);
            } else if (quantity == 2) {
                val = a;
            } else if (quantity == 3) {
                val = b;
            } else {
                val = f;
            }
        } else {
            Real const gn = dPhiDr(rb,zb)*nrn + dPhiDz(rb,zb)*nzn;
            if (quantity == 0) {
                val = eb_gn_scale * gn;
            } else if (quantity == 1) {
                val = phiExact(rb, zb);
            } else if (quantity == 2) {
                val = ebRobinA(rb, zb, step);
            } else if (quantity == 3) {
                val = ebRobinB(rb, zb, step);
            } else {
                Real const a = ebRobinA(rb, zb, step);
                Real const b = ebRobinB(rb, zb, step);
                val = a * phiExact(rb, zb) + b * gn;
            }
        }
        len_sum += len;
        val_sum += len * val;
    };

    if (contains(r0, r1, lob, align_tol)) {
        Real const a = amrex::max(z0c, zlo);
        Real const b = amrex::min(z1c, out);
        add_segment(b-a, lob, Real(0.5)*(a+b), Real(-1.0), Real(0.0));
    }
    if (contains(r0, r1, hib, align_tol)) {
        Real const a = amrex::max(z0c, zlo);
        Real const b = amrex::min(z1c, out);
        add_segment(b-a, hib, Real(0.5)*(a+b), Real(1.0), Real(0.0));
    }
    if (contains(z0c, z1c, out, align_tol)) {
        Real a = amrex::max(r0, rlo);
        Real b = amrex::min(r1, lob);
        add_segment(b-a, Real(0.5)*(a+b), out, Real(0.0), Real(-1.0));

        a = amrex::max(r0, hib);
        b = amrex::min(r1, rhi);
        add_segment(b-a, Real(0.5)*(a+b), out, Real(0.0), Real(-1.0));
    }

    return (len_sum > Real(0.0)) ? val_sum / len_sum : Real(0.0);
}

Real
MyTest::ebNormalDerivativeCellAverage (int i, int j) const noexcept
{
    return ebBoundaryCellAverage(i, j, 0);
}

Real
MyTest::ebDirichletCellAverage (int i, int j) const noexcept
{
    return ebBoundaryCellAverage(i, j, 1);
}

Real
MyTest::ebRobinACellAverage (int i, int j, int step) const noexcept
{
    return ebBoundaryCellAverage(i, j, 2, step);
}

Real
MyTest::ebRobinBCellAverage (int i, int j, int step) const noexcept
{
    return ebBoundaryCellAverage(i, j, 3, step);
}

Real
MyTest::ebRobinFCellAverage (int i, int j, int step) const noexcept
{
    return ebBoundaryCellAverage(i, j, 4, step);
}

Real
MyTest::analyticEBFluxRZIntegral () const noexcept
{
    if (hall_pic_source_smoke) { return Real(0.0); }

    Real q_total = Real(0.0);
    auto add_record = [&] (Real rz_measure, Real rb, Real zb,
                           Real nrn, Real nzn) noexcept
    {
        if (rz_measure <= Real(0.0)) { return; }
        Real const gn = eb_gn_scale * (dPhiDr(rb,zb)*nrn + dPhiDz(rb,zb)*nzn);
        q_total += -sigma * gn * rz_measure * eb_flux_scale;
    };

    for (int j = 0; j < jout; ++j) {
        Real const za = zlo + Real(j)*dz;
        Real const zb = za + dz;
        Real const zc = Real(0.5)*(za+zb);
        add_record(lob*dz, lob, zc, Real(-1.0), Real(0.0));
        add_record(hib*dz, hib, zc, Real(1.0), Real(0.0));
    }
    for (int i = 0; i < ilob; ++i) {
        Real const ra = rlo + Real(i)*dr;
        Real const rb = ra + dr;
        Real const rc = Real(0.5)*(ra+rb);
        add_record(Real(0.5)*(rb*rb-ra*ra), rc, out, Real(0.0), Real(-1.0));
    }
    for (int i = ihib; i < nr; ++i) {
        Real const ra = rlo + Real(i)*dr;
        Real const rb = ra + dr;
        Real const rc = Real(0.5)*(ra+rb);
        add_record(Real(0.5)*(rb*rb-ra*ra), rc, out, Real(0.0), Real(-1.0));
    }

    return q_total;
}

bool
MyTest::hostOwnerNode (BoxArray const& ba, int box_index, int i, int j) const noexcept
{
    IntVect const iv(AMREX_D_DECL(i,j,0));
    for (int n = 0; n < box_index; ++n) {
        if (ba[n].contains(iv)) { return false; }
    }
    return true;
}

bool
MyTest::isPhysicalBoundaryNode (int i, int j) const noexcept
{
    return i == 0 || i == nr || j == 0 || j == nz;
}

bool
MyTest::isEBNode (NodeGeom const& g) const noexcept
{
    return g.aeb > Real(100.0)*std::numeric_limits<Real>::epsilon();
}

Real
MyTest::physicalBoundaryMeasure (int face) const noexcept
{
    if (face == 0) { // r-lo axis: only plume side is active in this Hall geometry.
        return zhi - out;
    } else if (face == 1) { // r-hi open boundary: only plume side is active.
        return zhi - out;
    } else if (face == 2) { // z-lo inlet: only channel opening is active.
        return hib - lob;
    } else { // z-hi plume far field: full radial span is active.
        return rhi - rlo;
    }
}

int
MyTest::physicalBoundaryActiveNodeCount (int face) const noexcept
{
    int n = 0;
    if (face == 0) {
        for (int j = 0; j <= nz; ++j) { n += nodes[nidx(0,j)].v2d > Real(0.0); }
    } else if (face == 1) {
        for (int j = 0; j <= nz; ++j) { n += nodes[nidx(nr,j)].v2d > Real(0.0); }
    } else if (face == 2) {
        for (int i = 0; i <= nr; ++i) { n += nodes[nidx(i,0)].v2d > Real(0.0); }
    } else {
        for (int i = 0; i <= nr; ++i) { n += nodes[nidx(i,nz)].v2d > Real(0.0); }
    }
    return n;
}

void
MyTest::computeNode (int i, int j)
{
    Real r = rlo + Real(i)*dr;
    Real z = zlo + Real(j)*dz;
    Rect d{amrex::max(rlo,r-Real(0.5)*dr), amrex::min(rhi,r+Real(0.5)*dr),
           amrex::max(zlo,z-Real(0.5)*dz), amrex::min(zhi,z+Real(0.5)*dz)};

    Rect channel{lob, hib, zlo, out};
    Rect plume{rlo, rhi, out, zhi};

    NodeGeom g;
    g.v2d = rectArea(d, channel) + rectArea(d, plume);
    g.vrz = rectRZVolume(d, channel) + rectRZVolume(d, plume);
    g.arm = verticalFluidLength(d.rlo, d.zlo, d.zhi);
    g.arp = verticalFluidLength(d.rhi, d.zlo, d.zhi);
    g.azm = horizontalFluidLength(d.zlo, d.rlo, d.rhi);
    g.azp = horizontalFluidLength(d.zhi, d.rlo, d.rhi);
    for (int s = 0; s < 4; ++s) {
        g.aeb += ebLengthInNode(s, d);
    }

    if (isEBNode(g)) {
        g.type = 'E';
    } else if (isPhysicalBoundaryNode(i,j) && g.v2d > Real(0.0)) {
        g.type = 'B';
    } else if (g.v2d > Real(0.0)) {
        g.type = 'A';
    } else {
        g.type = 'X';
    }
    nodes[nidx(i,j)] = g;
}

MyTest::NodeGeom
MyTest::analyticNodeGeom (int nr_l, int nz_l, int i, int j) const noexcept
{
    Real const dr_l = (rhi-rlo) / Real(nr_l);
    Real const dz_l = (zhi-zlo) / Real(nz_l);
    Real const r = rlo + Real(i)*dr_l;
    Real const z = zlo + Real(j)*dz_l;
    Rect d{amrex::max(rlo,r-Real(0.5)*dr_l), amrex::min(rhi,r+Real(0.5)*dr_l),
           amrex::max(zlo,z-Real(0.5)*dz_l), amrex::min(zhi,z+Real(0.5)*dz_l)};

    Rect channel{lob, hib, zlo, out};
    Rect plume{rlo, rhi, out, zhi};

    NodeGeom g;
    g.v2d = rectArea(d, channel) + rectArea(d, plume);
    g.vrz = rectRZVolume(d, channel) + rectRZVolume(d, plume);
    g.arm = verticalFluidLength(d.rlo, d.zlo, d.zhi);
    g.arp = verticalFluidLength(d.rhi, d.zlo, d.zhi);
    g.azm = horizontalFluidLength(d.zlo, d.rlo, d.rhi);
    g.azp = horizontalFluidLength(d.zhi, d.rlo, d.rhi);
    for (int s = 0; s < 4; ++s) {
        g.aeb += ebLengthInNode(s, d);
    }
    if (isEBNode(g)) {
        g.type = 'E';
    } else if ((i == 0 || i == nr_l || j == 0 || j == nz_l) && g.v2d > Real(0.0)) {
        g.type = 'B';
    } else if (g.v2d > Real(0.0)) {
        g.type = 'A';
    } else {
        g.type = 'X';
    }
    return g;
}

Vector<std::array<Real,6> >
MyTest::analyticLevelGeometry (int nr_l, int nz_l) const
{
    Vector<std::array<Real,6> > g((nr_l+1)*(nz_l+1));
    auto idx = [nr_l] (int i, int j) noexcept { return i + (nr_l+1)*j; };
    for (int j = 0; j <= nz_l; ++j) {
        for (int i = 0; i <= nr_l; ++i) {
            NodeGeom const ng = analyticNodeGeom(nr_l, nz_l, i, j);
            g[idx(i,j)] = {{ng.v2d, ng.arm, ng.arp, ng.azm, ng.azp, ng.aeb}};
        }
    }
    return g;
}

Vector<std::array<Real,6> >
MyTest::coarsenLevelGeometry (Vector<std::array<Real,6> > const& fine,
                              int nf_r, int nf_z) const
{
    int const nc_r = nf_r / 2;
    int const nc_z = nf_z / 2;
    Vector<std::array<Real,6> > coarse((nc_r+1)*(nc_z+1));
    auto fidx = [nf_r] (int i, int j) noexcept { return i + (nf_r+1)*j; };
    auto cidx_l = [nc_r] (int i, int j) noexcept { return i + (nc_r+1)*j; };
    auto get = [&] (int i, int j, int n) noexcept -> Real {
        if (i < 0 || i > nf_r || j < 0 || j > nf_z) { return Real(0.0); }
        return fine[fidx(i,j)][n];
    };
    auto overlap_1d = [] (Real a0, Real a1, Real b0, Real b1) noexcept -> Real {
        Real lo = amrex::max(a0, b0);
        Real hi = amrex::min(a1, b1);
        return amrex::max(Real(0.0), hi-lo);
    };

    for (int J = 0; J <= nc_z; ++J) {
        for (int I = 0; I <= nc_r; ++I) {
            int const ic = 2*I;
            int const jc = 2*J;
            Real const cx0 = amrex::max(Real(ic)-Real(1.0), Real(0.0));
            Real const cx1 = amrex::min(Real(ic)+Real(1.0), Real(nf_r));
            Real const cy0 = amrex::max(Real(jc)-Real(1.0), Real(0.0));
            Real const cy1 = amrex::min(Real(jc)+Real(1.0), Real(nf_z));

            Real wx[3] = {Real(0.0), Real(0.0), Real(0.0)};
            Real wy[3] = {Real(0.0), Real(0.0), Real(0.0)};
            Real fxfrac[3] = {Real(0.0), Real(0.0), Real(0.0)};
            Real fyfrac[3] = {Real(0.0), Real(0.0), Real(0.0)};
            for (int oi = -1; oi <= 1; ++oi) {
                int const ip = ic + oi;
                Real const fx0 = amrex::max(Real(ip)-Real(0.5), Real(0.0));
                Real const fx1 = amrex::min(Real(ip)+Real(0.5), Real(nf_r));
                wx[oi+1] = overlap_1d(cx0, cx1, fx0, fx1);
                Real const lx = amrex::max(Real(0.0), fx1-fx0);
                fxfrac[oi+1] = (lx > Real(0.0)) ? (wx[oi+1]/lx) : Real(0.0);
            }
            for (int oj = -1; oj <= 1; ++oj) {
                int const jp = jc + oj;
                Real const fy0 = amrex::max(Real(jp)-Real(0.5), Real(0.0));
                Real const fy1 = amrex::min(Real(jp)+Real(0.5), Real(nf_z));
                wy[oj+1] = overlap_1d(cy0, cy1, fy0, fy1);
                Real const ly = amrex::max(Real(0.0), fy1-fy0);
                fyfrac[oj+1] = (ly > Real(0.0)) ? (wy[oj+1]/ly) : Real(0.0);
            }

            std::array<Real,6> cg{{Real(0.0), Real(0.0), Real(0.0),
                                   Real(0.0), Real(0.0), Real(0.0)}};
            for (int oj = -1; oj <= 1; ++oj) {
                for (int oi = -1; oi <= 1; ++oi) {
                    Real const w = fxfrac[oi+1] * fyfrac[oj+1];
                    if (w > Real(0.0)) {
                        cg[0] += w * get(ic+oi, jc+oj, 0);
                    }
                }
            }
            for (int oj = -1; oj <= 1; ++oj) {
                Real const wyj = fyfrac[oj+1];
                if (wyj > Real(0.0)) {
                    cg[1] += wyj * get(ic, jc+oj, 1);
                    cg[2] += wyj * get(ic, jc+oj, 2);
                }
            }
            for (int oi = -1; oi <= 1; ++oi) {
                Real const wxi = fxfrac[oi+1];
                if (wxi > Real(0.0)) {
                    cg[3] += wxi * get(ic+oi, jc, 3);
                    cg[4] += wxi * get(ic+oi, jc, 4);
                }
            }
            for (int jj = 0; jj < 2; ++jj) {
                for (int ii = 0; ii < 2; ++ii) {
                    cg[5] += get(2*I+ii, 2*J+jj, 5);
                }
            }
            coarse[cidx_l(I,J)] = cg;
        }
    }
    return coarse;
}

void
MyTest::computeSegments ()
{
    segments.clear();
    segments.push_back({"Gamma1 r=lob", {{-1.0,0.0}}, out-zlo, lob*(out-zlo), 0.0, 0.0});
    segments.push_back({"Gamma2 r=hib", {{ 1.0,0.0}}, out-zlo, hib*(out-zlo), 0.0, 0.0});
    segments.push_back({"Gamma3 z=out low", {{0.0,-1.0}}, lob-rlo, Real(0.5)*(lob*lob-rlo*rlo), 0.0, 0.0});
    segments.push_back({"Gamma4 z=out high", {{0.0,-1.0}}, rhi-hib, Real(0.5)*(rhi*rhi-hib*hib), 0.0, 0.0});

    for (int j = 0; j <= nz; ++j) {
        for (int i = 0; i <= nr; ++i) {
            Real r = rlo + Real(i)*dr;
            Real z = zlo + Real(j)*dz;
            Rect d{amrex::max(rlo,r-Real(0.5)*dr), amrex::min(rhi,r+Real(0.5)*dr),
                   amrex::max(zlo,z-Real(0.5)*dz), amrex::min(zhi,z+Real(0.5)*dz)};
            for (int s = 0; s < 4; ++s) {
                segments[s].a2d_nodal += ebLengthInNode(s, d);
                segments[s].arz_nodal += ebRZMeasureInNode(s, d);
            }
        }
    }
}

void
MyTest::printSummary () const
{
    if (!ParallelDescriptor::IOProcessor()) { return; }

    Real sum_v2d = 0.0, sum_vrz = 0.0, sum_aeb = 0.0;
    int n_active = 0, n_covered = 0, n_eb = 0, n_phys = 0;
    for (auto const& g : nodes) {
        sum_v2d += g.v2d;
        sum_vrz += g.vrz;
        sum_aeb += g.aeb;
        if (g.v2d > Real(0.0)) { ++n_active; } else { ++n_covered; }
        if (g.type == 'E') { ++n_eb; }
        if (g.type == 'B') { ++n_phys; }
    }

    Real area_exact = (hib-lob)*(out-zlo) + (rhi-rlo)*(zhi-out);
    Real vrz_exact = Real(0.5)*(hib*hib-lob*lob)*(out-zlo)
                   + Real(0.5)*(rhi*rhi-rlo*rlo)*(zhi-out);
    Real aeb_exact = Real(2.0)*(out-zlo) + (lob-rlo) + (rhi-hib);
    Real aeb_rz_exact = (lob+hib)*(out-zlo)
                      + Real(0.5)*(lob*lob-rlo*rlo)
                      + Real(0.5)*(rhi*rhi-hib*hib);
    Real aeb_rz_nodal = 0.0;
    for (auto const& s : segments) { aeb_rz_nodal += s.arz_nodal; }

    Print() << "\n[HallRZ geometry-only]\n";
    Print() << "domain r=[" << rlo << ", " << rhi << "], z=[" << zlo << ", " << zhi << "]\n";
    Print() << "nr=" << nr << ", nz=" << nz << ", dr=" << dr << ", dz=" << dz << "\n";
    Print() << "lob=" << lob << " (i=" << ilob << "), hib=" << hib << " (i=" << ihib
            << "), out=" << out << " (j=" << jout << ")\n";
    Print() << "hall_mms_case=" << hall_mms_case
            << ", max_coarsening_level=" << max_coarsening_level
            << ", do_semicoarsening=" << do_semicoarsening
            << ", max_semicoarsening_level=" << max_semicoarsening_level
            << ", semicoarsening_direction=" << semicoarsening_direction
            << ", hall_use_analytic_coarse_geom=" << hall_use_analytic_coarse_geom << "\n";
    Print() << "rz_metric_mode=1, rz_geom_weighted=0 (planar geometry is generated here)\n";
    Print() << "node counts: active(V2D>0)=" << n_active << ", covered=" << n_covered
            << ", EB nodes=" << n_eb << ", physical-boundary nodes=" << n_phys << "\n";
    Print() << "active-set consistency placeholders: N(V2D>0 but levset>0)=0, "
            << "N(V2D=0 but levset<=0)=0 (analytic self-check; EB2/levset not constructed yet)\n";

    Print() << std::scientific << std::setprecision(16);
    Print() << "\n[analytic checks]\n";
    Print() << "sum V2D          = " << sum_v2d << ", exact area      = " << area_exact
            << ", diff = " << sum_v2d-area_exact << "\n";
    Print() << "sum VRZ exact    = " << sum_vrz << ", exact RZ volume = " << vrz_exact
            << ", diff = " << sum_vrz-vrz_exact << "\n";
    Print() << "sum AEB2D nodal  = " << sum_aeb << ", exact EB length = " << aeb_exact
            << ", diff = " << sum_aeb-aeb_exact << "\n";
    Print() << "sum AEBRZ nodal  = " << aeb_rz_nodal << ", exact EB RZ     = " << aeb_rz_exact
            << ", diff = " << aeb_rz_nodal-aeb_rz_exact << "\n";

    Print() << "\n[EB segment summary]\n";
    Print() << "name                 normal_r normal_z       A2D_exact       A2D_nodal       ARZ_exact       ARZ_nodal\n";
    for (auto const& s : segments) {
        Print() << std::left << std::setw(20) << s.name << std::right
                << std::setw(9) << s.normal[0] << " " << std::setw(8) << s.normal[1]
                << " " << std::setw(16) << s.a2d_exact
                << " " << std::setw(16) << s.a2d_nodal
                << " " << std::setw(16) << s.arz_exact
                << " " << std::setw(16) << s.arz_nodal << "\n";
    }

    Print() << "\n[physical boundary summary]\n";
    Print() << "face    role                                      active_nodes  active_measure_2D\n";
    Print() << "r-lo    axis homogeneous Neumann regularity       " << std::setw(8)
            << physicalBoundaryActiveNodeCount(0) << "  " << std::setw(18)
            << physicalBoundaryMeasure(0) << "\n";
    Print() << "r-hi    open boundary placeholder                 " << std::setw(8)
            << physicalBoundaryActiveNodeCount(1) << "  " << std::setw(18)
            << physicalBoundaryMeasure(1) << "\n";
    Print() << "z-lo    inlet, active only on channel opening      " << std::setw(8)
            << physicalBoundaryActiveNodeCount(2) << "  " << std::setw(18)
            << physicalBoundaryMeasure(2) << "\n";
    Print() << "z-hi    plume far-field placeholder               " << std::setw(8)
            << physicalBoundaryActiveNodeCount(3) << "  " << std::setw(18)
            << physicalBoundaryMeasure(3) << "\n";
}

void
MyTest::printCellMap () const
{
    Print() << "\n[cell type map] rows=i(r) descending, columns=j(z) ascending; L=low covered, C=channel fluid, H=high covered, P=plume fluid\n";
    for (int i = nr-1; i >= 0; --i) {
        Print() << "i=" << std::setw(2) << i << "  ";
        for (int j = 0; j < nz; ++j) {
            Print() << cell_type[cidx(i,j)] << ' ';
        }
        Print() << "\n";
    }
}

void
MyTest::printNodeMap () const
{
    Print() << "\n[node type map] rows=i(r) descending, columns=j(z) ascending; E=EB node, B=physical boundary, A=active, X=covered/inactive\n";
    for (int i = nr; i >= 0; --i) {
        Print() << "i=" << std::setw(2) << i << "  ";
        for (int j = 0; j <= nz; ++j) {
            Print() << nodes[nidx(i,j)].type << ' ';
        }
        Print() << "\n";
    }
}

void
MyTest::printEB2FlagMap (Vector<char> const& eb2_map) const
{
    Print() << "\n[EB2 cell flag map] rows=i(r) descending, columns=j(z) ascending; R=regular, S=singleValued, X=covered, M=multiValued\n";
    for (int i = nr-1; i >= 0; --i) {
        Print() << "i=" << std::setw(2) << i << "  ";
        for (int j = 0; j < nz; ++j) {
            Print() << eb2_map[cidx(i,j)] << ' ';
        }
        Print() << "\n";
    }
}

void
MyTest::printScalarNodeMap (std::string const& name, Vector<Real> const& values) const
{
    Print() << "\n[" << name << "] rows=i(r) descending, columns=j(z) ascending\n";
    Print() << std::fixed << std::setprecision(4);
    for (int i = nr; i >= 0; --i) {
        Print() << "i=" << std::setw(2) << i << " ";
        for (int j = 0; j <= nz; ++j) {
            Print() << ' ' << std::setw(11) << values[nidx(i,j)];
        }
        Print() << "\n";
    }
    Print() << std::scientific << std::setprecision(16);
}

void
MyTest::printMaps () const
{
    if (!ParallelDescriptor::IOProcessor()) { return; }
    printCellMap();
    printNodeMap();

    Vector<Real> v(nodes.size()), armap(nodes.size()), arpmap(nodes.size());
    Vector<Real> azmmap(nodes.size()), azpmap(nodes.size()), aebmap(nodes.size());
    Vector<Real> vrzratio(nodes.size());
    for (int j = 0; j <= nz; ++j) {
        for (int i = 0; i <= nr; ++i) {
            auto const& g = nodes[nidx(i,j)];
            v[nidx(i,j)] = g.v2d / (dr*dz);
            armap[nidx(i,j)] = g.arm / dz;
            arpmap[nidx(i,j)] = g.arp / dz;
            azmmap[nidx(i,j)] = g.azm / dr;
            azpmap[nidx(i,j)] = g.azp / dr;
            aebmap[nidx(i,j)] = g.aeb / amrex::min(dr,dz);

            Real r = rlo + Real(i)*dr;
            Real z = zlo + Real(j)*dz;
            Rect d{amrex::max(rlo,r-Real(0.5)*dr), amrex::min(rhi,r+Real(0.5)*dr),
                   amrex::max(zlo,z-Real(0.5)*dz), amrex::min(zhi,z+Real(0.5)*dz)};
            Real vreg = Real(0.5)*(d.rhi*d.rhi-d.rlo*d.rlo)*(d.zhi-d.zlo);
            vrzratio[nidx(i,j)] = (vreg > Real(0.0)) ? g.vrz/vreg : Real(0.0);
        }
    }

    printScalarNodeMap("V2D/(dr*dz)", v);
    printScalarNodeMap("Ar- / dz", armap);
    printScalarNodeMap("Ar+ / dz", arpmap);
    printScalarNodeMap("Az- / dr", azmmap);
    printScalarNodeMap("Az+ / dr", azpmap);
    printScalarNodeMap("AEB2D / min(dr,dz)", aebmap);
    printScalarNodeMap("VRZ_exact / VRZ_regular", vrzratio);
}

void
MyTest::printRobinSummary () const
{
    if (!ParallelDescriptor::IOProcessor()) { return; }
    auto count_face = [this] (int face) {
        int n = 0;
        if (face == 1) {
            for (int j = 0; j <= nz; ++j) {
                if (nodes[nidx(nr,j)].v2d > Real(0.0)) { ++n; }
            }
        } else if (face == 3) {
            for (int i = 0; i <= nr; ++i) {
                if (nodes[nidx(i,nz)].v2d > Real(0.0)) { ++n; }
            }
        }
        return n;
    };

    if (hall_warpx_repro) {
        Print() << "diag_warpx_repro_bc: inlet_phi=" << hall_inlet_phi
                << ", phi_inf=" << hall_phi_inf
                << ", cathode_rmin=" << hall_cathode_rmin
                << ", cathode_rmax=" << hall_cathode_rmax
                << ", cathode_potential=" << hall_cathode_potential
                << ", rhi/zhi Robin use Python virtual-infinity formulas" << "\n";
        return;
    }

    Print() << "diag_robin_summary: face=rhi active=" << (hall_robin_rhi ? 1 : 0)
            << " active_nodes=" << count_face(1)
            << " a_min=" << hall_robin_a_rhi << " a_max=" << hall_robin_a_rhi
            << " b_min=" << hall_robin_b_rhi << " b_max=" << hall_robin_b_rhi
            << " min_abs_a_plus_b=" << std::abs(hall_robin_a_rhi)+std::abs(hall_robin_b_rhi)
            << "\n";
    Print() << "diag_robin_summary: face=zhi active=" << (hall_robin_zhi ? 1 : 0)
            << " active_nodes=" << count_face(3)
            << " a_min=" << hall_robin_a_zhi << " a_max=" << hall_robin_a_zhi
            << " b_min=" << hall_robin_b_zhi << " b_max=" << hall_robin_b_zhi
            << " min_abs_a_plus_b=" << std::abs(hall_robin_a_zhi)+std::abs(hall_robin_b_zhi)
            << "\n";
    if (hall_robin_rhi) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(hall_robin_a_rhi)+std::abs(hall_robin_b_rhi) > Real(0.0),
                                         "r-hi Robin requires |a|+|b| > 0");
    }
    if (hall_robin_zhi) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(hall_robin_a_zhi)+std::abs(hall_robin_b_zhi) > Real(0.0),
                                         "z-hi Robin requires |a|+|b| > 0");
    }
}

Real
MyTest::phiExact (Real r, Real z) const noexcept
{
    Real const R = rhi-rlo;
    Real const Z = zhi-zlo;
    Real const x = r / R;
    Real const y = (z-zlo) / Z;
    Real const pi = Real(3.141592653589793238462643383279502884);
    Real value = hall_mms_phi_c
        + hall_mms_A_r*x*x
        + hall_mms_A_z*y*y
        + hall_mms_A_rz*x*x*y
        + hall_mms_A_s*x*x*std::sin(pi*y);

    if (hall_mms_case == 1) {
        value += hall_mms_A_e*x*x*std::tanh((z-out)/hall_mms_w_e);
    } else if (hall_mms_case == 2) {
        Real const rho = x*x;
        Real const dzp = z-hall_mms_z_c;
        Real const g = std::exp(-((rho-hall_mms_rho_c)*(rho-hall_mms_rho_c))/
                                (hall_mms_lambda_r*hall_mms_lambda_r)
                                -(dzp*dzp)/(hall_mms_lambda_z*hall_mms_lambda_z));
        value += hall_mms_A_p*g;
    } else if (hall_mms_case == 3) {
        auto corner = [this,x,r,z] (Real r0) noexcept {
            Real const drc = r-r0;
            Real const dzc = z-out;
            Real const g = std::exp(-(drc*drc)/(hall_mms_delta_r*hall_mms_delta_r)
                                    -(dzc*dzc)/(hall_mms_delta_z*hall_mms_delta_z));
            return x*x*g;
        };
        value += hall_mms_A_c*(corner(lob) + corner(hib));
    }
    return value;
}

Real
MyTest::dPhiDr (Real r, Real z) const noexcept
{
    Real const R = rhi-rlo;
    Real const Z = zhi-zlo;
    Real const x = r / R;
    Real const y = (z-zlo) / Z;
    Real const pi = Real(3.141592653589793238462643383279502884);
    Real value = (Real(2.0)*hall_mms_A_r*x
        + Real(2.0)*hall_mms_A_rz*x*y
        + Real(2.0)*hall_mms_A_s*x*std::sin(pi*y)) / R;

    if (hall_mms_case == 1) {
        value += Real(2.0)*hall_mms_A_e*x*std::tanh((z-out)/hall_mms_w_e) / R;
    } else if (hall_mms_case == 2) {
        Real const rho = x*x;
        Real const dzp = z-hall_mms_z_c;
        Real const g = std::exp(-((rho-hall_mms_rho_c)*(rho-hall_mms_rho_c))/
                                (hall_mms_lambda_r*hall_mms_lambda_r)
                                -(dzp*dzp)/(hall_mms_lambda_z*hall_mms_lambda_z));
        Real const a = -Real(4.0)*x*(rho-hall_mms_rho_c) /
                       (hall_mms_lambda_r*hall_mms_lambda_r*R);
        value += hall_mms_A_p*g*a;
    } else if (hall_mms_case == 3) {
        auto corner_dr = [this,R,x,r,z] (Real r0) noexcept {
            Real const drc = r-r0;
            Real const dzc = z-out;
            Real const g = std::exp(-(drc*drc)/(hall_mms_delta_r*hall_mms_delta_r)
                                    -(dzc*dzc)/(hall_mms_delta_z*hall_mms_delta_z));
            Real const a = -Real(2.0)*drc/(hall_mms_delta_r*hall_mms_delta_r);
            return g*(Real(2.0)*x/R + x*x*a);
        };
        value += hall_mms_A_c*(corner_dr(lob) + corner_dr(hib));
    }
    return value;
}

Real
MyTest::dPhiDz (Real r, Real z) const noexcept
{
    Real const R = rhi-rlo;
    Real const Z = zhi-zlo;
    Real const x = r / R;
    Real const y = (z-zlo) / Z;
    Real const pi = Real(3.141592653589793238462643383279502884);
    Real value = (Real(2.0)*hall_mms_A_z*y
        + hall_mms_A_rz*x*x
        + hall_mms_A_s*x*x*pi*std::cos(pi*y)) / Z;

    if (hall_mms_case == 1) {
        Real const t = std::tanh((z-out)/hall_mms_w_e);
        Real const sech2 = Real(1.0)-t*t;
        value += hall_mms_A_e*x*x*sech2/hall_mms_w_e;
    } else if (hall_mms_case == 2) {
        Real const rho = x*x;
        Real const dzp = z-hall_mms_z_c;
        Real const g = std::exp(-((rho-hall_mms_rho_c)*(rho-hall_mms_rho_c))/
                                (hall_mms_lambda_r*hall_mms_lambda_r)
                                -(dzp*dzp)/(hall_mms_lambda_z*hall_mms_lambda_z));
        Real const b = -Real(2.0)*dzp/(hall_mms_lambda_z*hall_mms_lambda_z);
        value += hall_mms_A_p*g*b;
    } else if (hall_mms_case == 3) {
        auto corner_z = [this,x,r,z] (Real r0) noexcept {
            Real const drc = r-r0;
            Real const dzc = z-out;
            Real const g = std::exp(-(drc*drc)/(hall_mms_delta_r*hall_mms_delta_r)
                                    -(dzc*dzc)/(hall_mms_delta_z*hall_mms_delta_z));
            Real const b = -Real(2.0)*dzc/(hall_mms_delta_z*hall_mms_delta_z);
            return x*x*g*b;
        };
        value += hall_mms_A_c*(corner_z(lob) + corner_z(hib));
    }
    return value;
}

Real
MyTest::lapRZ (Real r, Real z) const noexcept
{
    Real const R = rhi-rlo;
    Real const Z = zhi-zlo;
    Real const x = r / R;
    Real const y = (z-zlo) / Z;
    Real const pi = Real(3.141592653589793238462643383279502884);
    Real value =
        Real(4.0)*hall_mms_A_r/(R*R)
        + Real(4.0)*hall_mms_A_rz*y/(R*R)
        + Real(4.0)*hall_mms_A_s*std::sin(pi*y)/(R*R)
        + Real(2.0)*hall_mms_A_z/(Z*Z)
        - hall_mms_A_s*x*x*pi*pi*std::sin(pi*y)/(Z*Z);

    if (hall_mms_case == 1) {
        Real const t = std::tanh((z-out)/hall_mms_w_e);
        Real const sech2 = Real(1.0)-t*t;
        value += Real(4.0)*hall_mms_A_e*t/(R*R)
               - Real(2.0)*hall_mms_A_e*x*x*sech2*t/
                 (hall_mms_w_e*hall_mms_w_e);
    } else if (hall_mms_case == 2) {
        Real const rho = x*x;
        Real const dzp = z-hall_mms_z_c;
        Real const lr2 = hall_mms_lambda_r*hall_mms_lambda_r;
        Real const lz2 = hall_mms_lambda_z*hall_mms_lambda_z;
        Real const g = std::exp(-((rho-hall_mms_rho_c)*(rho-hall_mms_rho_c))/lr2
                                -(dzp*dzp)/lz2);
        Real const a = -Real(4.0)*x*(rho-hall_mms_rho_c)/(lr2*R);
        Real const ap = -Real(4.0)*(Real(3.0)*x*x-hall_mms_rho_c)/(lr2*R*R);
        Real const gr = g*a;
        Real const grr = g*(a*a + ap);
        Real const gr_over_r = (std::abs(r) > Real(1.e-30))
            ? gr/r
            : g*Real(4.0)*hall_mms_rho_c/(lr2*R*R);
        Real const b = -Real(2.0)*dzp/lz2;
        Real const gzz = g*(b*b - Real(2.0)/lz2);
        value += hall_mms_A_p*(grr + gr_over_r + gzz);
    } else if (hall_mms_case == 3) {
        auto corner_lap = [this,R,x,r,z] (Real r0) noexcept {
            Real const drc = r-r0;
            Real const dzc = z-out;
            Real const dr2 = hall_mms_delta_r*hall_mms_delta_r;
            Real const dz2 = hall_mms_delta_z*hall_mms_delta_z;
            Real const g = std::exp(-(drc*drc)/dr2 -(dzc*dzc)/dz2);
            Real const f = x*x;
            Real const fr = Real(2.0)*r/(R*R);
            Real const frr = Real(2.0)/(R*R);
            Real const a = -Real(2.0)*drc/dr2;
            Real const grr_over_g = a*a - Real(2.0)/dr2;
            Real const hr = fr*g + f*g*a;
            Real const hrr = frr*g + Real(2.0)*fr*g*a + f*g*grr_over_g;
            Real const hr_over_r = (std::abs(r) > Real(1.e-30)) ? hr/r : Real(2.0)*g/(R*R);
            Real const b = -Real(2.0)*dzc/dz2;
            Real const hzz = f*g*(b*b - Real(2.0)/dz2);
            return hrr + hr_over_r + hzz;
        };
        value += hall_mms_A_c*(corner_lap(lob) + corner_lap(hib));
    }
    return value;
}

Real
MyTest::warpxDomainRobinA (int face, Real r, Real z) const noexcept
{
    if (face == 1) {
        return rhi / (rhi*rhi + z*z);
    }
    if (face == 3) {
        Real const Lz = zhi - zlo;
        return Lz / (Lz*Lz + r*r);
    }
    return Real(0.0);
}

void
MyTest::warpxEBRobin (Real r, Real z, Real& a, Real& b, Real& f) const noexcept
{
    ignore_unused(z);
    a = Real(0.0);
    b = Real(1.0);
    f = Real(0.0);

    if (r >= hall_cathode_rmin-align_tol && r <= hall_cathode_rmax+align_tol) {
        a = Real(1.0);
        b = Real(0.0);
        f = hall_cathode_potential;
    } else if (r >= hall_cathode_rmax-align_tol) {
        a = -out / (out*out + r*r);
        b = Real(1.0);
        f = a * hall_phi_inf;
    }
}

Real
MyTest::ebRobinA (Real, Real z, int step) const noexcept
{
    Real const eta = (z-zlo) / (zhi-zlo);
    Real const pi = Real(3.141592653589793238462643383279502884);
    Real const base = hall_eb_robin_a0 * (Real(1.0) + hall_eb_robin_a1*std::sin(pi*eta));
    if (!hall_vary_eb_robin) {
        return base;
    }
    Real const phase = Real(2.0) * pi * Real(step) / Real(hall_eb_robin_vary_period);
    return base * (Real(1.0) + hall_eb_robin_vary_a_amp*std::sin(phase));
}

Real
MyTest::ebRobinB (Real r, Real, int step) const noexcept
{
    Real const xi = (r-rlo) / (rhi-rlo);
    Real const pi = Real(3.141592653589793238462643383279502884);
    Real const base = hall_eb_robin_b0 * (Real(1.0) + hall_eb_robin_b1*std::cos(pi*xi));
    if (!hall_vary_eb_robin) {
        return base;
    }
    Real const phase = Real(2.0) * pi * Real(step) / Real(hall_eb_robin_vary_period);
    return base * (Real(1.0) + hall_eb_robin_vary_b_amp*std::cos(phase));
}

Real
MyTest::sourceRHS (Real r, Real z, int step) const noexcept
{
    Real const rc = Real(0.5)*(lob+hib);
    Real const zc = Real(0.5)*(zlo+out);
    Real const rp = Real(0.030);
    Real const zp = Real(0.060);
    Real const pi = Real(3.141592653589793238462643383279502884);
    Real const phase = hall_vary_source
        ? Real(2.0)*pi*Real(step)/Real(hall_source_period)
        : Real(0.0);
    auto gaussian = [] (Real x, Real xc, Real l) noexcept {
        Real const a = (x-xc)/l;
        return std::exp(-a*a);
    };

    Real src = Real(0.0);
    if (hall_source_mode == 0) {
        src = hall_source_amp
            * gaussian(r, rc, hall_source_lambda_r)
            * gaussian(z, zc, hall_source_lambda_z);
    } else if (hall_source_mode == 1) {
        src = hall_source_amp * gaussian(z, out, hall_source_exit_lambda);
        if (hall_vary_source) {
            src *= Real(1.0) + hall_source_alpha*std::sin(phase);
        }
    } else if (hall_source_mode == 2) {
        src = hall_source_amp
            * gaussian(r, rp, hall_source_lambda_r)
            * gaussian(z, zp, hall_source_lambda_z);
    } else {
        Real const smooth = hall_source_amp
            * (Real(0.6)*gaussian(r, rc, hall_source_lambda_r)*gaussian(z, zc, hall_source_lambda_z)
               + Real(0.4)*gaussian(r, rp, hall_source_lambda_r)*gaussian(z, zp, hall_source_lambda_z));
        Real const eta = Real(0.10)*std::sin(Real(12.0)*pi*r/rhi + phase)
                       * std::sin(Real(10.0)*pi*z/zhi)
                       + Real(0.05)*std::cos(Real(7.0)*pi*r/rhi + Real(9.0)*pi*z/zhi + phase);
        src = smooth * (Real(1.0)+eta);
    }
    return src;
}

void
MyTest::initSolverData ()
{
    RealBox rb({AMREX_D_DECL(rlo,zlo,0.0)}, {AMREX_D_DECL(rhi,zhi,1.0)});
    std::array<int,AMREX_SPACEDIM> is_per {{AMREX_D_DECL(0,0,0)}};
    Geometry::Setup(&rb, 0, is_per.data());
    Box domain(IntVect{AMREX_D_DECL(0,0,0)}, IntVect{AMREX_D_DECL(nr-1,nz-1,0)});
    geom.define(domain);
    grids.define(domain);
    grids.maxSize(max_grid_size);
    dmap.define(grids);

    buildEB2IndexSpace();
    factory = std::make_unique<EBFArrayBoxFactory>(
        EB2::IndexSpace::top().getLevel(geom), geom, grids, dmap,
        Vector<int>{2,2,2}, EBSupport::full);

    BoxArray nba = amrex::convert(grids, IntVect::TheNodeVector());
    phi.define(nba, dmap, 1, 1, MFInfo().SetArena(The_Managed_Arena()), *factory);
    rhs.define(nba, dmap, 1, 0, MFInfo().SetArena(The_Managed_Arena()), *factory);
    neumann_bc.define(nba, dmap, 2*AMREX_SPACEDIM, 0,
                      MFInfo().SetArena(The_Managed_Arena()), *factory);
    robin_a.define(nba, dmap, 2*AMREX_SPACEDIM, 0,
                   MFInfo().SetArena(The_Managed_Arena()), *factory);
    robin_b.define(nba, dmap, 2*AMREX_SPACEDIM, 0,
                   MFInfo().SetArena(The_Managed_Arena()), *factory);
    robin_f.define(nba, dmap, 2*AMREX_SPACEDIM, 0,
                   MFInfo().SetArena(The_Managed_Arena()), *factory);
    eb_gn_cc.define(grids, dmap, 1, 0, MFInfo().SetArena(The_Managed_Arena()), *factory);
    eb_phi_cc.define(grids, dmap, 1, 0, MFInfo().SetArena(The_Managed_Arena()), *factory);
    eb_robin_a_cc.define(grids, dmap, 1, 0, MFInfo().SetArena(The_Managed_Arena()), *factory);
    eb_robin_b_cc.define(grids, dmap, 1, 0, MFInfo().SetArena(The_Managed_Arena()), *factory);
    eb_robin_f_cc.define(grids, dmap, 1, 0, MFInfo().SetArena(The_Managed_Arena()), *factory);
    eb_node_geom.define(nba, dmap, 6, 1, MFInfo().SetArena(The_Managed_Arena()));

    phi.setVal(0.0);
    rhs.setVal(0.0);
    neumann_bc.setVal(0.0);
    robin_a.setVal(0.0);
    robin_b.setVal(0.0);
    robin_f.setVal(0.0);
    eb_gn_cc.setVal(0.0);
    eb_phi_cc.setVal(0.0);
    eb_robin_a_cc.setVal(0.0);
    eb_robin_b_cc.setVal(0.0);
    eb_robin_f_cc.setVal(0.0);
    eb_node_geom.setVal(0.0);
}

void
MyTest::fillProblem ()
{
    auto dx = geom.CellSizeArray();
    auto plo = geom.ProbLoArray();
    Box const nd = surroundingNodes(geom.Domain());

    for (MFIter mfi(rhs); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& rarr = rhs.array(mfi);
        auto const& narr = neumann_bc.array(mfi);
        auto const& parr = phi.array(mfi);
        auto const& ra = robin_a.array(mfi);
        auto const& rb = robin_b.array(mfi);
        auto const& rf = robin_f.array(mfi);
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                Real r = plo[0] + Real(i)*dx[0];
                Real z = plo[1] + Real(j)*dx[1];
                rarr(i,j,0) = hall_pic_source_smoke ? sourceRHS(r,z,0) : sigma * lapRZ(r,z);
                // MLNodeLinOp physical face data use positive coordinate
                // derivatives, not outward-normal derivatives.
                if (i == nd.smallEnd(0)) {
                    narr(i,j,0,0) = hall_pic_source_smoke ? Real(0.0) : dPhiDr(r,z);
                }
                if (hall_robin_rhi && i == nd.bigEnd(0)) {
                    if (hall_warpx_repro) {
                        Real const a = warpxDomainRobinA(1, r, z);
                        ra(i,j,0,1) = a;
                        rb(i,j,0,1) = Real(1.0);
                        rf(i,j,0,1) = a * hall_phi_inf;
                    } else {
                        ra(i,j,0,1) = hall_robin_a_rhi;
                        rb(i,j,0,1) = hall_robin_b_rhi;
                        rf(i,j,0,1) = hall_pic_source_smoke ? Real(0.0)
                            : hall_robin_a_rhi * phiExact(r,z)
                            + hall_robin_b_rhi * dPhiDr(r,z);
                    }
                }
                if (hall_robin_zhi && j == nd.bigEnd(1)) {
                    if (hall_warpx_repro) {
                        Real const a = warpxDomainRobinA(3, r, z);
                        ra(i,j,0,3) = a;
                        rb(i,j,0,3) = Real(1.0);
                        rf(i,j,0,3) = a * hall_phi_inf;
                    } else {
                        ra(i,j,0,3) = hall_robin_a_zhi;
                        rb(i,j,0,3) = hall_robin_b_zhi;
                        rf(i,j,0,3) = hall_pic_source_smoke ? Real(0.0)
                            : hall_robin_a_zhi * phiExact(r,z)
                            + hall_robin_b_zhi * dPhiDz(r,z);
                    }
                }
                bool is_dirichlet = ((i == nd.bigEnd(0) && !hall_robin_rhi) ||
                                     j == nd.smallEnd(1) ||
                                     (j == nd.bigEnd(1) && !hall_robin_zhi));
                if (is_dirichlet) {
                    if (hall_warpx_repro && j == nd.smallEnd(1)) {
                        parr(i,j,0) = hall_inlet_phi;
                    } else {
                        parr(i,j,0) = hall_pic_source_smoke ? Real(0.0) : phiExact(r,z);
                    }
                }
            }
        }
    }

    for (MFIter mfi(eb_gn_cc); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& gn = eb_gn_cc.array(mfi);
        auto const& ep = eb_phi_cc.array(mfi);
        auto const& ea = eb_robin_a_cc.array(mfi);
        auto const& eb = eb_robin_b_cc.array(mfi);
        auto const& ef = eb_robin_f_cc.array(mfi);
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                // EB-FVM cut-cell data use the EB normal from fluid to covered.
                bool const zero_smoke_eb = hall_pic_source_smoke && !hall_warpx_repro;
                gn(i,j,0) = zero_smoke_eb ? Real(0.0)
                    : ebNormalDerivativeCellAverage(i,j);
                ep(i,j,0) = zero_smoke_eb ? Real(0.0)
                    : ebDirichletCellAverage(i,j);
                ea(i,j,0) = zero_smoke_eb ? Real(0.0)
                    : ebRobinACellAverage(i,j);
                eb(i,j,0) = zero_smoke_eb ? Real(0.0)
                    : ebRobinBCellAverage(i,j);
                ef(i,j,0) = zero_smoke_eb ? Real(0.0)
                    : ebRobinFCellAverage(i,j);
            }
        }
    }

    if (hall_verbosity >= 1) {
        printRobinSummary();
    }
}

void
MyTest::fillEBRobinBC (int step)
{
    for (MFIter mfi(eb_robin_a_cc); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& ea = eb_robin_a_cc.array(mfi);
        auto const& eb = eb_robin_b_cc.array(mfi);
        auto const& ef = eb_robin_f_cc.array(mfi);
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                bool const zero_smoke_eb = hall_pic_source_smoke && !hall_warpx_repro;
                ea(i,j,0) = zero_smoke_eb ? Real(0.0)
                    : ebRobinACellAverage(i,j,step);
                eb(i,j,0) = zero_smoke_eb ? Real(0.0)
                    : ebRobinBCellAverage(i,j,step);
                ef(i,j,0) = zero_smoke_eb ? Real(0.0)
                    : ebRobinFCellAverage(i,j,step);
            }
        }
    }
}

void
MyTest::fillPicSourceRHS (int step)
{
    AMREX_ALWAYS_ASSERT(hall_pic_source_smoke);

    auto dx = geom.CellSizeArray();
    auto plo = geom.ProbLoArray();
    for (MFIter mfi(rhs); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& rarr = rhs.array(mfi);
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                Real const r = plo[0] + Real(i)*dx[0];
                Real const z = plo[1] + Real(j)*dx[1];
                rarr(i,j,0) = sourceRHS(r,z,step);
            }
        }
    }
}

void
MyTest::fillEBNodalGeom ()
{
    for (MFIter mfi(eb_node_geom); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& g = eb_node_geom.array(mfi);
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                NodeGeom const& ng = nodes[nidx(i,j)];
                g(i,j,0,0) = ng.v2d;
                g(i,j,0,1) = ng.arm;
                g(i,j,0,2) = ng.arp;
                g(i,j,0,3) = ng.azm;
                g(i,j,0,4) = ng.azp;
                g(i,j,0,5) = ng.aeb;
            }
        }
    }
    eb_node_geom.FillBoundary(geom.periodicity());
    if (hall_verbosity >= 1) {
        Print() << "diag_active_set: analytic nodal geometry filled from HallRZ masks\n";
    }
}

void
MyTest::setAnalyticCoarseGeometry (MLEBNodeFVLaplacian& linop)
{
    if (!hall_use_analytic_coarse_geom) { return; }

    int nr_l = nr;
    int nz_l = nz;
    for (int lev = 1; lev <= max_coarsening_level; ++lev) {
        if ((nr_l % 2) != 0 || (nz_l % 2) != 0) { break; }
        nr_l /= 2;
        nz_l /= 2;
        Real const dr_l = (rhi-rlo) / Real(nr_l);
        Real const dz_l = (zhi-zlo) / Real(nz_l);
        Real const idx_lob = (lob-rlo)/dr_l;
        Real const idx_hib = (hib-rlo)/dr_l;
        Real const idx_out = (out-zlo)/dz_l;
        auto fracdist = [] (Real x) noexcept {
            return std::abs(x - std::round(x));
        };
        if (fracdist(idx_lob) >= align_tol ||
            fracdist(idx_hib) >= align_tol ||
            fracdist(idx_out) >= align_tol) {
            if (hall_verbosity >= 1) {
                Print() << "diag_hall_analytic_coarse_geom: stop before lev=" << lev
                        << " because Hall faces are not aligned on this candidate level\n";
            }
            break;
        }

        IntVect const ratio(AMREX_D_DECL(1 << lev, 1 << lev, 1));
        BoxArray cba = amrex::coarsen(grids, ratio);
        DistributionMapping cdm(cba);
        BoxArray nba = amrex::convert(cba, IntVect::TheNodeVector());
        MultiFab cgeom(nba, cdm, 6, 1, MFInfo().SetArena(The_Managed_Arena()));
        cgeom.setVal(Real(0.0));
        for (MFIter mfi(cgeom); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.validbox();
            auto const& ga = cgeom.array(mfi);
            for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                    NodeGeom const ng = analyticNodeGeom(nr_l, nz_l, i, j);
                    ga(i,j,0,0) = ng.v2d;
                    ga(i,j,0,1) = ng.arm;
                    ga(i,j,0,2) = ng.arp;
                    ga(i,j,0,3) = ng.azm;
                    ga(i,j,0,4) = ng.azp;
                    ga(i,j,0,5) = ng.aeb;
                }
            }
        }
        cgeom.FillBoundary(geom.periodicity());
        if (hall_verbosity >= 1) {
            Print() << "diag_hall_analytic_coarse_geom: set mglev=" << lev
                    << " nr=" << nr_l << " nz=" << nz_l << "\n";
        }
        linop.setEBNodalGeometry(0, lev, cgeom);
    }
}

void
MyTest::runRAPDiagnostics (MLEBNodeFVLaplacian& linop)
{
    BL_PROFILE("MyTest::runRAPDiagnostics()");
    auto& dlinop = static_cast<HallRZDiagnosticLinOp&>(linop);

    Print() << "\n[HallRZ matrix-free RAP / coarse-correction diagnostics]\n";
    Print() << "diag_hall_rap_id: eb_fvm_rap_probe\n";
    Print() << "diag_hall_rap_note: diagnostic only; solver semantics are not changed.\n";

    linop.prepareForSolve();
    int const nmg = linop.NMGLevels(0);
    int const fmglev = hall_diag_rap_fmglev;
    int const cmglev = fmglev + 1;
    Print() << "diag_hall_rap_setup: nmg=" << nmg
            << ", fmglev=" << fmglev
            << ", cmglev=" << cmglev
            << ", smooth_iters=" << hall_diag_rap_smooth_iters << "\n";
    if (cmglev >= nmg) {
        Print() << "diag_hall_rap_skip: requested cmglev is not present in current hierarchy\n";
        return;
    }

#ifdef AMREX_USE_GPU
    std::size_t const gpu_free_before = Gpu::Device::freeMemAvailable();
#else
    std::size_t const gpu_free_before = 0;
#endif
    if (ParallelDescriptor::IOProcessor()) {
        std::ostringstream os;
        Arena::PrintUsageToStream(os, "  ");
        Print() << "diag_hall_rap_arena_before:\n" << os.str();
    }

    IntVect const ng_restrict = dlinop.getNGrowVectRestriction();
    Vector<std::unique_ptr<MultiFab> > rlev(fmglev+1);
    MultiFab rhs0(dlinop.make(0, 0, ng_restrict));
    rhs0.setVal(Real(0.0));
    MultiFab::Copy(rhs0, rhs, 0, 0, 1, 0);
    linop.applyMetricTerm(0, 0, rhs0);
    linop.unimposeNeumannBC(0, rhs0);
    linop.applyInhomogNeumannTerm(0, rhs0);
    linop.applyOverset(0, rhs0);
    bool const rhs_scaled = linop.scaleRHS(0, &rhs0);

    MultiFab x0(dlinop.make(0, 0, IntVect(1)));
    MultiFab ax0(dlinop.make(0, 0, IntVect(0)));
    x0.setVal(Real(0.0));
    MultiFab::Copy(x0, phi, 0, 0, 1, 1);
    ax0.setVal(Real(0.0));
    linop.apply(0, 0, ax0, x0,
                MLLinOpT<MultiFab>::BCMode::Inhomogeneous,
                MLLinOpT<MultiFab>::StateMode::Solution);

    rlev[0] = std::make_unique<MultiFab>(dlinop.make(0, 0, ng_restrict));
    rlev[0]->setVal(Real(0.0));
    MultiFab::Copy(*rlev[0], rhs0, 0, 0, 1, 0);
    MultiFab::Subtract(*rlev[0], ax0, 0, 0, 1, 0);
    rlev[0]->FillBoundary(linop.Geom(0, 0).periodicity());
    for (int mglev = 1; mglev <= fmglev; ++mglev) {
        rlev[mglev] = std::make_unique<MultiFab>(dlinop.make(0, mglev, ng_restrict));
        rlev[mglev]->setVal(Real(0.0));
        linop.restriction(0, mglev, *rlev[mglev], *rlev[mglev-1]);
        rlev[mglev]->FillBoundary(linop.Geom(0, mglev).periodicity());
    }
    Print() << "diag_hall_rap_rhs: rhs_scaled=" << static_cast<int>(rhs_scaled) << "\n";

    MultiFab rc(dlinop.make(0, cmglev, ng_restrict));
    rc.setVal(Real(0.0));
    linop.restriction(0, cmglev, rc, *rlev[fmglev]);
    rc.FillBoundary(linop.Geom(0, cmglev).periodicity());

    MultiFab ec(dlinop.make(0, cmglev, IntVect(1)));
    ec.setVal(Real(0.0));
    linop.smooth(0, cmglev, ec, rc, false, hall_diag_rap_smooth_iters);
    ec.FillBoundary(linop.Geom(0, cmglev).periodicity());

    MultiFab pf(dlinop.make(0, fmglev, IntVect(1)));
    pf.setVal(Real(0.0));
    linop.interpolation(0, fmglev, pf, ec);
    pf.FillBoundary(linop.Geom(0, fmglev).periodicity());

    MultiFab pf_apply(dlinop.make(0, fmglev, IntVect(1)));
    pf_apply.setVal(Real(0.0));
    MultiFab::Copy(pf_apply, pf, 0, 0, 1, 1);
    MultiFab apf(dlinop.make(0, fmglev, IntVect(0)));
    apf.setVal(Real(0.0));
    linop.apply(0, fmglev, apf, pf_apply,
                MLLinOpT<MultiFab>::BCMode::Homogeneous,
                MLLinOpT<MultiFab>::StateMode::Correction);

    MultiFab after(dlinop.make(0, fmglev, IntVect(0)));
    after.setVal(Real(0.0));
    MultiFab::Copy(after, *rlev[fmglev], 0, 0, 1, 0);
    MultiFab::Subtract(after, apf, 0, 0, 1, 0);

    auto f_owner = MLNodeLinOp::makeOwnerMask(
        rlev[fmglev]->boxArray(), rlev[fmglev]->DistributionMap(), linop.Geom(0, fmglev));
    iMultiFab active_cat(rlev[fmglev]->boxArray(), rlev[fmglev]->DistributionMap(), 1, 0,
                         MFInfo().SetArena(The_Managed_Arena()));
    iMultiFab eb_cat(active_cat.boxArray(), active_cat.DistributionMap(), 1, 0,
                     MFInfo().SetArena(The_Managed_Arena()));
    iMultiFab sliver_cat(active_cat.boxArray(), active_cat.DistributionMap(), 1, 0,
                         MFInfo().SetArena(The_Managed_Arena()));
    iMultiFab regular_cat(active_cat.boxArray(), active_cat.DistributionMap(), 1, 0,
                          MFInfo().SetArena(The_Managed_Arena()));
    active_cat.setVal(0);
    eb_cat.setVal(0);
    sliver_cat.setVal(0);
    regular_cat.setVal(0);

    Geometry const& fgeom = linop.Geom(0, fmglev);
    Geometry const& cgeom = linop.Geom(0, cmglev);
    int const nr_f = fgeom.Domain().length(0);
    int const nz_f = fgeom.Domain().length(1);
    int const nr_c = cgeom.Domain().length(0);
    int const nz_c = cgeom.Domain().length(1);
    Real const dr_c = (rhi-rlo) / Real(nr_c);
    Real const dz_c = (zhi-zlo) / Real(nz_c);
    Vector<std::array<Real,6> > fgeom_chain;
    Vector<std::array<Real,6> > cgeom_chain;
    {
        auto geom_chain = analyticLevelGeometry(nr, nz);
        int cur_nr = nr;
        int cur_nz = nz;
        if (fmglev == 0) { fgeom_chain = geom_chain; }
        for (int lev = 1; lev <= cmglev; ++lev) {
            geom_chain = coarsenLevelGeometry(geom_chain, cur_nr, cur_nz);
            cur_nr /= 2;
            cur_nz /= 2;
            if (lev == fmglev) { fgeom_chain = geom_chain; }
            if (lev == cmglev) { cgeom_chain = geom_chain; }
        }
    }
    auto fidx = [nr_f] (int i, int j) noexcept { return i + (nr_f+1)*j; };
    auto cidx_l = [nr_c] (int i, int j) noexcept { return i + (nr_c+1)*j; };
    auto regular_area = [] (int i, int j, int nr_l, int nz_l,
                            Real dr_l, Real dz_l) noexcept
    {
        Real const wr = (i == 0 || i == nr_l) ? Real(0.5)*dr_l : dr_l;
        Real const wz = (j == 0 || j == nz_l) ? Real(0.5)*dz_l : dz_l;
        return wr*wz;
    };
    auto is_eb_near = [&] (int i, int j) noexcept
    {
        for (int jj = amrex::max(0,j-1); jj <= amrex::min(nz_f,j+1); ++jj) {
            for (int ii = amrex::max(0,i-1); ii <= amrex::min(nr_f,i+1); ++ii) {
                if (fgeom_chain[fidx(ii,jj)][5] > Real(0.0)) {
                    return true;
                }
            }
        }
        return false;
    };
    auto is_sliver_near = [&] (int i, int j) noexcept
    {
        int const ci0 = amrex::min(nr_c, amrex::max(0, i/2));
        int const cj0 = amrex::min(nz_c, amrex::max(0, j/2));
        for (int cj = amrex::max(0,cj0-1); cj <= amrex::min(nz_c,cj0+1); ++cj) {
            for (int ci = amrex::max(0,ci0-1); ci <= amrex::min(nr_c,ci0+1); ++ci) {
                Real const cv = cgeom_chain[cidx_l(ci,cj)][0];
                Real const ar = regular_area(ci, cj, nr_c, nz_c, dr_c, dz_c);
                if (cv > Real(0.0) && ar > Real(0.0) &&
                    cv/ar < hall_diag_mg_chain_tiny_vratio)
                {
                    return true;
                }
            }
        }
        return false;
    };

    for (MFIter mfi(active_cat); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& aa = active_cat.array(mfi);
        auto const& ea = eb_cat.array(mfi);
        auto const& sa = sliver_cat.array(mfi);
        auto const& ra = regular_cat.array(mfi);
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                bool const active = fgeom_chain[fidx(i,j)][0] > Real(0.0);
                bool const eb_near = active && is_eb_near(i, j);
                bool const sliver_near = active && is_sliver_near(i, j);
                aa(i,j,0) = active ? 1 : 0;
                ea(i,j,0) = eb_near ? 1 : 0;
                sa(i,j,0) = sliver_near ? 1 : 0;
                ra(i,j,0) = (active && !eb_near && !sliver_near) ? 1 : 0;
            }
        }
    }

    iMultiFab active_owner(active_cat.boxArray(), active_cat.DistributionMap(), 1, 0);
    iMultiFab eb_owner(active_cat.boxArray(), active_cat.DistributionMap(), 1, 0);
    iMultiFab sliver_owner(active_cat.boxArray(), active_cat.DistributionMap(), 1, 0);
    iMultiFab regular_owner(active_cat.boxArray(), active_cat.DistributionMap(), 1, 0);
    combine_owner_category_mask(active_owner, *f_owner, active_cat);
    combine_owner_category_mask(eb_owner, *f_owner, eb_cat);
    combine_owner_category_mask(sliver_owner, *f_owner, sliver_cat);
    combine_owner_category_mask(regular_owner, *f_owner, regular_cat);

    auto split_norm = [&] (MultiFab const& mf) {
        RAPSplitNorms n;
        n.global = masked_norm(*f_owner, mf);
        n.eb = masked_norm(eb_owner, mf);
        n.sliver = masked_norm(sliver_owner, mf);
        n.regular = masked_norm(regular_owner, mf);
        n.global_count = f_owner->sum(0, 0, false);
        n.eb_count = eb_owner.sum(0, 0, false);
        n.sliver_count = sliver_owner.sum(0, 0, false);
        n.regular_count = regular_owner.sum(0, 0, false);
        return n;
    };
    RAPSplitNorms const before_n = split_norm(*rlev[fmglev]);
    RAPSplitNorms const after_n = split_norm(after);
    Real const raw_before = std::sqrt(amrex::max(
        Real(0.0), amrex::Dot(*rlev[fmglev], 0, 1, IntVect(0), false)));
    Real const raw_after = std::sqrt(amrex::max(
        Real(0.0), amrex::Dot(after, 0, 1, IntVect(0), false)));
    Print() << "diag_hall_rap_residual_split_header: label global eb_near sliver_near regular_interior raw_unmasked "
            << "global_count eb_count sliver_count regular_count\n";
    Print() << "diag_hall_rap_residual_split: before"
            << " " << before_n.global << " " << before_n.eb
            << " " << before_n.sliver << " " << before_n.regular
            << " " << raw_before
            << " " << before_n.global_count << " " << before_n.eb_count
            << " " << before_n.sliver_count << " " << before_n.regular_count << "\n";
    Print() << "diag_hall_rap_residual_split: after"
            << " " << after_n.global << " " << after_n.eb
            << " " << after_n.sliver << " " << after_n.regular
            << " " << raw_after
            << " " << after_n.global_count << " " << after_n.eb_count
            << " " << after_n.sliver_count << " " << after_n.regular_count << "\n";
    auto ratio = [] (Real a, Real b) noexcept {
        if (b > Real(0.0)) {
            return a/b;
        }
        return (a > Real(0.0)) ? std::numeric_limits<Real>::infinity() : Real(0.0);
    };
    Print() << "diag_hall_rap_residual_ratio: global=" << ratio(after_n.global, before_n.global)
            << ", eb_near=" << ratio(after_n.eb, before_n.eb)
            << ", sliver_near=" << ratio(after_n.sliver, before_n.sliver)
            << ", regular=" << ratio(after_n.regular, before_n.regular)
            << ", raw_unmasked=" << ratio(raw_after, raw_before) << "\n";

    auto c_owner = MLNodeLinOp::makeOwnerMask(
        rc.boxArray(), rc.DistributionMap(), linop.Geom(0, cmglev));
    MultiFab xc(dlinop.make(0, cmglev, IntVect(1)));
    MultiFab pxc(dlinop.make(0, fmglev, IntVect(1)));
    MultiFab pxc_apply(dlinop.make(0, fmglev, IntVect(1)));
    MultiFab afpx(dlinop.make(0, fmglev, IntVect(0)));
    MultiFab afpx_g(dlinop.make(0, fmglev, ng_restrict));
    MultiFab yc(dlinop.make(0, cmglev, ng_restrict));
    fill_deterministic_vector(xc, linop.Geom(0, cmglev), 1);
    xc.FillBoundary(linop.Geom(0, cmglev).periodicity());
    pxc.setVal(Real(0.0));
    linop.interpolation(0, fmglev, pxc, xc);
    pxc.FillBoundary(linop.Geom(0, fmglev).periodicity());
    pxc_apply.setVal(Real(0.0));
    MultiFab::Copy(pxc_apply, pxc, 0, 0, 1, 1);
    afpx.setVal(Real(0.0));
    linop.apply(0, fmglev, afpx, pxc_apply,
                MLLinOpT<MultiFab>::BCMode::Homogeneous,
                MLLinOpT<MultiFab>::StateMode::Correction);
    afpx_g.setVal(Real(0.0));
    MultiFab::Copy(afpx_g, afpx, 0, 0, 1, 0);
    yc.setVal(Real(0.0));
    linop.restriction(0, cmglev, yc, afpx_g);
    Real const lhs = masked_dot(*c_owner, xc, yc);
    Real const rhs_dot = masked_dot(*f_owner, pxc_apply, afpx);
    Real const denom = amrex::max(Real(1.e-300), amrex::max(std::abs(lhs), std::abs(rhs_dot)));
    Print() << "diag_hall_rap_dot_identity: lhs_xc_RAfPxc=" << lhs
            << ", rhs_Pxc_AfPxc=" << rhs_dot
            << ", abs_diff=" << std::abs(lhs-rhs_dot)
            << ", rel_diff=" << std::abs(lhs-rhs_dot)/denom << "\n";

    MultiFab one_c(dlinop.make(0, cmglev, IntVect(1)));
    MultiFab p_one(dlinop.make(0, fmglev, IntVect(1)));
    MultiFab one_f(dlinop.make(0, fmglev, IntVect(0)));
    MultiFab p_one_diff(dlinop.make(0, fmglev, IntVect(0)));
    one_c.setVal(Real(1.0));
    one_c.FillBoundary(linop.Geom(0, cmglev).periodicity());
    p_one.setVal(Real(0.0));
    linop.interpolation(0, fmglev, p_one, one_c);
    one_f.setVal(Real(1.0));
    p_one_diff.setVal(Real(0.0));
    MultiFab::Copy(p_one_diff, p_one, 0, 0, 1, 0);
    MultiFab::Subtract(p_one_diff, one_f, 0, 0, 1, 0);
    Real const p1_err = masked_norm(active_owner, p_one_diff);
    Real const p1_ref = masked_norm(active_owner, one_f);
    Print() << "diag_hall_rap_constant_preservation: active_owner_count="
            << active_owner.sum(0, 0, false)
            << ", norm_P1_minus_1=" << p1_err
            << ", norm_1=" << p1_ref
            << ", rel=" << ratio(p1_err, p1_ref) << "\n";

#ifdef AMREX_USE_GPU
    Gpu::streamSynchronize();
    std::size_t const gpu_free_after = Gpu::Device::freeMemAvailable();
    Print() << "diag_hall_rap_gpu_memory: free_before_MB="
            << (gpu_free_before/(1024*1024))
            << ", free_after_MB=" << (gpu_free_after/(1024*1024))
            << ", delta_after_minus_before_MB="
            << (static_cast<long long>(gpu_free_after) - static_cast<long long>(gpu_free_before))
                  / static_cast<long long>(1024*1024) << "\n";
#else
    Print() << "diag_hall_rap_gpu_memory: not_a_gpu_build\n";
#endif
    if (ParallelDescriptor::IOProcessor()) {
        std::ostringstream os;
        Arena::PrintUsageToStream(os, "  ");
        Print() << "diag_hall_rap_arena_after:\n" << os.str();
    }
}

void
MyTest::runTailDiagnostics (MLEBNodeFVLaplacian& linop)
{
    BL_PROFILE("MyTest::runTailDiagnostics()");
    auto& dlinop = static_cast<HallRZDiagnosticLinOp&>(linop);

    Print() << "\n[HallRZ Galerkin tail diagnostics]\n";
    Print() << "diag_hall_tail_note: diagnostic only; verifies P/R/RAP algebraic contracts.\n";

    linop.prepareForSolve();
    int const nmg = linop.NMGLevels(0);
    int const mglev = nmg - 1;
    auto const stats = linop.summarizeEBFVMGalerkinTailBottom();
    Print() << "diag_hall_tail_setup: nmg=" << nmg
            << ", bottom_mglev=" << mglev
            << ", cache_backend=" << stats.cache_backend
            << ", nlev=" << stats.nlev
            << ", nf=" << stats.nf
            << ", nc=" << stats.nc
            << ", nnz_s=" << stats.nnz_s
            << ", nnz_h=" << stats.nnz_h
            << ", estimated_bytes=" << stats.estimated_bytes
            << ", cache_build_seconds=" << stats.cache_build_seconds
            << ", bottom_iterations=" << stats.bottom_iterations
            << ", bottom_relative_residual=" << stats.bottom_relative_residual
            << ", aggregate_count=" << stats.aggregate_count
            << ", active_count=" << stats.active_count
            << ", master_count=" << stats.master_count
            << ", member_count=" << stats.member_count
            << ", duplicate_count=" << stats.duplicate_count
            << ", min_aggregate_size="
            << (stats.min_aggregate_size == std::numeric_limits<Long>::max()
                ? Long(0) : stats.min_aggregate_size)
            << ", max_aggregate_size=" << stats.max_aggregate_size
            << ", illegal_count=" << stats.illegal_count
            << ", max_abs_P1_minus_1=" << stats.max_p_one_error
            << "\n";
    if (stats.aggregate_count == 0) {
        Print() << "diag_hall_tail_skip: no active Galerkin tail bottom\n";
        return;
    }

#ifdef AMREX_USE_GPU
    Real constexpr tol = Real(1.e-10);
#else
    Real constexpr tol = Real(1.e-12);
#endif
    auto rel = [] (Real a, Real b) noexcept {
        return a / amrex::max(Real(1.e-300), b);
    };

    MultiFab one_tail(dlinop.make(0, mglev, IntVect(1)));
    MultiFab p_one(dlinop.make(0, mglev, IntVect(1)));
    MultiFab one_eff(dlinop.make(0, mglev, IntVect(1)));
    MultiFab p_diff(dlinop.make(0, mglev, IntVect(0)));
    one_tail.setVal(Real(1.0));
    linop.maskGalerkinTailBottom(one_tail);
    p_one.setVal(Real(0.0));
    linop.expandGalerkinTailBottom(p_one, one_tail);
    one_eff.setVal(Real(1.0));
    p_diff.setVal(Real(0.0));
    MultiFab::Copy(p_diff, p_one, 0, 0, 1, 0);
    MultiFab::Subtract(p_diff, one_eff, 0, 0, 1, 0);
    Real const p1_err = std::sqrt(amrex::max(
        Real(0.0), linop.dotGalerkinTailExpandedBottom(p_diff, p_diff, false)));
    Real const p1_ref = std::sqrt(amrex::max(
        Real(0.0), linop.dotGalerkinTailExpandedBottom(one_eff, one_eff, false)));
    Real const p1_rel = rel(p1_err, p1_ref);
    Print() << "diag_hall_tail_P1: err=" << p1_err
            << ", ref=" << p1_ref
            << ", rel=" << p1_rel << "\n";
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(p1_rel <= tol,
                                     "Galerkin tail P1 preservation failed");

    MultiFab r_eff(dlinop.make(0, mglev, IntVect(1)));
    MultiFab x_tail(dlinop.make(0, mglev, IntVect(1)));
    MultiFab r_tail(dlinop.make(0, mglev, IntVect(0)));
    MultiFab p_x(x_tail.boxArray(), x_tail.DistributionMap(), 1, IntVect(4));
    fill_deterministic_vector(r_eff, linop.Geom(0, mglev), 1);
    fill_deterministic_vector(x_tail, linop.Geom(0, mglev), 2);
    linop.maskGalerkinTailBottom(x_tail);
    r_tail.setVal(Real(0.0));
    linop.foldGalerkinTailBottom(r_tail, r_eff);
    p_x.setVal(Real(0.0));
    linop.expandGalerkinTailBottom(p_x, x_tail);
    Real const adj_lhs = linop.xdoty(0, mglev, r_tail, x_tail, false);
    Real const adj_rhs = linop.dotGalerkinTailExpandedBottom(r_eff, p_x, false);
    Real const adj_den = amrex::max(amrex::Math::abs(adj_lhs), amrex::Math::abs(adj_rhs));
    Real const adj_rel = rel(amrex::Math::abs(adj_lhs-adj_rhs), adj_den);
    Print() << "diag_hall_tail_adjoint: lhs_Rr_x=" << adj_lhs
            << ", rhs_r_Px=" << adj_rhs
            << ", rel_diff=" << adj_rel << "\n";
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(adj_rel <= tol,
                                     "Galerkin tail R/P adjoint identity failed");

    MultiFab y_tail(dlinop.make(0, mglev, IntVect(0)));
    MultiFab a_eff(dlinop.make(0, mglev, IntVect(0)));
    y_tail.setVal(Real(0.0));
    a_eff.setVal(Real(0.0));
    linop.FapplyGalerkinTailBottom(0, mglev, y_tail, x_tail);
    if (linop.diagnosticIsEBFVMAggregatedLevel(0, mglev)) {
        linop.FapplyAggregatedLevel(0, mglev, a_eff, p_x);
    } else {
        linop.FapplyFull(0, mglev, a_eff, p_x);
    }
    Real const rap_lhs = linop.xdoty(0, mglev, x_tail, y_tail, false);
    Real const rap_rhs = linop.dotGalerkinTailExpandedBottom(p_x, a_eff, false);
    Real const rap_den = amrex::max(amrex::Math::abs(rap_lhs), amrex::Math::abs(rap_rhs));
    Real const rap_rel = rel(amrex::Math::abs(rap_lhs-rap_rhs), rap_den);
    Print() << "diag_hall_tail_energy: lhs_xT_AT_xT=" << rap_lhs
            << ", rhs_Px_Aeff_Px=" << rap_rhs
            << ", rel_diff=" << rap_rel << "\n";
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(rap_rel <= tol,
                                     "Galerkin tail RAP energy identity failed");

    MultiFab z_tail(dlinop.make(0, mglev, IntVect(1)));
    MultiFab y_z(dlinop.make(0, mglev, IntVect(0)));
    fill_deterministic_vector(z_tail, linop.Geom(0, mglev), 3);
    linop.maskGalerkinTailBottom(z_tail);
    y_z.setVal(Real(0.0));
    linop.FapplyGalerkinTailBottom(0, mglev, y_z, z_tail);
    Real const sym_lhs = linop.xdoty(0, mglev, z_tail, y_tail, false);
    Real const sym_rhs = linop.xdoty(0, mglev, x_tail, y_z, false);
    Real const sym_den = amrex::max(amrex::Math::abs(sym_lhs), amrex::Math::abs(sym_rhs));
    Real const sym_rel = rel(amrex::Math::abs(sym_lhs-sym_rhs), sym_den);
    Print() << "diag_hall_tail_symmetry: lhs_zT_AT_xT=" << sym_lhs
            << ", rhs_xT_AT_zT=" << sym_rhs
            << ", rel_diff=" << sym_rel << "\n";
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(sym_rel <= tol,
                                     "Galerkin tail RAP symmetry identity failed");
}

void
MyTest::runTailExactDiagnostics (MLEBNodeFVLaplacian& linop)
{
    BL_PROFILE("MyTest::runTailExactDiagnostics()");
    auto& dlinop = static_cast<HallRZDiagnosticLinOp&>(linop);

    std::ostringstream report;
    auto emit = [&] (std::string const& line)
    {
        Print() << line << "\n";
        if (ParallelDescriptor::IOProcessor()) {
            report << line << "\n";
        }
    };
    auto ratio = [] (Real a, Real b) noexcept {
        if (b > Real(0.0)) {
            return a/b;
        }
        return (a > Real(0.0)) ? std::numeric_limits<Real>::infinity() : Real(0.0);
    };

    emit("");
    emit("[HallRZ Galerkin tail exact correction diagnostic]");
    emit("diag_hall_tail_exact_id: eb_fvm_tail_exact_correction");
    emit("diag_hall_tail_exact_note: diagnostic only; no MLMG bottom smoother or zero-correction fallback is used.");

    linop.prepareForSolve();
    int const nmg = linop.NMGLevels(0);
    int const mglev = nmg - 1;
    auto const stats = linop.summarizeEBFVMGalerkinTailBottom();

    {
        std::ostringstream os;
        os << "diag_hall_tail_exact_setup: nmg=" << nmg
           << ", requested_level_L=" << hall_diag_tail_exact_level_L
           << ", actual_tail_level_L=" << mglev
           << ", solve=" << hall_diag_tail_exact_solve
           << ", tol=" << hall_diag_tail_exact_tol
           << ", max_dof_dense=" << hall_diag_tail_exact_max_dof_dense
           << ", max_iter=" << hall_diag_tail_exact_max_iter;
        emit(os.str());
    }
    if (hall_diag_tail_exact_level_L >= 0 && hall_diag_tail_exact_level_L != mglev) {
        std::ostringstream os;
        os << "diag_hall_tail_exact_level_note: v1 diagnoses the active tail bottom only; "
           << "requested=" << hall_diag_tail_exact_level_L
           << ", using_actual=" << mglev;
        emit(os.str());
    }
    {
        std::ostringstream os;
        os << "diag_hall_tail_exact_aggregates: active_count=" << stats.active_count
           << ", cache_backend=" << stats.cache_backend
           << ", nlev=" << stats.nlev
           << ", nf=" << stats.nf
           << ", nc=" << stats.nc
           << ", nnz_s=" << stats.nnz_s
           << ", nnz_h=" << stats.nnz_h
           << ", estimated_bytes=" << stats.estimated_bytes
           << ", cache_build_seconds=" << stats.cache_build_seconds
           << ", bottom_iterations=" << stats.bottom_iterations
           << ", bottom_relative_residual=" << stats.bottom_relative_residual
           << ", aggregate_count=" << stats.aggregate_count
           << ", master_count=" << stats.master_count
           << ", member_count=" << stats.member_count
           << ", duplicate_count=" << stats.duplicate_count
           << ", split_component_count=" << stats.split_component_count
           << ", eb_touch_count=" << stats.eb_touch_count
           << ", phys_bndry_touch_count=" << stats.phys_bndry_touch_count
           << ", min_aggregate_size="
           << (stats.min_aggregate_size == std::numeric_limits<Long>::max()
               ? Long(0) : stats.min_aggregate_size)
           << ", max_aggregate_size=" << stats.max_aggregate_size
           << ", illegal_count=" << stats.illegal_count
           << ", max_abs_P1_minus_1=" << stats.max_p_one_error;
        emit(os.str());
    }

    if (stats.aggregate_count == 0) {
        emit("diag_hall_tail_exact_conclusion: C inconclusive because no active Galerkin tail bottom exists.");
        return;
    }
    if (hall_diag_tail_exact_build_matrix == 0) {
        emit("diag_hall_tail_exact_conclusion: C inconclusive because hall_diag_tail_exact_build_matrix=0.");
        return;
    }

    // Keep the algebraic identities in the exact path so a report cannot
    // accidentally skip the P/R/RAP contract checks.  Do not call
    // runTailDiagnostics here because it calls prepareForSolve again and would
    // rebuild the already-truncated hierarchy without the tail.
    {
        auto rel = [] (Real a, Real b) noexcept {
            return a / amrex::max(Real(1.e-300), b);
        };
        Real const id_tol = amrex::max(hall_diag_tail_exact_tol, Real(1.e-12));

        MultiFab one_tail(dlinop.make(0, mglev, IntVect(1)));
        MultiFab p_one(dlinop.make(0, mglev, IntVect(1)));
        MultiFab one_eff(dlinop.make(0, mglev, IntVect(1)));
        MultiFab p_diff(dlinop.make(0, mglev, IntVect(0)));
        one_tail.setVal(Real(1.0));
        linop.maskGalerkinTailBottom(one_tail);
        p_one.setVal(Real(0.0));
        linop.expandGalerkinTailBottom(p_one, one_tail);
        one_eff.setVal(Real(1.0));
        p_diff.setVal(Real(0.0));
        MultiFab::Copy(p_diff, p_one, 0, 0, 1, 0);
        MultiFab::Subtract(p_diff, one_eff, 0, 0, 1, 0);
        Real const p1_err = std::sqrt(amrex::max(
            Real(0.0), linop.dotGalerkinTailExpandedBottom(p_diff, p_diff, false)));
        Real const p1_ref = std::sqrt(amrex::max(
            Real(0.0), linop.dotGalerkinTailExpandedBottom(one_eff, one_eff, false)));
        Real const p1_rel = rel(p1_err, p1_ref);
        {
            std::ostringstream os;
            os << "diag_hall_tail_exact_P1: err=" << p1_err
               << ", ref=" << p1_ref
               << ", rel=" << p1_rel;
            emit(os.str());
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(p1_rel <= id_tol,
                                         "Galerkin tail exact P1 preservation failed");

        MultiFab r_eff(dlinop.make(0, mglev, IntVect(1)));
        MultiFab x_tail(dlinop.make(0, mglev, IntVect(1)));
        MultiFab r_tail_diag(dlinop.make(0, mglev, IntVect(0)));
        MultiFab p_x(x_tail.boxArray(), x_tail.DistributionMap(), 1, IntVect(4));
        fill_deterministic_vector(r_eff, linop.Geom(0, mglev), 1);
        fill_deterministic_vector(x_tail, linop.Geom(0, mglev), 2);
        linop.maskGalerkinTailBottom(x_tail);
        r_tail_diag.setVal(Real(0.0));
        linop.foldGalerkinTailBottom(r_tail_diag, r_eff);
        p_x.setVal(Real(0.0));
        linop.expandGalerkinTailBottom(p_x, x_tail);
        Real const adj_lhs = linop.xdoty(0, mglev, r_tail_diag, x_tail, false);
        Real const adj_rhs = linop.dotGalerkinTailExpandedBottom(r_eff, p_x, false);
        Real const adj_den = amrex::max(amrex::Math::abs(adj_lhs), amrex::Math::abs(adj_rhs));
        Real const adj_rel = rel(amrex::Math::abs(adj_lhs-adj_rhs), adj_den);
        {
            std::ostringstream os;
            os << "diag_hall_tail_exact_adjoint: lhs_Rr_x=" << adj_lhs
               << ", rhs_r_Px=" << adj_rhs
               << ", rel_diff=" << adj_rel;
            emit(os.str());
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(adj_rel <= id_tol,
                                         "Galerkin tail exact R/P adjoint identity failed");

        MultiFab y_tail_diag(dlinop.make(0, mglev, IntVect(0)));
        MultiFab a_eff(dlinop.make(0, mglev, IntVect(0)));
        y_tail_diag.setVal(Real(0.0));
        a_eff.setVal(Real(0.0));
        linop.FapplyGalerkinTailBottom(0, mglev, y_tail_diag, x_tail);
        if (linop.diagnosticIsEBFVMAggregatedLevel(0, mglev)) {
            linop.FapplyAggregatedLevel(0, mglev, a_eff, p_x);
        } else {
            linop.FapplyFull(0, mglev, a_eff, p_x);
        }
        Real const rap_lhs = linop.xdoty(0, mglev, x_tail, y_tail_diag, false);
        Real const rap_rhs = linop.dotGalerkinTailExpandedBottom(p_x, a_eff, false);
        Real const rap_den = amrex::max(amrex::Math::abs(rap_lhs), amrex::Math::abs(rap_rhs));
        Real const rap_rel = rel(amrex::Math::abs(rap_lhs-rap_rhs), rap_den);
        {
            std::ostringstream os;
            os << "diag_hall_tail_exact_energy: lhs_xT_AT_xT=" << rap_lhs
               << ", rhs_Px_Aeff_Px=" << rap_rhs
               << ", rel_diff=" << rap_rel;
            emit(os.str());
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(rap_rel <= id_tol,
                                         "Galerkin tail exact RAP energy identity failed");

        MultiFab z_tail(dlinop.make(0, mglev, IntVect(1)));
        MultiFab y_z(dlinop.make(0, mglev, IntVect(0)));
        fill_deterministic_vector(z_tail, linop.Geom(0, mglev), 3);
        linop.maskGalerkinTailBottom(z_tail);
        y_z.setVal(Real(0.0));
        linop.FapplyGalerkinTailBottom(0, mglev, y_z, z_tail);
        Real const sym_lhs = linop.xdoty(0, mglev, z_tail, y_tail_diag, false);
        Real const sym_rhs = linop.xdoty(0, mglev, x_tail, y_z, false);
        Real const sym_den = amrex::max(amrex::Math::abs(sym_lhs), amrex::Math::abs(sym_rhs));
        Real const sym_rel = rel(amrex::Math::abs(sym_lhs-sym_rhs), sym_den);
        {
            std::ostringstream os;
            os << "diag_hall_tail_exact_symmetry: lhs_zT_AT_xT=" << sym_lhs
               << ", rhs_xT_AT_zT=" << sym_rhs
               << ", rel_diff=" << sym_rel;
            emit(os.str());
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(sym_rel <= id_tol,
                                         "Galerkin tail exact RAP symmetry identity failed");
    }

    MultiFab tail_template(dlinop.make(0, mglev, IntVect(0)));
    BoxArray const& tail_ba = tail_template.boxArray();
    DistributionMapping const& tail_dm = tail_template.DistributionMap();
    auto owner_raw = MLNodeLinOp::makeOwnerMask(tail_ba, tail_dm, linop.Geom(0, mglev));
    iMultiFab owner(tail_ba, tail_dm, 1, 0, MFInfo().SetArena(The_Managed_Arena()));
    owner.setVal(0);
    owner.ParallelCopy(*owner_raw, 0, 0, 1, IntVect(0), IntVect(0),
                       linop.Geom(0, mglev).periodicity());

    MultiFab marker(tail_ba, tail_dm, 1, 0, MFInfo().SetArena(The_Managed_Arena()));
    marker.setVal(Real(1.0));
    linop.maskGalerkinTailBottom(marker);
    Gpu::streamSynchronize();

    auto local_owned_value = [&] (MultiFab const& mf, TailExactNode const& node) {
        Real value = Real(0.0);
        IntVect const iv(AMREX_D_DECL(node.i, node.j, node.k));
        for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.validbox();
            if (bx.contains(iv) &&
                owner.const_array(mfi)(node.i,node.j,node.k) != 0)
            {
                value = mf.const_array(mfi)(node.i,node.j,node.k);
                break;
            }
        }
        return value;
    };

    auto set_node_all_copies = [&] (MultiFab& mf, TailExactNode const& node, Real value) {
        IntVect const iv(AMREX_D_DECL(node.i, node.j, node.k));
        for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.validbox();
            if (bx.contains(iv)) {
                mf.array(mfi)(node.i,node.j,node.k) = value;
            }
        }
    };

    Vector<TailExactNode> nodes;
    Box const ndom = surroundingNodes(linop.Geom(0, mglev).Domain());
    for (int j = ndom.smallEnd(1); j <= ndom.bigEnd(1); ++j) {
        for (int i = ndom.smallEnd(0); i <= ndom.bigEnd(0); ++i) {
            TailExactNode node{i,j,0};
            Real present = local_owned_value(marker, node);
            ParallelDescriptor::ReduceRealSum(present);
            if (present > Real(0.5)) {
                nodes.push_back(node);
            }
        }
    }

    Long const ndof = static_cast<Long>(nodes.size());
    {
        std::ostringstream os;
        os << "diag_hall_tail_exact_dof: tail_matrix_dof=" << ndof
           << ", stats_aggregate_count=" << stats.aggregate_count
           << ", stats_master_count=" << stats.master_count;
        emit(os.str());
    }
    if (ndof <= 0) {
        emit("diag_hall_tail_exact_conclusion: C inconclusive because no owned tail DOF was enumerated.");
        return;
    }
    if (ndof > hall_diag_tail_exact_max_dof_dense) {
        std::ostringstream os;
        os << "diag_hall_tail_exact_conclusion: C inconclusive because tail DOF "
           << ndof << " exceeds dense cap " << hall_diag_tail_exact_max_dof_dense
           << "; sparse direct is not implemented in this diagnostic path.";
        emit(os.str());
        return;
    }
    if (hall_diag_tail_exact_solve != "dense_lu" &&
        hall_diag_tail_exact_solve != "direct" &&
        hall_diag_tail_exact_solve != "sparse_lu")
    {
        std::ostringstream os;
        os << "diag_hall_tail_exact_conclusion: C inconclusive because solver '"
           << hall_diag_tail_exact_solve
           << "' is not available in v1 exact diagnostic.";
        emit(os.str());
        return;
    }
    if (hall_diag_tail_exact_solve == "sparse_lu") {
        emit("diag_hall_tail_exact_solver_note: sparse_lu requested; using dense_lu because DOF is within dense cap.");
    }

    IntVect const ng_restrict = dlinop.getNGrowVectRestriction();
    Vector<std::unique_ptr<MultiFab> > rlev(mglev+1);
    MultiFab rhs0(dlinop.make(0, 0, ng_restrict));
    rhs0.setVal(Real(0.0));
    MultiFab::Copy(rhs0, rhs, 0, 0, 1, 0);
    linop.applyMetricTerm(0, 0, rhs0);
    linop.unimposeNeumannBC(0, rhs0);
    linop.applyInhomogNeumannTerm(0, rhs0);
    linop.applyOverset(0, rhs0);
    bool const rhs_scaled = linop.scaleRHS(0, &rhs0);

    MultiFab x0(dlinop.make(0, 0, IntVect(1)));
    MultiFab ax0(dlinop.make(0, 0, IntVect(0)));
    x0.setVal(Real(0.0));
    MultiFab::Copy(x0, phi, 0, 0, 1, 1);
    ax0.setVal(Real(0.0));
    linop.apply(0, 0, ax0, x0,
                MLLinOpT<MultiFab>::BCMode::Inhomogeneous,
                MLLinOpT<MultiFab>::StateMode::Solution);

    rlev[0] = std::make_unique<MultiFab>(dlinop.make(0, 0, ng_restrict));
    rlev[0]->setVal(Real(0.0));
    MultiFab::Copy(*rlev[0], rhs0, 0, 0, 1, 0);
    MultiFab::Subtract(*rlev[0], ax0, 0, 0, 1, 0);
    rlev[0]->FillBoundary(linop.Geom(0, 0).periodicity());
    for (int lev = 1; lev <= mglev; ++lev) {
        rlev[lev] = std::make_unique<MultiFab>(dlinop.make(0, lev, ng_restrict));
        rlev[lev]->setVal(Real(0.0));
        linop.restriction(0, lev, *rlev[lev], *rlev[lev-1]);
        rlev[lev]->FillBoundary(linop.Geom(0, lev).periodicity());
    }
    emit(std::string("diag_hall_tail_exact_rhs: rhs_scaled=") +
         std::to_string(static_cast<int>(rhs_scaled)));

    // Region split is needed before the exact solve so singular 512^2 cases
    // still report which tentative basis columns hit EB/sliver/regular nodes.
    auto f_owner_metric_raw = MLNodeLinOp::makeOwnerMask(
        rlev[mglev]->boxArray(), rlev[mglev]->DistributionMap(), linop.Geom(0, mglev));
    iMultiFab f_owner_metric(f_owner_metric_raw->boxArray(),
                             f_owner_metric_raw->DistributionMap(), 1, 0,
                             MFInfo().SetArena(The_Managed_Arena()));
    f_owner_metric.setVal(0);
    f_owner_metric.ParallelCopy(*f_owner_metric_raw, 0, 0, 1, IntVect(0), IntVect(0),
                                linop.Geom(0, mglev).periodicity());
    Geometry const& metric_geom = linop.Geom(0, mglev);
    int const nr_f_metric = metric_geom.Domain().length(0);
    int const nz_f_metric = metric_geom.Domain().length(1);
    int const nr_c_metric = amrex::max(1, nr_f_metric/2);
    int const nz_c_metric = amrex::max(1, nz_f_metric/2);
    Real const dr_c_metric = (rhi-rlo) / Real(nr_c_metric);
    Real const dz_c_metric = (zhi-zlo) / Real(nz_c_metric);
    Vector<std::array<Real,6> > fgeom_metric_chain;
    Vector<std::array<Real,6> > cgeom_metric_chain;
    {
        auto geom_chain = analyticLevelGeometry(nr, nz);
        int cur_nr = nr;
        int cur_nz = nz;
        if (mglev == 0) {
            fgeom_metric_chain = geom_chain;
        }
        for (int lev = 1; lev <= mglev+1; ++lev) {
            geom_chain = coarsenLevelGeometry(geom_chain, cur_nr, cur_nz);
            cur_nr = amrex::max(1, cur_nr/2);
            cur_nz = amrex::max(1, cur_nz/2);
            if (lev == mglev) {
                fgeom_metric_chain = geom_chain;
            }
            if (lev == mglev+1) {
                cgeom_metric_chain = geom_chain;
            }
        }
    }
    auto fidx_metric = [nr_f_metric] (int i, int j) noexcept {
        return i + (nr_f_metric+1)*j;
    };
    auto cidx_metric = [nr_c_metric] (int i, int j) noexcept {
        return i + (nr_c_metric+1)*j;
    };
    auto regular_area_metric = [] (int i, int j, int nr_l, int nz_l,
                                   Real dr_l, Real dz_l) noexcept
    {
        Real const wr = (i == 0 || i == nr_l) ? Real(0.5)*dr_l : dr_l;
        Real const wz = (j == 0 || j == nz_l) ? Real(0.5)*dz_l : dz_l;
        return wr*wz;
    };
    auto is_eb_near_metric = [&] (int i, int j) noexcept
    {
        for (int jj = amrex::max(0,j-1); jj <= amrex::min(nz_f_metric,j+1); ++jj) {
            for (int ii = amrex::max(0,i-1); ii <= amrex::min(nr_f_metric,i+1); ++ii) {
                if (fgeom_metric_chain[fidx_metric(ii,jj)][5] > Real(0.0)) {
                    return true;
                }
            }
        }
        return false;
    };
    auto is_sliver_near_metric = [&] (int i, int j) noexcept
    {
        int const ci0 = amrex::min(nr_c_metric, amrex::max(0, i/2));
        int const cj0 = amrex::min(nz_c_metric, amrex::max(0, j/2));
        for (int cj = amrex::max(0,cj0-1); cj <= amrex::min(nz_c_metric,cj0+1); ++cj) {
            for (int ci = amrex::max(0,ci0-1); ci <= amrex::min(nr_c_metric,ci0+1); ++ci) {
                Real const cv = cgeom_metric_chain[cidx_metric(ci,cj)][0];
                Real const ar = regular_area_metric(ci, cj, nr_c_metric, nz_c_metric,
                                                    dr_c_metric, dz_c_metric);
                if (cv > Real(0.0) && ar > Real(0.0) &&
                    cv/ar < hall_diag_mg_chain_tiny_vratio)
                {
                    return true;
                }
            }
        }
        return false;
    };
    auto split_norm_manual = [&] (MultiFab const& mf) {
        RAPSplitNorms n;
        Real global2 = Real(0.0);
        Real eb2 = Real(0.0);
        Real sliver2 = Real(0.0);
        Real regular2 = Real(0.0);
        Long global_count = 0;
        Long eb_count = 0;
        Long sliver_count = 0;
        Long regular_count = 0;
        for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.validbox();
            auto const& ma = mf.const_array(mfi);
            auto const& oa = f_owner_metric.const_array(mfi);
            for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                    if (oa(i,j,0) == 0) { continue; }
                    Real const v = ma(i,j,0);
                    global2 += v*v;
                    ++global_count;
                    bool const active = fgeom_metric_chain[fidx_metric(i,j)][0] > Real(0.0);
                    if (!active) { continue; }
                    bool const eb_near = is_eb_near_metric(i, j);
                    bool const sliver_near = is_sliver_near_metric(i, j);
                    if (eb_near) {
                        eb2 += v*v;
                        ++eb_count;
                    }
                    if (sliver_near) {
                        sliver2 += v*v;
                        ++sliver_count;
                    }
                    if (!eb_near && !sliver_near) {
                        regular2 += v*v;
                        ++regular_count;
                    }
                }
            }
        }
        ParallelDescriptor::ReduceRealSum(global2);
        ParallelDescriptor::ReduceRealSum(eb2);
        ParallelDescriptor::ReduceRealSum(sliver2);
        ParallelDescriptor::ReduceRealSum(regular2);
        ParallelDescriptor::ReduceLongSum(global_count);
        ParallelDescriptor::ReduceLongSum(eb_count);
        ParallelDescriptor::ReduceLongSum(sliver_count);
        ParallelDescriptor::ReduceLongSum(regular_count);
        n.global = std::sqrt(amrex::max(Real(0.0), global2));
        n.eb = std::sqrt(amrex::max(Real(0.0), eb2));
        n.sliver = std::sqrt(amrex::max(Real(0.0), sliver2));
        n.regular = std::sqrt(amrex::max(Real(0.0), regular2));
        n.global_count = global_count;
        n.eb_count = eb_count;
        n.sliver_count = sliver_count;
        n.regular_count = regular_count;
        return n;
    };

    auto evaluate_tail_vector = [&] (std::string const& prefix,
                                     Vector<Real> const& full_tail_x)
    {
        MultiFab e_tail_eval(tail_ba, tail_dm, 1, 1,
                             MFInfo().SetArena(The_Managed_Arena()));
        e_tail_eval.setVal(Real(0.0));
        for (Long row = 0; row < ndof; ++row) {
            set_node_all_copies(e_tail_eval, nodes[static_cast<std::size_t>(row)],
                                full_tail_x[static_cast<std::size_t>(row)]);
        }
        e_tail_eval.FillBoundary(linop.Geom(0, mglev).periodicity());
        linop.maskGalerkinTailBottom(e_tail_eval);

        MultiFab e_eff_eval(tail_ba, tail_dm, 1, 4,
                            MFInfo().SetArena(The_Managed_Arena()));
        e_eff_eval.setVal(Real(0.0));
        linop.expandGalerkinTailBottom(e_eff_eval, e_tail_eval);

        MultiFab ae_eval(tail_ba, tail_dm, 1, 0,
                         MFInfo().SetArena(The_Managed_Arena()));
        ae_eval.setVal(Real(0.0));
        if (linop.diagnosticIsEBFVMAggregatedLevel(0, mglev)) {
            linop.FapplyAggregatedLevel(0, mglev, ae_eval, e_eff_eval);
        } else {
            linop.FapplyFull(0, mglev, ae_eval, e_eff_eval);
        }

        MultiFab after_eval(rlev[mglev]->boxArray(), rlev[mglev]->DistributionMap(),
                            1, 0, MFInfo().SetArena(The_Managed_Arena()));
        after_eval.setVal(Real(0.0));
        MultiFab::Copy(after_eval, *rlev[mglev], 0, 0, 1, 0);
        MultiFab::Subtract(after_eval, ae_eval, 0, 0, 1, 0);
        Gpu::streamSynchronize();

        MultiFab before_eval(rlev[mglev]->boxArray(), rlev[mglev]->DistributionMap(),
                             1, 0, MFInfo().SetArena(The_Managed_Arena()));
        before_eval.setVal(Real(0.0));
        MultiFab::Copy(before_eval, *rlev[mglev], 0, 0, 1, 0);
        Gpu::streamSynchronize();

        RAPSplitNorms const before_n = split_norm_manual(before_eval);
        RAPSplitNorms const after_n = split_norm_manual(after_eval);
        bool const before_nan = before_eval.contains_nan(0, 1, IntVect(0), false);
        bool const before_inf = before_eval.contains_inf(0, 1, IntVect(0), false);
        bool const after_nan = after_eval.contains_nan(0, 1, IntVect(0), false);
        bool const after_inf = after_eval.contains_inf(0, 1, IntVect(0), false);

        if (hall_diag_tail_exact_dump_residual_split) {
            emit(prefix + "_residual_split_header: label global eb_near "
                 "sliver_near regular_interior global_count eb_count "
                 "sliver_count regular_count");
            {
                std::ostringstream os;
                os << prefix << "_residual_split: before"
                   << " " << before_n.global << " " << before_n.eb
                   << " " << before_n.sliver << " " << before_n.regular
                   << " " << before_n.global_count << " " << before_n.eb_count
                   << " " << before_n.sliver_count << " " << before_n.regular_count;
                emit(os.str());
            }
            {
                std::ostringstream os;
                os << prefix << "_residual_split: after"
                   << " " << after_n.global << " " << after_n.eb
                   << " " << after_n.sliver << " " << after_n.regular
                   << " " << after_n.global_count << " " << after_n.eb_count
                   << " " << after_n.sliver_count << " " << after_n.regular_count;
                emit(os.str());
            }
        }
        {
            std::ostringstream os;
            os << prefix << "_residual_ratio: global="
               << ratio(after_n.global, before_n.global)
               << ", eb_near=" << ratio(after_n.eb, before_n.eb)
               << ", sliver_near=" << ratio(after_n.sliver, before_n.sliver)
               << ", regular=" << ratio(after_n.regular, before_n.regular);
            emit(os.str());
        }
        {
            std::ostringstream os;
            os << prefix << "_nonfinite: before_nan=" << static_cast<int>(before_nan)
               << ", before_inf=" << static_cast<int>(before_inf)
               << ", after_nan=" << static_cast<int>(after_nan)
               << ", after_inf=" << static_cast<int>(after_inf);
            emit(os.str());
        }
        bool const finite = !before_nan && !before_inf && !after_nan && !after_inf;
        bool const global_reduces = after_n.global < before_n.global;
        bool const sliver_inject =
            (before_n.sliver == Real(0.0) &&
             after_n.sliver > Real(1.e-10)*amrex::max(before_n.global, Real(1.0)));
        bool const regular_inject =
            (before_n.regular == Real(0.0) &&
             after_n.regular > Real(1.e-10)*amrex::max(before_n.global, Real(1.0)));
        if (finite && global_reduces && !sliver_inject && !regular_inject) {
            emit(prefix + "_conclusion: A correction reduces level-L residual "
                 "without abnormal sliver/regular injection.");
        } else if (finite && global_reduces) {
            emit(prefix + "_conclusion: B correction reduces global residual but "
                 "still injects abnormal sliver or regular residual.");
        } else {
            emit(prefix + "_conclusion: B correction does not reduce level-L residual.");
        }
    };

    MultiFab r_tail(tail_ba, tail_dm, 1, 0, MFInfo().SetArena(The_Managed_Arena()));
    r_tail.setVal(Real(0.0));
    linop.foldGalerkinTailBottom(r_tail, *rlev[mglev]);
    Gpu::streamSynchronize();

    Vector<Real> rhs_tail(static_cast<std::size_t>(ndof), Real(0.0));
    for (Long row = 0; row < ndof; ++row) {
        rhs_tail[static_cast<std::size_t>(row)] =
            local_owned_value(r_tail, nodes[static_cast<std::size_t>(row)]);
    }
    ParallelDescriptor::ReduceRealSum(rhs_tail.data(), static_cast<int>(rhs_tail.size()));

    Vector<Real> amat(static_cast<std::size_t>(ndof*ndof), Real(0.0));
    MultiFab x_tail(tail_ba, tail_dm, 1, 1, MFInfo().SetArena(The_Managed_Arena()));
    MultiFab y_tail(tail_ba, tail_dm, 1, 0, MFInfo().SetArena(The_Managed_Arena()));
    MultiFab p_col(tail_ba, tail_dm, 1, 4, MFInfo().SetArena(The_Managed_Arena()));
    MultiFab a_col(tail_ba, tail_dm, 1, 0, MFInfo().SetArena(The_Managed_Arena()));
    Vector<Real> col_values(static_cast<std::size_t>(ndof), Real(0.0));
    Vector<TailColumnMetric> col_metrics;
    if (hall_diag_tail_exact_dump_column_influence) {
        col_metrics.reserve(static_cast<std::size_t>(ndof));
    }
    for (Long col = 0; col < ndof; ++col) {
        x_tail.setVal(Real(0.0));
        set_node_all_copies(x_tail, nodes[static_cast<std::size_t>(col)], Real(1.0));
        x_tail.FillBoundary(linop.Geom(0, mglev).periodicity());
        linop.maskGalerkinTailBottom(x_tail);
        y_tail.setVal(Real(0.0));
        linop.FapplyGalerkinTailBottom(0, mglev, y_tail, x_tail);
        Gpu::streamSynchronize();
        std::fill(col_values.begin(), col_values.end(), Real(0.0));
        for (Long row = 0; row < ndof; ++row) {
            col_values[static_cast<std::size_t>(row)] =
                local_owned_value(y_tail, nodes[static_cast<std::size_t>(row)]);
        }
        ParallelDescriptor::ReduceRealSum(col_values.data(),
                                          static_cast<int>(col_values.size()));
        for (Long row = 0; row < ndof; ++row) {
            amat[static_cast<std::size_t>(row*ndof+col)] =
                col_values[static_cast<std::size_t>(row)];
        }
        if (hall_diag_tail_exact_dump_column_influence) {
            p_col.setVal(Real(0.0));
            linop.expandGalerkinTailBottom(p_col, x_tail);
            a_col.setVal(Real(0.0));
            if (linop.diagnosticIsEBFVMAggregatedLevel(0, mglev)) {
                linop.FapplyAggregatedLevel(0, mglev, a_col, p_col);
            } else {
                linop.FapplyFull(0, mglev, a_col, p_col);
            }
            Gpu::streamSynchronize();
            RAPSplitNorms const cn = split_norm_manual(a_col);
            TailColumnMetric cm;
            cm.col = col;
            cm.node = nodes[static_cast<std::size_t>(col)];
            cm.global = cn.global;
            cm.eb = cn.eb;
            cm.sliver = cn.sliver;
            cm.regular = cn.regular;
            cm.energy = std::abs(col_values[static_cast<std::size_t>(col)]);
            cm.rhs = rhs_tail[static_cast<std::size_t>(col)];
            col_metrics.push_back(cm);
        }
    }

    TailExactMatrixStats const mat_stats = tail_exact_matrix_stats(amat, ndof);
    if (hall_diag_tail_exact_dump_matrix_stats) {
        std::ostringstream os;
        os << "diag_hall_tail_exact_matrix: dof=" << mat_stats.dof
           << ", nnz=" << mat_stats.nnz
           << ", nnz_per_row_min=" << mat_stats.nnz_row_min
           << ", nnz_per_row_p50=" << mat_stats.nnz_row_p50
           << ", nnz_per_row_p95=" << mat_stats.nnz_row_p95
           << ", nnz_per_row_max=" << mat_stats.nnz_row_max
           << ", row_sum_abs_min=" << mat_stats.row_sum_abs_min
           << ", row_sum_abs_p50=" << mat_stats.row_sum_abs_p50
           << ", row_sum_abs_max=" << mat_stats.row_sum_abs_max
           << ", diagonal_min=" << mat_stats.diag_min
           << ", diagonal_p50=" << mat_stats.diag_p50
           << ", diagonal_max=" << mat_stats.diag_max
           << ", offdiag_abs_sum_min=" << mat_stats.off_abs_sum_min
           << ", offdiag_abs_sum_p50=" << mat_stats.off_abs_sum_p50
           << ", offdiag_abs_sum_max=" << mat_stats.off_abs_sum_max
           << ", diag_margin_min=" << mat_stats.diag_margin_min
           << ", diag_margin_p01=" << mat_stats.diag_margin_p01
           << ", diag_margin_p05=" << mat_stats.diag_margin_p05
           << ", diag_margin_p50=" << mat_stats.diag_margin_p50
           << ", nan_inf_count=" << mat_stats.nan_inf_count
           << ", condition_estimate=not_computed";
        emit(os.str());
    }

    auto node_rz_string = [&] (TailExactNode const& node) {
        auto const dx = linop.Geom(0, mglev).CellSizeArray();
        auto const plo = linop.Geom(0, mglev).ProbLoArray();
        std::ostringstream os;
        os << "i=" << node.i
           << ":j=" << node.j
           << ":r=" << (plo[0] + Real(node.i)*dx[0])
           << ":z=" << (plo[1] + Real(node.j)*dx[1]);
        return os.str();
    };

    int const diag_topn = amrex::min<int>(
        static_cast<int>(ndof), amrex::max(0, hall_diag_tail_exact_topn));
    int const support_topn = amrex::min(8, diag_topn);

    auto emit_top_columns = [&] (char const* metric_name, auto&& getter) {
        if (!hall_diag_tail_exact_dump_column_influence || diag_topn <= 0) {
            return;
        }
        Vector<Long> order(static_cast<std::size_t>(ndof));
        std::iota(order.begin(), order.end(), Long(0));
        std::sort(order.begin(), order.end(),
                  [&] (Long a, Long b) {
                      return getter(col_metrics[static_cast<std::size_t>(a)]) >
                             getter(col_metrics[static_cast<std::size_t>(b)]);
                  });
        for (int nout = 0; nout < diag_topn; ++nout) {
            auto const& cm = col_metrics[static_cast<std::size_t>(order[static_cast<std::size_t>(nout)])];
            Real const value = getter(cm);
            std::ostringstream os;
            os << "diag_hall_tail_exact_column_top: metric=" << metric_name
               << ", rank=" << nout
               << ", col=" << cm.col
               << ", " << node_rz_string(cm.node)
               << ", value=" << value
               << ", global=" << cm.global
               << ", eb=" << cm.eb
               << ", sliver=" << cm.sliver
               << ", regular=" << cm.regular
               << ", energy_abs=" << cm.energy
               << ", rhs=" << cm.rhs
               << ", coeff=" << cm.coeff;
            emit(os.str());
        }
    };

    if (hall_diag_tail_exact_dump_column_influence) {
        emit_top_columns("global_apply_norm",
                         [] (TailColumnMetric const& cm) { return cm.global; });
        emit_top_columns("eb_apply_norm",
                         [] (TailColumnMetric const& cm) { return cm.eb; });
        emit_top_columns("sliver_apply_norm",
                         [] (TailColumnMetric const& cm) { return cm.sliver; });
        emit_top_columns("regular_apply_norm",
                         [] (TailColumnMetric const& cm) { return cm.regular; });
        emit_top_columns("energy_abs",
                         [] (TailColumnMetric const& cm) { return cm.energy; });
    }

    TailDenseNullspaceInfo right_ns;
    TailDenseNullspaceInfo left_ns;
    bool have_nullspace_info = false;
    if (hall_diag_tail_exact_dump_nullspace || hall_diag_tail_harmonic != 0) {
        right_ns = dense_nullspace_info(amat, ndof, hall_diag_tail_exact_pivot_tol_scale);
        left_ns = dense_nullspace_info(dense_transpose(amat, ndof), ndof,
                                       hall_diag_tail_exact_pivot_tol_scale);
        have_nullspace_info = true;
    }

    if (hall_diag_tail_exact_dump_nullspace) {
        {
            std::ostringstream os;
            os << "diag_hall_tail_exact_nullspace: side=right"
               << ", method=rref"
               << ", rank=" << right_ns.rank
               << ", nullity=" << right_ns.nullity
               << ", pivot_tol=" << right_ns.pivot_tol
               << ", max_abs_a=" << right_ns.max_abs_a
               << ", min_pivot_abs=" << right_ns.min_pivot_abs
               << ", max_pivot_abs=" << right_ns.max_pivot_abs;
            emit(os.str());
        }
        {
            std::ostringstream os;
            os << "diag_hall_tail_exact_nullspace: side=left"
               << ", method=rref_transpose"
               << ", rank=" << left_ns.rank
               << ", nullity=" << left_ns.nullity
               << ", pivot_tol=" << left_ns.pivot_tol
               << ", max_abs_a=" << left_ns.max_abs_a
               << ", min_pivot_abs=" << left_ns.min_pivot_abs
               << ", max_pivot_abs=" << left_ns.max_pivot_abs;
            emit(os.str());
        }

        auto emit_null_support = [&] (char const* side,
                                      TailDenseNullspaceInfo const& ns)
        {
            int const nmodes = amrex::min<int>(
                static_cast<int>(ns.modes.size()),
                amrex::max(0, hall_diag_tail_exact_nullspace_max_modes));
            for (int imode = 0; imode < nmodes; ++imode) {
                auto const& mode = ns.modes[static_cast<std::size_t>(imode)];
                Vector<Long> order(static_cast<std::size_t>(ndof));
                std::iota(order.begin(), order.end(), Long(0));
                std::sort(order.begin(), order.end(),
                          [&] (Long a, Long b) {
                              return std::abs(mode[static_cast<std::size_t>(a)]) >
                                     std::abs(mode[static_cast<std::size_t>(b)]);
                          });
                Real max_abs = Real(0.0);
                for (Real v : mode) {
                    max_abs = amrex::max(max_abs, std::abs(v));
                }
                std::ostringstream os;
                os << "diag_hall_tail_exact_nullmode_support: side=" << side
                   << ", mode=" << imode
                   << ", free_col="
                   << (imode < static_cast<int>(ns.free_cols.size())
                       ? ns.free_cols[static_cast<std::size_t>(imode)] : Long(-1))
                   << ", max_abs=" << max_abs
                   << ", support=";
                for (int nout = 0; nout < support_topn; ++nout) {
                    Long const idx = order[static_cast<std::size_t>(nout)];
                    auto const& node = nodes[static_cast<std::size_t>(idx)];
                    os << (nout == 0 ? "" : ";")
                       << "idx=" << idx
                       << ":" << node_rz_string(node)
                       << ":val=" << mode[static_cast<std::size_t>(idx)];
                }
                emit(os.str());
            }
        };
        emit_null_support("right", right_ns);
        emit_null_support("left", left_ns);

        Real rhs_norm2 = Real(0.0);
        for (Real v : rhs_tail) {
            rhs_norm2 += v*v;
        }
        Real const rhs_norm = std::sqrt(amrex::max(Real(0.0), rhs_norm2));
        int const nleft = amrex::min<int>(
            static_cast<int>(left_ns.modes.size()),
            amrex::max(0, hall_diag_tail_exact_nullspace_max_modes));
        for (int imode = 0; imode < nleft; ++imode) {
            auto const& z = left_ns.modes[static_cast<std::size_t>(imode)];
            Real ztr = Real(0.0);
            for (Long i = 0; i < ndof; ++i) {
                ztr += z[static_cast<std::size_t>(i)] *
                       rhs_tail[static_cast<std::size_t>(i)];
            }
            std::ostringstream os;
            os << "diag_hall_tail_exact_compatibility: left_mode=" << imode
               << ", zTr=" << ztr
               << ", abs_zTr=" << std::abs(ztr)
               << ", rhs_norm=" << rhs_norm
               << ", rel=" << std::abs(ztr) /
                    amrex::max(Real(1.e-300), rhs_norm);
            emit(os.str());
        }
    }

    if (hall_diag_tail_harmonic != 0) {
        // This is a diagnostic Schur complement inside the current tail space:
        // P_total = P_naive * P_harm_tail.  It does not alter production MLMG.
        emit("diag_hall_tail_harmonic_note: diagnostic nested Schur/harmonic prolongation in current tail space; production solver is unchanged.");

        Vector<int> protect(static_cast<std::size_t>(ndof), 0);
        Long protect_metric = 0;
        Long protect_boundary = 0;
        Long protect_null = 0;
        auto mark_protected = [&] (Long idx, Long& counter) {
            if (idx < 0 || idx >= ndof) { return; }
            auto& flag = protect[static_cast<std::size_t>(idx)];
            if (flag == 0) {
                flag = 1;
                ++counter;
            }
        };
        auto mark_top_metric = [&] (auto&& getter) {
            if (!hall_diag_tail_exact_dump_column_influence ||
                col_metrics.empty() || hall_diag_tail_harmonic_protect_topn <= 0)
            {
                return;
            }
            Vector<Long> order(static_cast<std::size_t>(ndof));
            std::iota(order.begin(), order.end(), Long(0));
            std::sort(order.begin(), order.end(),
                      [&] (Long a, Long b) {
                          return getter(col_metrics[static_cast<std::size_t>(a)]) >
                                 getter(col_metrics[static_cast<std::size_t>(b)]);
                      });
            int const nmark = amrex::min<int>(
                static_cast<int>(ndof), hall_diag_tail_harmonic_protect_topn);
            for (int nout = 0; nout < nmark; ++nout) {
                Long const idx = order[static_cast<std::size_t>(nout)];
                if (getter(col_metrics[static_cast<std::size_t>(idx)]) >
                    hall_diag_tail_harmonic_metric_floor)
                {
                    mark_protected(idx, protect_metric);
                }
            }
        };

        if (hall_diag_tail_exact_dump_column_influence && !col_metrics.empty()) {
            for (Long idx = 0; idx < ndof; ++idx) {
                auto const& cm = col_metrics[static_cast<std::size_t>(idx)];
                if (cm.eb > hall_diag_tail_harmonic_metric_floor ||
                    cm.sliver > hall_diag_tail_harmonic_metric_floor)
                {
                    mark_protected(idx, protect_metric);
                }
            }
            mark_top_metric([] (TailColumnMetric const& cm) { return cm.sliver; });
            mark_top_metric([] (TailColumnMetric const& cm) { return cm.eb; });
            mark_top_metric([] (TailColumnMetric const& cm) { return cm.regular; });
            mark_top_metric([] (TailColumnMetric const& cm) { return cm.energy; });
        }

        int const boundary_width = amrex::max(0, hall_diag_tail_harmonic_boundary_width);
        if (boundary_width > 0) {
            int const ilo = ndom.smallEnd(0);
            int const ihi = ndom.bigEnd(0);
            int const jlo = ndom.smallEnd(1);
            int const jhi = ndom.bigEnd(1);
            for (Long idx = 0; idx < ndof; ++idx) {
                auto const& node = nodes[static_cast<std::size_t>(idx)];
                if (node.i <= ilo + boundary_width ||
                    node.i >= ihi - boundary_width ||
                    node.j <= jlo + boundary_width ||
                    node.j >= jhi - boundary_width)
                {
                    mark_protected(idx, protect_boundary);
                }
            }
        }

        auto mark_null_support = [&] (TailDenseNullspaceInfo const& ns) {
            if (!have_nullspace_info) { return; }
            int const nmodes = amrex::min<int>(
                static_cast<int>(ns.modes.size()),
                amrex::max(0, hall_diag_tail_exact_nullspace_max_modes));
            int const nmark = amrex::max(0, hall_diag_tail_harmonic_nullspace_support_topn);
            for (int imode = 0; imode < nmodes; ++imode) {
                auto const& mode = ns.modes[static_cast<std::size_t>(imode)];
                Real max_abs = Real(0.0);
                for (Real v : mode) {
                    max_abs = amrex::max(max_abs, std::abs(v));
                }
                Vector<Long> order(static_cast<std::size_t>(ndof));
                std::iota(order.begin(), order.end(), Long(0));
                std::sort(order.begin(), order.end(),
                          [&] (Long a, Long b) {
                              return std::abs(mode[static_cast<std::size_t>(a)]) >
                                     std::abs(mode[static_cast<std::size_t>(b)]);
                          });
                for (int nout = 0; nout < amrex::min<int>(nmark, static_cast<int>(ndof));
                     ++nout)
                {
                    Long const idx = order[static_cast<std::size_t>(nout)];
                    if (std::abs(mode[static_cast<std::size_t>(idx)]) >
                        hall_diag_tail_harmonic_null_support_rel *
                        amrex::max(max_abs, Real(1.e-300)))
                    {
                        mark_protected(idx, protect_null);
                    }
                }
            }
        };
        mark_null_support(right_ns);
        mark_null_support(left_ns);

        Vector<Long> f_dofs;
        Vector<Long> c_dofs;
        f_dofs.reserve(static_cast<std::size_t>(ndof));
        c_dofs.reserve(static_cast<std::size_t>(ndof));
        for (Long idx = 0; idx < ndof; ++idx) {
            if (protect[static_cast<std::size_t>(idx)] != 0) {
                f_dofs.push_back(idx);
            } else {
                c_dofs.push_back(idx);
            }
        }
        Long const nf = static_cast<Long>(f_dofs.size());
        Long const nc = static_cast<Long>(c_dofs.size());
        {
            std::ostringstream os;
            os << "diag_hall_tail_harmonic_split: total=" << ndof
               << ", protected_F=" << nf
               << ", core_C=" << nc
               << ", metric_mark_count=" << protect_metric
               << ", boundary_mark_count=" << protect_boundary
               << ", null_mark_count=" << protect_null
               << ", boundary_width=" << boundary_width
               << ", protect_topn=" << hall_diag_tail_harmonic_protect_topn
               << ", normalize_p1=" << hall_diag_tail_harmonic_normalize_p1;
            emit(os.str());
        }

        bool harmonic_ok = true;
        std::string harmonic_failure;
        Vector<Real> full_harmonic_x(static_cast<std::size_t>(ndof), Real(0.0));
        if (nf <= 0 || nc <= 0) {
            harmonic_ok = false;
            harmonic_failure = "empty_F_or_C_split";
        }

        Vector<Real> aff;
        Vector<Real> hmat;
        if (harmonic_ok) {
            aff.assign(static_cast<std::size_t>(nf*nf), Real(0.0));
            hmat.assign(static_cast<std::size_t>(nf*nc), Real(0.0));
            for (Long i = 0; i < nf; ++i) {
                Long const oi = f_dofs[static_cast<std::size_t>(i)];
                for (Long j = 0; j < nf; ++j) {
                    Long const oj = f_dofs[static_cast<std::size_t>(j)];
                    aff[static_cast<std::size_t>(i*nf+j)] =
                        amat[static_cast<std::size_t>(oi*ndof+oj)];
                }
            }
            for (Long c = 0; c < nc && harmonic_ok; ++c) {
                Long const oc = c_dofs[static_cast<std::size_t>(c)];
                Vector<Real> rhs_f(static_cast<std::size_t>(nf), Real(0.0));
                for (Long i = 0; i < nf; ++i) {
                    Long const oi = f_dofs[static_cast<std::size_t>(i)];
                    rhs_f[static_cast<std::size_t>(i)] =
                        -amat[static_cast<std::size_t>(oi*ndof+oc)];
                }
                TailExactSolveResult hsolve = solve_dense_lu(aff, rhs_f, nf);
                if (!hsolve.ok || hsolve.relative_residual >
                    amrex::max(hall_diag_tail_exact_tol, Real(1.e-10)))
                {
                    harmonic_ok = false;
                    harmonic_failure = "A_FF_solve_failed_col_" +
                        std::to_string(c) + "_reason_" +
                        (hsolve.failure.empty() ? std::string("bad_residual")
                                                : hsolve.failure) +
                        "_rel_" + std::to_string(hsolve.relative_residual);
                    break;
                }
                for (Long i = 0; i < nf; ++i) {
                    hmat[static_cast<std::size_t>(i*nc+c)] =
                        hsolve.x[static_cast<std::size_t>(i)];
                }
            }
        }

        Real p1_before = Real(0.0);
        Real p1_after = Real(0.0);
        Real p1_corr_max = Real(0.0);
        if (harmonic_ok) {
            for (Long i = 0; i < nf; ++i) {
                Real row_sum = Real(0.0);
                for (Long c = 0; c < nc; ++c) {
                    row_sum += hmat[static_cast<std::size_t>(i*nc+c)];
                }
                p1_before += (row_sum-Real(1.0))*(row_sum-Real(1.0));
                if (hall_diag_tail_harmonic_normalize_p1 != 0) {
                    Real const corr = (Real(1.0)-row_sum) / Real(nc);
                    p1_corr_max = amrex::max(p1_corr_max, std::abs(corr));
                    for (Long c = 0; c < nc; ++c) {
                        hmat[static_cast<std::size_t>(i*nc+c)] += corr;
                    }
                }
                Real row_sum_after = Real(0.0);
                for (Long c = 0; c < nc; ++c) {
                    row_sum_after += hmat[static_cast<std::size_t>(i*nc+c)];
                }
                p1_after += (row_sum_after-Real(1.0))*(row_sum_after-Real(1.0));
            }
            p1_before = std::sqrt(p1_before / amrex::max(Real(1.0), Real(ndof)));
            p1_after = std::sqrt(p1_after / amrex::max(Real(1.0), Real(ndof)));
            std::ostringstream os;
            os << "diag_hall_tail_harmonic_P1: before_norm_rel=" << p1_before
               << ", after_norm_rel=" << p1_after
               << ", row_correction_max=" << p1_corr_max;
            emit(os.str());
        }

        Vector<Real> pmat;
        Vector<Real> smat;
        Vector<Real> rhs_h;
        if (harmonic_ok) {
            pmat.assign(static_cast<std::size_t>(ndof*nc), Real(0.0));
            for (Long c = 0; c < nc; ++c) {
                Long const oc = c_dofs[static_cast<std::size_t>(c)];
                pmat[static_cast<std::size_t>(oc*nc+c)] = Real(1.0);
                for (Long i = 0; i < nf; ++i) {
                    Long const oi = f_dofs[static_cast<std::size_t>(i)];
                    pmat[static_cast<std::size_t>(oi*nc+c)] =
                        hmat[static_cast<std::size_t>(i*nc+c)];
                }
            }

            Vector<Real> ap(static_cast<std::size_t>(ndof*nc), Real(0.0));
            for (Long i = 0; i < ndof; ++i) {
                for (Long c = 0; c < nc; ++c) {
                    Real v = Real(0.0);
                    for (Long j = 0; j < ndof; ++j) {
                        v += amat[static_cast<std::size_t>(i*ndof+j)] *
                             pmat[static_cast<std::size_t>(j*nc+c)];
                    }
                    ap[static_cast<std::size_t>(i*nc+c)] = v;
                }
            }
            smat.assign(static_cast<std::size_t>(nc*nc), Real(0.0));
            rhs_h.assign(static_cast<std::size_t>(nc), Real(0.0));
            for (Long c = 0; c < nc; ++c) {
                for (Long i = 0; i < ndof; ++i) {
                    rhs_h[static_cast<std::size_t>(c)] +=
                        pmat[static_cast<std::size_t>(i*nc+c)] *
                        rhs_tail[static_cast<std::size_t>(i)];
                }
                for (Long d = 0; d < nc; ++d) {
                    Real v = Real(0.0);
                    for (Long i = 0; i < ndof; ++i) {
                        v += pmat[static_cast<std::size_t>(i*nc+c)] *
                             ap[static_cast<std::size_t>(i*nc+d)];
                    }
                    smat[static_cast<std::size_t>(c*nc+d)] = v;
                }
            }

            TailExactMatrixStats const h_stats = tail_exact_matrix_stats(smat, nc);
            {
                std::ostringstream os;
                os << "diag_hall_tail_harmonic_matrix: dof=" << h_stats.dof
                   << ", nnz=" << h_stats.nnz
                   << ", nnz_per_row_min=" << h_stats.nnz_row_min
                   << ", nnz_per_row_p50=" << h_stats.nnz_row_p50
                   << ", nnz_per_row_p95=" << h_stats.nnz_row_p95
                   << ", nnz_per_row_max=" << h_stats.nnz_row_max
                   << ", diag_margin_min=" << h_stats.diag_margin_min
                   << ", diag_margin_p01=" << h_stats.diag_margin_p01
                   << ", diag_margin_p05=" << h_stats.diag_margin_p05
                   << ", diag_margin_p50=" << h_stats.diag_margin_p50
                   << ", nan_inf_count=" << h_stats.nan_inf_count;
                emit(os.str());
            }

            Vector<Real> xc(static_cast<std::size_t>(nc), Real(0.0));
            Vector<Real> yc(static_cast<std::size_t>(nc), Real(0.0));
            for (Long c = 0; c < nc; ++c) {
                xc[static_cast<std::size_t>(c)] =
                    std::sin(Real(0.37)*Real(c+1)) +
                    Real(0.25)*std::cos(Real(0.13)*Real(c+1));
                yc[static_cast<std::size_t>(c)] =
                    std::cos(Real(0.29)*Real(c+1));
            }
            auto dense_dot = [] (Vector<Real> const& x, Vector<Real> const& y) {
                Real v = Real(0.0);
                for (std::size_t i = 0; i < x.size(); ++i) {
                    v += x[i]*y[i];
                }
                return v;
            };
            auto mat_vec = [] (Vector<Real> const& a, Vector<Real> const& x, Long n) {
                Vector<Real> y(static_cast<std::size_t>(n), Real(0.0));
                for (Long i = 0; i < n; ++i) {
                    for (Long j = 0; j < n; ++j) {
                        y[static_cast<std::size_t>(i)] +=
                            a[static_cast<std::size_t>(i*n+j)] *
                            x[static_cast<std::size_t>(j)];
                    }
                }
                return y;
            };
            auto prolong_dense = [&] (Vector<Real> const& xc_in) {
                Vector<Real> xf(static_cast<std::size_t>(ndof), Real(0.0));
                for (Long i = 0; i < ndof; ++i) {
                    for (Long c = 0; c < nc; ++c) {
                        xf[static_cast<std::size_t>(i)] +=
                            pmat[static_cast<std::size_t>(i*nc+c)] *
                            xc_in[static_cast<std::size_t>(c)];
                    }
                }
                return xf;
            };
            Vector<Real> sxc = mat_vec(smat, xc, nc);
            Vector<Real> pxc = prolong_dense(xc);
            Vector<Real> apxc = mat_vec(amat, pxc, ndof);
            Real const energy_lhs = dense_dot(xc, sxc);
            Real const energy_rhs = dense_dot(pxc, apxc);
            Real const energy_rel = std::abs(energy_lhs-energy_rhs) /
                amrex::max(Real(1.e-300),
                           amrex::max(std::abs(energy_lhs), std::abs(energy_rhs)));
            Vector<Real> syc = mat_vec(smat, yc, nc);
            Real const sym_lhs = dense_dot(yc, sxc);
            Real const sym_rhs = dense_dot(xc, syc);
            Real const sym_rel = std::abs(sym_lhs-sym_rhs) /
                amrex::max(Real(1.e-300),
                           amrex::max(std::abs(sym_lhs), std::abs(sym_rhs)));
            {
                std::ostringstream os;
                os << "diag_hall_tail_harmonic_energy: lhs_xT_S_x=" << energy_lhs
                   << ", rhs_Phix_A_Phix=" << energy_rhs
                   << ", rel_diff=" << energy_rel;
                emit(os.str());
            }
            {
                std::ostringstream os;
                os << "diag_hall_tail_harmonic_symmetry: lhs_yT_S_x=" << sym_lhs
                   << ", rhs_xT_S_y=" << sym_rhs
                   << ", rel_diff=" << sym_rel;
                emit(os.str());
            }

            TailExactSolveResult hsolve = solve_dense_lu(smat, rhs_h, nc);
            std::string h_solver_type = "dense_lu";
            std::string h_fallback_status = "not_attempted";
            if (!hsolve.ok || hsolve.relative_residual > hall_diag_tail_exact_tol) {
                TailExactSolveResult rr_solve =
                    solve_dense_rank_revealing(smat, rhs_h, nc);
                h_fallback_status = std::string("dense_rank_revealing_ok=") +
                    std::to_string(static_cast<int>(rr_solve.ok)) +
                    "_rel=" + std::to_string(rr_solve.relative_residual) +
                    "_reason=" + (rr_solve.failure.empty() ? std::string("none")
                                                           : rr_solve.failure);
                if (rr_solve.ok &&
                    (!hsolve.ok || rr_solve.relative_residual < hsolve.relative_residual))
                {
                    hsolve = std::move(rr_solve);
                    h_solver_type = "dense_rank_revealing";
                }
            }
            {
                std::ostringstream os;
                os << "diag_hall_tail_harmonic_solve: solver_type=" << h_solver_type
                   << ", ok=" << static_cast<int>(hsolve.ok)
                   << ", residual_norm=" << hsolve.residual_norm
                   << ", relative_residual=" << hsolve.relative_residual
                   << ", failure_reason="
                   << (hsolve.failure.empty() ? "none" : hsolve.failure)
                   << ", fallback_status=" << h_fallback_status;
                emit(os.str());
            }
            if (hsolve.ok && hsolve.relative_residual <= hall_diag_tail_exact_tol) {
                full_harmonic_x = prolong_dense(hsolve.x);
                evaluate_tail_vector("diag_hall_tail_harmonic", full_harmonic_x);
            } else {
                harmonic_ok = false;
                harmonic_failure = "S_solve_failed_reason_" +
                    (hsolve.failure.empty() ? std::string("bad_residual")
                                            : hsolve.failure);
            }
        }

        if (!harmonic_ok) {
            emit(std::string("diag_hall_tail_harmonic_conclusion: C inconclusive because ") +
                 harmonic_failure);
        }
    }

    if (hall_diag_level_harmonic != 0) {
        // This diagnostic works in the level-L effective nodal space, before
        // the naive 2x2 tail aggregation.  It uses A_L^eff, including the
        // current all-level aggregation if mglev is aggregated.
        emit("diag_hall_level_harmonic_note: diagnostic level-L effective nodal Schur/harmonic prolongation; production solver is unchanged.");

        bool const level_is_aggregated = linop.diagnosticIsEBFVMAggregatedLevel(0, mglev);
        MultiFab level_marker_src(tail_ba, tail_dm, 1, 4,
                                  MFInfo().SetArena(The_Managed_Arena()));
        MultiFab level_marker(tail_ba, tail_dm, 1, 0,
                              MFInfo().SetArena(The_Managed_Arena()));
        level_marker_src.setVal(Real(0.0));
        level_marker.setVal(Real(0.0));
        if (level_is_aggregated) {
            level_marker_src.setVal(Real(1.0));
            linop.foldAggregatedLevel(0, mglev, level_marker, level_marker_src);
        } else {
            for (MFIter mfi(level_marker); mfi.isValid(); ++mfi) {
                Box const& bx = mfi.validbox();
                auto const& ma = level_marker.array(mfi);
                auto const& oa = owner.const_array(mfi);
                for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                    for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                        bool const active =
                            oa(i,j,0) != 0 &&
                            fgeom_metric_chain[fidx_metric(i,j)][0] > Real(0.0);
                        ma(i,j,0) = active ? Real(1.0) : Real(0.0);
                    }
                }
            }
        }
        Gpu::streamSynchronize();

        Vector<TailExactNode> level_nodes;
        for (int j = ndom.smallEnd(1); j <= ndom.bigEnd(1); ++j) {
            for (int i = ndom.smallEnd(0); i <= ndom.bigEnd(0); ++i) {
                TailExactNode node{i,j,0};
                Real present = local_owned_value(level_marker, node);
                ParallelDescriptor::ReduceRealSum(present);
                if (present > Real(0.5)) {
                    level_nodes.push_back(node);
                }
            }
        }
        Long const nlev_dof = static_cast<Long>(level_nodes.size());
        {
            std::ostringstream os;
            os << "diag_hall_level_harmonic_setup: mglev=" << mglev
               << ", level_is_aggregated=" << static_cast<int>(level_is_aggregated)
               << ", effective_dof=" << nlev_dof
               << ", dense_cap=" << hall_diag_tail_exact_max_dof_dense
               << ", protect_eb=" << hall_diag_level_harmonic_protect_eb
               << ", protect_sliver=" << hall_diag_level_harmonic_protect_sliver
               << ", boundary_width=" << hall_diag_level_harmonic_boundary_width
               << ", normalize_p1=" << hall_diag_level_harmonic_normalize_p1
               << ", particular=" << hall_diag_level_harmonic_particular
               << ", krylov=" << hall_diag_level_harmonic_krylov
               << ", mf_krylov=" << hall_diag_level_harmonic_mf_krylov
               << ", krylov_tol=" << hall_diag_level_harmonic_krylov_tol
               << ", krylov_max_iter=" << hall_diag_level_harmonic_krylov_max_iter;
            emit(os.str());
        }

        bool level_ok = true;
        std::string level_failure;
        if (nlev_dof <= 0) {
            level_ok = false;
            level_failure = "no_effective_level_dof";
        } else if (nlev_dof > hall_diag_tail_exact_max_dof_dense) {
            level_ok = false;
            level_failure = "effective_dof_exceeds_dense_cap";
        }

        Vector<Real> rhs_level;
        Vector<Real> a_level;
        Vector<int> level_eb_near;
        Vector<int> level_sliver_near;
        Vector<int> level_regular;
        Vector<int> protect_level;
        Vector<Long> f_dofs_level;
        Vector<Long> c_dofs_level;
        if (level_ok) {
            MultiFab r_level(tail_ba, tail_dm, 1, 0,
                             MFInfo().SetArena(The_Managed_Arena()));
            r_level.setVal(Real(0.0));
            if (level_is_aggregated) {
                linop.foldAggregatedLevel(0, mglev, r_level, *rlev[mglev]);
            } else {
                MultiFab::Copy(r_level, *rlev[mglev], 0, 0, 1, 0);
            }
            Gpu::streamSynchronize();

            rhs_level.assign(static_cast<std::size_t>(nlev_dof), Real(0.0));
            for (Long row = 0; row < nlev_dof; ++row) {
                rhs_level[static_cast<std::size_t>(row)] =
                    local_owned_value(r_level, level_nodes[static_cast<std::size_t>(row)]);
            }
            ParallelDescriptor::ReduceRealSum(rhs_level.data(),
                                              static_cast<int>(rhs_level.size()));

            a_level.assign(static_cast<std::size_t>(nlev_dof*nlev_dof), Real(0.0));
            MultiFab x_level(tail_ba, tail_dm, 1, 4,
                             MFInfo().SetArena(The_Managed_Arena()));
            MultiFab y_level(tail_ba, tail_dm, 1, 0,
                             MFInfo().SetArena(The_Managed_Arena()));
            Vector<Real> col_values_level(static_cast<std::size_t>(nlev_dof), Real(0.0));
            for (Long col = 0; col < nlev_dof; ++col) {
                x_level.setVal(Real(0.0));
                set_node_all_copies(x_level, level_nodes[static_cast<std::size_t>(col)],
                                    Real(1.0));
                x_level.FillBoundary(linop.Geom(0, mglev).periodicity());
                y_level.setVal(Real(0.0));
                if (level_is_aggregated) {
                    linop.FapplyAggregatedLevel(0, mglev, y_level, x_level);
                } else {
                    linop.FapplyFull(0, mglev, y_level, x_level);
                }
                Gpu::streamSynchronize();
                std::fill(col_values_level.begin(), col_values_level.end(), Real(0.0));
                for (Long row = 0; row < nlev_dof; ++row) {
                    col_values_level[static_cast<std::size_t>(row)] =
                        local_owned_value(y_level, level_nodes[static_cast<std::size_t>(row)]);
                }
                ParallelDescriptor::ReduceRealSum(col_values_level.data(),
                                                  static_cast<int>(col_values_level.size()));
                for (Long row = 0; row < nlev_dof; ++row) {
                    a_level[static_cast<std::size_t>(row*nlev_dof+col)] =
                        col_values_level[static_cast<std::size_t>(row)];
                }
            }
            TailExactMatrixStats const level_stats =
                tail_exact_matrix_stats(a_level, nlev_dof);
            {
                std::ostringstream os;
                os << "diag_hall_level_harmonic_level_matrix: dof=" << level_stats.dof
                   << ", nnz=" << level_stats.nnz
                   << ", nnz_per_row_min=" << level_stats.nnz_row_min
                   << ", nnz_per_row_p50=" << level_stats.nnz_row_p50
                   << ", nnz_per_row_p95=" << level_stats.nnz_row_p95
                   << ", nnz_per_row_max=" << level_stats.nnz_row_max
                   << ", diag_margin_min=" << level_stats.diag_margin_min
                   << ", diag_margin_p01=" << level_stats.diag_margin_p01
                   << ", diag_margin_p05=" << level_stats.diag_margin_p05
                   << ", diag_margin_p50=" << level_stats.diag_margin_p50
                   << ", nan_inf_count=" << level_stats.nan_inf_count;
                emit(os.str());
            }

            int const boundary_width =
                amrex::max(0, hall_diag_level_harmonic_boundary_width);
            level_eb_near.assign(static_cast<std::size_t>(nlev_dof), 0);
            level_sliver_near.assign(static_cast<std::size_t>(nlev_dof), 0);
            level_regular.assign(static_cast<std::size_t>(nlev_dof), 0);
            protect_level.assign(static_cast<std::size_t>(nlev_dof), 0);
            Long eb_count = 0;
            Long sliver_count = 0;
            Long regular_count = 0;
            Long boundary_count = 0;
            for (Long idx = 0; idx < nlev_dof; ++idx) {
                auto const& node = level_nodes[static_cast<std::size_t>(idx)];
                bool const eb_near = is_eb_near_metric(node.i, node.j);
                bool const sliver_near = is_sliver_near_metric(node.i, node.j);
                bool const boundary_near =
                    node.i <= ndom.smallEnd(0) + boundary_width ||
                    node.i >= ndom.bigEnd(0) - boundary_width ||
                    node.j <= ndom.smallEnd(1) + boundary_width ||
                    node.j >= ndom.bigEnd(1) - boundary_width;
                level_eb_near[static_cast<std::size_t>(idx)] = eb_near ? 1 : 0;
                level_sliver_near[static_cast<std::size_t>(idx)] = sliver_near ? 1 : 0;
                level_regular[static_cast<std::size_t>(idx)] =
                    (!eb_near && !sliver_near) ? 1 : 0;
                if (eb_near) { ++eb_count; }
                if (sliver_near) { ++sliver_count; }
                if (!eb_near && !sliver_near) { ++regular_count; }
                if (boundary_near) { ++boundary_count; }
                bool const protected_node =
                    (hall_diag_level_harmonic_protect_eb != 0 && eb_near) ||
                    (hall_diag_level_harmonic_protect_sliver != 0 && sliver_near) ||
                    boundary_near;
                protect_level[static_cast<std::size_t>(idx)] =
                    protected_node ? 1 : 0;
                if (protected_node) {
                    f_dofs_level.push_back(idx);
                } else {
                    c_dofs_level.push_back(idx);
                }
            }
            Long const nf_level = static_cast<Long>(f_dofs_level.size());
            Long const nc_level = static_cast<Long>(c_dofs_level.size());
            {
                std::ostringstream os;
                os << "diag_hall_level_harmonic_split: total=" << nlev_dof
                   << ", protected_F=" << nf_level
                   << ", core_C=" << nc_level
                   << ", eb_near_count=" << eb_count
                   << ", sliver_near_count=" << sliver_count
                   << ", regular_count=" << regular_count
                   << ", boundary_near_count=" << boundary_count;
                emit(os.str());
            }
            if (nf_level <= 0 || nc_level <= 0) {
                level_ok = false;
                level_failure = "empty_F_or_C_split";
            }
        }

        Vector<Real> full_level_x(static_cast<std::size_t>(nlev_dof), Real(0.0));
        if (level_ok) {
            Long const nf_level = static_cast<Long>(f_dofs_level.size());
            Long const nc_level = static_cast<Long>(c_dofs_level.size());
            Vector<Real> aff_level(static_cast<std::size_t>(nf_level*nf_level), Real(0.0));
            for (Long i = 0; i < nf_level; ++i) {
                Long const oi = f_dofs_level[static_cast<std::size_t>(i)];
                for (Long j = 0; j < nf_level; ++j) {
                    Long const oj = f_dofs_level[static_cast<std::size_t>(j)];
                    aff_level[static_cast<std::size_t>(i*nf_level+j)] =
                        a_level[static_cast<std::size_t>(oi*nlev_dof+oj)];
                }
            }
            TailExactMatrixStats const aff_stats =
                tail_exact_matrix_stats(aff_level, nf_level);
            {
                std::ostringstream os;
                os << "diag_hall_level_harmonic_AFF: dof=" << aff_stats.dof
                   << ", nnz=" << aff_stats.nnz
                   << ", diag_margin_min=" << aff_stats.diag_margin_min
                   << ", diag_margin_p05=" << aff_stats.diag_margin_p05
                   << ", diag_margin_p50=" << aff_stats.diag_margin_p50
                   << ", nan_inf_count=" << aff_stats.nan_inf_count;
                emit(os.str());
            }
            TailDenseLUFactor const aff_factor = factor_dense_lu(aff_level, nf_level);
            if (!aff_factor.ok) {
                level_ok = false;
                level_failure = std::string("A_FF_factor_failed_") + aff_factor.failure;
            }

            Vector<Real> hmat_level;
            Vector<Real> g_level_full(static_cast<std::size_t>(nlev_dof), Real(0.0));
            Real max_aff_solve_rel = Real(0.0);
            if (level_ok) {
                hmat_level.assign(static_cast<std::size_t>(nf_level*nc_level), Real(0.0));
                for (Long c = 0; c < nc_level; ++c) {
                    Long const oc = c_dofs_level[static_cast<std::size_t>(c)];
                    Vector<Real> rhs_f(static_cast<std::size_t>(nf_level), Real(0.0));
                    for (Long i = 0; i < nf_level; ++i) {
                        Long const oi = f_dofs_level[static_cast<std::size_t>(i)];
                        rhs_f[static_cast<std::size_t>(i)] =
                            -a_level[static_cast<std::size_t>(oi*nlev_dof+oc)];
                    }
                    TailExactSolveResult hsolve =
                        solve_dense_lu_factored(aff_factor, aff_level, rhs_f);
                    max_aff_solve_rel = amrex::max(max_aff_solve_rel,
                                                   hsolve.relative_residual);
                    if (!hsolve.ok || hsolve.relative_residual >
                        amrex::max(hall_diag_tail_exact_tol, Real(1.e-10)))
                    {
                        level_ok = false;
                        level_failure = "A_FF_solve_failed_col_" +
                            std::to_string(c) + "_reason_" +
                            (hsolve.failure.empty() ? std::string("bad_residual")
                                                    : hsolve.failure) +
                            "_rel_" + std::to_string(hsolve.relative_residual);
                        break;
                    }
                    for (Long i = 0; i < nf_level; ++i) {
                        hmat_level[static_cast<std::size_t>(i*nc_level+c)] =
                            hsolve.x[static_cast<std::size_t>(i)];
                    }
                }
                {
                    std::ostringstream os;
                    os << "diag_hall_level_harmonic_AFF_solve: ok="
                       << static_cast<int>(level_ok)
                       << ", max_relative_residual=" << max_aff_solve_rel;
                    emit(os.str());
                }
            }

            if (level_ok && hall_diag_level_harmonic_particular != 0) {
                Vector<Real> rhs_f(static_cast<std::size_t>(nf_level), Real(0.0));
                for (Long i = 0; i < nf_level; ++i) {
                    Long const oi = f_dofs_level[static_cast<std::size_t>(i)];
                    rhs_f[static_cast<std::size_t>(i)] =
                        rhs_level[static_cast<std::size_t>(oi)];
                }
                TailExactSolveResult gsolve =
                    solve_dense_lu_factored(aff_factor, aff_level, rhs_f);
                {
                    std::ostringstream os;
                    os << "diag_hall_level_harmonic_particular: ok="
                       << static_cast<int>(gsolve.ok)
                       << ", residual_norm=" << gsolve.residual_norm
                       << ", relative_residual=" << gsolve.relative_residual
                       << ", failure_reason="
                       << (gsolve.failure.empty() ? "none" : gsolve.failure);
                    emit(os.str());
                }
                if (!gsolve.ok || gsolve.relative_residual >
                    amrex::max(hall_diag_tail_exact_tol, Real(1.e-10)))
                {
                    level_ok = false;
                    level_failure = "A_FF_particular_solve_failed_reason_" +
                        (gsolve.failure.empty() ? std::string("bad_residual")
                                                : gsolve.failure);
                } else {
                    for (Long i = 0; i < nf_level; ++i) {
                        Long const oi = f_dofs_level[static_cast<std::size_t>(i)];
                        g_level_full[static_cast<std::size_t>(oi)] =
                            gsolve.x[static_cast<std::size_t>(i)];
                    }
                }
            }

            Real p1_before = Real(0.0);
            Real p1_after = Real(0.0);
            Real p1_corr_max = Real(0.0);
            if (level_ok) {
                for (Long i = 0; i < nf_level; ++i) {
                    Real row_sum = Real(0.0);
                    for (Long c = 0; c < nc_level; ++c) {
                        row_sum += hmat_level[static_cast<std::size_t>(i*nc_level+c)];
                    }
                    p1_before += (row_sum-Real(1.0))*(row_sum-Real(1.0));
                    if (hall_diag_level_harmonic_normalize_p1 != 0) {
                        Real const corr = (Real(1.0)-row_sum) / Real(nc_level);
                        p1_corr_max = amrex::max(p1_corr_max, std::abs(corr));
                        for (Long c = 0; c < nc_level; ++c) {
                            hmat_level[static_cast<std::size_t>(i*nc_level+c)] += corr;
                        }
                    }
                    Real row_sum_after = Real(0.0);
                    for (Long c = 0; c < nc_level; ++c) {
                        row_sum_after += hmat_level[static_cast<std::size_t>(i*nc_level+c)];
                    }
                    p1_after += (row_sum_after-Real(1.0))*(row_sum_after-Real(1.0));
                }
                p1_before = std::sqrt(p1_before /
                    amrex::max(Real(1.0), Real(nlev_dof)));
                p1_after = std::sqrt(p1_after /
                    amrex::max(Real(1.0), Real(nlev_dof)));
                std::ostringstream os;
                os << "diag_hall_level_harmonic_P1: before_norm_rel=" << p1_before
                   << ", after_norm_rel=" << p1_after
                   << ", row_correction_max=" << p1_corr_max;
                emit(os.str());
            }

            Vector<Real> pmat_level;
            Vector<Real> smat_level;
            Vector<Real> rhs_h_level;
            if (level_ok) {
                pmat_level.assign(static_cast<std::size_t>(nlev_dof*nc_level), Real(0.0));
                for (Long c = 0; c < nc_level; ++c) {
                    Long const oc = c_dofs_level[static_cast<std::size_t>(c)];
                    pmat_level[static_cast<std::size_t>(oc*nc_level+c)] = Real(1.0);
                    for (Long i = 0; i < nf_level; ++i) {
                        Long const oi = f_dofs_level[static_cast<std::size_t>(i)];
                        pmat_level[static_cast<std::size_t>(oi*nc_level+c)] =
                            hmat_level[static_cast<std::size_t>(i*nc_level+c)];
                    }
                }
                Vector<Real> ap_level(static_cast<std::size_t>(nlev_dof*nc_level),
                                      Real(0.0));
                for (Long i = 0; i < nlev_dof; ++i) {
                    for (Long c = 0; c < nc_level; ++c) {
                        Real v = Real(0.0);
                        for (Long j = 0; j < nlev_dof; ++j) {
                            v += a_level[static_cast<std::size_t>(i*nlev_dof+j)] *
                                 pmat_level[static_cast<std::size_t>(j*nc_level+c)];
                        }
                        ap_level[static_cast<std::size_t>(i*nc_level+c)] = v;
                    }
                }
                Vector<Real> rhs_project_level = rhs_level;
                if (hall_diag_level_harmonic_particular != 0) {
                    for (Long i = 0; i < nlev_dof; ++i) {
                        Real ag = Real(0.0);
                        for (Long j = 0; j < nlev_dof; ++j) {
                            ag += a_level[static_cast<std::size_t>(i*nlev_dof+j)] *
                                  g_level_full[static_cast<std::size_t>(j)];
                        }
                        rhs_project_level[static_cast<std::size_t>(i)] -= ag;
                    }
                }
                smat_level.assign(static_cast<std::size_t>(nc_level*nc_level), Real(0.0));
                rhs_h_level.assign(static_cast<std::size_t>(nc_level), Real(0.0));
                for (Long c = 0; c < nc_level; ++c) {
                    for (Long i = 0; i < nlev_dof; ++i) {
                        rhs_h_level[static_cast<std::size_t>(c)] +=
                            pmat_level[static_cast<std::size_t>(i*nc_level+c)] *
                            rhs_project_level[static_cast<std::size_t>(i)];
                    }
                    for (Long d = 0; d < nc_level; ++d) {
                        Real v = Real(0.0);
                        for (Long i = 0; i < nlev_dof; ++i) {
                            v += pmat_level[static_cast<std::size_t>(i*nc_level+c)] *
                                 ap_level[static_cast<std::size_t>(i*nc_level+d)];
                        }
                        smat_level[static_cast<std::size_t>(c*nc_level+d)] = v;
                    }
                }

                {
                    struct CachedColumnFillResult {
                        Long unique_cols = 0;
                        Vector<Vector<Real> > y;
                        Vector<SparseRow> aff_rows;
                        Vector<SparseRow> afc_rows;
                        Vector<SparseRow> acf_rows;
                        Vector<SparseRow> acc_rows;
                    };
                    struct TouchedColumnRequest {
                        int block = 0;
                        Long row = 0;
                        Long col = 0;
                        Long original_row = 0;
                    };
                    struct TouchedColumnFillResult {
                        Long unique_cols = 0;
                        Long request_count = 0;
                        Vector<SparseRow> aff_rows;
                        Vector<SparseRow> afc_rows;
                        Vector<SparseRow> acf_rows;
                        Vector<SparseRow> acc_rows;
                    };
                    auto emit_row_pattern_summary =
                        [&] (char const* block_name, Vector<SparseRow> const& rows)
                    {
                        auto const s =
                            HarmonicSparseRowOps::patternSummary(rows);
                        std::ostringstream os;
                        os << "diag_hall_level_harmonic_sparse_pattern_stats: block="
                           << block_name
                           << ", rows=" << s.rows
                           << ", nnz=" << s.nnz
                           << ", empty_rows=" << s.empty_rows
                           << ", row_nnz_min=" << s.min_row_nnz
                           << ", row_nnz_p50=" << s.p50_row_nnz
                           << ", row_nnz_p95=" << s.p95_row_nnz
                           << ", row_nnz_max=" << s.max_row_nnz;
                        emit(os.str());
                    };
                    Vector<SparseRow> aff_rows(static_cast<std::size_t>(nf_level));
                    Vector<SparseRow> afc_rows(static_cast<std::size_t>(nf_level));
                    Vector<SparseRow> acf_rows(static_cast<std::size_t>(nc_level));
                    Vector<SparseRow> acc_rows(static_cast<std::size_t>(nc_level));
                    Vector<SparseRow> h_rows(static_cast<std::size_t>(nf_level));
                    Vector<SparseRow> h_cols(static_cast<std::size_t>(nc_level));
                    for (Long i = 0; i < nf_level; ++i) {
                        Long const oi = f_dofs_level[static_cast<std::size_t>(i)];
                        for (Long j = 0; j < nf_level; ++j) {
                            Long const oj = f_dofs_level[static_cast<std::size_t>(j)];
                            HarmonicSparseRowOps::addEntry(aff_rows, i, j,
                                      a_level[static_cast<std::size_t>(oi*nlev_dof+oj)]);
                        }
                        for (Long c = 0; c < nc_level; ++c) {
                            Long const oc = c_dofs_level[static_cast<std::size_t>(c)];
                            HarmonicSparseRowOps::addEntry(afc_rows, i, c,
                                      a_level[static_cast<std::size_t>(oi*nlev_dof+oc)]);
                            Real const hw =
                                hmat_level[static_cast<std::size_t>(i*nc_level+c)];
                            HarmonicSparseRowOps::addEntry(h_rows, i, c, hw);
                            HarmonicSparseRowOps::addEntry(h_cols, c, i, hw);
                        }
                    }
                    for (Long c = 0; c < nc_level; ++c) {
                        Long const oc = c_dofs_level[static_cast<std::size_t>(c)];
                        for (Long i = 0; i < nf_level; ++i) {
                            Long const oi = f_dofs_level[static_cast<std::size_t>(i)];
                            HarmonicSparseRowOps::addEntry(acf_rows, c, i,
                                      a_level[static_cast<std::size_t>(oc*nlev_dof+oi)]);
                        }
                        for (Long d = 0; d < nc_level; ++d) {
                            Long const od = c_dofs_level[static_cast<std::size_t>(d)];
                            HarmonicSparseRowOps::addEntry(acc_rows, c, d,
                                      a_level[static_cast<std::size_t>(oc*nlev_dof+od)]);
                        }
                    }

                    auto apply_sparse_schur = [&] (Vector<Real> const& xc_in) {
                        return HarmonicLocalStencilCache::applySFromRows(
                            aff_rows, afc_rows, acf_rows, acc_rows,
                            h_rows, h_cols, xc_in);
                    };

                    Real h_res2 = Real(0.0);
                    Real h_ref2 = Real(0.0);
                    Vector<Real> hcol(static_cast<std::size_t>(nf_level), Real(0.0));
                    for (Long c = 0; c < nc_level; ++c) {
                        std::fill(hcol.begin(), hcol.end(), Real(0.0));
                        for (auto const& iw : h_cols[static_cast<std::size_t>(c)]) {
                            hcol[static_cast<std::size_t>(iw.first)] = iw.second;
                        }
                        Vector<Real> affh = HarmonicSparseRowOps::applyRows(aff_rows, hcol);
                        for (Long i = 0; i < nf_level; ++i) {
                            Long const oi = f_dofs_level[static_cast<std::size_t>(i)];
                            Long const oc = c_dofs_level[static_cast<std::size_t>(c)];
                            Real const afc =
                                a_level[static_cast<std::size_t>(oi*nlev_dof+oc)];
                            Real const r = affh[static_cast<std::size_t>(i)] + afc;
                            h_res2 += r*r;
                            h_ref2 += afc*afc;
                        }
                    }

                    Vector<Real> gf(static_cast<std::size_t>(nf_level), Real(0.0));
                    Vector<Real> rhsf(static_cast<std::size_t>(nf_level), Real(0.0));
                    for (Long i = 0; i < nf_level; ++i) {
                        Long const oi = f_dofs_level[static_cast<std::size_t>(i)];
                        gf[static_cast<std::size_t>(i)] =
                            g_level_full[static_cast<std::size_t>(oi)];
                        rhsf[static_cast<std::size_t>(i)] =
                            rhs_level[static_cast<std::size_t>(oi)];
                    }
                    Vector<Real> affg = HarmonicSparseRowOps::applyRows(aff_rows, gf);
                    Real g_res2 = Real(0.0);
                    Real g_ref2 = Real(0.0);
                    for (Long i = 0; i < nf_level; ++i) {
                        Real const r = affg[static_cast<std::size_t>(i)] -
                            (hall_diag_level_harmonic_particular != 0
                             ? rhsf[static_cast<std::size_t>(i)] : Real(0.0));
                        g_res2 += r*r;
                        g_ref2 += rhsf[static_cast<std::size_t>(i)] *
                                  rhsf[static_cast<std::size_t>(i)];
                    }

                    Vector<Real> rhs_sparse =
                        HarmonicLocalStencilCache::makeRhsFromRows(
                            aff_rows, acf_rows, gf, rhsf, rhs_level,
                            c_dofs_level, h_cols,
                            hall_diag_level_harmonic_particular != 0);

                    Vector<Real> x_probe(static_cast<std::size_t>(nc_level), Real(0.0));
                    for (Long c = 0; c < nc_level; ++c) {
                        x_probe[static_cast<std::size_t>(c)] =
                            std::sin(Real(0.37)*Real(c+1)) +
                            Real(0.25)*std::cos(Real(0.13)*Real(c+1));
                    }
                    Vector<Real> s_sparse = apply_sparse_schur(x_probe);
                    Vector<Real> s_dense(static_cast<std::size_t>(nc_level), Real(0.0));
                    for (Long c = 0; c < nc_level; ++c) {
                        for (Long d = 0; d < nc_level; ++d) {
                            s_dense[static_cast<std::size_t>(c)] +=
                                smat_level[static_cast<std::size_t>(c*nc_level+d)] *
                                x_probe[static_cast<std::size_t>(d)];
                        }
                    }
                    std::ostringstream os;
                    os << "diag_hall_level_harmonic_sparse_block_stats: aff_nnz="
                       << HarmonicSparseRowOps::countNnz(aff_rows)
                       << ", afc_nnz=" << HarmonicSparseRowOps::countNnz(afc_rows)
                       << ", acf_nnz=" << HarmonicSparseRowOps::countNnz(acf_rows)
                       << ", acc_nnz=" << HarmonicSparseRowOps::countNnz(acc_rows)
                       << ", h_nnz=" << HarmonicSparseRowOps::countNnz(h_rows)
                       << ", h_density="
                       << Real(HarmonicSparseRowOps::countNnz(h_rows)) /
                          amrex::max(Real(1.0), Real(nf_level)*Real(nc_level));
                    emit(os.str());
                    emit_row_pattern_summary("AFF", aff_rows);
                    emit_row_pattern_summary("AFC", afc_rows);
                    emit_row_pattern_summary("ACF", acf_rows);
                    emit_row_pattern_summary("ACC", acc_rows);
                    emit_row_pattern_summary("H", h_rows);

                    auto build_coordinate_5pt_pattern =
                        [&] (Vector<Long> const& row_dofs, Vector<Long> const& col_dofs)
                    {
                        Vector<SparseRow> rows(row_dofs.size());
                        for (Long lr = 0; lr < static_cast<Long>(row_dofs.size()); ++lr) {
                            auto const& rn =
                                level_nodes[static_cast<std::size_t>(
                                    row_dofs[static_cast<std::size_t>(lr)])];
                            for (Long lc = 0; lc < static_cast<Long>(col_dofs.size()); ++lc) {
                                auto const& cn =
                                    level_nodes[static_cast<std::size_t>(
                                        col_dofs[static_cast<std::size_t>(lc)])];
                                int const di = std::abs(rn.i - cn.i);
                                int const dj = std::abs(rn.j - cn.j);
                                if (di + dj <= 1) {
                                    HarmonicSparseRowOps::addEntry(rows, lr, lc, Real(1.0));
                                }
                            }
                        }
                        return rows;
                    };
                    Vector<SparseRow> aff_rows_coord =
                        build_coordinate_5pt_pattern(f_dofs_level, f_dofs_level);
                    Vector<SparseRow> afc_rows_coord =
                        build_coordinate_5pt_pattern(f_dofs_level, c_dofs_level);
                    Vector<SparseRow> acf_rows_coord =
                        build_coordinate_5pt_pattern(c_dofs_level, f_dofs_level);
                    Vector<SparseRow> acc_rows_coord =
                        build_coordinate_5pt_pattern(c_dofs_level, c_dofs_level);
                    emit_row_pattern_summary("AFF_coordinate_5pt", aff_rows_coord);
                    emit_row_pattern_summary("AFC_coordinate_5pt", afc_rows_coord);
                    emit_row_pattern_summary("ACF_coordinate_5pt", acf_rows_coord);
                    emit_row_pattern_summary("ACC_coordinate_5pt", acc_rows_coord);
                    {
                        auto const aff_diff =
                            HarmonicSparseRowOps::patternExtraMissingCount(aff_rows_coord, aff_rows);
                        auto const afc_diff =
                            HarmonicSparseRowOps::patternExtraMissingCount(afc_rows_coord, afc_rows);
                        auto const acf_diff =
                            HarmonicSparseRowOps::patternExtraMissingCount(acf_rows_coord, acf_rows);
                        auto const acc_diff =
                            HarmonicSparseRowOps::patternExtraMissingCount(acc_rows_coord, acc_rows);
                        std::ostringstream osc;
                        osc << "diag_hall_level_harmonic_coordinate_5pt_pattern_check: "
                            << "aff_row_mismatch="
                            << HarmonicSparseRowOps::patternMismatchCount(aff_rows_coord, aff_rows)
                            << ", afc_row_mismatch="
                            << HarmonicSparseRowOps::patternMismatchCount(afc_rows_coord, afc_rows)
                            << ", acf_row_mismatch="
                            << HarmonicSparseRowOps::patternMismatchCount(acf_rows_coord, acf_rows)
                            << ", acc_row_mismatch="
                            << HarmonicSparseRowOps::patternMismatchCount(acc_rows_coord, acc_rows)
                            << ", aff_extra=" << aff_diff.first
                            << ", aff_missing=" << aff_diff.second
                            << ", afc_extra=" << afc_diff.first
                            << ", afc_missing=" << afc_diff.second
                            << ", acf_extra=" << acf_diff.first
                            << ", acf_missing=" << acf_diff.second
                            << ", acc_extra=" << acc_diff.first
                            << ", acc_missing=" << acc_diff.second;
                        emit(osc.str());
                    }
                    auto emit_pattern_delta_examples =
                        [&] (char const* block_name,
                             Vector<SparseRow> const& candidate_rows,
                             Vector<SparseRow> const& reference_rows,
                             Vector<Long> const& row_dofs,
                             Vector<Long> const& col_dofs,
                             bool emit_expand_support)
                    {
                        int emitted = 0;
                        int constexpr max_emit = 8;
                        for (Long lr = 0;
                             lr < static_cast<Long>(candidate_rows.size()) &&
                             emitted < max_emit; ++lr)
                        {
                            SparseRow const& xr =
                                candidate_rows[static_cast<std::size_t>(lr)];
                            SparseRow const& yr =
                                reference_rows[static_cast<std::size_t>(lr)];
                            Long ix = 0;
                            Long iy = 0;
                            while ((ix < static_cast<Long>(xr.size()) ||
                                    iy < static_cast<Long>(yr.size())) &&
                                   emitted < max_emit)
                            {
                                bool const take_extra =
                                    iy >= static_cast<Long>(yr.size()) ||
                                    (ix < static_cast<Long>(xr.size()) &&
                                     xr[static_cast<std::size_t>(ix)].first <
                                     yr[static_cast<std::size_t>(iy)].first);
                                bool const take_missing =
                                    !take_extra &&
                                    (ix >= static_cast<Long>(xr.size()) ||
                                     yr[static_cast<std::size_t>(iy)].first <
                                     xr[static_cast<std::size_t>(ix)].first);
                                if (!take_extra && !take_missing) {
                                    ++ix;
                                    ++iy;
                                    continue;
                                }

                                Long const lc = take_extra
                                    ? xr[static_cast<std::size_t>(ix)].first
                                    : yr[static_cast<std::size_t>(iy)].first;
                                Real const val = take_extra
                                    ? xr[static_cast<std::size_t>(ix)].second
                                    : yr[static_cast<std::size_t>(iy)].second;
                                auto const& rn =
                                    level_nodes[static_cast<std::size_t>(
                                        row_dofs[static_cast<std::size_t>(lr)])];
                                auto const& cn =
                                    level_nodes[static_cast<std::size_t>(
                                        col_dofs[static_cast<std::size_t>(lc)])];
                                std::ostringstream osd;
                                osd << "diag_hall_level_harmonic_coordinate_5pt_pattern_delta: "
                                    << "block=" << block_name
                                    << ", kind=" << (take_extra ? "extra" : "missing")
                                    << ", row=" << lr
                                    << ", col=" << lc
                                    << ", row_i=" << rn.i
                                    << ", row_j=" << rn.j
                                    << ", col_i=" << cn.i
                                    << ", col_j=" << cn.j
                                    << ", di=" << std::abs(rn.i-cn.i)
                                    << ", dj=" << std::abs(rn.j-cn.j)
                                    << ", reference_or_candidate_value=" << val;
                                emit(osd.str());
                                if (take_missing && emit_expand_support &&
                                    level_is_aggregated)
                                {
                                    MultiFab eff_basis(tail_ba, tail_dm, 1, 4,
                                                       MFInfo().SetArena(The_Managed_Arena()));
                                    MultiFab expanded_basis(tail_ba, tail_dm, 1, 4,
                                                           MFInfo().SetArena(The_Managed_Arena()));
                                    eff_basis.setVal(Real(0.0));
                                    expanded_basis.setVal(Real(0.0));
                                    set_node_all_copies(eff_basis, cn, Real(1.0));
                                    eff_basis.FillBoundary(linop.Geom(0, mglev).periodicity());
                                    linop.expandAggregatedLevel(
                                        0, mglev, expanded_basis, eff_basis);
                                    Gpu::streamSynchronize();
                                    int support_emitted = 0;
                                    int constexpr max_support_emit = 12;
                                    int const ilo_s = amrex::max(
                                        ndom.smallEnd(0), amrex::min(rn.i, cn.i)-2);
                                    int const ihi_s = amrex::min(
                                        ndom.bigEnd(0), amrex::max(rn.i, cn.i)+2);
                                    int const jlo_s = amrex::max(
                                        ndom.smallEnd(1), amrex::min(rn.j, cn.j)-2);
                                    int const jhi_s = amrex::min(
                                        ndom.bigEnd(1), amrex::max(rn.j, cn.j)+2);
                                    for (int sj = jlo_s;
                                         sj <= jhi_s && support_emitted < max_support_emit;
                                         ++sj)
                                    {
                                        for (int si = ilo_s;
                                             si <= ihi_s &&
                                             support_emitted < max_support_emit;
                                             ++si)
                                        {
                                            TailExactNode const sn{si, sj, 0};
                                            Real sv = local_owned_value(expanded_basis, sn);
                                            ParallelDescriptor::ReduceRealSum(sv);
                                            if (std::abs(sv) <= Real(0.5)) { continue; }
                                            std::ostringstream oss;
                                            oss << "diag_hall_level_harmonic_coordinate_5pt_expand_support: "
                                                << "block=" << block_name
                                                << ", row=" << lr
                                                << ", col=" << lc
                                                << ", support_i=" << si
                                                << ", support_j=" << sj
                                                << ", value=" << sv;
                                            emit(oss.str());
                                            ++support_emitted;
                                        }
                                    }
                                }
                                ++emitted;
                                if (take_extra) {
                                    ++ix;
                                } else {
                                    ++iy;
                                }
                            }
                        }
                    };
                    emit_pattern_delta_examples("AFF", aff_rows_coord, aff_rows,
                                                f_dofs_level, f_dofs_level, true);
                    emit_pattern_delta_examples("AFC", afc_rows_coord, afc_rows,
                                                f_dofs_level, c_dofs_level, false);
                    emit_pattern_delta_examples("ACF", acf_rows_coord, acf_rows,
                                                c_dofs_level, f_dofs_level, false);
                    emit_pattern_delta_examples("ACC", acc_rows_coord, acc_rows,
                                                c_dofs_level, c_dofs_level, false);

                    if (hall_diag_level_harmonic_construct_blocks != 0) {
                        Vector<TailExactNode> all_domain_nodes;
                        all_domain_nodes.reserve(
                            static_cast<std::size_t>(ndom.numPts()));
                        for (int jj = ndom.smallEnd(1); jj <= ndom.bigEnd(1); ++jj) {
                            for (int ii = ndom.smallEnd(0); ii <= ndom.bigEnd(0); ++ii) {
                                all_domain_nodes.push_back(TailExactNode{ii,jj,0});
                            }
                        }
                        int const nx_nodes = ndom.length(0);
                        auto domain_node_index = [&] (int ii, int jj) {
                            return (ii - ndom.smallEnd(0)) +
                                nx_nodes * (jj - ndom.smallEnd(1));
                        };

                        Vector<Vector<TailExactNode> > expanded_supports(
                            static_cast<std::size_t>(nlev_dof));
                        MultiFab eff_basis(tail_ba, tail_dm, 1, 4,
                                           MFInfo().SetArena(The_Managed_Arena()));
                        MultiFab expanded_basis(tail_ba, tail_dm, 1, 4,
                                               MFInfo().SetArena(The_Managed_Arena()));
                        Vector<Real> flags(all_domain_nodes.size(), Real(0.0));
                        Real const expanded_t0 = amrex::second();
                        for (Long od = 0; od < nlev_dof; ++od) {
                            std::fill(flags.begin(), flags.end(), Real(0.0));
                            if (level_is_aggregated) {
                                eff_basis.setVal(Real(0.0));
                                expanded_basis.setVal(Real(0.0));
                                set_node_all_copies(
                                    eff_basis,
                                    level_nodes[static_cast<std::size_t>(od)],
                                    Real(1.0));
                                eff_basis.FillBoundary(linop.Geom(0, mglev).periodicity());
                                linop.expandAggregatedLevel(
                                    0, mglev, expanded_basis, eff_basis);
                                Gpu::streamSynchronize();
                            } else {
                                expanded_basis.setVal(Real(0.0));
                                set_node_all_copies(
                                    expanded_basis,
                                    level_nodes[static_cast<std::size_t>(od)],
                                    Real(1.0));
                                Gpu::streamSynchronize();
                            }
                            for (MFIter mfi(expanded_basis); mfi.isValid(); ++mfi) {
                                Box const& bx = mfi.validbox();
                                auto const& xa = expanded_basis.const_array(mfi);
                                auto const& oa = owner.const_array(mfi);
                                for (int jj = bx.smallEnd(1); jj <= bx.bigEnd(1); ++jj) {
                                    for (int ii = bx.smallEnd(0); ii <= bx.bigEnd(0); ++ii) {
                                        if (oa(ii,jj,0) == 0 ||
                                            std::abs(xa(ii,jj,0)) <= Real(0.5))
                                        {
                                            continue;
                                        }
                                        flags[static_cast<std::size_t>(
                                            domain_node_index(ii,jj))] = Real(1.0);
                                    }
                                }
                            }
                            ParallelDescriptor::ReduceRealSum(
                                flags.data(), static_cast<int>(flags.size()));
                            auto& support =
                                expanded_supports[static_cast<std::size_t>(od)];
                            for (Long n = 0;
                                 n < static_cast<Long>(all_domain_nodes.size()); ++n)
                            {
                                if (flags[static_cast<std::size_t>(n)] > Real(0.5)) {
                                    support.push_back(
                                        all_domain_nodes[static_cast<std::size_t>(n)]);
                                }
                            }
                        }
                        Real const expanded_time = amrex::second() - expanded_t0;
                        Long support_total = 0;
                        Long support_max = 0;
                        for (auto const& s : expanded_supports) {
                            Long const ns = static_cast<Long>(s.size());
                            support_total += ns;
                            support_max = amrex::max(support_max, ns);
                        }
                        {
                            std::ostringstream ose;
                            ose << "diag_hall_level_harmonic_expanded_support_stats: seconds="
                                << expanded_time
                                << ", dof=" << nlev_dof
                                << ", support_total=" << support_total
                                << ", support_max=" << support_max;
                            emit(ose.str());
                        }

                        auto support_extra_missing_count =
                            [&] (Vector<Vector<TailExactNode> > const& candidate,
                                 Vector<Vector<TailExactNode> > const& reference)
                        {
                            Long extra = 0;
                            Long missing = 0;
                            for (Long od = 0; od < nlev_dof; ++od) {
                                auto const& xs = candidate[static_cast<std::size_t>(od)];
                                auto const& ys = reference[static_cast<std::size_t>(od)];
                                Long ix = 0;
                                Long iy = 0;
                                while (ix < static_cast<Long>(xs.size()) ||
                                       iy < static_cast<Long>(ys.size()))
                                {
                                    auto node_key = [&] (TailExactNode const& n) {
                                        return domain_node_index(n.i, n.j);
                                    };
                                    if (iy >= static_cast<Long>(ys.size()) ||
                                        (ix < static_cast<Long>(xs.size()) &&
                                         node_key(xs[static_cast<std::size_t>(ix)]) <
                                         node_key(ys[static_cast<std::size_t>(iy)])))
                                    {
                                        ++extra;
                                        ++ix;
                                    } else if (ix >= static_cast<Long>(xs.size()) ||
                                               node_key(ys[static_cast<std::size_t>(iy)]) <
                                               node_key(xs[static_cast<std::size_t>(ix)]))
                                    {
                                        ++missing;
                                        ++iy;
                                    } else {
                                        ++ix;
                                        ++iy;
                                    }
                                }
                            }
                            return std::make_pair(extra, missing);
                        };

                        auto build_support_5pt_pattern =
                            [&] (Vector<Vector<TailExactNode> > const& supports,
                                 Vector<Long> const& row_dofs,
                                 Vector<Long> const& col_dofs)
                        {
                            Vector<SparseRow> rows(row_dofs.size());
                            for (Long lr = 0;
                                 lr < static_cast<Long>(row_dofs.size()); ++lr)
                            {
                                auto const& rs =
                                    supports[static_cast<std::size_t>(
                                        row_dofs[static_cast<std::size_t>(lr)])];
                                for (Long lc = 0;
                                     lc < static_cast<Long>(col_dofs.size()); ++lc)
                                {
                                    auto const& cs =
                                        supports[static_cast<std::size_t>(
                                            col_dofs[static_cast<std::size_t>(lc)])];
                                    bool adjacent = false;
                                    for (auto const& rn : rs) {
                                        for (auto const& cn : cs) {
                                            int const di = std::abs(rn.i - cn.i);
                                            int const dj = std::abs(rn.j - cn.j);
                                            if (di + dj <= 1) {
                                                adjacent = true;
                                                break;
                                            }
                                        }
                                        if (adjacent) { break; }
                                    }
                                    if (adjacent) {
                                        HarmonicSparseRowOps::addEntry(rows, lr, lc, Real(1.0));
                                    }
                                }
                            }
                            return rows;
                        };

                        Vector<SparseRow> aff_rows_exp =
                            build_support_5pt_pattern(
                                expanded_supports, f_dofs_level, f_dofs_level);
                        Vector<SparseRow> afc_rows_exp =
                            build_support_5pt_pattern(
                                expanded_supports, f_dofs_level, c_dofs_level);
                        Vector<SparseRow> acf_rows_exp =
                            build_support_5pt_pattern(
                                expanded_supports, c_dofs_level, f_dofs_level);
                        Vector<SparseRow> acc_rows_exp =
                            build_support_5pt_pattern(
                                expanded_supports, c_dofs_level, c_dofs_level);
                        emit_row_pattern_summary("AFF_expanded_5pt", aff_rows_exp);
                        emit_row_pattern_summary("AFC_expanded_5pt", afc_rows_exp);
                        emit_row_pattern_summary("ACF_expanded_5pt", acf_rows_exp);
                        emit_row_pattern_summary("ACC_expanded_5pt", acc_rows_exp);
                        auto const aff_exp_diff =
                            HarmonicSparseRowOps::patternExtraMissingCount(aff_rows_exp, aff_rows);
                        auto const afc_exp_diff =
                            HarmonicSparseRowOps::patternExtraMissingCount(afc_rows_exp, afc_rows);
                        auto const acf_exp_diff =
                            HarmonicSparseRowOps::patternExtraMissingCount(acf_rows_exp, acf_rows);
                        auto const acc_exp_diff =
                            HarmonicSparseRowOps::patternExtraMissingCount(acc_rows_exp, acc_rows);
                        {
                            std::ostringstream ose;
                            ose << "diag_hall_level_harmonic_expanded_5pt_pattern_check: "
                                << "aff_row_mismatch="
                                << HarmonicSparseRowOps::patternMismatchCount(aff_rows_exp, aff_rows)
                                << ", afc_row_mismatch="
                                << HarmonicSparseRowOps::patternMismatchCount(afc_rows_exp, afc_rows)
                                << ", acf_row_mismatch="
                                << HarmonicSparseRowOps::patternMismatchCount(acf_rows_exp, acf_rows)
                                << ", acc_row_mismatch="
                                << HarmonicSparseRowOps::patternMismatchCount(acc_rows_exp, acc_rows)
                                << ", aff_extra=" << aff_exp_diff.first
                                << ", aff_missing=" << aff_exp_diff.second
                                << ", afc_extra=" << afc_exp_diff.first
                                << ", afc_missing=" << afc_exp_diff.second
                                << ", acf_extra=" << acf_exp_diff.first
                                << ", acf_missing=" << acf_exp_diff.second
                                << ", acc_extra=" << acc_exp_diff.first
                                << ", acc_missing=" << acc_exp_diff.second;
                            emit(ose.str());
                        }

                        Vector<Vector<TailExactNode> > direct_supports(
                            static_cast<std::size_t>(nlev_dof));
                        Real const direct_t0 = amrex::second();
                        Vector<Real> direct_flags(
                            static_cast<std::size_t>(nlev_dof) *
                            all_domain_nodes.size(), Real(0.0));
                        auto find_level_dof = [&] (int mi, int mj) -> Long {
                            for (Long od = 0; od < nlev_dof; ++od) {
                                auto const& node =
                                    level_nodes[static_cast<std::size_t>(od)];
                                if (node.i == mi && node.j == mj) {
                                    return od;
                                }
                            }
                            return Long(-1);
                        };
                        if (level_is_aggregated) {
                            iMultiFab const* cls_src =
                                linop.diagnosticGetEBFVMAggregationClass(0, mglev);
                            iMultiFab const* master_src =
                                linop.diagnosticGetEBFVMAggregationMaster(0, mglev);
                            if (cls_src == nullptr || master_src == nullptr) {
                                emit("diag_hall_level_harmonic_direct_support_skip: missing_aggregation_metadata");
                            } else {
                                auto cls_aligned = std::make_unique<iMultiFab>(
                                    tail_ba, tail_dm, 1, 1,
                                    MFInfo().SetArena(The_Managed_Arena()));
                                auto master_aligned = std::make_unique<iMultiFab>(
                                    tail_ba, tail_dm, 3, 1,
                                    MFInfo().SetArena(The_Managed_Arena()));
                                cls_aligned->setVal(-1);
                                master_aligned->setVal(0);
                                cls_aligned->ParallelCopy(
                                    *cls_src, 0, 0, 1, IntVect(1), IntVect(1),
                                    linop.Geom(0, mglev).periodicity());
                                master_aligned->ParallelCopy(
                                    *master_src, 0, 0, 3, IntVect(1), IntVect(1),
                                    linop.Geom(0, mglev).periodicity());
                                iMultiFab const* cls_mf = cls_aligned.get();
                                iMultiFab const* master_mf = master_aligned.get();
                                Gpu::streamSynchronize();
                                for (MFIter mfi(owner); mfi.isValid(); ++mfi) {
                                    Box const& bx = mfi.validbox();
                                    auto const& oa = owner.const_array(mfi);
                                    auto const& cls = cls_mf->const_array(mfi);
                                    auto const& master = master_mf->const_array(mfi);
                                    for (int jj = bx.smallEnd(1);
                                         jj <= bx.bigEnd(1); ++jj)
                                    {
                                        for (int ii = bx.smallEnd(0);
                                             ii <= bx.bigEnd(0); ++ii)
                                        {
                                            if (oa(ii,jj,0) == 0) { continue; }
                                            int const c = cls(ii,jj,0);
                                            Long od = Long(-1);
                                            if (c == 0) {
                                                od = find_level_dof(ii, jj);
                                            } else if (c == 1 &&
                                                       master(ii,jj,0,2) != 0)
                                            {
                                                od = find_level_dof(
                                                    ii + master(ii,jj,0,0),
                                                    jj + master(ii,jj,0,1));
                                            }
                                            if (od < 0) { continue; }
                                            Long const nid = domain_node_index(ii, jj);
                                            direct_flags[
                                                static_cast<std::size_t>(
                                                    od * static_cast<Long>(
                                                        all_domain_nodes.size()) + nid)] =
                                                Real(1.0);
                                        }
                                    }
                                }
                            }
                        } else {
                            for (Long od = 0; od < nlev_dof; ++od) {
                                auto const& node =
                                    level_nodes[static_cast<std::size_t>(od)];
                                Long const nid = domain_node_index(node.i, node.j);
                                direct_flags[
                                    static_cast<std::size_t>(
                                        od * static_cast<Long>(
                                            all_domain_nodes.size()) + nid)] =
                                    Real(1.0);
                            }
                        }
                        ParallelDescriptor::ReduceRealSum(
                            direct_flags.data(),
                            static_cast<int>(direct_flags.size()));
                        for (Long od = 0; od < nlev_dof; ++od) {
                            auto& support =
                                direct_supports[static_cast<std::size_t>(od)];
                            for (Long n = 0;
                                 n < static_cast<Long>(all_domain_nodes.size()); ++n)
                            {
                                if (direct_flags[
                                        static_cast<std::size_t>(
                                            od * static_cast<Long>(
                                                all_domain_nodes.size()) + n)] >
                                    Real(0.5))
                                {
                                    support.push_back(
                                        all_domain_nodes[static_cast<std::size_t>(n)]);
                                }
                            }
                        }
                        Real const direct_time = amrex::second() - direct_t0;
                        Long direct_support_total = 0;
                        Long direct_support_max = 0;
                        for (auto const& s : direct_supports) {
                            Long const ns = static_cast<Long>(s.size());
                            direct_support_total += ns;
                            direct_support_max = amrex::max(direct_support_max, ns);
                        }
                        auto const direct_support_diff =
                            support_extra_missing_count(
                                direct_supports, expanded_supports);
                        {
                            std::ostringstream osd;
                            osd << "diag_hall_level_harmonic_direct_support_stats: seconds="
                                << direct_time
                                << ", dof=" << nlev_dof
                                << ", support_total=" << direct_support_total
                                << ", support_max=" << direct_support_max
                                << ", support_extra_vs_expand="
                                << direct_support_diff.first
                                << ", support_missing_vs_expand="
                                << direct_support_diff.second;
                            emit(osd.str());
                        }
                        Vector<SparseRow> aff_rows_direct =
                            build_support_5pt_pattern(
                                direct_supports, f_dofs_level, f_dofs_level);
                        Vector<SparseRow> afc_rows_direct =
                            build_support_5pt_pattern(
                                direct_supports, f_dofs_level, c_dofs_level);
                        Vector<SparseRow> acf_rows_direct =
                            build_support_5pt_pattern(
                                direct_supports, c_dofs_level, f_dofs_level);
                        Vector<SparseRow> acc_rows_direct =
                            build_support_5pt_pattern(
                                direct_supports, c_dofs_level, c_dofs_level);
                        emit_row_pattern_summary("AFF_direct_support_5pt", aff_rows_direct);
                        emit_row_pattern_summary("AFC_direct_support_5pt", afc_rows_direct);
                        emit_row_pattern_summary("ACF_direct_support_5pt", acf_rows_direct);
                        emit_row_pattern_summary("ACC_direct_support_5pt", acc_rows_direct);
                        auto const aff_direct_diff =
                            HarmonicSparseRowOps::patternExtraMissingCount(aff_rows_direct, aff_rows);
                        auto const afc_direct_diff =
                            HarmonicSparseRowOps::patternExtraMissingCount(afc_rows_direct, afc_rows);
                        auto const acf_direct_diff =
                            HarmonicSparseRowOps::patternExtraMissingCount(acf_rows_direct, acf_rows);
                        auto const acc_direct_diff =
                            HarmonicSparseRowOps::patternExtraMissingCount(acc_rows_direct, acc_rows);
                        {
                            std::ostringstream osd;
                            osd << "diag_hall_level_harmonic_direct_support_5pt_pattern_check: "
                                << "aff_row_mismatch="
                                << HarmonicSparseRowOps::patternMismatchCount(aff_rows_direct, aff_rows)
                                << ", afc_row_mismatch="
                                << HarmonicSparseRowOps::patternMismatchCount(afc_rows_direct, afc_rows)
                                << ", acf_row_mismatch="
                                << HarmonicSparseRowOps::patternMismatchCount(acf_rows_direct, acf_rows)
                                << ", acc_row_mismatch="
                                << HarmonicSparseRowOps::patternMismatchCount(acc_rows_direct, acc_rows)
                                << ", aff_extra=" << aff_direct_diff.first
                                << ", aff_missing=" << aff_direct_diff.second
                                << ", afc_extra=" << afc_direct_diff.first
                                << ", afc_missing=" << afc_direct_diff.second
                                << ", acf_extra=" << acf_direct_diff.first
                                << ", acf_missing=" << acf_direct_diff.second
                                << ", acc_extra=" << acc_direct_diff.first
                                << ", acc_missing=" << acc_direct_diff.second;
                            emit(osd.str());
                        }
                    } else {
                        emit("diag_hall_level_harmonic_expanded_5pt_pattern_skip: construct_blocks=0");
                    }
                    std::ostringstream os2;
                    os2 << "diag_hall_level_harmonic_sparse_block_check: h_residual_rel="
                        << std::sqrt(amrex::max(Real(0.0), h_res2)) /
                           amrex::max(Real(1.e-300),
                                      std::sqrt(amrex::max(Real(0.0), h_ref2)))
                        << ", g_residual_rel="
                        << std::sqrt(amrex::max(Real(0.0), g_res2)) /
                           amrex::max(Real(1.e-300),
                                      std::sqrt(amrex::max(Real(0.0), g_ref2)))
                        << ", rhs_rel_diff=" << HarmonicSparseRowOps::relVecDiff(rhs_sparse, rhs_h_level)
                        << ", sx_rel_diff=" << HarmonicSparseRowOps::relVecDiff(s_sparse, s_dense)
                        << ", rhs_sparse_norm=" << HarmonicSparseRowOps::denseNorm(rhs_sparse)
                        << ", sx_sparse_norm=" << HarmonicSparseRowOps::denseNorm(s_sparse);
                    emit(os2.str());

                    if (hall_diag_level_harmonic_construct_blocks != 0) {
                        Real const construct_t0 = amrex::second();
                        MultiFab xb(tail_ba, tail_dm, 1, 4,
                                    MFInfo().SetArena(The_Managed_Arena()));
                        MultiFab yb(tail_ba, tail_dm, 1, 0,
                                    MFInfo().SetArena(The_Managed_Arena()));
                        auto construct_block_rows =
                            [&] (Vector<Long> const& row_dofs, Vector<Long> const& col_dofs)
                        {
                            Vector<SparseRow> rows(row_dofs.size());
                            Vector<Real> vals(row_dofs.size(), Real(0.0));
                            for (Long lc = 0; lc < static_cast<Long>(col_dofs.size()); ++lc) {
                                Long const oc = col_dofs[static_cast<std::size_t>(lc)];
                                xb.setVal(Real(0.0));
                                set_node_all_copies(
                                    xb, level_nodes[static_cast<std::size_t>(oc)], Real(1.0));
                                xb.FillBoundary(linop.Geom(0, mglev).periodicity());
                                yb.setVal(Real(0.0));
                                if (level_is_aggregated) {
                                    linop.FapplyAggregatedLevel(0, mglev, yb, xb);
                                } else {
                                    linop.FapplyFull(0, mglev, yb, xb);
                                }
                                Gpu::streamSynchronize();
                                std::fill(vals.begin(), vals.end(), Real(0.0));
                                for (Long lr = 0; lr < static_cast<Long>(row_dofs.size()); ++lr) {
                                    Long const orow = row_dofs[static_cast<std::size_t>(lr)];
                                    vals[static_cast<std::size_t>(lr)] =
                                        local_owned_value(
                                            yb, level_nodes[static_cast<std::size_t>(orow)]);
                                }
                                ParallelDescriptor::ReduceRealSum(
                                    vals.data(), static_cast<int>(vals.size()));
                                for (Long lr = 0; lr < static_cast<Long>(row_dofs.size()); ++lr) {
                                    HarmonicSparseRowOps::addEntry(rows, lr, lc, vals[static_cast<std::size_t>(lr)]);
                                }
                            }
                            return rows;
                        };

                        Vector<SparseRow> aff_rows_constructed =
                            construct_block_rows(f_dofs_level, f_dofs_level);
                        Vector<SparseRow> afc_rows_constructed =
                            construct_block_rows(f_dofs_level, c_dofs_level);
                        Vector<SparseRow> acf_rows_constructed =
                            construct_block_rows(c_dofs_level, f_dofs_level);
                        Vector<SparseRow> acc_rows_constructed =
                            construct_block_rows(c_dofs_level, c_dofs_level);
                        Real const construct_time = amrex::second() - construct_t0;

                        Vector<Real> s_constructed =
                            HarmonicLocalStencilCache::applySFromRows(
                                aff_rows_constructed, afc_rows_constructed,
                                acf_rows_constructed, acc_rows_constructed,
                                h_rows, h_cols, x_probe);
                        Vector<Real> rhs_constructed =
                            HarmonicLocalStencilCache::makeRhsFromRows(
                                aff_rows_constructed, acf_rows_constructed,
                                gf, rhsf, rhs_level, c_dofs_level, h_cols,
                                hall_diag_level_harmonic_particular != 0);

                        auto emit_sparse_block_check =
                            [&] (char const* tag,
                                 Vector<SparseRow> const& aff_in,
                                 Vector<SparseRow> const& afc_in,
                                 Vector<SparseRow> const& acf_in,
                                 Vector<SparseRow> const& acc_in,
                                 Vector<Real> const& rhs_in,
                                 Vector<Real> const& sx_in)
                        {
                            std::ostringstream os;
                            os << tag << ": aff_row_mismatch="
                               << HarmonicSparseRowOps::patternMismatchCount(
                                      aff_in, aff_rows_constructed)
                               << ", afc_row_mismatch="
                               << HarmonicSparseRowOps::patternMismatchCount(
                                      afc_in, afc_rows_constructed)
                               << ", acf_row_mismatch="
                               << HarmonicSparseRowOps::patternMismatchCount(
                                      acf_in, acf_rows_constructed)
                               << ", acc_row_mismatch="
                               << HarmonicSparseRowOps::patternMismatchCount(
                                      acc_in, acc_rows_constructed)
                               << ", aff_rel_diff="
                               << HarmonicSparseRowOps::rowsRelDiff(aff_in,
                                                aff_rows_constructed, nf_level)
                               << ", afc_rel_diff="
                               << HarmonicSparseRowOps::rowsRelDiff(afc_in,
                                                afc_rows_constructed, nc_level)
                               << ", acf_rel_diff="
                               << HarmonicSparseRowOps::rowsRelDiff(acf_in,
                                                acf_rows_constructed, nf_level)
                               << ", acc_rel_diff="
                               << HarmonicSparseRowOps::rowsRelDiff(acc_in,
                                                acc_rows_constructed, nc_level)
                               << ", rhs_rel_diff_vs_constructed="
                               << HarmonicSparseRowOps::relVecDiff(rhs_in, rhs_constructed)
                               << ", sx_rel_diff_vs_constructed="
                               << HarmonicSparseRowOps::relVecDiff(sx_in, s_constructed)
                               << ", rhs_rel_diff_vs_reference="
                               << HarmonicSparseRowOps::relVecDiff(rhs_in, rhs_h_level)
                               << ", sx_rel_diff_vs_reference="
                               << HarmonicSparseRowOps::relVecDiff(sx_in, s_dense);
                            emit(os.str());
                        };

                        auto emit_sparse_block_probe =
                            [&] (char const* stats_tag,
                                 char const* check_tag,
                                 Real seconds,
                                 std::string const& pre_nnz_stats,
                                 std::string const& post_nnz_stats,
                                 Vector<SparseRow> const& aff_in,
                                 Vector<SparseRow> const& afc_in,
                                 Vector<SparseRow> const& acf_in,
                                 Vector<SparseRow> const& acc_in)
                        {
                            Vector<Real> sx_in =
                                HarmonicLocalStencilCache::applySFromRows(
                                    aff_in, afc_in, acf_in, acc_in,
                                    h_rows, h_cols, x_probe);
                            Vector<Real> rhs_in =
                                HarmonicLocalStencilCache::makeRhsFromRows(
                                    aff_in, acf_in, gf, rhsf, rhs_level,
                                    c_dofs_level, h_cols,
                                    hall_diag_level_harmonic_particular != 0);

                            std::ostringstream os;
                            os << stats_tag << ": seconds=" << seconds
                               << pre_nnz_stats
                               << ", aff_nnz=" << HarmonicSparseRowOps::countNnz(aff_in)
                               << ", afc_nnz=" << HarmonicSparseRowOps::countNnz(afc_in)
                               << ", acf_nnz=" << HarmonicSparseRowOps::countNnz(acf_in)
                               << ", acc_nnz=" << HarmonicSparseRowOps::countNnz(acc_in)
                               << post_nnz_stats;
                            emit(os.str());

                            emit_sparse_block_check(
                                check_tag, aff_in, afc_in, acf_in, acc_in,
                                rhs_in, sx_in);
                        };

                        std::ostringstream os3;
                        os3 << "diag_hall_level_harmonic_sparse_construct_stats: seconds="
                            << construct_time
                            << ", aff_nnz=" << HarmonicSparseRowOps::countNnz(aff_rows_constructed)
                            << ", afc_nnz=" << HarmonicSparseRowOps::countNnz(afc_rows_constructed)
                            << ", acf_nnz=" << HarmonicSparseRowOps::countNnz(acf_rows_constructed)
                            << ", acc_nnz=" << HarmonicSparseRowOps::countNnz(acc_rows_constructed);
                        emit(os3.str());
                        std::ostringstream osp;
                        osp << "diag_hall_level_harmonic_sparse_construct_pattern_check: aff_row_mismatch="
                            << HarmonicSparseRowOps::patternMismatchCount(aff_rows_constructed, aff_rows)
                            << ", afc_row_mismatch="
                            << HarmonicSparseRowOps::patternMismatchCount(afc_rows_constructed, afc_rows)
                            << ", acf_row_mismatch="
                            << HarmonicSparseRowOps::patternMismatchCount(acf_rows_constructed, acf_rows)
                            << ", acc_row_mismatch="
                            << HarmonicSparseRowOps::patternMismatchCount(acc_rows_constructed, acc_rows);
                        emit(osp.str());
                        std::ostringstream os4;
                        os4 << "diag_hall_level_harmonic_sparse_construct_check: aff_rel_diff="
                            << HarmonicSparseRowOps::rowsRelDiff(aff_rows_constructed, aff_rows, nf_level)
                            << ", afc_rel_diff="
                            << HarmonicSparseRowOps::rowsRelDiff(afc_rows_constructed, afc_rows, nc_level)
                            << ", acf_rel_diff="
                            << HarmonicSparseRowOps::rowsRelDiff(acf_rows_constructed, acf_rows, nf_level)
                            << ", acc_rel_diff="
                            << HarmonicSparseRowOps::rowsRelDiff(acc_rows_constructed, acc_rows, nc_level)
                            << ", rhs_rel_diff="
                            << HarmonicSparseRowOps::relVecDiff(rhs_constructed, rhs_h_level)
                            << ", sx_rel_diff="
                            << HarmonicSparseRowOps::relVecDiff(s_constructed, s_dense);
                        emit(os4.str());

                        auto apply_level_column_to_yb = [&] (Long od)
                        {
                            xb.setVal(Real(0.0));
                            set_node_all_copies(
                                xb, level_nodes[static_cast<std::size_t>(od)],
                                Real(1.0));
                            xb.FillBoundary(linop.Geom(0, mglev).periodicity());
                            yb.setVal(Real(0.0));
                            if (level_is_aggregated) {
                                linop.FapplyAggregatedLevel(0, mglev, yb, xb);
                            } else {
                                linop.FapplyFull(0, mglev, yb, xb);
                            }
                            Gpu::streamSynchronize();
                        };

                        auto fill_block_values_from_pattern =
                            [&] (Vector<SparseRow> const& pattern_rows,
                                 Vector<Long> const& row_dofs,
                                 Vector<Long> const& col_dofs)
                        {
                            Vector<Vector<Long> > col_to_rows(col_dofs.size());
                            for (Long lr = 0;
                                 lr < static_cast<Long>(pattern_rows.size()); ++lr)
                            {
                                for (auto const& cv :
                                     pattern_rows[static_cast<std::size_t>(lr)])
                                {
                                    col_to_rows[static_cast<std::size_t>(cv.first)]
                                        .push_back(lr);
                                }
                            }

                            Vector<SparseRow> rows(pattern_rows.size());
                            Long columns_used = 0;
                            for (Long lc = 0; lc < static_cast<Long>(col_dofs.size()); ++lc) {
                                auto const& touched_rows =
                                    col_to_rows[static_cast<std::size_t>(lc)];
                                if (touched_rows.empty()) { continue; }
                                ++columns_used;

                                Long const oc = col_dofs[static_cast<std::size_t>(lc)];
                                apply_level_column_to_yb(oc);

                                Vector<Real> vals(touched_rows.size(), Real(0.0));
                                for (Long k = 0; k < static_cast<Long>(touched_rows.size()); ++k) {
                                    Long const lr =
                                        touched_rows[static_cast<std::size_t>(k)];
                                    Long const orow = row_dofs[static_cast<std::size_t>(lr)];
                                    vals[static_cast<std::size_t>(k)] =
                                        local_owned_value(
                                            yb, level_nodes[static_cast<std::size_t>(orow)]);
                                }
                                ParallelDescriptor::ReduceRealSum(
                                    vals.data(), static_cast<int>(vals.size()));
                                for (Long k = 0; k < static_cast<Long>(touched_rows.size()); ++k) {
                                    Long const lr =
                                        touched_rows[static_cast<std::size_t>(k)];
                                    HarmonicSparseRowOps::addEntry(rows, lr, lc, vals[static_cast<std::size_t>(k)]);
                                }
                            }
                            return std::make_pair(std::move(rows), columns_used);
                        };

                        Real const pattern_fill_t0 = amrex::second();
                        auto aff_rows_pattern_fill = fill_block_values_from_pattern(
                            aff_rows, f_dofs_level, f_dofs_level);
                        auto afc_rows_pattern_fill = fill_block_values_from_pattern(
                            afc_rows, f_dofs_level, c_dofs_level);
                        auto acf_rows_pattern_fill = fill_block_values_from_pattern(
                            acf_rows, c_dofs_level, f_dofs_level);
                        auto acc_rows_pattern_fill = fill_block_values_from_pattern(
                            acc_rows, c_dofs_level, c_dofs_level);
                        Real const pattern_fill_time = amrex::second() - pattern_fill_t0;

                        std::ostringstream pattern_post_stats;
                        pattern_post_stats
                            << ", aff_cols_used=" << aff_rows_pattern_fill.second
                            << ", afc_cols_used=" << afc_rows_pattern_fill.second
                            << ", acf_cols_used=" << acf_rows_pattern_fill.second
                            << ", acc_cols_used=" << acc_rows_pattern_fill.second;
                        emit_sparse_block_probe(
                            "diag_hall_level_harmonic_pattern_fill_stats",
                            "diag_hall_level_harmonic_pattern_fill_check",
                            pattern_fill_time, std::string(),
                            pattern_post_stats.str(),
                            aff_rows_pattern_fill.first,
                            afc_rows_pattern_fill.first,
                            acf_rows_pattern_fill.first,
                            acc_rows_pattern_fill.first);

                        auto fill_cached_column_rows =
                            [&] ()
                        {
                            CachedColumnFillResult result;
                            result.y.resize(static_cast<std::size_t>(nlev_dof));
                            Vector<int> cached_col_needed(
                                static_cast<std::size_t>(nlev_dof), 0);

                            auto mark_pattern_columns =
                                [&] (Vector<SparseRow> const& pattern_rows,
                                     Vector<Long> const& col_dofs)
                            {
                                for (auto const& row : pattern_rows) {
                                    for (auto const& cv : row) {
                                        Long const od =
                                            col_dofs[static_cast<std::size_t>(cv.first)];
                                        cached_col_needed[static_cast<std::size_t>(od)] = 1;
                                    }
                                }
                            };
                            mark_pattern_columns(aff_rows, f_dofs_level);
                            mark_pattern_columns(afc_rows, c_dofs_level);
                            mark_pattern_columns(acf_rows, f_dofs_level);
                            mark_pattern_columns(acc_rows, c_dofs_level);

                            Vector<Real> cached_col_values(
                                static_cast<std::size_t>(nlev_dof), Real(0.0));
                            for (Long oc = 0; oc < nlev_dof; ++oc) {
                                if (cached_col_needed[static_cast<std::size_t>(oc)] == 0) {
                                    continue;
                                }
                                ++result.unique_cols;
                                apply_level_column_to_yb(oc);
                                std::fill(cached_col_values.begin(),
                                          cached_col_values.end(), Real(0.0));
                                for (Long row = 0; row < nlev_dof; ++row) {
                                    cached_col_values[static_cast<std::size_t>(row)] =
                                        local_owned_value(
                                            yb,
                                            level_nodes[static_cast<std::size_t>(row)]);
                                }
                                ParallelDescriptor::ReduceRealSum(
                                    cached_col_values.data(),
                                    static_cast<int>(cached_col_values.size()));
                                result.y[static_cast<std::size_t>(oc)] =
                                    cached_col_values;
                            }

                            auto fill_block_values_from_cached_columns =
                                [&] (Vector<SparseRow> const& pattern_rows,
                                     Vector<Long> const& row_dofs,
                                     Vector<Long> const& col_dofs)
                            {
                                Vector<SparseRow> rows(pattern_rows.size());
                                for (Long lr = 0;
                                     lr < static_cast<Long>(pattern_rows.size()); ++lr)
                                {
                                    Long const orow =
                                        row_dofs[static_cast<std::size_t>(lr)];
                                    for (auto const& cv :
                                         pattern_rows[static_cast<std::size_t>(lr)])
                                    {
                                        Long const oc =
                                            col_dofs[static_cast<std::size_t>(cv.first)];
                                        HarmonicSparseRowOps::addEntry(
                                            rows, lr, cv.first,
                                            result.y[static_cast<std::size_t>(oc)]
                                                    [static_cast<std::size_t>(orow)]);
                                    }
                                }
                                return rows;
                            };

                            result.aff_rows = fill_block_values_from_cached_columns(
                                aff_rows, f_dofs_level, f_dofs_level);
                            result.afc_rows = fill_block_values_from_cached_columns(
                                afc_rows, f_dofs_level, c_dofs_level);
                            result.acf_rows = fill_block_values_from_cached_columns(
                                acf_rows, c_dofs_level, f_dofs_level);
                            result.acc_rows = fill_block_values_from_cached_columns(
                                acc_rows, c_dofs_level, c_dofs_level);
                            return result;
                        };

                        Real const cached_fill_t0 = amrex::second();
                        CachedColumnFillResult cached_fill =
                            fill_cached_column_rows();
                        Real const cached_fill_time = amrex::second() - cached_fill_t0;

                        std::ostringstream cached_pre_stats;
                        cached_pre_stats << ", unique_cols="
                                         << cached_fill.unique_cols;
                        emit_sparse_block_probe(
                            "diag_hall_level_harmonic_cached_column_fill_stats",
                            "diag_hall_level_harmonic_cached_column_fill_check",
                            cached_fill_time, cached_pre_stats.str(), std::string(),
                            cached_fill.aff_rows, cached_fill.afc_rows,
                            cached_fill.acf_rows, cached_fill.acc_rows);

                        auto fill_touched_column_rows =
                            [&] ()
                        {
                            Vector<Vector<TouchedColumnRequest> > touched_requests(
                                static_cast<std::size_t>(nlev_dof));
                            auto add_touched_requests =
                                [&] (int block_id,
                                     Vector<SparseRow> const& pattern_rows,
                                     Vector<Long> const& row_dofs,
                                     Vector<Long> const& col_dofs)
                            {
                                for (Long lr = 0;
                                     lr < static_cast<Long>(pattern_rows.size()); ++lr)
                                {
                                    Long const orow =
                                        row_dofs[static_cast<std::size_t>(lr)];
                                    for (auto const& cv :
                                         pattern_rows[static_cast<std::size_t>(lr)])
                                    {
                                        Long const oc =
                                            col_dofs[static_cast<std::size_t>(cv.first)];
                                        touched_requests[static_cast<std::size_t>(oc)]
                                            .push_back(TouchedColumnRequest{
                                                block_id, lr, cv.first, orow});
                                    }
                                }
                            };
                            add_touched_requests(0, aff_rows, f_dofs_level, f_dofs_level);
                            add_touched_requests(1, afc_rows, f_dofs_level, c_dofs_level);
                            add_touched_requests(2, acf_rows, c_dofs_level, f_dofs_level);
                            add_touched_requests(3, acc_rows, c_dofs_level, c_dofs_level);

                            TouchedColumnFillResult result;
                            result.aff_rows.resize(aff_rows.size());
                            result.afc_rows.resize(afc_rows.size());
                            result.acf_rows.resize(acf_rows.size());
                            result.acc_rows.resize(acc_rows.size());
                            for (Long oc = 0; oc < nlev_dof; ++oc) {
                                auto const& requests =
                                    touched_requests[static_cast<std::size_t>(oc)];
                                if (requests.empty()) { continue; }
                                ++result.unique_cols;
                                result.request_count +=
                                    static_cast<Long>(requests.size());

                                apply_level_column_to_yb(oc);

                                Vector<Real> vals(requests.size(), Real(0.0));
                                for (Long k = 0;
                                     k < static_cast<Long>(requests.size()); ++k)
                                {
                                    auto const& req =
                                        requests[static_cast<std::size_t>(k)];
                                    vals[static_cast<std::size_t>(k)] =
                                        local_owned_value(
                                            yb,
                                            level_nodes[static_cast<std::size_t>(
                                                req.original_row)]);
                                }
                                ParallelDescriptor::ReduceRealSum(
                                    vals.data(), static_cast<int>(vals.size()));
                                for (Long k = 0;
                                     k < static_cast<Long>(requests.size()); ++k)
                                {
                                    auto const& req =
                                        requests[static_cast<std::size_t>(k)];
                                    Real const val = vals[static_cast<std::size_t>(k)];
                                    if (req.block == 0) {
                                        HarmonicSparseRowOps::addEntry(result.aff_rows, req.row, req.col, val);
                                    } else if (req.block == 1) {
                                        HarmonicSparseRowOps::addEntry(result.afc_rows, req.row, req.col, val);
                                    } else if (req.block == 2) {
                                        HarmonicSparseRowOps::addEntry(result.acf_rows, req.row, req.col, val);
                                    } else {
                                        HarmonicSparseRowOps::addEntry(result.acc_rows, req.row, req.col, val);
                                    }
                                }
                            }
                            return result;
                        };

                        Real const touched_fill_t0 = amrex::second();
                        TouchedColumnFillResult touched_fill =
                            fill_touched_column_rows();
                        Real const touched_fill_time = amrex::second() - touched_fill_t0;

                        std::ostringstream touched_pre_stats;
                        touched_pre_stats
                            << ", unique_cols=" << touched_fill.unique_cols
                            << ", request_count=" << touched_fill.request_count;
                        emit_sparse_block_probe(
                            "diag_hall_level_harmonic_touched_column_fill_stats",
                            "diag_hall_level_harmonic_touched_column_fill_check",
                            touched_fill_time, touched_pre_stats.str(), std::string(),
                            touched_fill.aff_rows, touched_fill.afc_rows,
                            touched_fill.acf_rows, touched_fill.acc_rows);

                        Real const local_cache_t0 = amrex::second();
                        Box const cc_domain = linop.Geom(0, mglev).Domain();
                        HarmonicLocalStencilCacheBuildResult local_cache_result =
                            HarmonicLocalStencilCacheBuilder::build(
                                linop, mglev, ndom, cc_domain, owner,
                                level_is_aggregated, tail_ba, tail_dm,
                                nlev_dof, nf_level, nc_level, level_nodes,
                                f_dofs_level, c_dofs_level,
                                aff_rows, afc_rows, acf_rows, acc_rows);
                        emit(local_cache_result.ownership_report);
                        HarmonicSparseBlockAccumulator const& sparse_accum =
                            local_cache_result.sparse_accum;
                        Long const sparse_accum_nnz = sparse_accum.nnz();
                        Long const sparse_accum_estimated_bytes =
                            sparse_accum.estimatedBytes();
                        HarmonicLocalStencilCache const& local_sparse_cache =
                            local_cache_result.cache;
                        Long const local_owned_rows =
                            local_sparse_cache.owned_full_rows;
                        Long const local_stencil_terms =
                            local_sparse_cache.stencil_terms;
                        Real const local_formula_time =
                            local_sparse_cache.value_seconds;
                        Vector<SparseRow> const& aff_rows_local_stencil =
                            local_sparse_cache.aff_rows;
                        Vector<SparseRow> const& afc_rows_local_stencil =
                            local_sparse_cache.afc_rows;
                        Vector<SparseRow> const& acf_rows_local_stencil =
                            local_sparse_cache.acf_rows;
                        Vector<SparseRow> const& acc_rows_local_stencil =
                            local_sparse_cache.acc_rows;
                        Real const local_cache_sx_t0 = amrex::second();
                        Vector<Real> s_local_stencil =
                            local_sparse_cache.applyS(x_probe, h_rows, h_cols);
                        Real const local_cache_sx_time =
                            amrex::second() - local_cache_sx_t0;
                        Real const local_cache_rhs_t0 = amrex::second();
                        Vector<Real> rhs_local_stencil =
                            local_sparse_cache.makeRhs(
                                gf, rhsf, rhs_level, c_dofs_level, h_cols,
                                hall_diag_level_harmonic_particular != 0);
                        Real const local_cache_rhs_time =
                            amrex::second() - local_cache_rhs_t0;
                        Real const local_cache_total_time =
                            amrex::second() - local_cache_t0;
                        Vector<Real> s_local_stencil_ref =
                            HarmonicLocalStencilCache::applySFromRows(
                                aff_rows_local_stencil, afc_rows_local_stencil,
                                acf_rows_local_stencil, acc_rows_local_stencil,
                                h_rows, h_cols, x_probe);
                        Vector<Real> rhs_local_stencil_ref =
                            HarmonicLocalStencilCache::makeRhsFromRows(
                                aff_rows_local_stencil, acf_rows_local_stencil,
                                gf, rhsf, rhs_level, c_dofs_level, h_cols,
                                hall_diag_level_harmonic_particular != 0);

                        std::ostringstream oslf;
                        oslf << "diag_hall_level_harmonic_local_stencil_fill_stats: seconds="
                             << local_formula_time
                             << ", owned_full_rows=" << local_owned_rows
                             << ", stencil_terms=" << local_stencil_terms
                             << ", aff_nnz=" << HarmonicSparseRowOps::countNnz(aff_rows_local_stencil)
                             << ", afc_nnz=" << HarmonicSparseRowOps::countNnz(afc_rows_local_stencil)
                             << ", acf_nnz=" << HarmonicSparseRowOps::countNnz(acf_rows_local_stencil)
                             << ", acc_nnz=" << HarmonicSparseRowOps::countNnz(acc_rows_local_stencil);
                        emit(oslf.str());

                        emit(local_sparse_cache.pipelineLine(
                            "diag_hall_level_harmonic_local_cache_pipeline",
                            local_cache_sx_time, local_cache_rhs_time,
                            local_cache_total_time, nlev_dof, ndom.numPts(),
                            cc_domain.numPts()));

                        emit(local_sparse_cache.statsLine(
                            "diag_hall_level_harmonic_local_sparse_cache_stats"));

                        std::ostringstream oslcache_check;
                        oslcache_check << "diag_hall_level_harmonic_local_sparse_cache_check: "
                                       << "rhs_rel_diff_vs_lambda="
                                       << HarmonicSparseRowOps::relVecDiff(rhs_local_stencil,
                                                       rhs_local_stencil_ref)
                                       << ", sx_rel_diff_vs_lambda="
                                       << HarmonicSparseRowOps::relVecDiff(s_local_stencil,
                                                       s_local_stencil_ref)
                                       << ", rhs_rel_diff_vs_reference="
                                       << HarmonicSparseRowOps::relVecDiff(rhs_local_stencil,
                                                       rhs_h_level)
                                       << ", sx_rel_diff_vs_reference="
                                       << HarmonicSparseRowOps::relVecDiff(s_local_stencil,
                                                       s_dense);
                        emit(oslcache_check.str());

                        std::ostringstream oslsa;
                        oslsa << "diag_hall_level_harmonic_sparse_accum_stats: "
                              << "hits=" << sparse_accum.hits
                              << ", misses=" << sparse_accum.misses
                              << ", nnz=" << sparse_accum_nnz
                              << ", estimated_bytes="
                              << sparse_accum_estimated_bytes
                              << ", aff_nnz="
                              << HarmonicSparseRowOps::countNnz(sparse_accum.aff_rows)
                              << ", afc_nnz="
                              << HarmonicSparseRowOps::countNnz(sparse_accum.afc_rows)
                              << ", acf_nnz="
                              << HarmonicSparseRowOps::countNnz(sparse_accum.acf_rows)
                              << ", acc_nnz="
                              << HarmonicSparseRowOps::countNnz(sparse_accum.acc_rows);
                        emit(oslsa.str());

                        std::ostringstream oslsac;
                        oslsac << "diag_hall_level_harmonic_sparse_accum_check: "
                               << "aff_row_mismatch="
                               << HarmonicSparseRowOps::patternMismatchCount(
                                      sparse_accum.aff_rows, aff_rows_constructed)
                               << ", afc_row_mismatch="
                               << HarmonicSparseRowOps::patternMismatchCount(
                                      sparse_accum.afc_rows, afc_rows_constructed)
                               << ", acf_row_mismatch="
                               << HarmonicSparseRowOps::patternMismatchCount(
                                      sparse_accum.acf_rows, acf_rows_constructed)
                               << ", acc_row_mismatch="
                               << HarmonicSparseRowOps::patternMismatchCount(
                                      sparse_accum.acc_rows, acc_rows_constructed)
                               << ", aff_rel_diff="
                               << HarmonicSparseRowOps::rowsRelDiff(sparse_accum.aff_rows,
                                                aff_rows_constructed, nf_level)
                               << ", afc_rel_diff="
                               << HarmonicSparseRowOps::rowsRelDiff(sparse_accum.afc_rows,
                                                afc_rows_constructed, nc_level)
                               << ", acf_rel_diff="
                               << HarmonicSparseRowOps::rowsRelDiff(sparse_accum.acf_rows,
                                                acf_rows_constructed, nf_level)
                               << ", acc_rel_diff="
                               << HarmonicSparseRowOps::rowsRelDiff(sparse_accum.acc_rows,
                                                acc_rows_constructed, nc_level);
                        emit(oslsac.str());

                        emit_sparse_block_check(
                            "diag_hall_level_harmonic_local_stencil_fill_check",
                            aff_rows_local_stencil, afc_rows_local_stencil,
                            acf_rows_local_stencil, acc_rows_local_stencil,
                            rhs_local_stencil, s_local_stencil);
                    } else {
                        emit("diag_hall_level_harmonic_sparse_construct_skip: construct_blocks=0");
                    }
                }

                TailExactMatrixStats const s_stats =
                    tail_exact_matrix_stats(smat_level, nc_level);
                {
                    std::ostringstream os;
                    os << "diag_hall_level_harmonic_matrix: dof=" << s_stats.dof
                       << ", nnz=" << s_stats.nnz
                       << ", nnz_per_row_min=" << s_stats.nnz_row_min
                       << ", nnz_per_row_p50=" << s_stats.nnz_row_p50
                       << ", nnz_per_row_p95=" << s_stats.nnz_row_p95
                       << ", nnz_per_row_max=" << s_stats.nnz_row_max
                       << ", diag_margin_min=" << s_stats.diag_margin_min
                       << ", diag_margin_p01=" << s_stats.diag_margin_p01
                       << ", diag_margin_p05=" << s_stats.diag_margin_p05
                       << ", diag_margin_p50=" << s_stats.diag_margin_p50
                       << ", nan_inf_count=" << s_stats.nan_inf_count;
                    emit(os.str());
                }

                auto dense_dot = [] (Vector<Real> const& x, Vector<Real> const& y) {
                    Real v = Real(0.0);
                    for (std::size_t i = 0; i < x.size(); ++i) {
                        v += x[i]*y[i];
                    }
                    return v;
                };
                auto mat_vec = [] (Vector<Real> const& a, Vector<Real> const& x, Long n) {
                    Vector<Real> y(static_cast<std::size_t>(n), Real(0.0));
                    for (Long i = 0; i < n; ++i) {
                        for (Long j = 0; j < n; ++j) {
                            y[static_cast<std::size_t>(i)] +=
                                a[static_cast<std::size_t>(i*n+j)] *
                                x[static_cast<std::size_t>(j)];
                        }
                    }
                    return y;
                };
                auto prolong_level_dense = [&] (Vector<Real> const& xc_in) {
                    Vector<Real> xf(static_cast<std::size_t>(nlev_dof), Real(0.0));
                    for (Long i = 0; i < nlev_dof; ++i) {
                        for (Long c = 0; c < nc_level; ++c) {
                            xf[static_cast<std::size_t>(i)] +=
                                pmat_level[static_cast<std::size_t>(i*nc_level+c)] *
                                xc_in[static_cast<std::size_t>(c)];
                        }
                    }
                    return xf;
                };
                Vector<Real> xc(static_cast<std::size_t>(nc_level), Real(0.0));
                Vector<Real> yc(static_cast<std::size_t>(nc_level), Real(0.0));
                for (Long c = 0; c < nc_level; ++c) {
                    xc[static_cast<std::size_t>(c)] =
                        std::sin(Real(0.37)*Real(c+1)) +
                        Real(0.25)*std::cos(Real(0.13)*Real(c+1));
                    yc[static_cast<std::size_t>(c)] =
                        std::cos(Real(0.29)*Real(c+1));
                }
                Vector<Real> sxc = mat_vec(smat_level, xc, nc_level);
                Vector<Real> pxc = prolong_level_dense(xc);
                Vector<Real> apxc = mat_vec(a_level, pxc, nlev_dof);
                Real const energy_lhs = dense_dot(xc, sxc);
                Real const energy_rhs = dense_dot(pxc, apxc);
                Real const energy_rel = std::abs(energy_lhs-energy_rhs) /
                    amrex::max(Real(1.e-300),
                               amrex::max(std::abs(energy_lhs), std::abs(energy_rhs)));
                Vector<Real> syc = mat_vec(smat_level, yc, nc_level);
                Real const sym_lhs = dense_dot(yc, sxc);
                Real const sym_rhs = dense_dot(xc, syc);
                Real const sym_rel = std::abs(sym_lhs-sym_rhs) /
                    amrex::max(Real(1.e-300),
                               amrex::max(std::abs(sym_lhs), std::abs(sym_rhs)));
                {
                    std::ostringstream os;
                    os << "diag_hall_level_harmonic_energy: lhs_xT_S_x="
                       << energy_lhs << ", rhs_Phix_A_Phix=" << energy_rhs
                       << ", rel_diff=" << energy_rel;
                    emit(os.str());
                }
                {
                    std::ostringstream os;
                    os << "diag_hall_level_harmonic_symmetry: lhs_yT_S_x="
                       << sym_lhs << ", rhs_xT_S_y=" << sym_rhs
                       << ", rel_diff=" << sym_rel;
                    emit(os.str());
                }

                TailExactSolveResult lsolve =
                    solve_dense_lu(smat_level, rhs_h_level, nc_level);
                std::string l_solver_type = "dense_lu";
                std::string l_fallback_status = "not_attempted";
                if (!lsolve.ok || lsolve.relative_residual > hall_diag_tail_exact_tol) {
                    TailExactSolveResult rr_solve =
                        solve_dense_rank_revealing(smat_level, rhs_h_level, nc_level);
                    l_fallback_status = std::string("dense_rank_revealing_ok=") +
                        std::to_string(static_cast<int>(rr_solve.ok)) +
                        "_rel=" + std::to_string(rr_solve.relative_residual) +
                        "_reason=" + (rr_solve.failure.empty() ? std::string("none")
                                                               : rr_solve.failure);
                    if (rr_solve.ok &&
                        (!lsolve.ok || rr_solve.relative_residual < lsolve.relative_residual))
                    {
                        lsolve = std::move(rr_solve);
                        l_solver_type = "dense_rank_revealing";
                    }
                }
                {
                    std::ostringstream os;
                    os << "diag_hall_level_harmonic_solve: solver_type="
                       << l_solver_type
                       << ", ok=" << static_cast<int>(lsolve.ok)
                       << ", residual_norm=" << lsolve.residual_norm
                       << ", relative_residual=" << lsolve.relative_residual
                       << ", failure_reason="
                       << (lsolve.failure.empty() ? "none" : lsolve.failure)
                       << ", fallback_status=" << l_fallback_status;
                    emit(os.str());
                }
                if (lsolve.ok && lsolve.relative_residual <= hall_diag_tail_exact_tol) {
                    full_level_x = prolong_level_dense(lsolve.x);
                    if (hall_diag_level_harmonic_particular != 0) {
                        for (Long i = 0; i < nlev_dof; ++i) {
                            full_level_x[static_cast<std::size_t>(i)] +=
                                g_level_full[static_cast<std::size_t>(i)];
                        }
                    }
                    Vector<Real> after_level(static_cast<std::size_t>(nlev_dof), Real(0.0));
                    for (Long i = 0; i < nlev_dof; ++i) {
                        Real ax = Real(0.0);
                        for (Long j = 0; j < nlev_dof; ++j) {
                            ax += a_level[static_cast<std::size_t>(i*nlev_dof+j)] *
                                  full_level_x[static_cast<std::size_t>(j)];
                        }
                        after_level[static_cast<std::size_t>(i)] =
                            rhs_level[static_cast<std::size_t>(i)] - ax;
                    }
                    auto dense_split_level = [&] (Vector<Real> const& v) {
                        RAPSplitNorms n;
                        Real g2 = Real(0.0);
                        Real e2 = Real(0.0);
                        Real s2 = Real(0.0);
                        Real r2 = Real(0.0);
                        for (Long i = 0; i < nlev_dof; ++i) {
                            Real const vi = v[static_cast<std::size_t>(i)];
                            g2 += vi*vi;
                            ++n.global_count;
                            if (level_eb_near[static_cast<std::size_t>(i)] != 0) {
                                e2 += vi*vi;
                                ++n.eb_count;
                            }
                            if (level_sliver_near[static_cast<std::size_t>(i)] != 0) {
                                s2 += vi*vi;
                                ++n.sliver_count;
                            }
                            if (level_regular[static_cast<std::size_t>(i)] != 0) {
                                r2 += vi*vi;
                                ++n.regular_count;
                            }
                        }
                        n.global = std::sqrt(amrex::max(Real(0.0), g2));
                        n.eb = std::sqrt(amrex::max(Real(0.0), e2));
                        n.sliver = std::sqrt(amrex::max(Real(0.0), s2));
                        n.regular = std::sqrt(amrex::max(Real(0.0), r2));
                        return n;
                    };
                    auto nonfinite_count = [] (Vector<Real> const& v) {
                        Long nbad = 0;
                        for (Real x : v) {
                            if (!std::isfinite(x)) { ++nbad; }
                        }
                        return nbad;
                    };
                    RAPSplitNorms const before_n = dense_split_level(rhs_level);
                    RAPSplitNorms const after_n = dense_split_level(after_level);
                    emit("diag_hall_level_harmonic_residual_split_header: label global eb_near sliver_near regular_interior global_count eb_count sliver_count regular_count");
                    {
                        std::ostringstream os;
                        os << "diag_hall_level_harmonic_residual_split: before"
                           << " " << before_n.global << " " << before_n.eb
                           << " " << before_n.sliver << " " << before_n.regular
                           << " " << before_n.global_count << " " << before_n.eb_count
                           << " " << before_n.sliver_count << " " << before_n.regular_count;
                        emit(os.str());
                    }
                    {
                        std::ostringstream os;
                        os << "diag_hall_level_harmonic_residual_split: after"
                           << " " << after_n.global << " " << after_n.eb
                           << " " << after_n.sliver << " " << after_n.regular
                           << " " << after_n.global_count << " " << after_n.eb_count
                           << " " << after_n.sliver_count << " " << after_n.regular_count;
                        emit(os.str());
                    }
                    {
                        std::ostringstream os;
                        os << "diag_hall_level_harmonic_residual_ratio: global="
                           << ratio(after_n.global, before_n.global)
                           << ", eb_near=" << ratio(after_n.eb, before_n.eb)
                           << ", sliver_near=" << ratio(after_n.sliver, before_n.sliver)
                           << ", regular=" << ratio(after_n.regular, before_n.regular);
                        emit(os.str());
                    }
                    Long const before_bad = nonfinite_count(rhs_level);
                    Long const after_bad = nonfinite_count(after_level);
                    {
                        std::ostringstream os;
                        os << "diag_hall_level_harmonic_nonfinite: before_count="
                           << before_bad << ", after_count=" << after_bad;
                        emit(os.str());
                    }
                    bool const finite = (before_bad == 0 && after_bad == 0);
                    bool const global_reduces = after_n.global < before_n.global;
                    bool const eb_reduces = after_n.eb < before_n.eb;
                    bool const sliver_inject =
                        (before_n.sliver == Real(0.0) &&
                         after_n.sliver >
                         Real(1.e-10)*amrex::max(before_n.global, Real(1.0)));
                    bool const regular_inject =
                        (before_n.regular == Real(0.0) &&
                         after_n.regular >
                         Real(1.e-10)*amrex::max(before_n.global, Real(1.0)));
                    if (finite && global_reduces && eb_reduces &&
                        !sliver_inject && !regular_inject)
                    {
                        emit("diag_hall_level_harmonic_conclusion: A level-L harmonic correction reduces effective residual without abnormal zero-region injection.");
                    } else if (finite && global_reduces) {
                        emit("diag_hall_level_harmonic_conclusion: B level-L harmonic correction reduces global effective residual but still fails one protected-region criterion.");
                    } else {
                        emit("diag_hall_level_harmonic_conclusion: B level-L harmonic correction does not reduce global effective residual.");
                    }

                    if (hall_diag_level_harmonic_krylov != 0) {
                        TailExactSolveResult ksolve =
                            solve_dense_bicgstab(smat_level, rhs_h_level, nc_level,
                                                 hall_diag_level_harmonic_krylov_tol,
                                                 hall_diag_level_harmonic_krylov_max_iter);
                        {
                            std::ostringstream os;
                            os << "diag_hall_level_harmonic_krylov_solve: solver_type=dense_bicgstab"
                               << ", ok=" << static_cast<int>(ksolve.ok)
                               << ", residual_norm=" << ksolve.residual_norm
                               << ", relative_residual=" << ksolve.relative_residual
                               << ", iterations=" << ksolve.iterations
                               << ", failure_reason="
                               << (ksolve.failure.empty() ? "none" : ksolve.failure);
                            emit(os.str());
                        }
                        if (ksolve.ok &&
                            ksolve.relative_residual <= hall_diag_level_harmonic_krylov_tol)
                        {
                            Vector<Real> full_krylov_x = prolong_level_dense(ksolve.x);
                            if (hall_diag_level_harmonic_particular != 0) {
                                for (Long i = 0; i < nlev_dof; ++i) {
                                    full_krylov_x[static_cast<std::size_t>(i)] +=
                                        g_level_full[static_cast<std::size_t>(i)];
                                }
                            }
                            Vector<Real> after_krylov(static_cast<std::size_t>(nlev_dof),
                                                      Real(0.0));
                            for (Long i = 0; i < nlev_dof; ++i) {
                                Real ax = Real(0.0);
                                for (Long j = 0; j < nlev_dof; ++j) {
                                    ax += a_level[static_cast<std::size_t>(i*nlev_dof+j)] *
                                          full_krylov_x[static_cast<std::size_t>(j)];
                                }
                                after_krylov[static_cast<std::size_t>(i)] =
                                    rhs_level[static_cast<std::size_t>(i)] - ax;
                            }
                            RAPSplitNorms const before_k = dense_split_level(rhs_level);
                            RAPSplitNorms const after_k = dense_split_level(after_krylov);
                            emit("diag_hall_level_harmonic_krylov_residual_split_header: label global eb_near sliver_near regular_interior global_count eb_count sliver_count regular_count");
                            {
                                std::ostringstream os;
                                os << "diag_hall_level_harmonic_krylov_residual_split: before"
                                   << " " << before_k.global << " " << before_k.eb
                                   << " " << before_k.sliver << " " << before_k.regular
                                   << " " << before_k.global_count << " " << before_k.eb_count
                                   << " " << before_k.sliver_count << " " << before_k.regular_count;
                                emit(os.str());
                            }
                            {
                                std::ostringstream os;
                                os << "diag_hall_level_harmonic_krylov_residual_split: after"
                                   << " " << after_k.global << " " << after_k.eb
                                   << " " << after_k.sliver << " " << after_k.regular
                                   << " " << after_k.global_count << " " << after_k.eb_count
                                   << " " << after_k.sliver_count << " " << after_k.regular_count;
                                emit(os.str());
                            }
                            {
                                std::ostringstream os;
                                os << "diag_hall_level_harmonic_krylov_residual_ratio: global="
                                   << ratio(after_k.global, before_k.global)
                                   << ", eb_near=" << ratio(after_k.eb, before_k.eb)
                                   << ", sliver_near=" << ratio(after_k.sliver, before_k.sliver)
                                   << ", regular=" << ratio(after_k.regular, before_k.regular);
                                emit(os.str());
                            }
                            Long const before_k_bad = nonfinite_count(rhs_level);
                            Long const after_k_bad = nonfinite_count(after_krylov);
                            {
                                std::ostringstream os;
                                os << "diag_hall_level_harmonic_krylov_nonfinite: before_count="
                                   << before_k_bad << ", after_count=" << after_k_bad;
                                emit(os.str());
                            }
                            bool const k_finite = (before_k_bad == 0 && after_k_bad == 0);
                            bool const k_global_reduces = after_k.global < before_k.global;
                            bool const k_eb_reduces = after_k.eb < before_k.eb;
                            bool const k_sliver_inject =
                                (before_k.sliver == Real(0.0) &&
                                 after_k.sliver >
                                 Real(1.e-10)*amrex::max(before_k.global, Real(1.0)));
                            bool const k_regular_inject =
                                (before_k.regular == Real(0.0) &&
                                 after_k.regular >
                                 Real(1.e-10)*amrex::max(before_k.global, Real(1.0)));
                            if (k_finite && k_global_reduces && k_eb_reduces &&
                                !k_sliver_inject && !k_regular_inject)
                            {
                                emit("diag_hall_level_harmonic_krylov_conclusion: A dense BiCGStab reproduces valid level-L harmonic correction.");
                            } else if (k_finite && k_global_reduces) {
                                emit("diag_hall_level_harmonic_krylov_conclusion: B dense BiCGStab reduces global residual but fails one protected-region criterion.");
                            } else {
                                emit("diag_hall_level_harmonic_krylov_conclusion: B dense BiCGStab correction does not reduce global effective residual.");
                            }
                        } else {
                            emit("diag_hall_level_harmonic_krylov_conclusion: C dense BiCGStab did not solve S accurately enough.");
                        }
                    }

                    if (hall_diag_level_harmonic_mf_krylov != 0) {
                        struct LevelHarmonicMFApply {
                            MLEBNodeFVLaplacian& linop;
                            iMultiFab const& owner;
                            Vector<TailExactNode> const& nodes;
                            Vector<Real> const& pmat;
                            int mglev = 0;
                            bool aggregated = false;
                            Long nlev = 0;
                            Long nc = 0;
                            MultiFab sx;
                            MultiFab sy;
                            Vector<Real> full_x;
                            Vector<Real> level_y;
                            Vector<Vector<std::pair<Long,Real> > > p_rows;
                            Vector<Vector<std::pair<Long,Real> > > p_cols;
                            Vector<Vector<Long> > scatter_nodes_by_fab;
                            Vector<Vector<Long> > gather_nodes_by_fab;
                            Long p_nnz = 0;
                            Long max_p_row_nnz = 0;
                            Long max_p_col_nnz = 0;
                            Long scatter_entry_count = 0;
                            Long gather_entry_count = 0;
                            Long max_scatter_nodes_per_fab = 0;
                            Long max_gather_nodes_per_fab = 0;
                            Long apply_count = 0;
                            Real apply_time = Real(0.0);
                            Real prolong_time = Real(0.0);
                            Real scatter_time = Real(0.0);
                            Real fillboundary_time = Real(0.0);
                            Real fapply_time = Real(0.0);
                            Real gather_time = Real(0.0);
                            Real reduce_time = Real(0.0);
                            Real restrict_time = Real(0.0);

                            LevelHarmonicMFApply (MLEBNodeFVLaplacian& a_linop,
                                                  iMultiFab const& a_owner,
                                                  Vector<TailExactNode> const& a_nodes,
                                                  Vector<Real> const& a_pmat,
                                                  int a_mglev, bool a_aggregated,
                                                  Long a_nlev, Long a_nc,
                                                  BoxArray const& ba,
                                                  DistributionMapping const& dm)
                                : linop(a_linop),
                                  owner(a_owner),
                                  nodes(a_nodes),
                                  pmat(a_pmat),
                                  mglev(a_mglev),
                                  aggregated(a_aggregated),
                                  nlev(a_nlev),
                                  nc(a_nc),
                                  sx(ba, dm, 1, 4, MFInfo().SetArena(The_Managed_Arena())),
                                  sy(ba, dm, 1, 0, MFInfo().SetArena(The_Managed_Arena())),
                                  full_x(static_cast<std::size_t>(a_nlev), Real(0.0)),
                                  level_y(static_cast<std::size_t>(a_nlev), Real(0.0)),
                                  p_rows(static_cast<std::size_t>(a_nlev)),
                                  p_cols(static_cast<std::size_t>(a_nc))
                            {
                                for (Long i = 0; i < nlev; ++i) {
                                    for (Long c = 0; c < nc; ++c) {
                                        Real const w =
                                            pmat[static_cast<std::size_t>(i*nc+c)];
                                        if (w == Real(0.0)) { continue; }
                                        p_rows[static_cast<std::size_t>(i)].push_back(
                                            std::make_pair(c, w));
                                        p_cols[static_cast<std::size_t>(c)].push_back(
                                            std::make_pair(i, w));
                                        ++p_nnz;
                                    }
                                }
                                for (auto const& row : p_rows) {
                                    max_p_row_nnz =
                                        amrex::max(max_p_row_nnz,
                                                   static_cast<Long>(row.size()));
                                }
                                for (auto const& col : p_cols) {
                                    max_p_col_nnz =
                                        amrex::max(max_p_col_nnz,
                                                   static_cast<Long>(col.size()));
                                }

                                int max_li = -1;
                                for (MFIter mfi(sx); mfi.isValid(); ++mfi) {
                                    max_li = amrex::max(max_li, mfi.LocalIndex());
                                }
                                scatter_nodes_by_fab.resize(static_cast<std::size_t>(max_li+1));
                                gather_nodes_by_fab.resize(static_cast<std::size_t>(max_li+1));

                                for (Long idx = 0; idx < nlev; ++idx) {
                                    auto const& node = nodes[static_cast<std::size_t>(idx)];
                                    IntVect const iv(AMREX_D_DECL(node.i, node.j, node.k));
                                    for (MFIter mfi(sx); mfi.isValid(); ++mfi) {
                                        Box const& bx = mfi.validbox();
                                        if (!bx.contains(iv)) { continue; }
                                        int const li = mfi.LocalIndex();
                                        scatter_nodes_by_fab[static_cast<std::size_t>(li)]
                                            .push_back(idx);
                                        ++scatter_entry_count;
                                        if (owner.const_array(mfi)(node.i,node.j,node.k) != 0) {
                                            gather_nodes_by_fab[static_cast<std::size_t>(li)]
                                                .push_back(idx);
                                            ++gather_entry_count;
                                        }
                                    }
                                }
                                for (auto const& v : scatter_nodes_by_fab) {
                                    max_scatter_nodes_per_fab =
                                        amrex::max(max_scatter_nodes_per_fab,
                                                   static_cast<Long>(v.size()));
                                }
                                for (auto const& v : gather_nodes_by_fab) {
                                    max_gather_nodes_per_fab =
                                        amrex::max(max_gather_nodes_per_fab,
                                                   static_cast<Long>(v.size()));
                                }
                            }

                            Vector<Real> prolong_dense_reference (Vector<Real> const& xc_in) const
                            {
                                Vector<Real> y(static_cast<std::size_t>(nlev), Real(0.0));
                                for (Long i = 0; i < nlev; ++i) {
                                    for (Long c = 0; c < nc; ++c) {
                                        y[static_cast<std::size_t>(i)] +=
                                            pmat[static_cast<std::size_t>(i*nc+c)] *
                                            xc_in[static_cast<std::size_t>(c)];
                                    }
                                }
                                return y;
                            }

                            Vector<Real> prolong_sparse (Vector<Real> const& xc_in) const
                            {
                                Vector<Real> y(static_cast<std::size_t>(nlev), Real(0.0));
                                for (Long i = 0; i < nlev; ++i) {
                                    for (auto const& cw : p_rows[static_cast<std::size_t>(i)]) {
                                        y[static_cast<std::size_t>(i)] +=
                                            cw.second *
                                            xc_in[static_cast<std::size_t>(cw.first)];
                                    }
                                }
                                return y;
                            }

                            Vector<Real> restrict_dense_reference (Vector<Real> const& y_in) const
                            {
                                Vector<Real> yc(static_cast<std::size_t>(nc), Real(0.0));
                                for (Long c = 0; c < nc; ++c) {
                                    for (Long i = 0; i < nlev; ++i) {
                                        yc[static_cast<std::size_t>(c)] +=
                                            pmat[static_cast<std::size_t>(i*nc+c)] *
                                            y_in[static_cast<std::size_t>(i)];
                                    }
                                }
                                return yc;
                            }

                            Vector<Real> restrict_sparse (Vector<Real> const& y_in) const
                            {
                                Vector<Real> yc(static_cast<std::size_t>(nc), Real(0.0));
                                for (Long c = 0; c < nc; ++c) {
                                    for (auto const& iw : p_cols[static_cast<std::size_t>(c)]) {
                                        yc[static_cast<std::size_t>(c)] +=
                                            iw.second *
                                            y_in[static_cast<std::size_t>(iw.first)];
                                    }
                                }
                                return yc;
                            }

                            Vector<Real> operator() (Vector<Real> const& xc_in)
                            {
                                Real const t0 = amrex::second();
                                ++apply_count;
                                Real t_phase = amrex::second();
                                std::fill(full_x.begin(), full_x.end(), Real(0.0));
                                for (Long i = 0; i < nlev; ++i) {
                                    for (auto const& cw :
                                         p_rows[static_cast<std::size_t>(i)])
                                    {
                                        full_x[static_cast<std::size_t>(i)] +=
                                            cw.second *
                                            xc_in[static_cast<std::size_t>(cw.first)];
                                    }
                                }
                                prolong_time += amrex::second() - t_phase;

                                t_phase = amrex::second();
                                sx.setVal(Real(0.0));
                                for (MFIter mfi(sx); mfi.isValid(); ++mfi) {
                                    int const li = mfi.LocalIndex();
                                    auto const& node_ids =
                                        scatter_nodes_by_fab[static_cast<std::size_t>(li)];
                                    if (node_ids.empty()) { continue; }
                                    auto const& a = sx.array(mfi);
                                    for (Long idx : node_ids) {
                                        auto const& node =
                                            nodes[static_cast<std::size_t>(idx)];
                                        a(node.i,node.j,node.k) =
                                            full_x[static_cast<std::size_t>(idx)];
                                    }
                                }
                                scatter_time += amrex::second() - t_phase;

                                t_phase = amrex::second();
                                sx.FillBoundary(linop.Geom(0, mglev).periodicity());
                                fillboundary_time += amrex::second() - t_phase;

                                t_phase = amrex::second();
                                sy.setVal(Real(0.0));
                                if (aggregated) {
                                    linop.FapplyAggregatedLevel(0, mglev, sy, sx);
                                } else {
                                    linop.FapplyFull(0, mglev, sy, sx);
                                }
                                Gpu::streamSynchronize();
                                fapply_time += amrex::second() - t_phase;

                                t_phase = amrex::second();
                                std::fill(level_y.begin(), level_y.end(), Real(0.0));
                                for (MFIter mfi(sy); mfi.isValid(); ++mfi) {
                                    int const li = mfi.LocalIndex();
                                    auto const& node_ids =
                                        gather_nodes_by_fab[static_cast<std::size_t>(li)];
                                    if (node_ids.empty()) { continue; }
                                    auto const& a = sy.const_array(mfi);
                                    for (Long idx : node_ids) {
                                        auto const& node =
                                            nodes[static_cast<std::size_t>(idx)];
                                        level_y[static_cast<std::size_t>(idx)] =
                                            a(node.i,node.j,node.k);
                                    }
                                }
                                gather_time += amrex::second() - t_phase;

                                t_phase = amrex::second();
                                ParallelDescriptor::ReduceRealSum(
                                    level_y.data(), static_cast<int>(level_y.size()));
                                reduce_time += amrex::second() - t_phase;

                                t_phase = amrex::second();
                                Vector<Real> yc_out(static_cast<std::size_t>(nc), Real(0.0));
                                for (Long c = 0; c < nc; ++c) {
                                    for (auto const& iw :
                                         p_cols[static_cast<std::size_t>(c)])
                                    {
                                        yc_out[static_cast<std::size_t>(c)] +=
                                            iw.second *
                                            level_y[static_cast<std::size_t>(iw.first)];
                                    }
                                }
                                restrict_time += amrex::second() - t_phase;
                                apply_time += amrex::second() - t0;
                                return yc_out;
                            }
                        };
                        LevelHarmonicMFApply apply_schur_mf(
                            linop, owner, level_nodes, pmat_level, mglev,
                            level_is_aggregated, nlev_dof, nc_level, tail_ba, tail_dm);
                        {
                            std::ostringstream os;
                            os << "diag_hall_level_harmonic_mf_cache: local_fab_count="
                               << apply_schur_mf.scatter_nodes_by_fab.size()
                               << ", p_nnz=" << apply_schur_mf.p_nnz
                               << ", p_density="
                               << (Real(apply_schur_mf.p_nnz) /
                                   amrex::max(Real(1.0),
                                              Real(nlev_dof)*Real(nc_level)))
                               << ", max_p_row_nnz="
                               << apply_schur_mf.max_p_row_nnz
                               << ", max_p_col_nnz="
                               << apply_schur_mf.max_p_col_nnz
                               << ", scatter_entries="
                               << apply_schur_mf.scatter_entry_count
                               << ", gather_entries="
                               << apply_schur_mf.gather_entry_count
                               << ", max_scatter_nodes_per_fab="
                               << apply_schur_mf.max_scatter_nodes_per_fab
                               << ", max_gather_nodes_per_fab="
                               << apply_schur_mf.max_gather_nodes_per_fab;
                            emit(os.str());
                        }
                        {
                            Vector<Real> const dense_px =
                                apply_schur_mf.prolong_dense_reference(xc);
                            Vector<Real> const sparse_px =
                                apply_schur_mf.prolong_sparse(xc);
                            Vector<Real> const dense_pt =
                                apply_schur_mf.restrict_dense_reference(rhs_level);
                            Vector<Real> const sparse_pt =
                                apply_schur_mf.restrict_sparse(rhs_level);
                            Real px_diff2 = Real(0.0);
                            Real px_ref2 = Real(0.0);
                            for (Long i = 0; i < nlev_dof; ++i) {
                                Real const d =
                                    sparse_px[static_cast<std::size_t>(i)] -
                                    dense_px[static_cast<std::size_t>(i)];
                                px_diff2 += d*d;
                                px_ref2 += dense_px[static_cast<std::size_t>(i)] *
                                           dense_px[static_cast<std::size_t>(i)];
                            }
                            Real pt_diff2 = Real(0.0);
                            Real pt_ref2 = Real(0.0);
                            for (Long c = 0; c < nc_level; ++c) {
                                Real const d =
                                    sparse_pt[static_cast<std::size_t>(c)] -
                                    dense_pt[static_cast<std::size_t>(c)];
                                pt_diff2 += d*d;
                                pt_ref2 += dense_pt[static_cast<std::size_t>(c)] *
                                           dense_pt[static_cast<std::size_t>(c)];
                            }
                            std::ostringstream os;
                            os << "diag_hall_level_harmonic_mf_sparse_p_check: px_rel_diff="
                               << std::sqrt(amrex::max(Real(0.0), px_diff2)) /
                                  amrex::max(Real(1.e-300),
                                             std::sqrt(amrex::max(Real(0.0), px_ref2)))
                               << ", pt_rel_diff="
                               << std::sqrt(amrex::max(Real(0.0), pt_diff2)) /
                                  amrex::max(Real(1.e-300),
                                             std::sqrt(amrex::max(Real(0.0), pt_ref2)));
                            emit(os.str());
                        }

                        Vector<Real> const dense_probe = mat_vec(smat_level, xc, nc_level);
                        Vector<Real> const mf_probe = apply_schur_mf(xc);
                        Real mf_diff2 = Real(0.0);
                        Real mf_ref2 = Real(0.0);
                        for (Long c = 0; c < nc_level; ++c) {
                            Real const d =
                                mf_probe[static_cast<std::size_t>(c)] -
                                dense_probe[static_cast<std::size_t>(c)];
                            mf_diff2 += d*d;
                            mf_ref2 += dense_probe[static_cast<std::size_t>(c)] *
                                       dense_probe[static_cast<std::size_t>(c)];
                        }
                        {
                            std::ostringstream os;
                            os << "diag_hall_level_harmonic_mf_apply_check: probe_rel_diff="
                               << std::sqrt(amrex::max(Real(0.0), mf_diff2)) /
                                  amrex::max(Real(1.e-300),
                                             std::sqrt(amrex::max(Real(0.0), mf_ref2)));
                            emit(os.str());
                        }

                        TailExactSolveResult mfsolve =
                            solve_apply_bicgstab(apply_schur_mf, rhs_h_level, nc_level,
                                                 hall_diag_level_harmonic_krylov_tol,
                                                 hall_diag_level_harmonic_krylov_max_iter);
                        {
                            std::ostringstream os;
                            os << "diag_hall_level_harmonic_mf_krylov_solve: solver_type=matrix_free_bicgstab"
                               << ", ok=" << static_cast<int>(mfsolve.ok)
                               << ", residual_norm=" << mfsolve.residual_norm
                               << ", relative_residual=" << mfsolve.relative_residual
                               << ", iterations=" << mfsolve.iterations
                               << ", failure_reason="
                               << (mfsolve.failure.empty() ? "none" : mfsolve.failure);
                            emit(os.str());
                        }
                        if (mfsolve.ok &&
                            mfsolve.relative_residual <= hall_diag_level_harmonic_krylov_tol)
                        {
                            Vector<Real> full_mf_x = prolong_level_dense(mfsolve.x);
                            if (hall_diag_level_harmonic_particular != 0) {
                                for (Long i = 0; i < nlev_dof; ++i) {
                                    full_mf_x[static_cast<std::size_t>(i)] +=
                                        g_level_full[static_cast<std::size_t>(i)];
                                }
                            }
                            Vector<Real> after_mf(static_cast<std::size_t>(nlev_dof),
                                                  Real(0.0));
                            for (Long i = 0; i < nlev_dof; ++i) {
                                Real ax = Real(0.0);
                                for (Long j = 0; j < nlev_dof; ++j) {
                                    ax += a_level[static_cast<std::size_t>(i*nlev_dof+j)] *
                                          full_mf_x[static_cast<std::size_t>(j)];
                                }
                                after_mf[static_cast<std::size_t>(i)] =
                                    rhs_level[static_cast<std::size_t>(i)] - ax;
                            }
                            RAPSplitNorms const before_mf = dense_split_level(rhs_level);
                            RAPSplitNorms const after_mf_n = dense_split_level(after_mf);
                            emit("diag_hall_level_harmonic_mf_krylov_residual_split_header: label global eb_near sliver_near regular_interior global_count eb_count sliver_count regular_count");
                            {
                                std::ostringstream os;
                                os << "diag_hall_level_harmonic_mf_krylov_residual_split: before"
                                   << " " << before_mf.global << " " << before_mf.eb
                                   << " " << before_mf.sliver << " " << before_mf.regular
                                   << " " << before_mf.global_count << " " << before_mf.eb_count
                                   << " " << before_mf.sliver_count << " " << before_mf.regular_count;
                                emit(os.str());
                            }
                            {
                                std::ostringstream os;
                                os << "diag_hall_level_harmonic_mf_krylov_residual_split: after"
                                   << " " << after_mf_n.global << " " << after_mf_n.eb
                                   << " " << after_mf_n.sliver << " " << after_mf_n.regular
                                   << " " << after_mf_n.global_count << " " << after_mf_n.eb_count
                                   << " " << after_mf_n.sliver_count << " " << after_mf_n.regular_count;
                                emit(os.str());
                            }
                            {
                                std::ostringstream os;
                                os << "diag_hall_level_harmonic_mf_krylov_residual_ratio: global="
                                   << ratio(after_mf_n.global, before_mf.global)
                                   << ", eb_near=" << ratio(after_mf_n.eb, before_mf.eb)
                                   << ", sliver_near=" << ratio(after_mf_n.sliver, before_mf.sliver)
                                   << ", regular=" << ratio(after_mf_n.regular, before_mf.regular);
                                emit(os.str());
                            }
                            Long const before_mf_bad = nonfinite_count(rhs_level);
                            Long const after_mf_bad = nonfinite_count(after_mf);
                            {
                                std::ostringstream os;
                                os << "diag_hall_level_harmonic_mf_krylov_nonfinite: before_count="
                                   << before_mf_bad << ", after_count=" << after_mf_bad;
                                emit(os.str());
                            }
                            bool const mf_finite = (before_mf_bad == 0 && after_mf_bad == 0);
                            bool const mf_global_reduces =
                                after_mf_n.global < before_mf.global;
                            bool const mf_eb_reduces = after_mf_n.eb < before_mf.eb;
                            bool const mf_sliver_inject =
                                (before_mf.sliver == Real(0.0) &&
                                 after_mf_n.sliver >
                                 Real(1.e-10)*amrex::max(before_mf.global, Real(1.0)));
                            bool const mf_regular_inject =
                                (before_mf.regular == Real(0.0) &&
                                 after_mf_n.regular >
                                 Real(1.e-10)*amrex::max(before_mf.global, Real(1.0)));
                            if (mf_finite && mf_global_reduces && mf_eb_reduces &&
                                !mf_sliver_inject && !mf_regular_inject)
                            {
                                emit("diag_hall_level_harmonic_mf_krylov_conclusion: A matrix-free BiCGStab reproduces valid level-L harmonic correction.");
                            } else if (mf_finite && mf_global_reduces) {
                                emit("diag_hall_level_harmonic_mf_krylov_conclusion: B matrix-free BiCGStab reduces global residual but fails one protected-region criterion.");
                            } else {
                                emit("diag_hall_level_harmonic_mf_krylov_conclusion: B matrix-free BiCGStab correction does not reduce global effective residual.");
                            }
                        } else {
                            emit("diag_hall_level_harmonic_mf_krylov_conclusion: C matrix-free BiCGStab did not solve S accurately enough.");
                        }
                        {
                            std::ostringstream os;
                            os << "diag_hall_level_harmonic_mf_apply_stats: calls="
                               << apply_schur_mf.apply_count
                               << ", seconds=" << apply_schur_mf.apply_time
                               << ", seconds_per_call="
                               << (apply_schur_mf.apply_count > 0
                                   ? apply_schur_mf.apply_time /
                                     Real(apply_schur_mf.apply_count)
                                   : Real(0.0));
                            emit(os.str());
                        }
                        {
                            std::ostringstream os;
                            os << "diag_hall_level_harmonic_mf_phase_stats: calls="
                               << apply_schur_mf.apply_count
                               << ", prolong_seconds="
                               << apply_schur_mf.prolong_time
                               << ", scatter_seconds="
                               << apply_schur_mf.scatter_time
                               << ", fillboundary_seconds="
                               << apply_schur_mf.fillboundary_time
                               << ", fapply_seconds="
                               << apply_schur_mf.fapply_time
                               << ", gather_seconds="
                               << apply_schur_mf.gather_time
                               << ", reduce_seconds="
                               << apply_schur_mf.reduce_time
                               << ", restrict_seconds="
                               << apply_schur_mf.restrict_time;
                            emit(os.str());
                        }
                    }
                } else {
                    level_ok = false;
                    level_failure = "S_solve_failed_reason_" +
                        (lsolve.failure.empty() ? std::string("bad_residual")
                                                : lsolve.failure);
                }
            }
        }

        if (!level_ok) {
            emit(std::string("diag_hall_level_harmonic_conclusion: C inconclusive because ") +
                 level_failure);
        }
    }

    TailExactSolveResult solve = solve_dense_lu(amat, rhs_tail, ndof);
    std::string solver_type = "dense_lu";
    std::string fallback_status = "not_attempted";
    if (!solve.ok || solve.relative_residual > hall_diag_tail_exact_tol) {
        TailExactSolveResult rr_solve = solve_dense_rank_revealing(amat, rhs_tail, ndof);
        fallback_status = std::string("dense_rank_revealing_ok=") +
            std::to_string(static_cast<int>(rr_solve.ok)) +
            "_rel=" + std::to_string(rr_solve.relative_residual) +
            "_reason=" + (rr_solve.failure.empty() ? std::string("none") : rr_solve.failure);
        if (rr_solve.ok &&
            (!solve.ok || rr_solve.relative_residual < solve.relative_residual))
        {
            solve = std::move(rr_solve);
            solver_type = "dense_rank_revealing";
        }
    }
    {
        std::ostringstream os;
        os << "diag_hall_tail_exact_solve: solver_type=" << solver_type
           << ", ok=" << static_cast<int>(solve.ok)
           << ", residual_norm=" << solve.residual_norm
           << ", relative_residual=" << solve.relative_residual
           << ", iterations=0"
           << ", failure_reason=" << (solve.failure.empty() ? "none" : solve.failure)
           << ", fallback_status=" << fallback_status;
        emit(os.str());
    }
    if (!solve.ok || solve.relative_residual > hall_diag_tail_exact_tol) {
        emit("diag_hall_tail_exact_conclusion: C inconclusive because exact tail system was not solved accurately enough.");
        if (!hall_diag_tail_exact_report.empty() && ParallelDescriptor::IOProcessor()) {
            std::ofstream ofs(hall_diag_tail_exact_report);
            ofs << report.str();
        }
        return;
    }

    if (hall_diag_tail_exact_dump_column_influence) {
        for (Long col = 0; col < ndof; ++col) {
            col_metrics[static_cast<std::size_t>(col)].coeff =
                solve.x[static_cast<std::size_t>(col)];
        }
        emit_top_columns("global_solution_contribution",
                         [] (TailColumnMetric const& cm) {
                             return std::abs(cm.coeff) * cm.global;
                         });
        emit_top_columns("eb_solution_contribution",
                         [] (TailColumnMetric const& cm) {
                             return std::abs(cm.coeff) * cm.eb;
                         });
        emit_top_columns("sliver_solution_contribution",
                         [] (TailColumnMetric const& cm) {
                             return std::abs(cm.coeff) * cm.sliver;
                         });
        emit_top_columns("regular_solution_contribution",
                         [] (TailColumnMetric const& cm) {
                             return std::abs(cm.coeff) * cm.regular;
                         });
    }

    MultiFab e_tail(tail_ba, tail_dm, 1, 1, MFInfo().SetArena(The_Managed_Arena()));
    e_tail.setVal(Real(0.0));
    for (Long row = 0; row < ndof; ++row) {
        set_node_all_copies(e_tail, nodes[static_cast<std::size_t>(row)],
                            solve.x[static_cast<std::size_t>(row)]);
    }
    e_tail.FillBoundary(linop.Geom(0, mglev).periodicity());
    linop.maskGalerkinTailBottom(e_tail);

    MultiFab e_eff(tail_ba, tail_dm, 1, 4, MFInfo().SetArena(The_Managed_Arena()));
    e_eff.setVal(Real(0.0));
    linop.expandGalerkinTailBottom(e_eff, e_tail);

    MultiFab ae(tail_ba, tail_dm, 1, 0, MFInfo().SetArena(The_Managed_Arena()));
    ae.setVal(Real(0.0));
    if (linop.diagnosticIsEBFVMAggregatedLevel(0, mglev)) {
        linop.FapplyAggregatedLevel(0, mglev, ae, e_eff);
    } else {
        linop.FapplyFull(0, mglev, ae, e_eff);
    }

    MultiFab after(rlev[mglev]->boxArray(), rlev[mglev]->DistributionMap(), 1, 0,
                   MFInfo().SetArena(The_Managed_Arena()));
    after.setVal(Real(0.0));
    MultiFab::Copy(after, *rlev[mglev], 0, 0, 1, 0);
    MultiFab::Subtract(after, ae, 0, 0, 1, 0);
    Gpu::streamSynchronize();

    auto f_owner_raw = MLNodeLinOp::makeOwnerMask(
        rlev[mglev]->boxArray(), rlev[mglev]->DistributionMap(), linop.Geom(0, mglev));
    iMultiFab f_owner(f_owner_raw->boxArray(), f_owner_raw->DistributionMap(), 1, 0,
                      MFInfo().SetArena(The_Managed_Arena()));
    f_owner.setVal(0);
    f_owner.ParallelCopy(*f_owner_raw, 0, 0, 1, IntVect(0), IntVect(0),
                         linop.Geom(0, mglev).periodicity());

    iMultiFab active_cat(f_owner.boxArray(), f_owner.DistributionMap(), 1, 0,
                         MFInfo().SetArena(The_Managed_Arena()));
    iMultiFab eb_cat(active_cat.boxArray(), active_cat.DistributionMap(), 1, 0,
                     MFInfo().SetArena(The_Managed_Arena()));
    iMultiFab sliver_cat(active_cat.boxArray(), active_cat.DistributionMap(), 1, 0,
                         MFInfo().SetArena(The_Managed_Arena()));
    iMultiFab regular_cat(active_cat.boxArray(), active_cat.DistributionMap(), 1, 0,
                          MFInfo().SetArena(The_Managed_Arena()));
    active_cat.setVal(0);
    eb_cat.setVal(0);
    sliver_cat.setVal(0);
    regular_cat.setVal(0);

    Geometry const& fgeom = linop.Geom(0, mglev);
    int const nr_f = fgeom.Domain().length(0);
    int const nz_f = fgeom.Domain().length(1);
    int const nr_c = amrex::max(1, nr_f/2);
    int const nz_c = amrex::max(1, nz_f/2);
    Real const dr_c = (rhi-rlo) / Real(nr_c);
    Real const dz_c = (zhi-zlo) / Real(nz_c);
    Vector<std::array<Real,6> > fgeom_chain;
    Vector<std::array<Real,6> > cgeom_chain;
    {
        auto geom_chain = analyticLevelGeometry(nr, nz);
        int cur_nr = nr;
        int cur_nz = nz;
        if (mglev == 0) {
            fgeom_chain = geom_chain;
        }
        for (int lev = 1; lev <= mglev+1; ++lev) {
            geom_chain = coarsenLevelGeometry(geom_chain, cur_nr, cur_nz);
            cur_nr = amrex::max(1, cur_nr/2);
            cur_nz = amrex::max(1, cur_nz/2);
            if (lev == mglev) {
                fgeom_chain = geom_chain;
            }
            if (lev == mglev+1) {
                cgeom_chain = geom_chain;
            }
        }
    }
    auto fidx = [nr_f] (int i, int j) noexcept { return i + (nr_f+1)*j; };
    auto cidx_l = [nr_c] (int i, int j) noexcept { return i + (nr_c+1)*j; };
    auto regular_area = [] (int i, int j, int nr_l, int nz_l,
                            Real dr_l, Real dz_l) noexcept
    {
        Real const wr = (i == 0 || i == nr_l) ? Real(0.5)*dr_l : dr_l;
        Real const wz = (j == 0 || j == nz_l) ? Real(0.5)*dz_l : dz_l;
        return wr*wz;
    };
    auto is_eb_near = [&] (int i, int j) noexcept
    {
        for (int jj = amrex::max(0,j-1); jj <= amrex::min(nz_f,j+1); ++jj) {
            for (int ii = amrex::max(0,i-1); ii <= amrex::min(nr_f,i+1); ++ii) {
                if (fgeom_chain[fidx(ii,jj)][5] > Real(0.0)) {
                    return true;
                }
            }
        }
        return false;
    };
    auto is_sliver_near = [&] (int i, int j) noexcept
    {
        int const ci0 = amrex::min(nr_c, amrex::max(0, i/2));
        int const cj0 = amrex::min(nz_c, amrex::max(0, j/2));
        for (int cj = amrex::max(0,cj0-1); cj <= amrex::min(nz_c,cj0+1); ++cj) {
            for (int ci = amrex::max(0,ci0-1); ci <= amrex::min(nr_c,ci0+1); ++ci) {
                Real const cv = cgeom_chain[cidx_l(ci,cj)][0];
                Real const ar = regular_area(ci, cj, nr_c, nz_c, dr_c, dz_c);
                if (cv > Real(0.0) && ar > Real(0.0) &&
                    cv/ar < hall_diag_mg_chain_tiny_vratio)
                {
                    return true;
                }
            }
        }
        return false;
    };

    for (MFIter mfi(active_cat); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& aa = active_cat.array(mfi);
        auto const& ea = eb_cat.array(mfi);
        auto const& sa = sliver_cat.array(mfi);
        auto const& ra = regular_cat.array(mfi);
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                bool const active = fgeom_chain[fidx(i,j)][0] > Real(0.0);
                bool const eb_near = active && is_eb_near(i, j);
                bool const sliver_near = active && is_sliver_near(i, j);
                aa(i,j,0) = active ? 1 : 0;
                ea(i,j,0) = eb_near ? 1 : 0;
                sa(i,j,0) = sliver_near ? 1 : 0;
                ra(i,j,0) = (active && !eb_near && !sliver_near) ? 1 : 0;
            }
        }
    }

    iMultiFab active_owner(active_cat.boxArray(), active_cat.DistributionMap(), 1, 0,
                           MFInfo().SetArena(The_Managed_Arena()));
    iMultiFab eb_owner(active_cat.boxArray(), active_cat.DistributionMap(), 1, 0,
                       MFInfo().SetArena(The_Managed_Arena()));
    iMultiFab sliver_owner(active_cat.boxArray(), active_cat.DistributionMap(), 1, 0,
                           MFInfo().SetArena(The_Managed_Arena()));
    iMultiFab regular_owner(active_cat.boxArray(), active_cat.DistributionMap(), 1, 0,
                            MFInfo().SetArena(The_Managed_Arena()));
    combine_owner_category_mask(active_owner, f_owner, active_cat);
    combine_owner_category_mask(eb_owner, f_owner, eb_cat);
    combine_owner_category_mask(sliver_owner, f_owner, sliver_cat);
    combine_owner_category_mask(regular_owner, f_owner, regular_cat);

    auto split_norm = [&] (MultiFab const& mf) {
        RAPSplitNorms n;
        n.global = masked_norm(f_owner, mf);
        n.eb = masked_norm(eb_owner, mf);
        n.sliver = masked_norm(sliver_owner, mf);
        n.regular = masked_norm(regular_owner, mf);
        n.global_count = f_owner.sum(0, 0, false);
        n.eb_count = eb_owner.sum(0, 0, false);
        n.sliver_count = sliver_owner.sum(0, 0, false);
        n.regular_count = regular_owner.sum(0, 0, false);
        return n;
    };

    RAPSplitNorms const before_n = split_norm(*rlev[mglev]);
    RAPSplitNorms const after_n = split_norm(after);
    bool const before_nan = rlev[mglev]->contains_nan(0, 1, IntVect(0), false);
    bool const before_inf = rlev[mglev]->contains_inf(0, 1, IntVect(0), false);
    bool const after_nan = after.contains_nan(0, 1, IntVect(0), false);
    bool const after_inf = after.contains_inf(0, 1, IntVect(0), false);

    if (hall_diag_tail_exact_dump_residual_split) {
        emit("diag_hall_tail_exact_residual_split_header: label global eb_near sliver_near regular_interior global_count eb_count sliver_count regular_count");
        {
            std::ostringstream os;
            os << "diag_hall_tail_exact_residual_split: before"
               << " " << before_n.global << " " << before_n.eb
               << " " << before_n.sliver << " " << before_n.regular
               << " " << before_n.global_count << " " << before_n.eb_count
               << " " << before_n.sliver_count << " " << before_n.regular_count;
            emit(os.str());
        }
        {
            std::ostringstream os;
            os << "diag_hall_tail_exact_residual_split: after"
               << " " << after_n.global << " " << after_n.eb
               << " " << after_n.sliver << " " << after_n.regular
               << " " << after_n.global_count << " " << after_n.eb_count
               << " " << after_n.sliver_count << " " << after_n.regular_count;
            emit(os.str());
        }
    }
    {
        std::ostringstream os;
        os << "diag_hall_tail_exact_residual_ratio: global="
           << ratio(after_n.global, before_n.global)
           << ", eb_near=" << ratio(after_n.eb, before_n.eb)
           << ", sliver_near=" << ratio(after_n.sliver, before_n.sliver)
           << ", regular=" << ratio(after_n.regular, before_n.regular);
        emit(os.str());
    }
    {
        std::ostringstream os;
        os << "diag_hall_tail_exact_nonfinite: before_nan=" << static_cast<int>(before_nan)
           << ", before_inf=" << static_cast<int>(before_inf)
           << ", after_nan=" << static_cast<int>(after_nan)
           << ", after_inf=" << static_cast<int>(after_inf);
        emit(os.str());
    }

    bool const finite = !before_nan && !before_inf && !after_nan && !after_inf;
    bool const global_reduces = after_n.global < before_n.global;
    bool const sliver_inject =
        (before_n.sliver == Real(0.0) &&
         after_n.sliver > Real(1.e-10)*amrex::max(before_n.global, Real(1.0)));
    if (finite && global_reduces && !sliver_inject) {
        emit("diag_hall_tail_exact_conclusion: A exact tail correction reduces level-L residual; current P/R space is usable and bottom solver/preconditioner is the likely issue.");
    } else if (finite && global_reduces && sliver_inject) {
        emit("diag_hall_tail_exact_conclusion: B exact tail correction reduces global residual but injects abnormal sliver-neighborhood residual; current P/aggregate space is not acceptable.");
    } else {
        emit("diag_hall_tail_exact_conclusion: B exact tail correction does not reduce level-L residual; current P/aggregate space is not acceptable.");
    }

    if (!hall_diag_tail_exact_report.empty() && ParallelDescriptor::IOProcessor()) {
        std::ofstream ofs(hall_diag_tail_exact_report);
        ofs << report.str();
    }
}

void
MyTest::solveMMS ()
{
    initSolverData();
    fillProblem();
    fillEBNodalGeom();

    LPInfo info;
    info.setMaxCoarseningLevel(max_coarsening_level);
    if (do_semicoarsening != 0) {
        int const nsc = (max_semicoarsening_level > 0)
            ? max_semicoarsening_level : max_coarsening_level;
        info.setSemicoarsening(true);
        info.setMaxSemicoarseningLevel(nsc);
        info.setSemicoarseningDirection(semicoarsening_direction);
        if (hall_verbosity >= 1) {
            Print() << "diag_hall_semicoarsening: enabled max_level=" << nsc
                    << " direction=" << semicoarsening_direction << "\n";
        }
    }

    Vector<Geometry> pgeom{geom};
    Vector<BoxArray> pgrids{grids};
    Vector<DistributionMapping> pdmap{dmap};
    Vector<EBFArrayBoxFactory const*> pfac{factory.get()};

    HallRZDiagnosticLinOp linop(pgeom, pgrids, pdmap, info, pfac);
    Array<LinOpBCType,AMREX_SPACEDIM> lobc{
        AMREX_D_DECL(LinOpBCType::inhomogNeumann, LinOpBCType::Dirichlet, LinOpBCType::Dirichlet)};
    Array<LinOpBCType,AMREX_SPACEDIM> hibc{
        AMREX_D_DECL(hall_robin_rhi ? LinOpBCType::Robin : LinOpBCType::Dirichlet,
                     hall_robin_zhi ? LinOpBCType::Robin : LinOpBCType::Dirichlet,
                     LinOpBCType::Dirichlet)};
    linop.setDomainBC(lobc, hibc);
    linop.setSigma({AMREX_D_DECL(sigma,sigma,1.0_rt)});
    linop.setRZ(true);
    linop.setLevelBC(0, &neumann_bc, &robin_a, &robin_b, &robin_f);
    linop.setEBFVMForce(true);
    if (hall_eb_bc_type == 0) {
        linop.setEBInhomogNeumann(0, eb_gn_cc);
    } else if (hall_eb_bc_type == 1) {
        linop.setEBFVMDirichlet(0, eb_phi_cc);
    } else {
        linop.setEBFVMRobin(0, eb_robin_a_cc, eb_robin_b_cc, eb_robin_f_cc);
    }
    linop.setEBInhomogNeumannLengthMode(eb_len_mode);
    linop.setEBInhomogNeumannFluxScale(eb_flux_scale);
    linop.setEBNodalGeometry(0, 0, eb_node_geom);
    setAnalyticCoarseGeometry(linop);

    if (hall_verbosity >= 1) {
        Print() << "diag_hall_eb_bc: type=" << hall_eb_bc_type
                << ", robin_a0=" << hall_eb_robin_a0
                << ", robin_a1=" << hall_eb_robin_a1
                << ", robin_b0=" << hall_eb_robin_b0
                << ", robin_b1=" << hall_eb_robin_b1 << "\n";
    }

    if (diag_eb_flux_balance && hall_eb_bc_type == 0) {
        auto dx = geom.CellSizeArray();
        auto plo = geom.ProbLoArray();
        Real q_total = ParallelDescriptor::IOProcessor()
            ? analyticEBFluxRZIntegral() : Real(0.0);
        ParallelDescriptor::ReduceRealSum(q_total);

        MultiFab rhs_all(rhs.boxArray(), rhs.DistributionMap(), 1, 0,
                         MFInfo().SetArena(The_Managed_Arena()));
        rhs_all.setVal(0.0);
        linop.diagnosticApplyInhomogNeumannTerm(0, rhs_all);
        MultiFab rhs_dom(rhs.boxArray(), rhs.DistributionMap(), 1, 0,
                         MFInfo().SetArena(The_Managed_Arena()));
        rhs_dom.setVal(0.0);
        linop.clearEBInhomogNeumann(0);
        linop.diagnosticApplyInhomogNeumannTerm(0, rhs_dom);
        linop.setEBInhomogNeumann(0, eb_gn_cc);
        MultiFab rhs_eb(rhs.boxArray(), rhs.DistributionMap(), 1, 0,
                        MFInfo().SetArena(The_Managed_Arena()));
        MultiFab::Copy(rhs_eb, rhs_all, 0, 0, 1, 0);
        MultiFab::Subtract(rhs_eb, rhs_dom, 0, 0, 1, 0);

        Real q_added = 0.0;
        Box const nd = surroundingNodes(geom.Domain());
        int const ilo = nd.smallEnd(0);
        auto const& owner_ba = rhs_eb.boxArray();
        for (MFIter mfi(rhs_eb); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.validbox();
            auto const& ra = rhs_eb.const_array(mfi);
            auto const& ga = eb_node_geom.const_array(mfi);
            int const owner_box = mfi.index();
            for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                    Real V = ga(i,j,0,0);
                    if (!hostOwnerNode(owner_ba, owner_box, i, j) || V <= Real(0.0)) {
                        continue;
                    }
                    Real rnode = plo[0] + Real(i)*dx[0];
                    Real rcv = (i == ilo) ? Real(0.25)*dx[0] : amrex::max(rnode, Real(0.25)*dx[0]);
                    q_added += V * rcv * ra(i,j,0);
                }
            }
        }
        ParallelDescriptor::ReduceRealSum(q_added);
        Real eps_q = std::abs(q_total-q_added) / amrex::max(Real(1.e-50), std::abs(q_total));
        last_q_eb_total = q_total;
        last_q_eb_added = q_added;
        last_q_eb_diff = q_total - q_added;
        last_q_eb_eps = eps_q;
        if (hall_verbosity >= 1) {
            Print() << "diag_eb_flux_balance: q_EB_total_RZ=" << q_total
                    << ", q_EB_added_RZ=" << q_added
                    << ", q_EB_diff_RZ=" << last_q_eb_diff
                    << ", eps_q=" << eps_q << "\n";
        }
    } else if (diag_eb_flux_balance && hall_verbosity >= 1) {
        Print() << "diag_eb_flux_balance: skipped for hall_eb_bc_type="
                << hall_eb_bc_type << "\n";
    }

    MLMG mlmg(linop);
    mlmg.setVerbose(verbose);
    mlmg.setBottomVerbose(bottom_verbose);
    mlmg.setMaxIter(max_iter);
    if (bottom_solver_type >= 0) {
        mlmg.setBottomSolver(static_cast<BottomSolver>(bottom_solver_type));
    }
    if (bottom_max_iter >= 0) {
        mlmg.setBottomMaxIter(bottom_max_iter);
    }
    if (bottom_rel_tol >= Real(0.0)) {
        mlmg.setBottomTolerance(bottom_rel_tol);
    }
    if (bottom_abs_tol >= Real(0.0)) {
        mlmg.setBottomToleranceAbs(bottom_abs_tol);
    }
    if (bottom_smooth >= 0) {
        mlmg.setBottomSmooth(bottom_smooth);
    }
    if (final_smooth >= 0) {
        mlmg.setFinalSmooth(final_smooth);
    }

    if (hall_diag_tail_exact) {
        runTailExactDiagnostics(linop);
        if (hall_diag_tail_exact_only || hall_diag_tail_exact_disable_mg_solve) {
            return;
        }
    }

    if (hall_diag_tail) {
        runTailDiagnostics(linop);
        if (hall_diag_tail_only) {
            return;
        }
    }

    if (hall_diag_rap) {
        runRAPDiagnostics(linop);
        if (hall_diag_rap_only) {
            return;
        }
    }

    if (hall_apply_exact_diag) {
        MultiFab exact(phi.boxArray(), phi.DistributionMap(), 1, 1,
                       MFInfo().SetArena(The_Managed_Arena()), *factory);
        MultiFab aexact(phi.boxArray(), phi.DistributionMap(), 1, 0,
                        MFInfo().SetArena(The_Managed_Arena()), *factory);
        MultiFab rhs_work(rhs.boxArray(), rhs.DistributionMap(), 1, 0,
                          MFInfo().SetArena(The_Managed_Arena()), *factory);
        MultiFab diff(rhs.boxArray(), rhs.DistributionMap(), 1, 0,
                      MFInfo().SetArena(The_Managed_Arena()), *factory);
        MultiFab sum(rhs.boxArray(), rhs.DistributionMap(), 1, 0,
                     MFInfo().SetArena(The_Managed_Arena()), *factory);
        auto dx = geom.CellSizeArray();
        auto plo = geom.ProbLoArray();
        for (MFIter mfi(exact); mfi.isValid(); ++mfi) {
            Box const& bx = mfi.validbox();
            auto const& ea = exact.array(mfi);
            for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
                for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                    Real const r = plo[0] + Real(i)*dx[0];
                    Real const z = plo[1] + Real(j)*dx[1];
                    ea(i,j,0) = phiExact(r,z);
                }
            }
        }
        exact.FillBoundary(geom.periodicity());
        aexact.setVal(Real(0.0));
        mlmg.prepareForSolve(Vector<MultiFab*>{&phi}, Vector<MultiFab const*>{&rhs});
        linop.apply(0, 0, aexact, exact,
                    MLLinOpT<MultiFab>::BCMode::Inhomogeneous,
                    MLLinOpT<MultiFab>::StateMode::Solution);

        MultiFab::Copy(rhs_work, rhs, 0, 0, 1, 0);
        linop.diagnosticApplyInhomogNeumannTerm(0, rhs_work);
        bool const rhs_scaled = linop.scaleRHS(0, &rhs_work);
        ignore_unused(rhs_scaled);

        MultiFab::Copy(diff, aexact, 0, 0, 1, 0);
        MultiFab::Subtract(diff, rhs_work, 0, 0, 1, 0);
        MultiFab::Copy(sum, aexact, 0, 0, 1, 0);
        MultiFab::Add(sum, rhs_work, 0, 0, 1, 0);
        Real const linf = diff.norm0(0);
        Real const linf_plus = sum.norm0(0);
        Real const anorm = aexact.norm0(0);
        Real const rnorm = rhs_work.norm0(0);
        Print() << "diag_hall_apply_exact: linf=" << linf
                << ", linf_plus=" << linf_plus
                << ", apply_norm=" << anorm
                << ", rhs_norm=" << rnorm
                << ", eb_bc_type=" << hall_eb_bc_type
                << ", rhs_scaled=" << static_cast<int>(rhs_scaled) << "\n";
        if (hall_apply_exact_diag_only) {
            return;
        }
    }

    Vector<MultiFab*> pphi{&phi};
    Vector<MultiFab const*> prhs{&rhs};
    if (hall_pic_source_smoke && hall_tol_ref_diag) {
        Print() << "diag_tol_ref_begin: source_mode=" << hall_source_mode
                << ", ref_tol=" << hall_ref_tol << "\n";
        phi.setVal(Real(0.0));
        Real ref_resid = mlmg.solve(pphi, prhs, hall_ref_tol, abs_tol);
        Print() << "diag_tol_ref_reference: tol=" << hall_ref_tol
                << ", residual=" << ref_resid << "\n";
        checkSmokeDiagnostics(-1, nullptr);

        MultiFab ref_phi(phi.boxArray(), phi.DistributionMap(), 1, 1,
                         MFInfo().SetArena(The_Managed_Arena()));
        MultiFab::Copy(ref_phi, phi, 0, 0, 1, 0);
        ref_phi.FillBoundary(geom.periodicity());

        std::array<Real,5> const tols{{Real(1.e-6), Real(1.e-7), Real(1.e-8),
                                       Real(1.e-9), Real(1.e-10)}};
        for (Real tol : tols) {
            phi.setVal(Real(0.0));
            Print() << "diag_tol_ref_solve: tol=" << tol << "\n";
            Real resid = mlmg.solve(pphi, prhs, tol, abs_tol);
            Print() << "diag_tol_ref_residual: tol=" << tol
                    << ", residual=" << resid << "\n";
            checkSmokeDiagnostics(0, nullptr);
            compareToReference(ref_phi, tol);
        }
        return;
    }

    int const nsolve = hall_repeat_solve ? hall_repeat_count : 1;
    MultiFab prev_phi(phi.boxArray(), phi.DistributionMap(), 1, 0,
                      MFInfo().SetArena(The_Managed_Arena()));
    Real solve_time_total = Real(0.0);
    Real solve_time_min = std::numeric_limits<Real>::max();
    Real solve_time_max = Real(0.0);
    Long iter_total = 0;
    for (int k = 0; k < nsolve; ++k) {
        if (hall_pic_source_smoke && hall_vary_source) {
            fillPicSourceRHS(k);
        }
        if (hall_vary_eb_robin) {
            fillEBRobinBC(k);
            linop.setEBFVMRobin(0, eb_robin_a_cc, eb_robin_b_cc, eb_robin_f_cc);
        }
        if (hall_pic_source_smoke && k > 0) {
            MultiFab::Copy(prev_phi, phi, 0, 0, 1, 0);
        }
        Real const solve_start = amrex::second();
        Real resid = mlmg.solve(pphi, prhs, rel_tol, abs_tol);
        Real const solve_time = amrex::second() - solve_start;
        last_solve_iter = mlmg.getNumIters();
        last_solve_resid = resid;
        solve_time_total += solve_time;
        solve_time_min = amrex::min(solve_time_min, solve_time);
        solve_time_max = amrex::max(solve_time_max, solve_time);
        iter_total += last_solve_iter;
        if (hall_verbosity >= 1) {
            Print() << "MLMG final residual = " << resid << "\n";
        }
        if (hall_vary_eb_robin) {
            Print() << "diag_changing_eb_robin_solve: step=" << k
                    << ", solve_time_s=" << solve_time
                    << ", iter=" << last_solve_iter
                    << ", residual=" << resid << "\n";
        }
        if (hall_pic_source_smoke) {
            checkSmokeDiagnostics(k, (k > 0) ? &prev_phi : nullptr);
        } else {
            checkError();
        }
    }
    if (hall_vary_eb_robin) {
        Print() << "diag_changing_eb_robin_summary: nsolve=" << nsolve
                << ", total_solve_time_s=" << solve_time_total
                << ", avg_solve_time_s=" << solve_time_total / Real(nsolve)
                << ", min_solve_time_s=" << solve_time_min
                << ", max_solve_time_s=" << solve_time_max
                << ", avg_iter=" << Real(iter_total) / Real(nsolve)
                << ", last_residual=" << last_solve_resid << "\n";
    }
}

void
MyTest::checkError () const
{
    MultiFab sol(phi.boxArray(), phi.DistributionMap(), 1, 1,
                 MFInfo().SetArena(The_Managed_Arena()));
    MultiFab::Copy(sol, phi, 0, 0, 1, 1);
    sol.FillBoundary(geom.periodicity());

    MultiFab ex(phi.boxArray(), phi.DistributionMap(), 1, 0,
                MFInfo().SetArena(The_Managed_Arena()));
    MultiFab err(phi.boxArray(), phi.DistributionMap(), 1, 0,
                 MFInfo().SetArena(The_Managed_Arena()));
    auto dx = geom.CellSizeArray();
    auto plo = geom.ProbLoArray();
    for (MFIter mfi(ex); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& ea = ex.array(mfi);
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                Real r = plo[0] + Real(i)*dx[0];
                Real z = plo[1] + Real(j)*dx[1];
                ea(i,j,0) = phiExact(r,z);
            }
        }
    }
    MultiFab::Copy(err, sol, 0, 0, 1, 0);
    MultiFab::Subtract(err, ex, 0, 0, 1, 0);
    auto const& owner_ba = err.boxArray();
    Real err_inf = 0.0;
    Real ref_inf = 0.0;
    Real num = 0.0;
    Real den = 0.0;
    Real axis_max = 0.0;
    Real phi_min = std::numeric_limits<Real>::max();
    Real phi_max = -std::numeric_limits<Real>::max();
    Real er_min = std::numeric_limits<Real>::max();
    Real er_max = -std::numeric_limits<Real>::max();
    Real ez_min = std::numeric_limits<Real>::max();
    Real ez_max = -std::numeric_limits<Real>::max();
    Real er_num = 0.0;
    Real er_den = 0.0;
    Real ez_num = 0.0;
    Real ez_den = 0.0;
    Box const nd = surroundingNodes(geom.Domain());
    int const ilo = nd.smallEnd(0);
    int const ihi = nd.bigEnd(0);
    int const jlo = nd.smallEnd(1);
    int const jhi = nd.bigEnd(1);
    for (MFIter mfi(err); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& pa = sol.const_array(mfi);
        auto const& er = err.const_array(mfi);
        auto const& ref = ex.const_array(mfi);
        auto const& ga = eb_node_geom.const_array(mfi);
        int const owner_box = mfi.index();
        auto active = [&] (int ii, int jj) noexcept {
            return (ii >= ilo && ii <= ihi && jj >= jlo && jj <= jhi &&
                    ga(ii,jj,0,0) > Real(0.0));
        };
        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                Real V = ga(i,j,0,0);
                if (!hostOwnerNode(owner_ba, owner_box, i, j) || V <= Real(0.0)) {
                    continue;
                }
                err_inf = amrex::max(err_inf, std::abs(er(i,j,0)));
                ref_inf = amrex::max(ref_inf, std::abs(ref(i,j,0)));
                Real rnode = plo[0] + Real(i)*dx[0];
                Real rcv = (i == ilo) ? Real(0.25)*dx[0] : amrex::max(rnode, Real(0.25)*dx[0]);
                Real Veff = V * rcv;
                phi_min = amrex::min(phi_min, pa(i,j,0));
                phi_max = amrex::max(phi_max, pa(i,j,0));
                num += Veff * er(i,j,0) * er(i,j,0);
                den += Veff * ref(i,j,0) * ref(i,j,0);
                if (i <= ilo + 1) {
                    axis_max = amrex::max(axis_max, std::abs(er(i,j,0)));
                }

                bool have_er = false;
                Real er_numval = Real(0.0);
                if (i > ilo && i < ihi && active(i-1,j) && active(i+1,j)) {
                    er_numval = -(pa(i+1,j,0)-pa(i-1,j,0))/(Real(2.0)*dx[0]);
                    have_er = true;
                } else if (i == ilo && active(i+1,j)) {
                    er_numval = -(pa(i+1,j,0)-pa(i,j,0))/dx[0];
                    have_er = true;
                } else if (i == ihi && active(i-1,j)) {
                    er_numval = -(pa(i,j,0)-pa(i-1,j,0))/dx[0];
                    have_er = true;
                }
                if (have_er) {
                    Real const er_ex = -dPhiDr(rnode, plo[1] + Real(j)*dx[1]);
                    er_min = amrex::min(er_min, er_numval);
                    er_max = amrex::max(er_max, er_numval);
                    er_num += Veff * (er_numval-er_ex) * (er_numval-er_ex);
                    er_den += Veff * er_ex * er_ex;
                }

                bool have_ez = false;
                Real ez_numval = Real(0.0);
                if (j > jlo && j < jhi && active(i,j-1) && active(i,j+1)) {
                    ez_numval = -(pa(i,j+1,0)-pa(i,j-1,0))/(Real(2.0)*dx[1]);
                    have_ez = true;
                } else if (j == jlo && active(i,j+1)) {
                    ez_numval = -(pa(i,j+1,0)-pa(i,j,0))/dx[1];
                    have_ez = true;
                } else if (j == jhi && active(i,j-1)) {
                    ez_numval = -(pa(i,j,0)-pa(i,j-1,0))/dx[1];
                    have_ez = true;
                }
                if (have_ez) {
                    Real const ez_ex = -dPhiDz(rnode, plo[1] + Real(j)*dx[1]);
                    ez_min = amrex::min(ez_min, ez_numval);
                    ez_max = amrex::max(ez_max, ez_numval);
                    ez_num += Veff * (ez_numval-ez_ex) * (ez_numval-ez_ex);
                    ez_den += Veff * ez_ex * ez_ex;
                }
            }
        }
    }
    ParallelDescriptor::ReduceRealMax(err_inf);
    ParallelDescriptor::ReduceRealMax(ref_inf);
    ParallelDescriptor::ReduceRealSum(num);
    ParallelDescriptor::ReduceRealSum(den);
    ParallelDescriptor::ReduceRealMax(axis_max);
    ParallelDescriptor::ReduceRealMin(phi_min);
    ParallelDescriptor::ReduceRealMax(phi_max);
    ParallelDescriptor::ReduceRealMin(er_min);
    ParallelDescriptor::ReduceRealMax(er_max);
    ParallelDescriptor::ReduceRealMin(ez_min);
    ParallelDescriptor::ReduceRealMax(ez_max);
    ParallelDescriptor::ReduceRealSum(er_num);
    ParallelDescriptor::ReduceRealSum(er_den);
    ParallelDescriptor::ReduceRealSum(ez_num);
    ParallelDescriptor::ReduceRealSum(ez_den);
    Real rel_inf = err_inf / amrex::max(Real(1.e-50), ref_inf);
    Real rel_l2_vr = std::sqrt(num) / amrex::max(Real(1.e-50), std::sqrt(den));
    Real rel_l2_er = std::sqrt(er_num) / amrex::max(Real(1.e-50), std::sqrt(er_den));
    Real rel_l2_ez = std::sqrt(ez_num) / amrex::max(Real(1.e-50), std::sqrt(ez_den));
    Print() << "relLinf = " << rel_inf << "\n";
    Print() << "relL2_Vr = " << rel_l2_vr << "\n";
    Print() << "diag_axis_error: max_abs_r_lt_2h=" << axis_max << "\n";
    Print() << "diag_phi_range: min=" << phi_min << ", max=" << phi_max << "\n";
    Print() << "diag_E_range: Er_min=" << er_min << ", Er_max=" << er_max
            << ", Ez_min=" << ez_min << ", Ez_max=" << ez_max << "\n";
    Print() << "relL2_Er_Vr = " << rel_l2_er << "\n";
    Print() << "relL2_Ez_Vr = " << rel_l2_ez << "\n";
}

void
MyTest::checkSmokeDiagnostics (int repeat_iter, MultiFab const* prev_phi) const
{
    MultiFab sol(phi.boxArray(), phi.DistributionMap(), 1, 1,
                 MFInfo().SetArena(The_Managed_Arena()));
    MultiFab::Copy(sol, phi, 0, 0, 1, 1);
    sol.FillBoundary(geom.periodicity());

    MultiFab prev;
    if (prev_phi != nullptr) {
        prev.define(phi.boxArray(), phi.DistributionMap(), 1, 1,
                    MFInfo().SetArena(The_Managed_Arena()));
        MultiFab::Copy(prev, *prev_phi, 0, 0, 1, 0);
        prev.FillBoundary(geom.periodicity());
    }

    auto const& owner_ba = sol.boxArray();
    auto dx = geom.CellSizeArray();
    auto plo = geom.ProbLoArray();
    Box const nd = surroundingNodes(geom.Domain());
    int const ilo = nd.smallEnd(0);
    int const ihi = nd.bigEnd(0);
    int const jlo = nd.smallEnd(1);
    int const jhi = nd.bigEnd(1);

    Real phi_min = std::numeric_limits<Real>::max();
    Real phi_max = -std::numeric_limits<Real>::max();
    Real phi_sum = Real(0.0);
    Real vol_sum = Real(0.0);
    Real er_min = std::numeric_limits<Real>::max();
    Real er_max = -std::numeric_limits<Real>::max();
    Real ez_min = std::numeric_limits<Real>::max();
    Real ez_max = -std::numeric_limits<Real>::max();
    Real maxE_channel = Real(0.0);
    Real maxE_plume = Real(0.0);
    Real maxE_nearEB = Real(0.0);
    Real maxE_nearAxis = Real(0.0);
    Real dphi_num = Real(0.0);
    Real dphi_den = Real(0.0);
    Real dE_num = Real(0.0);
    Real dE_den = Real(0.0);
    Long nan_count = 0;
    Long inf_count = 0;

    for (MFIter mfi(sol); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& pa = sol.const_array(mfi);
        auto const& ga = eb_node_geom.const_array(mfi);
        int const owner_box = mfi.index();
        Array4<Real const> pprev;
        if (prev_phi != nullptr) {
            pprev = prev.const_array(mfi);
        }
        auto active = [&] (int ii, int jj) noexcept {
            return (ii >= ilo && ii <= ihi && jj >= jlo && jj <= jhi &&
                    ga(ii,jj,0,0) > Real(0.0));
        };
        auto er_at = [&] (Array4<Real const> const& a, int ii, int jj, bool& ok) noexcept {
            ok = false;
            if (ii > ilo && ii < ihi && active(ii-1,jj) && active(ii+1,jj)) {
                ok = true;
                return -(a(ii+1,jj,0)-a(ii-1,jj,0))/(Real(2.0)*dx[0]);
            }
            if (ii == ilo && active(ii+1,jj)) {
                ok = true;
                return -(a(ii+1,jj,0)-a(ii,jj,0))/dx[0];
            }
            if (ii == ihi && active(ii-1,jj)) {
                ok = true;
                return -(a(ii,jj,0)-a(ii-1,jj,0))/dx[0];
            }
            return Real(0.0);
        };
        auto ez_at = [&] (Array4<Real const> const& a, int ii, int jj, bool& ok) noexcept {
            ok = false;
            if (jj > jlo && jj < jhi && active(ii,jj-1) && active(ii,jj+1)) {
                ok = true;
                return -(a(ii,jj+1,0)-a(ii,jj-1,0))/(Real(2.0)*dx[1]);
            }
            if (jj == jlo && active(ii,jj+1)) {
                ok = true;
                return -(a(ii,jj+1,0)-a(ii,jj,0))/dx[1];
            }
            if (jj == jhi && active(ii,jj-1)) {
                ok = true;
                return -(a(ii,jj,0)-a(ii,jj-1,0))/dx[1];
            }
            return Real(0.0);
        };

        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                Real V = ga(i,j,0,0);
                if (!hostOwnerNode(owner_ba, owner_box, i, j) || V <= Real(0.0)) {
                    continue;
                }
                Real const rval = pa(i,j,0);
                if (std::isnan(rval)) { ++nan_count; continue; }
                if (!std::isfinite(rval)) { ++inf_count; continue; }
                Real const rnode = plo[0] + Real(i)*dx[0];
                Real const znode = plo[1] + Real(j)*dx[1];
                Real const rcv = (i == ilo) ? Real(0.25)*dx[0] : amrex::max(rnode, Real(0.25)*dx[0]);
                Real const Veff = V * rcv;
                phi_min = amrex::min(phi_min, rval);
                phi_max = amrex::max(phi_max, rval);
                phi_sum += Veff * rval;
                vol_sum += Veff;
                dphi_den += Veff * rval * rval;
                if (prev_phi != nullptr) {
                    Real const d = rval - pprev(i,j,0);
                    dphi_num += Veff * d * d;
                }

                bool okr = false, okz = false;
                Real const er = er_at(pa, i, j, okr);
                Real const ez = ez_at(pa, i, j, okz);
                if (!okr || !okz || !std::isfinite(er) || !std::isfinite(ez)) {
                    if ((okr && !std::isfinite(er)) || (okz && !std::isfinite(ez))) { ++inf_count; }
                    continue;
                }
                er_min = amrex::min(er_min, er);
                er_max = amrex::max(er_max, er);
                ez_min = amrex::min(ez_min, ez);
                ez_max = amrex::max(ez_max, ez);
                Real const emag = std::sqrt(er*er + ez*ez);
                if (znode < out && rnode > lob && rnode < hib) {
                    maxE_channel = amrex::max(maxE_channel, emag);
                }
                if (znode >= out) {
                    maxE_plume = amrex::max(maxE_plume, emag);
                }
                Real const deb = amrex::min(amrex::min(std::abs(rnode-lob), std::abs(rnode-hib)),
                                            std::abs(znode-out));
                if (deb < Real(2.0)*amrex::max(dx[0],dx[1])) {
                    maxE_nearEB = amrex::max(maxE_nearEB, emag);
                }
                if (rnode < Real(2.0)*dx[0]) {
                    maxE_nearAxis = amrex::max(maxE_nearAxis, emag);
                }
                dE_den += Veff * emag * emag;
                if (prev_phi != nullptr) {
                    bool okr0 = false, okz0 = false;
                    Real const er0 = er_at(pprev, i, j, okr0);
                    Real const ez0 = ez_at(pprev, i, j, okz0);
                    if (okr0 && okz0 && std::isfinite(er0) && std::isfinite(ez0)) {
                        dE_num += Veff * ((er-er0)*(er-er0) + (ez-ez0)*(ez-ez0));
                    }
                }
            }
        }
    }

    ParallelDescriptor::ReduceRealMin(phi_min);
    ParallelDescriptor::ReduceRealMax(phi_max);
    ParallelDescriptor::ReduceRealSum(phi_sum);
    ParallelDescriptor::ReduceRealSum(vol_sum);
    ParallelDescriptor::ReduceRealMin(er_min);
    ParallelDescriptor::ReduceRealMax(er_max);
    ParallelDescriptor::ReduceRealMin(ez_min);
    ParallelDescriptor::ReduceRealMax(ez_max);
    ParallelDescriptor::ReduceRealMax(maxE_channel);
    ParallelDescriptor::ReduceRealMax(maxE_plume);
    ParallelDescriptor::ReduceRealMax(maxE_nearEB);
    ParallelDescriptor::ReduceRealMax(maxE_nearAxis);
    ParallelDescriptor::ReduceRealSum(dphi_num);
    ParallelDescriptor::ReduceRealSum(dphi_den);
    ParallelDescriptor::ReduceRealSum(dE_num);
    ParallelDescriptor::ReduceRealSum(dE_den);
    ParallelDescriptor::ReduceLongSum(nan_count);
    ParallelDescriptor::ReduceLongSum(inf_count);

    Real const phi_mean = phi_sum / amrex::max(Real(1.e-50), vol_sum);
    Real const rel_dphi = (prev_phi == nullptr) ? Real(0.0)
        : std::sqrt(dphi_num) / amrex::max(Real(1.e-50), std::sqrt(dphi_den));
    Real const rel_dE = (prev_phi == nullptr) ? Real(0.0)
        : std::sqrt(dE_num) / amrex::max(Real(1.e-50), std::sqrt(dE_den));
    if (hall_verbosity == 0) {
        Real const emax = amrex::max(amrex::max(maxE_channel, maxE_plume),
                                    amrex::max(maxE_nearEB, maxE_nearAxis));
        Print() << "pic_smoke_summary: step=" << repeat_iter
                << ", iter=" << last_solve_iter
                << ", residual=" << last_solve_resid
                << ", q_EB_diff_RZ=" << last_q_eb_diff
                << ", phi_min=" << phi_min
                << ", phi_max=" << phi_max
                << ", E_max=" << emax
                << ", nan_count=" << nan_count
                << ", inf_count=" << inf_count
                << ", rel_delta_phi=" << rel_dphi
                << ", rel_delta_E=" << rel_dE << "\n";
        return;
    }
    Print() << "diag_pic_smoke: repeat=" << repeat_iter
            << ", phi_min=" << phi_min
            << ", phi_max=" << phi_max
            << ", phi_mean=" << phi_mean
            << ", Er_min=" << er_min
            << ", Er_max=" << er_max
            << ", Ez_min=" << ez_min
            << ", Ez_max=" << ez_max
            << ", maxE_channel=" << maxE_channel
            << ", maxE_plume=" << maxE_plume
            << ", maxE_nearEB=" << maxE_nearEB
            << ", maxE_nearAxis=" << maxE_nearAxis
            << ", nan_count=" << nan_count
            << ", inf_count=" << inf_count
            << ", rel_delta_phi=" << rel_dphi
            << ", rel_delta_E=" << rel_dE << "\n";
}

void
MyTest::compareToReference (MultiFab const& ref_phi, Real tol) const
{
    MultiFab sol(phi.boxArray(), phi.DistributionMap(), 1, 1,
                 MFInfo().SetArena(The_Managed_Arena()));
    MultiFab::Copy(sol, phi, 0, 0, 1, 1);
    sol.FillBoundary(geom.periodicity());

    MultiFab ref(ref_phi.boxArray(), ref_phi.DistributionMap(), 1, 1,
                 MFInfo().SetArena(The_Managed_Arena()));
    MultiFab::Copy(ref, ref_phi, 0, 0, 1, 1);
    ref.FillBoundary(geom.periodicity());

    auto const& owner_ba = sol.boxArray();
    auto dx = geom.CellSizeArray();
    auto plo = geom.ProbLoArray();
    Box const nd = surroundingNodes(geom.Domain());
    int const ilo = nd.smallEnd(0);
    int const ihi = nd.bigEnd(0);
    int const jlo = nd.smallEnd(1);
    int const jhi = nd.bigEnd(1);

    Real dphi_num = Real(0.0);
    Real phi_den = Real(0.0);
    Real der_num = Real(0.0);
    Real er_den = Real(0.0);
    Real dez_num = Real(0.0);
    Real ez_den = Real(0.0);
    Real maxDE_channel = Real(0.0);
    Real maxDE_plume = Real(0.0);
    Real maxDE_nearEB = Real(0.0);
    Real maxDE_nearAxis = Real(0.0);

    for (MFIter mfi(sol); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        auto const& pa = sol.const_array(mfi);
        auto const& pr = ref.const_array(mfi);
        auto const& ga = eb_node_geom.const_array(mfi);
        int const owner_box = mfi.index();
        auto active = [&] (int ii, int jj) noexcept {
            return (ii >= ilo && ii <= ihi && jj >= jlo && jj <= jhi &&
                    ga(ii,jj,0,0) > Real(0.0));
        };
        auto er_at = [&] (Array4<Real const> const& a, int ii, int jj, bool& ok) noexcept {
            ok = false;
            if (ii > ilo && ii < ihi && active(ii-1,jj) && active(ii+1,jj)) {
                ok = true;
                return -(a(ii+1,jj,0)-a(ii-1,jj,0))/(Real(2.0)*dx[0]);
            }
            if (ii == ilo && active(ii+1,jj)) {
                ok = true;
                return -(a(ii+1,jj,0)-a(ii,jj,0))/dx[0];
            }
            if (ii == ihi && active(ii-1,jj)) {
                ok = true;
                return -(a(ii,jj,0)-a(ii-1,jj,0))/dx[0];
            }
            return Real(0.0);
        };
        auto ez_at = [&] (Array4<Real const> const& a, int ii, int jj, bool& ok) noexcept {
            ok = false;
            if (jj > jlo && jj < jhi && active(ii,jj-1) && active(ii,jj+1)) {
                ok = true;
                return -(a(ii,jj+1,0)-a(ii,jj-1,0))/(Real(2.0)*dx[1]);
            }
            if (jj == jlo && active(ii,jj+1)) {
                ok = true;
                return -(a(ii,jj+1,0)-a(ii,jj,0))/dx[1];
            }
            if (jj == jhi && active(ii,jj-1)) {
                ok = true;
                return -(a(ii,jj,0)-a(ii,jj-1,0))/dx[1];
            }
            return Real(0.0);
        };

        for (int j = bx.smallEnd(1); j <= bx.bigEnd(1); ++j) {
            for (int i = bx.smallEnd(0); i <= bx.bigEnd(0); ++i) {
                Real V = ga(i,j,0,0);
                if (!hostOwnerNode(owner_ba, owner_box, i, j) || V <= Real(0.0)) {
                    continue;
                }
                Real const rnode = plo[0] + Real(i)*dx[0];
                Real const znode = plo[1] + Real(j)*dx[1];
                Real const rcv = (i == ilo) ? Real(0.25)*dx[0] : amrex::max(rnode, Real(0.25)*dx[0]);
                Real const Veff = V * rcv;
                Real const dp = pa(i,j,0) - pr(i,j,0);
                dphi_num += Veff * dp * dp;
                phi_den += Veff * pr(i,j,0) * pr(i,j,0);

                bool okr = false, okz = false, okrr = false, okzr = false;
                Real const er = er_at(pa, i, j, okr);
                Real const ez = ez_at(pa, i, j, okz);
                Real const err = er_at(pr, i, j, okrr);
                Real const ezr = ez_at(pr, i, j, okzr);
                if (!(okr && okz && okrr && okzr)) { continue; }
                Real const der = er-err;
                Real const dez = ez-ezr;
                der_num += Veff * der * der;
                er_den += Veff * err * err;
                dez_num += Veff * dez * dez;
                ez_den += Veff * ezr * ezr;
                Real const dE = std::sqrt(der*der + dez*dez);
                if (znode < out && rnode > lob && rnode < hib) {
                    maxDE_channel = amrex::max(maxDE_channel, dE);
                }
                if (znode >= out) {
                    maxDE_plume = amrex::max(maxDE_plume, dE);
                }
                Real const deb = amrex::min(amrex::min(std::abs(rnode-lob), std::abs(rnode-hib)),
                                            std::abs(znode-out));
                if (deb < Real(2.0)*amrex::max(dx[0],dx[1])) {
                    maxDE_nearEB = amrex::max(maxDE_nearEB, dE);
                }
                if (rnode < Real(2.0)*dx[0]) {
                    maxDE_nearAxis = amrex::max(maxDE_nearAxis, dE);
                }
            }
        }
    }

    ParallelDescriptor::ReduceRealSum(dphi_num);
    ParallelDescriptor::ReduceRealSum(phi_den);
    ParallelDescriptor::ReduceRealSum(der_num);
    ParallelDescriptor::ReduceRealSum(er_den);
    ParallelDescriptor::ReduceRealSum(dez_num);
    ParallelDescriptor::ReduceRealSum(ez_den);
    ParallelDescriptor::ReduceRealMax(maxDE_channel);
    ParallelDescriptor::ReduceRealMax(maxDE_plume);
    ParallelDescriptor::ReduceRealMax(maxDE_nearEB);
    ParallelDescriptor::ReduceRealMax(maxDE_nearAxis);

    Print() << "diag_tol_ref_compare: tol=" << tol
            << ", rel_delta_phi=" << std::sqrt(dphi_num)/amrex::max(Real(1.e-50), std::sqrt(phi_den))
            << ", rel_delta_Er=" << std::sqrt(der_num)/amrex::max(Real(1.e-50), std::sqrt(er_den))
            << ", rel_delta_Ez=" << std::sqrt(dez_num)/amrex::max(Real(1.e-50), std::sqrt(ez_den))
            << ", max_deltaE_channel=" << maxDE_channel
            << ", max_deltaE_plume=" << maxDE_plume
            << ", max_deltaE_nearEB=" << maxDE_nearEB
            << ", max_deltaE_nearAxis=" << maxDE_nearAxis << "\n";
}
