/// @file cpu/scf/ubse.cpp
/// @brief Spin-conserving BSE with static screening, JCP 162, 174117 (2025).
#include "atomiverse/cpu/scf/bse.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/scf/internal/fitted_mo.h"
#include "atomiverse/cpu/scf/internal/ubse.h"
#include "atomiverse/cpu/scf/internal/unrestricted_gw.h"
#include "atomiverse/cpu/scf/uhf.h"

namespace ATV::cpu::scf
{
namespace internal
{

// E = I + 2 F Delta^-1 F^T. A single factorization screens both
// spin blocks. Solve only for OO and (in full response) OV columns.
StaticScreening::StaticScreening(const RealMatrix& ov, const RealVector& gaps)
{
    const int aux = static_cast<int>(ov.shape(0));
    const int m = static_cast<int>(ov.shape(1));
    if (ov.shape(1) != gaps.size())
    {
        throw std::invalid_argument("UBSE: OV and gap counts differ");
    }
    RealMatrix g = ov;
    for (int k = 0; k < m; ++k)
    {
        if (!(gaps(k) > 0.) || !std::isfinite(gaps(k)))
        {
            throw std::runtime_error("UBSE: invalid quasiparticle gap");
        }
        const double f = std::sqrt(2. / gaps(k));
        for (int p = 0; p < aux; ++p)
        {
            g(p, k) *= f;
        }
    }
    lower_.resize(std::array{aux, aux});
    linalg::internal::syrk_lower('N', aux, m, 1., g.data(), aux, 0., lower_.data(), aux);
    // E >= I, so trace(E) bounds its condition number.
    double trace = 0.;
    for (int p = 0; p < aux; ++p)
    {
        lower_(p, p) += 1.;
        trace += lower_(p, p);
    }
    if (!(trace < 1e12))
    {
        throw std::runtime_error("UBSE: ill-conditioned static screening");
    }
    int info = 0;
    dpotrf_("L", &aux, lower_.data(), &aux, &info);
    if (info != 0)
    {
        throw std::runtime_error("UBSE: static dielectric factorization failed");
    }
}

void StaticScreening::screen(RealMatrix& rhs) const
{
    const int aux = static_cast<int>(lower_.shape(0));
    if (rhs.shape(0) != lower_.shape(0))
    {
        throw std::invalid_argument("UBSE: incompatible auxiliary dimensions");
    }
    const int count = static_cast<int>(rhs.shape(1));
    int info = 0;
    dpotrs_("L", &aux, &count, lower_.data(), &aux, rhs.data(), &aux, &info);
    if (info != 0)
    {
        throw std::runtime_error("UBSE: static screening solve failed");
    }
}

} // namespace internal

namespace
{
using internal::symmetric_pair;
using linalg::internal::gemm;
using linalg::internal::syrk_lower;

// M = sum_s o_s v_s. Dense response costs O(M^3) time and O(M^2)
// storage. The Cholesky congruence avoids a second full eigendecomposition.
// Preserve the original matrices for a direct residual test in Hartree.
std::vector<double> spectrum(const RealMatrix& plus, const RealMatrix& minus, int roots)
{
    const bool full = minus.size() != 0;
    const int m = static_cast<int>(plus.shape(0));
    RealMatrix h = plus;
    RealMatrix c = minus;
    int info = 0;
    if (full)
    {
        // M- = C C^T. M- M+ (C z) = C (C^T M+ C) z.
        dpotrf_("L", &m, c.data(), &m, &info);
        if (info != 0)
        {
            throw std::runtime_error("UBSE: A-B is not positive definite");
        }
        constexpr int type = 3;
        dsygst_(&type, "L", &m, h.data(), &m, c.data(), &m, &info);
        if (info != 0)
        {
            throw std::runtime_error("UBSE: symmetric reduction failed");
        }
    }
    constexpr int first = 1;
    constexpr double zero = 0.;
    int found = 0;
    std::vector<double> values(m);
    RealMatrix p = RealMatrix::from_shape(std::array{m, roots});
    // DSYEVR documented minima, including the index-range solve.
    const int lw = 26 * m;
    const int liw = 10 * m;
    std::vector<double> work(lw);
    std::vector<int> iwork(liw);
    std::vector<int> support(std::size_t{2} * roots);
    dsyevr_("V", "I", "L", &m, h.data(), &m, &zero, &zero, &first, &roots, &zero, &found, values.data(), p.data(), &m,
            support.data(), work.data(), &lw, iwork.data(), &liw, &info);
    if (info != 0 || found != roots)
    {
        throw std::runtime_error("UBSE: response eigensolve failed");
    }
    values.resize(roots);
    if (full)
    {
        constexpr double one = 1.;
        dtrmm_("L", "L", "N", "N", &m, &roots, &one, c.data(), &m, p.data(), &m);
    }
    for (int k = 0; k < roots; ++k)
    {
        if (!(values[k] > 0.) || !std::isfinite(values[k]))
        {
            throw std::runtime_error("UBSE: unstable excitation mode");
        }
        if (full)
        {
            values[k] = std::sqrt(values[k]);
            const double scale = 1. / std::sqrt(values[k]);
            for (int i = 0; i < m; ++i)
            {
                p(i, k) *= scale;
            }
        }
    }
    // q = M+ p / omega satisfies the first equation by construction.
    // Test M- q = omega p, or A p = omega p for TDA.
    RealMatrix image = RealMatrix::from_shape(std::array{m, roots});
    gemm('N', 'N', m, roots, m, 1., plus.data(), m, p.data(), m, 0., image.data(), m);
    if (full)
    {
        for (int k = 0; k < roots; ++k)
        {
            for (int i = 0; i < m; ++i)
            {
                image(i, k) /= values[k];
            }
        }
        gemm('N', 'N', m, roots, m, 1., minus.data(), m, image.data(), m, 0., h.data(), m);
    }
    const auto& action = full ? h : image;
    for (int k = 0; k < roots; ++k)
    {
        double norm2 = 0.;
        for (int i = 0; i < m; ++i)
        {
            const double residual = action(i, k) - values[k] * p(i, k);
            norm2 += residual * residual;
        }
        if (!(norm2 <= 1e-18))
        {
            throw std::runtime_error("UBSE: excitation residual exceeds 1e-9 Ha");
        }
        values[k] *= units::kHartreeInEv;
    }
    return values;
}
} // namespace

UBSEResult BSE<UHF>::solve(int n_states, bool tda) const
{
    if (mf_.coulomb() != Coulomb::Direct || mf_.density_fitting() != RI::None)
    {
        throw std::invalid_argument("UBSE: use direct Coulomb and disable density fitting for UHF");
    }
    if (!mf_.has_result() || mf_.stages_stale_)
    {
        throw std::runtime_error("UBSE: converge UHF with calc_energy(frame) under the current settings first");
    }
    const auto& det = mf_.determinant();
    using Spin = SlaterDeterminant::Spin;
    const int n = static_cast<int>(det.orbital_energies(Spin::alpha).size());
    const std::array<int, 2> occ{det.n_electrons(Spin::alpha), det.n_electrons(Spin::beta)};
    const int m = occ[0] * (n - occ[0]) + occ[1] * (n - occ[1]);
    if (n_states <= 0 || n_states > m)
    {
        throw std::invalid_argument("UBSE: n_states must be between 1 and the number of same-spin singles");
    }

    auto gw = internal::unrestricted_gw(det, mf_.integral_view_());
    const int aux = static_cast<int>(gw.ov.shape(0));
    RealVector gaps = RealVector::from_shape(std::array{m});
    int col = 0;
    for (int s = 0; s < 2; ++s)
    {
        for (int i = 0; i < occ[s]; ++i)
        {
            for (int a = occ[s]; a < n; ++a)
            {
                gaps(col++) = gw.qp(s, a) - gw.qp(s, i);
            }
        }
    }

    RealMatrix plus = RealMatrix::from_shape(std::array{m, m});
    RealMatrix minus;
    if (!tda)
    {
        minus = xt::zeros<double>({m, m});
    }
    // J couples both spins once in A and twice in A+B. It cancels in A-B.
    syrk_lower('T', m, aux, tda ? 1. : 2., gw.ov.data(), aux, 0., plus.data(), m);
    for (int i = 0; i < m; ++i)
    {
        plus(i, i) += gaps(i);
    }
    const internal::StaticScreening dielectric(gw.ov, gaps);
    int offset = 0;
    for (int s = 0; s < 2; ++s)
    {
        const int o = occ[s];
        const int v = n - o;
        const int count = o * v;
        if (count == 0)
        {
            continue;
        }
        const int oo = static_cast<int>(gw.oo[s].shape(1));
        const int vv = static_cast<int>(gw.vv[s].shape(1));
        dielectric.screen(gw.oo[s]);
        RealMatrix direct = RealMatrix::from_shape(std::array{oo, vv});
        gemm('T', 'N', oo, vv, aux, 1., gw.oo[s].data(), aux, gw.vv[s].data(), aux, 0., direct.data(), oo);
        RealMatrix crossed;
        if (!tda)
        {
            const auto* ov = gw.ov.data() + static_cast<std::size_t>(offset) * aux;
            RealMatrix bar = RealMatrix::from_shape(std::array{aux, count});
            std::copy_n(ov, bar.size(), bar.data());
            dielectric.screen(bar);
            crossed.resize(std::array{count, count});
            gemm('T', 'N', count, count, aux, 1., bar.data(), aux, ov, aux, 0., crossed.data(), count);
        }
        // Within a spin: -W(ij,ab) in A, -W(ib,aj) in B.
        for (int jb = 0; jb < count; ++jb)
        {
            const int j = jb / v;
            const int b = jb % v;
            for (int ia = jb; ia < count; ++ia)
            {
                const int i = ia / v;
                const int a = ia % v;
                const double wa = direct(symmetric_pair(i, j), symmetric_pair(a, b));
                const double wb = tda ? 0. : crossed(i * v + b, j * v + a);
                plus(offset + ia, offset + jb) -= wa + wb;
                if (!tda)
                {
                    const double value = (ia == jb ? gaps(offset + ia) : 0.) - wa + wb;
                    minus(offset + ia, offset + jb) = value;
                    minus(offset + jb, offset + ia) = value;
                }
            }
        }
        offset += count;
    }
    for (int j = 0; j < m; ++j)
    {
        for (int i = j + 1; i < m; ++i)
        {
            plus(j, i) = plus(i, j);
        }
    }
    return {spectrum(plus, minus, n_states), tda, std::move(gw.qp)};
}
} // namespace ATV::cpu::scf
