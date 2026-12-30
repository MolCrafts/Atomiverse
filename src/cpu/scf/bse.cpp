/// @file cpu/scf/bse.cpp
/// @brief Singlet BSE with exact static screening (Hillenbrand, Li & Zhu, JCP 162, 174117).
#include "atomiverse/cpu/scf/bse.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/scf/internal/bse.h"
#include "atomiverse/cpu/scf/internal/excited_states_result.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/unrestricted_gw.h"
#include "atomiverse/cpu/scf/rhf.h"

namespace ATV::cpu::scf
{
namespace internal
{
using linalg::internal::gemm;

// M = sum_s o_s v_s. Dense response costs O(M^3) time and O(M^2)
// storage. The Cholesky congruence avoids a second full eigendecomposition.
// Preserve the original matrices for a direct residual test in Hartree.
TDHFPack::Roots bse_roots(const RealMatrix& plus, const RealMatrix& minus, int roots, double omega2_floor)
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
            throw std::runtime_error("BSE: A-B is not positive definite");
        }
        constexpr int type = 3;
        dsygst_(&type, "L", &m, h.data(), &m, c.data(), &m, &info);
        if (info != 0)
        {
            throw std::runtime_error("BSE: symmetric reduction failed");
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
        throw std::runtime_error("BSE: response eigensolve failed");
    }
    values.resize(roots);
    if (full)
    {
        constexpr double one = 1.;
        dtrmm_("L", "L", "N", "N", &m, &roots, &one, c.data(), &m, p.data(), &m);
    }
    for (int k = 0; k < roots; ++k)
    {
        if (!(values[k] > (full ? omega2_floor : 0.)) || !std::isfinite(values[k]))
        {
            throw std::runtime_error("BSE: unstable excitation mode");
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
    RealMatrix q = p;
    if (full)
    {
        for (int k = 0; k < roots; ++k)
        {
            for (int i = 0; i < m; ++i)
                q(i, k) = image(i, k) / values[k];
        }
        gemm('N', 'N', m, roots, m, 1., minus.data(), m, q.data(), m, 0., h.data(), m);
    }
    TDHFPack::Roots result;
    result.omega.resize(std::array{roots});
    result.X.resize(std::array{roots, m});
    result.Y.resize(std::array{roots, m});
    for (int k = 0; k < roots; ++k)
    {
        result.omega(k) = values[k];
        TdhfResidual residual{};
        for (int i = 0; i < m; ++i)
        {
            const double x = 0.5 * (p(i, k) + q(i, k));
            const double y = 0.5 * (p(i, k) - q(i, k));
            result.X(k, i) = x;
            result.Y(k, i) = y;
            const double rp = image(i, k) - values[k] * q(i, k);
            const double rm = full ? h(i, k) - values[k] * p(i, k) : rp;
            residual.metric += p(i, k) * q(i, k);
            residual.norm_squared += x * x + y * y;
            residual.plus_squared += rp * rp;
            residual.minus_squared += rm * rm;
        }
        if (!residual.converged(true, k + 1, roots))
            throw std::runtime_error("BSE: invalid normalization or excitation residual above 1e-9 Ha");
    }
    return result;
}

int singlet_occupied(const SlaterDeterminant& det)
{
    if (!det.restricted())
        throw std::runtime_error("BSE::solve: closed-shell RHF reference required");

    using Spin = SlaterDeterminant::Spin;
    const int occupied = det.n_electrons(Spin::alpha);
    const auto& f = det.occupations(Spin::alpha);
    const int n = static_cast<int>(f.size());
    if (occupied < 1 || occupied >= n)
        throw std::invalid_argument("BSE::solve: need at least one occupied and one virtual orbital");
    // Screening indexes the occupied prefix, while the dipoles follow the mask.
    for (int p = 0; p < n; ++p)
    {
        if (f(p) != (p < occupied ? 1. : 0.))
            throw std::invalid_argument("BSE::solve: integer Aufbau occupations required");
    }
    return occupied;
}

// V = (ia|jb), K = diag(gaps) + 4 V. Woodbury gives
// W = v - 4 v[:,ov] K^-1 v[ov,:]. Factor K once, solving only
// for the smaller packed pair space and, in full BSE, OV.
// O(m^3) time and O(m^2) scratch for m = occupied * virtual.
std::pair<RealMatrix, RealMatrix> singlet_blocks(const xt::xtensor<double, 4>& eri, const std::vector<double>& eps,
                                                 int n_occ, bool tda)
{
    const int o = n_occ;
    const int v = static_cast<int>(eps.size()) - o;
    const int m = o * v;
    RealMatrix lower = RealMatrix::from_shape(std::array{m, m});
    RealMatrix plus = RealMatrix::from_shape(std::array{m, m});
    RealVector gaps = RealVector::from_shape(std::array{m});
    for (int u = 0; u < m; ++u)
    {
        gaps(u) = eps[o + u / o] - eps[u % o];
        if (!(gaps(u) > 0.) || !std::isfinite(gaps(u)))
            throw std::runtime_error("BSE: invalid quasiparticle gap");
        for (int t = u; t < m; ++t)
        {
            const double value = eri(u % o, o + u / o, t % o, o + t / o);
            lower(t, u) = 4. * value;
            plus(t, u) = plus(u, t) = value;
        }
        lower(u, u) += gaps(u);
    }
    int info = 0;
    dpotrf_("L", &m, lower.data(), &m, &info);
    if (info != 0)
        throw std::runtime_error("BSE: static screening factorization failed");
    const auto screen = [&](RealMatrix& rhs) {
        const int count = static_cast<int>(rhs.shape(1));
        dpotrs_("L", &m, &count, lower.data(), &m, rhs.data(), &m, &info);
        if (info != 0)
            throw std::runtime_error("BSE: static screening solve failed");
    };

    const int small = std::min(o, v);
    const int large = std::max(o, v);
    const int ns = symmetric_pair(small, 0);
    const int nl = symmetric_pair(large, 0);
    const int start = o < v ? 0 : o;
    RealMatrix rhs = RealMatrix::from_shape(std::array{m, ns});
    for (int a = 0; a < small; ++a)
    {
        for (int b = 0; b <= a; ++b)
        {
            for (int u = 0; u < m; ++u)
                rhs(u, symmetric_pair(a, b)) = eri(start + a, start + b, o + u / o, u % o);
        }
    }
    screen(rhs);
    // Stream the larger pair space in panels to bound memory for v >> o.
    const int width = std::min(m, nl);
    RealMatrix panel = RealMatrix::from_shape(std::array{m, width});
    RealMatrix correction = RealMatrix::from_shape(std::array{ns, nl});
    int used = 0;
    for (int a = 0; a < large; ++a)
    {
        for (int b = 0; b <= a; ++b)
        {
            for (int u = 0; u < m; ++u)
                panel(u, used) = eri(o - start + a, o - start + b, o + u / o, u % o);
            ++used;
            const int end = symmetric_pair(a, b) + 1;
            if (used == width || end == nl)
            {
                gemm('T', 'N', ns, used, m, 4., rhs.data(), m, panel.data(), m, 0., &correction(0, end - used), ns);
                used = 0;
            }
        }
    }
    RealMatrix minus;
    RealMatrix crossed;
    if (!tda)
    {
        // W_ov,ov = V - 4 V K^-1 V = diag(gaps) K^-1 V.
        crossed = plus;
        screen(crossed);
        minus = std::move(lower);
        for (int u = 0; u < m; ++u)
        {
            for (int t = u; t < m; ++t)
                crossed(t, u) = crossed(u, t) = 0.5 * (gaps(t) * crossed(t, u) + gaps(u) * crossed(u, t));
        }
    }
    for (int u = 0; u < m; ++u)
    {
        const int i = u % o;
        const int a = u / o;
        for (int t = u; t < m; ++t)
        {
            const int j = t % o;
            const int b = t / o;
            const int ij = symmetric_pair(i, j);
            const int ab = symmetric_pair(a, b);
            const double direct = eri(i, j, o + a, o + b) - (o < v ? correction(ij, ab) : correction(ab, ij));
            const double diagonal = (u == t ? gaps(u) : 0.) - direct;
            const double exchange = tda ? 0. : crossed(b * o + i, a * o + j);
            plus(t, u) = plus(u, t) = diagonal + (tda ? 2. : 4.) * plus(t, u) - exchange;
            if (!tda)
                minus(t, u) = minus(u, t) = diagonal + exchange;
        }
    }
    return {std::move(plus), std::move(minus)};
}
} // namespace internal

template <typename Method>
BSE<Method>::BSE(const Method& mf) : mf_(&mf)
{
}

template <typename Method>
BSEResult BSE<Method>::solve(int n_states, bool tda) const
{
    const Method& mf = *mf_;
    if (!mf.has_result() || mf.stages_stale_)
        throw std::runtime_error("BSE::solve: no SCF result — call calc_energy(frame) first");

    const SlaterDeterminant& det = mf.determinant();
    const int n_occ = internal::singlet_occupied(det);
    const RealMatrix& C = det.coefficients(SlaterDeterminant::Spin::alpha);
    const int n_mo = static_cast<int>(C.shape(1));
    const int n_vir = n_mo - n_occ;
    const int n_ov = n_occ * n_vir;
    if (n_states < 1 || n_states > n_ov)
    {
        throw std::invalid_argument("BSE::solve: n_states = " + std::to_string(n_states) +
                                    " outside [1, n_ov = " + std::to_string(n_ov) + "]");
    }

    // Avoid a second O(n^5) AO-to-MO transform. Screening reads (ia|jb)
    // with j < b and the OO and VV bra blocks, all untouched by G0W0.
    xt::xtensor<double, 4> eri;
    G0W0Result gw = G0W0<Method>{mf}.spectral_(eri);
    if (!gw.converged)
        throw std::runtime_error("BSE::solve: G0W0 quasiparticle solve did not converge");
    if (static_cast<int>(gw.qp_energy_ha.size()) != n_mo)
        throw std::runtime_error("BSE::solve: QP energy dimension mismatch");

    const internal::IntegralView pack = mf.integral_view_();
    const auto [plus, minus] = internal::singlet_blocks(eri, gw.qp_energy_ha, n_occ, tda);
    if (!tda)
    {
        RealMatrix shifted = minus;
        for (int u = 0; u < n_ov; ++u)
            shifted(u, u) -= 1e-10;
        int info = 0;
        dpotrf_("L", &n_ov, shifted.data(), &n_ov, &info);
        if (info != 0)
            throw std::runtime_error("BSE: A-B eigenvalues must exceed 1e-10 Ha");
    }
    const auto roots = internal::bse_roots(plus, minus, n_states, 1e-10);
    auto states = internal::excited_states_result(det, pack, roots, ExcitationChannel::singlet, tda);
    BSEResult out;
    out.energy_ev = std::move(states.energy_ev);
    out.oscillator_strength = std::move(states.oscillator_strength);
    out.transition_dipole_au = std::move(states.transition_dipole_au);
    out.tda = tda;
    out.gw = std::move(gw);
    return out;
}

template class BSE<RHF>;
} // namespace ATV::cpu::scf
