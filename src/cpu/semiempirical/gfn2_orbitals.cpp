/// @file src/cpu/semiempirical/gfn2_orbitals.cpp
/// @brief GFN2-xTB overlap factorization, eigensolve and orbital density.
#include "atomiverse/cpu/linalg/internal/blas.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"
#include "atomiverse/cpu/semiempirical/internal/gfn1_filling.h"
#include "gfn2_common.h"
#include "gfn2_evaluation.h"
#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>
#include <string>

namespace ATV::cpu::semiempirical
{
using internal::gfn2::active_columns;
using internal::gfn2::is_finite;

namespace
{
void check_lapack(int info, const char* routine)
{
    if (info != 0)
        throw std::runtime_error(std::string("GFN2: ") + routine + " failed, info=" + std::to_string(info));
}
} // namespace

/// S = L Lᵀ stays fixed throughout this SCC solve. Refresh it on each
/// launch because the geometry can change even at fixed basis size.
void GFN2::Evaluation::factor_overlap()
{
    if (!std::all_of(S.data(), S.data() + S.size(), is_finite))
        throw std::invalid_argument("GFN2: non-finite overlap");
    double* const factor = m.cholesky_.data();
    std::copy_n(S.data(), S.size(), factor);
    int info = 0;
    dpotrf_("L", &n_ao, factor, &n_ao, &info);
    check_lapack(info, "dpotrf");
}

void GFN2::Evaluation::diagonalize(Channel& channel, int columns)
{
    auto& H = channel.fock;
    auto& Cmat = channel.orbitals;
    auto& eps_mo = channel.energies;
    int info = 0;
    const int lwork = static_cast<int>(m.work_.size());
    const int liwork = static_cast<int>(m.iwork_.size());
    const double one = 1.0;
    const auto& L = m.cholesky_;
    using linalg::internal::gemm;
    if (!std::all_of(H.data(), H.data() + H.size(), is_finite))
        throw std::invalid_argument("GFN2: non-finite Fock matrix");
    // Reduce to L^-1 H L^-T by forward substitution on rows, then columns.
    // Cholesky fill cannot precede the first nonzero in a row: for j < lo,
    // S_ij and all earlier L_ik in the recurrence vanish. Keep every entry
    // from lo to the diagonal, including fill. With mean tile envelope w,
    // each solve costs O(n_ao² w), even when a few rows span the full basis.
    tiles([&](int i, int rows, int lo, int) {
        if (lo < i)
            gemm('N', 'N', rows, n_ao, i - lo, -1., &L(i, lo), n_ao, &H(lo, 0), n_ao, 1., &H(i, 0), n_ao);
        dtrsm_("L", "L", "N", "N", &rows, &n_ao, &one, &L(i, i), &n_ao, &H(i, 0), &n_ao);
    });
    tiles([&](int i, int rows, int lo, int) {
        if (lo < i)
            gemm('N', 'T', n_ao, rows, i - lo, -1., &H(0, lo), n_ao, &L(i, lo), n_ao, 1., &H(0, i), n_ao);
        dtrsm_("R", "L", "T", "N", &n_ao, &rows, &one, &L(i, i), &n_ao, &H(0, i), &n_ao);
    });
    dsytrd_("L", &n_ao, H.data(), &n_ao, eps_mo.data(), m.off_diagonal_.data(), m.reflectors_.data(), m.work_.data(),
            &lwork, &info);
    check_lapack(info, "dsytrd");
    dstedc_("I", &n_ao, eps_mo.data(), m.off_diagonal_.data(), Cmat.data(), &n_ao, m.work_.data(), &lwork,
            m.iwork_.data(), &liwork, &info);
    check_lapack(info, "dstedc");
    if (!std::ranges::all_of(eps_mo, is_finite))
        throw std::runtime_error("GFN2: non-finite eigenvalue");
    if (width_eh > 0.)
    {
        const std::span<const double> levels{eps_mo.data(), eps_mo.size()};
        auto& [alpha, beta] = spin_occupations;
        entropy = internal::Gfn1Filling::channel(levels, width_eh, n_occ, 1, alpha);
        if (n_paired == n_occ)
        {
            beta = alpha;
            entropy *= 2.;
        }
        else
        {
            entropy += internal::Gfn1Filling::channel(levels, width_eh, n_paired, 1, beta);
        }
        for (int i = 0; i < n_ao; ++i)
            occupations[U(i)] = alpha[U(i)] + beta[U(i)];
        active = active_columns(occupations);
        columns = std::max(columns, active);
    }
    if (columns == 0)
        return;
    dormtr_("L", "L", "N", &n_ao, &columns, H.data(), &n_ao, m.reflectors_.data(), Cmat.data(), &n_ao, m.work_.data(),
            &lwork, &info);
    check_lapack(info, "dormtr");
    // Solve Lᵀ C = Q in reverse, scattering each solved block to earlier rows.
    tiles<true>([&](int i, int rows, int lo, int) {
        dtrsm_("L", "L", "T", "N", &rows, &columns, &one, &L(i, i), &n_ao, &Cmat(i, 0), &n_ao);
        if (lo < i)
            gemm('T', 'N', i - lo, columns, rows, -1., &L(i, lo), n_ao, &Cmat(i, 0), n_ao, 1., &Cmat(lo, 0), n_ao);
    });
}

/// P = C diag(f) Cᵀ. Both spin populations
/// contribute to the same shell populations and multipoles.
void GFN2::Evaluation::update_density()
{
    using linalg::internal::gemm;
    const double* c = predicting ? alpha_channel.fock.data() : alpha_channel.orbitals.data();
    const int singles = n_occ - n_paired;
    if (width_eh > 0. && !predicting)
    {
        for (int o = 0; o < active; ++o)
        {
            const double weight = std::sqrt(occupations[U(o)]);
            for (int mu = 0; mu < n_ao; ++mu)
                alpha_channel.fock(mu, o) = weight * alpha_channel.orbitals(mu, o);
        }
        c = alpha_channel.fock.data();
    }
    tiles([&](int i, int rows, int lo, int width) {
        if (polarized())
        {
            // Form Pα and Pβ only where the overlap or its derivatives survive.
            const double* d = predicting ? beta_channel.fock.data() : beta_channel.orbitals.data();
            gemm('N', 'T', rows, width, n_occ, 1., c + i, n_ao, c + lo, n_ao, 0., &P(i, lo), n_ao);
            gemm('N', 'T', rows, width, n_paired, 1., d + i, n_ao, d + lo, n_ao, 0., &difference(i, lo), n_ao);
            for (int col = lo; col < lo + width; ++col)
            {
                for (int row = i; row < i + rows; ++row)
                {
                    const double a = P(row, col);
                    const double b = difference(row, col);
                    P(row, col) = a + b;
                    difference(row, col) = a - b;
                }
            }
            return;
        }
        if (width_eh > 0.)
        {
            if (predicting)
            {
                const auto* orbitals = alpha_channel.orbitals.data();
                gemm('N', 'T', rows, width, active, 1., c + i, n_ao, orbitals + lo, n_ao, 0., &P(i, lo), n_ao);
                gemm('N', 'T', rows, width, active, 1., orbitals + i, n_ao, c + lo, n_ao, 1., &P(i, lo), n_ao);
            }
            else
            {
                gemm('N', 'T', rows, width, active, 1., c + i, n_ao, c + lo, n_ao, 0., &P(i, lo), n_ao);
            }
            return;
        }
        if (n_paired || !singles)
            gemm('N', 'T', rows, width, n_paired, 2., c + i, n_ao, c + lo, n_ao, 0., &P(i, lo), n_ao);
        if (singles)
        {
            const double* single = c + U(n_paired) * U(n_ao);
            gemm('N', 'T', rows, width, singles, 1., single + i, n_ao, single + lo, n_ao, n_paired ? 1. : 0., &P(i, lo),
                 n_ao);
        }
    });
    moments_of_density();
    pack();
}
} // namespace ATV::cpu::semiempirical
