/// @file cpu/scf/internal/ucphf_pack.cpp
/// @brief Unrestricted CPHF linear response + analytic UHF nuclear-Hessian
///        assembly. See ucphf_pack.h for equations and references.

#include "atomiverse/cpu/scf/internal/ucphf_pack.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/views/xview.hpp>

#include "atomiverse/cpu/scf/internal/ao2mo.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include <cblas.h>

namespace ATV::cpu::scf::internal
{

namespace
{

// Ground-state and induced spin Focks share a single exact J/K pass.
void add_spin_potential(const ExactJK& jk, const RealMatrix& pa, const RealMatrix& pb, RealMatrix& fa, RealMatrix& fb)
{
    const RealMatrix total = pa + pb;
    RealMatrix j;
    RealMatrix ka;
    RealMatrix kb;
    const JKRequest requests[] = {{&total, &j}, {&pa, nullptr, &ka}, {&pb, nullptr, &kb}};
    jk.compute(requests);
    fa += j - ka;
    fb += j - kb;
}

void check_and_symmetrize(xt::xtensor<double, 2>& H)
{
    const int n3 = static_cast<int>(H.shape(0));
    if (!std::ranges::all_of(H, [](double value) { return std::isfinite(value); }))
        throw std::runtime_error("UCphfPack: nonfinite nuclear Hessian");
    for (int x = 0; x < n3; ++x)
    {
        for (int y = 0; y < x; ++y)
        {
            if (std::abs(H(x, y) - H(y, x)) > 1e-6)
                throw std::runtime_error("UCphfPack: nuclear Hessian asymmetry exceeds 1e-6 Hartree/Bohr^2");
            const double s = 0.5 * H(x, y) + 0.5 * H(y, x);
            H(x, y) = s;
            H(y, x) = s;
        }
    }
}

/// Coefficient columns and energies of the listed orbitals.
void select_orbitals(const RealMatrix& C, const RealVector& eps, const std::vector<int>& orbitals, RealMatrix& C_out,
                     RealVector& eps_out)
{
    const std::size_t n = C.shape(0);
    C_out = xt::zeros<double>({n, orbitals.size()});
    eps_out = xt::zeros<double>({orbitals.size()});
    for (std::size_t p = 0; p < orbitals.size(); ++p)
    {
        eps_out(p) = eps(orbitals[p]);
        for (std::size_t mu = 0; mu < n; ++mu)
            C_out(mu, p) = C(mu, orbitals[p]);
    }
}

} // namespace

UCphfPack::UCphfPack(const SlaterDeterminant& det, const internal::IntegralView& pack, const ExactJK& jk,
                     const xt::xtensor<double, 4>& dS_ao, const xt::xtensor<double, 4>& dFa_ao,
                     const xt::xtensor<double, 4>& dFb_ao)
    : det_(det), pack_(pack), jk_(jk), dS_ao_(dS_ao), dFa_ao_(dFa_ao), dFb_ao_(dFb_ao)
{
    if (det.restricted())
    {
        throw std::invalid_argument("UCphfPack: requires an unrestricted (UHF) determinant — use "
                                    "CphfPack for closed-shell RHF");
    }

    using Spin = SlaterDeterminant::Spin;
    const RealMatrix& Ca = det.coefficients(Spin::alpha);
    const RealMatrix& Cb = det.coefficients(Spin::beta);
    const RealVector& ea = det.orbital_energies(Spin::alpha);
    const RealVector& eb = det.orbital_energies(Spin::beta);
    const RealVector& fa = det.occupations(Spin::alpha);
    const RealVector& fb = det.occupations(Spin::beta);

    n_ = static_cast<int>(Ca.shape()[0]);
    natm_ = static_cast<int>(dS_ao.shape()[0]);
    const int n_mo_a = static_cast<int>(Ca.shape()[1]);
    const int n_mo_b = static_cast<int>(Cb.shape()[1]);

    if (static_cast<int>(dS_ao.shape()[2]) != n_ || static_cast<int>(dFa_ao.shape()[2]) != n_ ||
        static_cast<int>(dFb_ao.shape()[2]) != n_ || pack.n_basis != n_)
    {
        throw std::invalid_argument("UCphfPack: AO dimension mismatch between determinant (" + std::to_string(n_) +
                                    ") and derivative tensors");
    }

    // Integer-occupation split per spin (canonical UHF).
    std::vector<int> occ_a;
    std::vector<int> virt_a;
    std::vector<int> occ_b;
    std::vector<int> virt_b;
    for (int p = 0; p < n_mo_a; ++p)
        (fa(p) == 1.0 ? occ_a : virt_a).push_back(p);
    for (int p = 0; p < n_mo_b; ++p)
        (fb(p) == 1.0 ? occ_b : virt_b).push_back(p);
    no_a_ = static_cast<int>(occ_a.size());
    nv_a_ = static_cast<int>(virt_a.size());
    no_b_ = static_cast<int>(occ_b.size());
    nv_b_ = static_cast<int>(virt_b.size());
    if (no_a_ == 0 || nv_a_ == 0 || no_b_ == 0 || nv_b_ == 0)
    {
        throw std::invalid_argument("UCphfPack: each spin channel needs at least one occupied and "
                                    "one virtual orbital (n_occ_a=" +
                                    std::to_string(no_a_) + " n_virt_a=" + std::to_string(nv_a_) +
                                    " n_occ_b=" + std::to_string(no_b_) + " n_virt_b=" + std::to_string(nv_b_) + ")");
    }

    const auto rotations = static_cast<std::size_t>(nv_a_) * no_a_ + static_cast<std::size_t>(nv_b_) * no_b_;
    if (rotations > std::numeric_limits<int>::max())
        throw std::length_error("UCphfPack: rotation count exceeds the linear algebra index range");
    rot_a_ = nv_a_ * no_a_;
    rot_b_ = nv_b_ * no_b_;
    n_rot_ = rot_a_ + rot_b_;

    // Contiguous occ/virt columns (occupation order, not MO index order —
    // matches SOSCF/OrbitalHessian integer-occupation convention).
    select_orbitals(Ca, ea, occ_a, Co_a_, eps_oa_);
    select_orbitals(Ca, ea, virt_a, Cv_a_, eps_va_);
    select_orbitals(Cb, eb, occ_b, Co_b_, eps_ob_);
    select_orbitals(Cb, eb, virt_b, Cv_b_, eps_vb_);

    // MO-ERI blocks for (A+B) and for the RHS occ–occ contractions.
    // Pack each coefficient block once in the row-major transform layout.
    const xt::xtensor<double, 2> occ_a_coeff = Co_a_;
    const xt::xtensor<double, 2> virt_a_coeff = Cv_a_;
    const xt::xtensor<double, 2> occ_b_coeff = Co_b_;
    const xt::xtensor<double, 2> virt_b_coeff = Cv_b_;

    // Transform canonical AO pairs directly in the working basis. Complete
    // screened quartets down to the smallest normal cutoff before rotating:
    // the SCF screening error can be amplified by four coefficient factors.
    // A direct engine has no pair rows, so use its geometry's dense ERIs.
    std::optional<ExactJK> refined;
    const ExactJK* cache = nullptr;
    xt::xtensor<double, 4> working;
    if (jk.cached())
    {
        const auto bound = jk.coulomb_cache_frobenius_bound();
        const auto pairs = static_cast<std::size_t>(n_) * (n_ + 1) / 2;
        if (!bound || jk.cache_bytes() != pairs * (pairs + 1) / 2 * sizeof(double))
            throw std::invalid_argument("UCphfPack: expected a bare Coulomb cache matching the determinant");
        cache = &jk;
        if (*bound > 0)
            cache = &refined.emplace(pack, jk, std::numeric_limits<double>::min());
    }
    else if (!pack.ERI.size())
    {
        working = pack.eri_working();
    }
    const auto transform = [&](const auto& p, const auto& q, const auto& r, const auto& s) {
        if (cache)
            return ao2mo_cached_ov(*cache, p, q, r, s);
        return ao2mo_block(pack.ERI.size() ? pack.ERI : working, p, q, r, s);
    };
    ovov_aa_ = transform(virt_a_coeff, occ_a_coeff, virt_a_coeff, occ_a_coeff); // (ai|bj)
    oovv_aa_ = transform(occ_a_coeff, occ_a_coeff, virt_a_coeff, virt_a_coeff); // (ij|ab)
    ovov_bb_ = transform(virt_b_coeff, occ_b_coeff, virt_b_coeff, occ_b_coeff);
    oovv_bb_ = transform(occ_b_coeff, occ_b_coeff, virt_b_coeff, virt_b_coeff);
    ovov_ab_ = transform(virt_a_coeff, occ_a_coeff, virt_b_coeff, occ_b_coeff);          // (aαiα|bβjβ)
    const auto vooo_aa = transform(virt_a_coeff, occ_a_coeff, occ_a_coeff, occ_a_coeff); // (ai|kl) αα
    const auto vooo_ab = transform(virt_a_coeff, occ_a_coeff, occ_b_coeff, occ_b_coeff); // (aαiα|kβlβ)
    const auto vooo_bb = transform(virt_b_coeff, occ_b_coeff, occ_b_coeff, occ_b_coeff);
    const auto vooo_ba = transform(virt_b_coeff, occ_b_coeff, occ_a_coeff, occ_a_coeff); // (aβiβ|kαlα)

    // Skeleton derivative MO blocks + RHS B^x.
    const int n3 = 3 * natm_;
    S_oo_a_ = xt::zeros<double>({n3, no_a_, no_a_});
    S_oo_b_ = xt::zeros<double>({n3, no_b_, no_b_});
    B_ = xt::zeros<double>({n3, n_rot_});

    for (int A = 0; A < natm_; ++A)
    {
        for (int d = 0; d < 3; ++d)
        {
            const int x = 3 * A + d;
            RealMatrix dS = xt::view(dS_ao_, A, d, xt::all(), xt::all());
            RealMatrix dFa = xt::view(dFa_ao_, A, d, xt::all(), xt::all());
            RealMatrix dFb = xt::view(dFb_ao_, A, d, xt::all(), xt::all());

            const RealMatrix S_vo_a = xt::linalg::dot(xt::transpose(Cv_a_), xt::linalg::dot(dS, Co_a_));
            const RealMatrix S_oo_a = xt::linalg::dot(xt::transpose(Co_a_), xt::linalg::dot(dS, Co_a_));
            const RealMatrix F_vo_a = xt::linalg::dot(xt::transpose(Cv_a_), xt::linalg::dot(dFa, Co_a_));
            const RealMatrix S_vo_b = xt::linalg::dot(xt::transpose(Cv_b_), xt::linalg::dot(dS, Co_b_));
            const RealMatrix S_oo_b = xt::linalg::dot(xt::transpose(Co_b_), xt::linalg::dot(dS, Co_b_));
            const RealMatrix F_vo_b = xt::linalg::dot(xt::transpose(Cv_b_), xt::linalg::dot(dFb, Co_b_));

            xt::view(S_oo_a_, x, xt::all(), xt::all()) = S_oo_a;
            xt::view(S_oo_b_, x, xt::all(), xt::all()) = S_oo_b;

            set_rhs_block_(x, 0, F_vo_a, S_vo_a, S_oo_a, S_oo_b, eps_oa_, vooo_aa, vooo_ab);
            set_rhs_block_(x, rot_a_, F_vo_b, S_vo_b, S_oo_b, S_oo_a, eps_ob_, vooo_bb, vooo_ba);
        }
    }
}

void UCphfPack::set_rhs_block_(int x, int offset, const RealMatrix& F_vo, const RealMatrix& S_vo,
                               const RealMatrix& S_same, const RealMatrix& S_other, const RealVector& eps_o,
                               const xt::xtensor<double, 4>& vooo_same, const xt::xtensor<double, 4>& vooo_other)
{
    const int nv = static_cast<int>(F_vo.shape(0));
    const int no = static_cast<int>(F_vo.shape(1));
    const int no_other = static_cast<int>(S_other.shape(0));
    for (int a = 0; a < nv; ++a)
    {
        for (int i = 0; i < no; ++i)
        {
            double b = F_vo(a, i) - eps_o(i) * S_vo(a, i);
            for (int k = 0; k < no; ++k)
            {
                for (int l = 0; l < no; ++l)
                    b -= S_same(k, l) * (vooo_same(a, i, k, l) - vooo_same(a, k, i, l));
            }
            for (int k = 0; k < no_other; ++k)
            {
                for (int l = 0; l < no_other; ++l)
                    b -= S_other(k, l) * vooo_other(a, i, k, l);
            }
            B_(x, offset + a * no + i) = b;
        }
    }
}

// For each row ai, keep bj contiguous and store the transpose in a
// column-major panel. The opposite spin reads the same Coulomb block
// from either end. Assembly costs O(nrot²), independent of the RHS count.
void UCphfPack::pack_lhs_(RealMatrix& panel, int first, int count) const
{
    for (int k = 0; k < count; ++k)
    {
        const int p = first + k;
        const bool alpha = p < rot_a_;
        const int offset = alpha ? 0 : rot_a_;
        const int no = alpha ? no_a_ : no_b_;
        const int nv = alpha ? nv_a_ : nv_b_;
        const auto& ovov = alpha ? ovov_aa_ : ovov_bb_;
        const auto& oovv = alpha ? oovv_aa_ : oovv_bb_;
        const int a = (p - offset) / no;
        const int i = (p - offset) % no;
        for (int b = 0; b < nv; ++b)
        {
            for (int j = 0; j < no; ++j)
                panel(offset + b * no + j, k) = 2 * ovov(a, i, b, j) - oovv(i, j, a, b) - ovov(a, j, b, i);
        }
        panel(p, k) += alpha ? eps_va_(a) - eps_oa_(i) : eps_vb_(a) - eps_ob_(i);
        if (alpha)
        {
            for (int q = 0; q < rot_b_; ++q)
                panel(rot_a_ + q, k) = 2 * ovov_ab_.data()[static_cast<std::size_t>(p) * rot_b_ + q];
        }
        else
        {
            for (int q = 0; q < rot_a_; ++q)
                panel(q, k) = 2 * ovov_ab_.data()[static_cast<std::size_t>(q) * rot_b_ + p - rot_a_];
        }
    }
}

RealVector UCphfPack::apply_lhs(const RealVector& v) const
{
    if (static_cast<int>(v.size()) != n_rot_)
        throw std::invalid_argument("UCphfPack::apply_lhs: wrong rotation count");
    RealVector y = xt::empty<double>({n_rot_});
    RealMatrix row = xt::empty<double>({n_rot_, 1});
    for (int p = 0; p < n_rot_; ++p)
    {
        pack_lhs_(row, p, 1);
        y(p) = cblas_ddot(n_rot_, row.data(), 1, v.data(), 1);
    }
    return y;
}

void UCphfPack::set_dense_threshold(int n_rotations)
{
    if (n_rotations < 0)
        throw std::invalid_argument("UCphfPack: dense_threshold must be >= 0");
    dense_threshold_ = n_rotations;
}

void UCphfPack::multiply_(RealMatrix& panel, const RealMatrix& trial, RealMatrix& result, int count) const
{
    const int width = static_cast<int>(panel.shape(1));
    for (int first = 0; first < n_rot_; first += width)
    {
        const int rows = std::min(width, n_rot_ - first);
        if (width != n_rot_)
            pack_lhs_(panel, first, rows);
        cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, rows, count, n_rot_, 1., panel.data(), n_rot_,
                    trial.data(), n_rot_, 0., &result(first, 0), n_rot_);
    }
}

void UCphfPack::iterate_(RealMatrix& panel, const RealVector& diag, const RealVector& limit, RealMatrix& solution,
                         RealMatrix& residual, RealMatrix& product, int& steps) const
{
    const int n3 = 3 * natm_;
    RealMatrix direction = xt::zeros<double>({n_rot_, n3});
    RealVector rz = xt::zeros<double>({n3});
    std::vector<int> active;
    for (int x = 0; x < n3; ++x)
    {
        if (cblas_dnrm2(n_rot_, &residual(0, x), 1) > limit(x))
            active.push_back(x);
    }
    while (!active.empty() && steps < cg_max_iter)
    {
        const int count = static_cast<int>(active.size());
        for (int k = 0; k < count; ++k)
        {
            const int x = active[k];
            double next = 0;
            for (int p = 0; p < n_rot_; ++p)
                next += residual(p, x) * residual(p, x) / diag(p);
            const double beta = rz(x) == 0 ? 0 : next / rz(x);
            rz(x) = next;
            for (int p = 0; p < n_rot_; ++p)
                direction(p, k) = residual(p, x) / diag(p) + beta * direction(p, k);
        }
        multiply_(panel, direction, product, count);
        int keep = 0;
        for (int k = 0; k < count; ++k)
        {
            const int x = active[k];
            // A stationary open shell may be a saddle. Signed pivots
            // still give conjugate directions. Reject breakdown and
            // require the true equation residual in all cases.
            const double pivot = cblas_ddot(n_rot_, &direction(0, k), 1, &product(0, k), 1);
            if (pivot == 0 || !std::isfinite(pivot))
                throw std::runtime_error("UCphfPack: singular response direction");
            const double step = rz(x) / pivot;
            cblas_daxpy(n_rot_, step, &direction(0, k), 1, &solution(0, x), 1);
            cblas_daxpy(n_rot_, -step, &product(0, k), 1, &residual(0, x), 1);
            if (cblas_dnrm2(n_rot_, &residual(0, x), 1) > limit(x))
            {
                if (keep != k)
                    std::copy_n(&direction(0, k), n_rot_, &direction(0, keep));
                active[keep++] = x;
            }
        }
        active.resize(keep);
        ++steps;
    }
}

void UCphfPack::solve()
{
    solved_ = false;
    iterations_ = 0;
    const int n3 = 3 * natm_;
    // Divide before multiplying to bound the extra operator by 256 MiB.
    constexpr std::size_t capacity = (256u << 20) / sizeof(double);
    const int width = std::min(n_rot_, static_cast<int>(capacity / n_rot_));
    if (!width)
        throw std::length_error("UCphfPack: a single operator row exceeds the packing budget");
    RealMatrix panel = xt::empty<double>({n_rot_, width});
    if (width == n_rot_)
        pack_lhs_(panel, 0, width);

    RealMatrix solution = xt::zeros<double>({n_rot_, n3});
    RealMatrix residual = -xt::transpose(B_);
    RealVector limit = xt::empty<double>({n3});
    const bool dense = n_rot_ <= dense_threshold_ && width == n_rot_;
    for (int x = 0; x < n3; ++x)
    {
        const double norm = cblas_dnrm2(n_rot_, &residual(0, x), 1);
        if (!std::isfinite(norm))
            throw std::runtime_error("UCphfPack: nonfinite nuclear perturbation");
        limit(x) = cg_tol * std::max(1., norm);
        if (!dense && norm != 0.)
            ++iterations_;
    }
    // Independent CG recurrences share one matrix product per sweep.
    // Also use the full operator to re-evaluate -B - A U, even for zero
    // perturbations. Restart on this residual if the recurrence drifted.
    RealMatrix product = xt::empty<double>({n_rot_, n3});
    RealVector diag = xt::empty<double>({n_rot_});
    if (!dense)
    {
        for (int first = 0; first < n_rot_; first += width)
        {
            const int rows = std::min(width, n_rot_ - first);
            if (width != n_rot_)
                pack_lhs_(panel, first, rows);
            for (int k = 0; k < rows; ++k)
            {
                const double d = panel(first + k, k);
                if (!std::isfinite(d))
                    throw std::runtime_error("UCphfPack: nonfinite preconditioner");
                diag(first + k) = std::max(std::abs(d), 1e-10);
            }
        }
    }
    int steps = 0;
    while (steps < cg_max_iter)
    {
        if (dense)
        {
            solution += xt::linalg::solve(xt::transpose(panel), residual);
            ++steps;
        }
        else
        {
            iterate_(panel, diag, limit, solution, residual, product, steps);
        }
        multiply_(panel, solution, product, n3);
        residual = -xt::transpose(B_) - product;
        bool converged = true;
        for (int x = 0; x < n3; ++x)
        {
            const double norm = cblas_dnrm2(n_rot_, &residual(0, x), 1);
            if (!std::isfinite(norm))
                throw std::runtime_error("UCphfPack: nonfinite response residual");
            if (norm > limit(x))
                converged = false;
        }
        if (converged)
        {
            U_ = xt::transpose(solution);
            solved_ = true;
            return;
        }
    }
    throw std::runtime_error("UCphfPack: nuclear response residual exceeds tolerance after 400 steps");
}

RealMatrix UCphfPack::density_response_alpha(int x) const
{
    if (!solved_)
        throw std::runtime_error("UCphfPack::density_response_alpha: call solve() first");
    RealMatrix Umat = xt::zeros<double>({nv_a_, no_a_});
    for (int a = 0; a < nv_a_; ++a)
    {
        for (int i = 0; i < no_a_; ++i)
            Umat(a, i) = U_(x, a * no_a_ + i);
    }
    const RealMatrix Pvo = xt::linalg::dot(xt::linalg::dot(Cv_a_, Umat), xt::transpose(Co_a_));
    RealMatrix Soo = xt::view(S_oo_a_, x, xt::all(), xt::all());
    const RealMatrix Poo = xt::linalg::dot(xt::linalg::dot(Co_a_, Soo), xt::transpose(Co_a_));
    // Factor-1 spin density: δP = C_v U C_oᵀ + h.c. − C_o S_oo C_oᵀ.
    return (Pvo + xt::transpose(Pvo)) - Poo;
}

RealMatrix UCphfPack::density_response_beta(int x) const
{
    if (!solved_)
        throw std::runtime_error("UCphfPack::density_response_beta: call solve() first");
    RealMatrix Umat = xt::zeros<double>({nv_b_, no_b_});
    for (int a = 0; a < nv_b_; ++a)
    {
        for (int i = 0; i < no_b_; ++i)
            Umat(a, i) = U_(x, rot_a_ + a * no_b_ + i);
    }
    const RealMatrix Pvo = xt::linalg::dot(xt::linalg::dot(Cv_b_, Umat), xt::transpose(Co_b_));
    RealMatrix Soo = xt::view(S_oo_b_, x, xt::all(), xt::all());
    const RealMatrix Poo = xt::linalg::dot(xt::linalg::dot(Co_b_, Soo), xt::transpose(Co_b_));
    return (Pvo + xt::transpose(Pvo)) - Poo;
}

xt::xtensor<double, 2> UCphfPack::hessian() const
{
    if (!solved_)
        throw std::runtime_error("UCphfPack::hessian: call solve() first");
    const int n3 = 3 * natm_;

    using Spin = SlaterDeterminant::Spin;
    const RealMatrix Pa = det_.density(Spin::alpha);
    const RealMatrix Pb = det_.density(Spin::beta);
    const RealMatrix P = Pa + Pb;

    // Converged Fock matrices F^σ = h + J[P] − K[P^σ].
    RealMatrix Fa = pack_.Hcore;
    RealMatrix Fb = pack_.Hcore;
    add_spin_potential(jk_, Pa, Pb, Fa, Fb);

    // Energy-weighted density W = Σ_σ C_o^σ diag(ε) C_o^{σ⊤}.
    RealMatrix W = xt::zeros<double>({n_, n_});
    for (int i = 0; i < no_a_; ++i)
    {
        for (int mu = 0; mu < n_; ++mu)
        {
            for (int nu = 0; nu < n_; ++nu)
                W(mu, nu) += eps_oa_(i) * Co_a_(mu, i) * Co_a_(nu, i);
        }
    }
    for (int i = 0; i < no_b_; ++i)
    {
        for (int mu = 0; mu < n_; ++mu)
        {
            for (int nu = 0; nu < n_; ++nu)
                W(mu, nu) += eps_ob_(i) * Co_b_(mu, i) * Co_b_(nu, i);
        }
    }

    // ── Skeleton second-derivative part ──────────────────────────────
    const IntegralSecondDerivPack d2{pack_};
    xt::xtensor<double, 2> H = xt::zeros<double>({n3, n3});
    for (int A = 0; A < natm_; ++A)
    {
        for (int di = 0; di < 3; ++di)
        {
            for (int Bt = 0; Bt < natm_; ++Bt)
            {
                for (int dj = 0; dj < 3; ++dj)
                {
                    double acc = d2.d2V_nuc(A, di, Bt, dj);
                    for (int mu = 0; mu < n_; ++mu)
                    {
                        for (int nu = 0; nu < n_; ++nu)
                        {
                            const double h2 = d2.d2T(A, di, Bt, dj, mu, nu) + d2.d2V(A, di, Bt, dj, mu, nu);
                            acc += P(mu, nu) * h2 - W(mu, nu) * d2.d2S(A, di, Bt, dj, mu, nu);
                        }
                    }
                    H(3 * A + di, 3 * Bt + dj) += acc;
                }
            }
        }
    }
    accumulate_two_electron_hessian_uhf(H, pack_, Pa, Pb);

    // ── CPHF response: Σ_σ Tr[P^{σ,y} F^{σ(x)}] − Tr[W^y S^{(x)}] ──
    for (int y = 0; y < n3; ++y)
    {
        const RealMatrix dPa = density_response_alpha(y);
        const RealMatrix dPb = density_response_beta(y);
        RealMatrix dFa = xt::view(dFa_ao_, y / 3, y % 3, xt::all(), xt::all());
        RealMatrix dFb = xt::view(dFb_ao_, y / 3, y % 3, xt::all(), xt::all());
        add_spin_potential(jk_, dPa, dPb, dFa, dFb);
        // W^y = Σ_σ (δP^σ F^σ P^σ + P^σ δF^σ P^σ + P^σ F^σ δP^σ)
        // — derivative of W^σ = P^σ F^σ P^σ at an idempotent UHF density.
        const RealMatrix Wya = xt::linalg::dot(dPa, xt::linalg::dot(Fa, Pa)) +
                               xt::linalg::dot(Pa, xt::linalg::dot(dFa, Pa)) +
                               xt::linalg::dot(Pa, xt::linalg::dot(Fa, dPa));
        const RealMatrix Wyb = xt::linalg::dot(dPb, xt::linalg::dot(Fb, Pb)) +
                               xt::linalg::dot(Pb, xt::linalg::dot(dFb, Pb)) +
                               xt::linalg::dot(Pb, xt::linalg::dot(Fb, dPb));
        const RealMatrix Wy = Wya + Wyb;

        for (int x = 0; x < n3; ++x)
        {
            double resp = 0.0;
            for (int mu = 0; mu < n_; ++mu)
            {
                for (int nu = 0; nu < n_; ++nu)
                {
                    resp += dFa_ao_(x / 3, x % 3, mu, nu) * dPa(mu, nu) + dFb_ao_(x / 3, x % 3, mu, nu) * dPb(mu, nu) -
                            dS_ao_(x / 3, x % 3, mu, nu) * Wy(mu, nu);
                }
            }
            H(x, y) += resp;
        }
    }

    check_and_symmetrize(H);
    return H;
}

} // namespace ATV::cpu::scf::internal
