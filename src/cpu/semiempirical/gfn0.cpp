/// @file src/cpu/semiempirical/gfn0.cpp
/// @brief GFN0-xTB evaluation, charge equilibration and analytic gradient (Pracht 2019).
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/units/frame.h"
#include "gfn0_basis.h"
#include "gfn0_workspace.h"
#include "xtb_system.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::semiempirical
{
namespace
{
using basis_data::Gfn0Element;
using basis_data::kXtbEvInHartree;
using internal::Gfn0Shell;
using internal::ShellOverlap;
using internal::ShellPolynomial;

constexpr double kSqrtPi = 1.7724538509055160273;
// Bohr radius of the reference gradient coordinates. The fitted
// Hamiltonian still uses its own kXtbEvInHartree energy scale.
constexpr double kAatoau = units::kAngstromInBohr;

using Grad3 = std::array<double, 3>;

// Assembly and response must use the same shell pairs, radial factors
// and primitive screening. Each row visits earlier centres only.
template <class Visit>
void shell_pairs(const std::vector<const Gfn0Element*>& el, const std::vector<Grad3>& xyz,
                 std::span<const Gfn0Shell> shells, int i, Visit visit)
{
    const auto& u = shells[i];
    const auto& a = u.contraction->shell;
    for (int j = 0; j < i; ++j)
    {
        const auto& v = shells[j];
        if (u.atom == v.atom)
            continue;
        double d[3];
        const double r = internal::distance(xyz[u.atom], xyz[v.atom], d);
        if (r * r > u.contraction->extent + v.contraction->extent)
            continue;
        const auto& b = v.contraction->shell;
        const ShellOverlap overlap(a, b, r * r, internal::kGfn0OverlapExponent);
        const ShellPolynomial poly(a, b, r);
        const double km = internal::hamiltonian_scale(u, v, el[u.atom]->en_ham - el[v.atom]->en_ham);
        visit(v, overlap, poly, km, d, r);
    }
}

} // namespace

double GFN0::Basis::eeq_charges(GFN0& method, bool want_grad)
{
    const int n_at = static_cast<int>(elements.size());
    auto& qat = method.mutable_charges_();
    const int ndim = n_at + 1;
    linalg::RealMatrix J = xt::zeros<double>({ndim, ndim});
    linalg::RealVector x = xt::zeros<double>({ndim});
    for (int i = 0; i < n_at; ++i)
    {
        const auto& ei = *elements[static_cast<std::size_t>(i)];
        const double tmp = ei.eeq_kcn / (std::sqrt(cn[static_cast<std::size_t>(i)]) + 1.0e-14);
        x(i) = -ei.eeq_chi + tmp * cn[static_cast<std::size_t>(i)];
        if (want_grad)
            dxdcn[i] = 0.5 * tmp;
        const double gii = std::sqrt(0.5) / ei.eeq_alp;
        J(i, i) = 2.0 / kSqrtPi * gii + ei.eeq_gam;
        J(i, n_at) = 1.0;
        J(n_at, i) = 1.0;
        for (int j = 0; j < i; ++j)
        {
            const auto& ej = *elements[static_cast<std::size_t>(j)];
            double r2 = 0;
            for (int k = 0; k < 3; ++k)
            {
                const double d = xyz[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] -
                                 xyz[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)];
                r2 += d * d;
            }
            const double r = std::sqrt(r2);
            const double gij = 1.0 / std::sqrt(ei.eeq_alp * ei.eeq_alp + ej.eeq_alp * ej.eeq_alp);
            const double t = std::erf(gij * r) / r;
            J(i, j) = t;
            J(j, i) = t;
        }
    }
    x(n_at) = static_cast<double>(method.charge());
    J(n_at, n_at) = 0.0;
    std::copy_n(J.data(), J.size(), method.eeq_lu_.data());
    linalg::RealVector q = x;
    if (cxxlapack::gesv(ndim, 1, method.eeq_lu_.data(), ndim, method.eeq_pivots_.data(), q.data(), ndim) != 0)
        throw std::runtime_error("GFN0: singular EEQ matrix");
    qat.resize(static_cast<std::size_t>(n_at));
    for (int i = 0; i < n_at; ++i)
        qat[static_cast<std::size_t>(i)] = q(i);
    linalg::RealVector Jq = xt::linalg::dot(J, q);
    double e_ies = 0;
    for (int i = 0; i < ndim; ++i)
        e_ies += q(i) * (0.5 * Jq(i) - x(i));
    if (!want_grad)
        return e_ies;

    // Dense Coulomb derivative [moved * n_at + atom]. The charge constraint
    // is independent of geometry, so it needs no derivative column.
    auto& djdr = method.residual_derivative_;
    std::fill_n(djdr.begin(), static_cast<std::size_t>(n_at) * n_at, Grad3{});
    auto djdtr = std::span(diagonal).first(n_at);
    std::ranges::fill(djdtr, Grad3{});
    for (int i = 0; i < n_at; ++i)
    {
        const auto& ei = *elements[static_cast<std::size_t>(i)];
        for (int j = 0; j < i; ++j)
        {
            const auto& ej = *elements[static_cast<std::size_t>(j)];
            double vec[3];
            double r2 = 0;
            for (int k = 0; k < 3; ++k)
            {
                // vec = R_j - R_i (pprcht)
                vec[k] = xyz[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)] -
                         xyz[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)];
                r2 += vec[k] * vec[k];
            }
            const double gij2 = 1.0 / (ei.eeq_alp * ei.eeq_alp + ej.eeq_alp * ej.eeq_alp);
            const double g1 = std::erf(std::sqrt(gij2 * r2)) / std::sqrt(r2);
            const double pref = (2.0 * std::sqrt(gij2) * std::exp(-gij2 * r2) / kSqrtPi - g1) / r2;
            double dG[3] = {pref * vec[0], pref * vec[1], pref * vec[2]};
            const double qi = q(i);
            const double qj = q(j);
            for (int k = 0; k < 3; ++k)
            {
                djdr[static_cast<std::size_t>(i) * n_at + j][static_cast<std::size_t>(k)] -= dG[k] * qi;
                djdr[static_cast<std::size_t>(j) * n_at + i][static_cast<std::size_t>(k)] += dG[k] * qj;
                djdtr[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)] += dG[k] * qi;
                djdtr[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] -= dG[k] * qj;
            }
        }
    }
    for (int moved = 0; moved < n_at; ++moved)
    {
        for (int col = 0; col < n_at; ++col)
        {
            const auto& dr = djdr[static_cast<std::size_t>(moved) * n_at + col];
            for (std::size_t k = 0; k < 3; ++k)
                grad[static_cast<std::size_t>(moved)][k] += dr[k] * q(col);
        }
    }
    for (int iat = 0; iat < n_at; ++iat)
    {
        for (int k = 0; k < 3; ++k)
        {
            djdr[static_cast<std::size_t>(iat) * n_at + iat][static_cast<std::size_t>(k)] +=
                djdtr[static_cast<std::size_t>(iat)][static_cast<std::size_t>(k)];
        }
    }
    return e_ies;
}

double GFN0::Basis::eht_energy(GFN0& method, internal::Gfn0Filling filling, bool want_grad)
{
    const int n_at = static_cast<int>(elements.size());
    linalg::RealMatrix H = xt::zeros<double>({nao, nao});
    linalg::RealMatrix S = xt::zeros<double>({nao, nao});
    const int nsh = static_cast<int>(shells.size());
    // Each shell pair owns both symmetric blocks. Contract its primitive
    // pairs once, then evaluate all (2l+1)(2l'+1) real harmonics.
#pragma omp parallel for schedule(static, 1) if (nao > 64)
    for (int i = 0; i < nsh; ++i)
    {
        const auto& u = shells[i];
        const auto& a = u.contraction->shell;
        for (int m = 0; m < a.nao; ++m)
        {
            const int mu = u.ao0 + m;
            S(mu, mu) = 1;
            H(mu, mu) = u.level;
        }
        shell_pairs(elements, xyz, shells, i,
                    [&](const Gfn0Shell& v, const ShellOverlap& overlap, const ShellPolynomial& poly, double km,
                        const double* d, double /*r*/) {
                        const auto& b = v.contraction->shell;
                        const double h = 0.5 * km * (u.level + v.level) * poly.a * poly.b;
                        for (int t = 0; t < b.nao; ++t)
                        {
                            const int nu = v.ao0 + t;
                            for (int m = 0; m < a.nao; ++m)
                            {
                                const int mu = u.ao0 + m;
                                const double sij = overlap.value(m, t, d);
                                S(mu, nu) = S(nu, mu) = sij;
                                H(mu, nu) = H(nu, mu) = h * sij;
                            }
                        }
                    });
    }
    const double e_ha = band_energy(method, filling, want_grad, H, S);
    if (!want_grad)
        return e_ha;
    const auto& P = H;
    const auto& W = S;

    // Each pair contributes to both atoms. Reduce the Cartesian, CN and
    // charge derivatives together before the single EEQ adjoint solve.
    const auto n = static_cast<std::size_t>(n_at);
    double* direct = method.gradient_.data();
    double* dHdcn = method.cn_gradient_.data();
    double* dHdq = method.lambda_.data();
    std::fill_n(direct, 3 * n, 0.0);
    std::fill_n(dHdcn, n, 0.0);
    std::fill_n(dHdq, n + 1, 0.0);
#if defined(_OPENMP) && _OPENMP >= 201511
#pragma omp parallel for schedule(static, 1) if (nao > 64)                                                             \
    reduction(+ : direct[ : 3 * n_at], dHdcn[ : n_at], dHdq[ : n_at])
#endif
    for (int i = 0; i < nsh; ++i)
    {
        const auto& u = shells[i];
        const auto& a = u.contraction->shell;
        double population = 0;
        for (int m = 0; m < a.nao; ++m)
            population += P(u.ao0 + m, u.ao0 + m) * kXtbEvInHartree;
        shell_pairs(elements, xyz, shells, i,
                    [&](const Gfn0Shell& v, const ShellOverlap& overlap, const ShellPolynomial& poly, double km,
                        const double* d, double r) {
                        const auto& b = v.contraction->shell;
                        const double hav = 0.5 * km * (u.level + v.level);
                        const double h = hav * poly.a * poly.b;
                        Grad3 pair{};
                        double ps = 0;
                        for (int t = 0; t < b.nao; ++t)
                        {
                            const int nu = v.ao0 + t;
                            for (int m = 0; m < a.nao; ++m)
                            {
                                const int mu = u.ao0 + m;
                                double ds[3];
                                const double sij = overlap.value(m, t, d, ds);
                                const double pij = P(mu, nu) * kXtbEvInHartree;
                                ps += pij * sij;
                                const double slope = 2 * (h * pij - W(mu, nu));
                                for (int k = 0; k < 3; ++k)
                                    pair[k] += slope * ds[k];
                            }
                        }
                        // Differentiate the polynomial directly, including at its zeros.
                        const double radial = 2 * hav * ps * poly.slope / r;
                        for (int k = 0; k < 3; ++k)
                        {
                            const double component = pair[k] + radial * d[k];
                            direct[3 * u.atom + k] += component;
                            direct[3 * v.atom + k] -= component;
                        }
                        const double weight = km * poly.a * poly.b * ps;
                        population += weight;
                        dHdcn[v.atom] += weight * v.dcn;
                        dHdq[v.atom] += weight * v.dq;
                    });
        dHdcn[u.atom] += population * u.dcn;
        dHdq[u.atom] += population * u.dq;
    }
    // J q = x, so dE/dq · dq = -lambda^T (dJ q - dx). The constraint
    // multiplier has zero energy sensitivity. Reuse the charge solve's LU.
    const int ndim = n_at + 1;
    if (cxxlapack::getrs('T', ndim, 1, method.eeq_lu_.data(), ndim, method.eeq_pivots_.data(), dHdq, ndim) != 0)
        throw std::runtime_error("GFN0: EEQ adjoint solve failed");
    for (int moved = 0; moved < n_at; ++moved)
    {
        for (int k = 0; k < 3; ++k)
            grad[static_cast<std::size_t>(moved)][static_cast<std::size_t>(k)] += direct[3 * moved + k];
        for (int a = 0; a < n_at; ++a)
        {
            const auto index = static_cast<std::size_t>(moved) * n_at + a;
            const auto& dr = method.residual_derivative_[index];
            for (std::size_t k = 0; k < 3; ++k)
                grad[static_cast<std::size_t>(moved)][k] -= dr[k] * dHdq[a];
        }
    }
    return e_ha;
}

GFN0::GFN0(int charge, int multiplicity, double electronic_temperature)
    : charge_(charge), multiplicity_(multiplicity), electronic_temperature_(electronic_temperature)
{
    if (!std::isfinite(electronic_temperature) || electronic_temperature < 0)
        throw std::invalid_argument("GFN0: electronic temperature must be finite and nonnegative [K]");
    if (multiplicity < 1)
        throw std::invalid_argument("GFN0: multiplicity must be positive");
}

void GFN0::initialize_(const Frame& frame)
{
    const auto n = static_cast<std::size_t>(frame.nlocal());
    eeq_lu_.resize((n + 1) * (n + 1));
    eeq_pivots_.resize(n + 1);
    residual_derivative_.resize(n * n);
    basis_ = std::make_shared<Basis>();
    mutable_charges_().reserve(n);
    basis_->cn.resize(n);
    basis_->cap.resize(n);
    basis_->dxdcn.resize(n);
    basis_->srb.resize(n);
    basis_->seen.resize(n);
    basis_->xyz.resize(n);
    basis_->grad.reserve(n);
    basis_->diagonal.resize(n);
    basis_->prepare_elements(n);
    basis_->prepare_orbitals(*this, n);
    // A driver phase can request forces at any launch.
    gradient_.resize(3 * n);
    cn_gradient_.resize(n);
    lambda_.resize(n + 1);
}

void GFN0::launch(const LaunchContext& ctx)
{
    clear_results_();
    if (units::needs_conversion(ctx.frame, "electronic"))
    {
        units::evaluate_in(ctx.frame, "electronic", [&](Frame& native) {
            std::optional<Runtime::ScopedFrame> binding;
            if (ctx.runtime.exec.runtime)
                binding.emplace(*ctx.runtime.exec.runtime, native);
            compute_(native, ctx, ctx.forces_requested);
        });
        accept_results_(ctx.frame);
        return;
    }
    compute_(ctx.frame, ctx, ctx.forces_requested);
}

void GFN0::compute_(Frame& f, const LaunchContext& ctx, bool do_f)
{
    const cpu::internal::OpenPositions open(f);
    const int n_at = f.nlocal();
    if (n_at < 1)
        throw std::invalid_argument("GFN0: empty frame");

    if (static_cast<std::size_t>(n_at) > cn_gradient_.size())
        throw std::logic_error("GFN0: rebuild after increasing the atom count");

    const auto type = f.span(kAtom_atomic_number);
    StorageReal* x = f.span(kAtom_x);
    StorageReal* y = f.span(kAtom_y);
    StorageReal* z = f.span(kAtom_z);
    AccReal* fx = f.span(kAtom_fx);
    AccReal* fy = f.span(kAtom_fy);
    AccReal* fz = f.span(kAtom_fz);

    auto& w = *basis_;
    w.numbers.assign(type.data(), type.data() + n_at);
    w.xyz.resize(n_at);
    for (int i = 0; i < n_at; ++i)
        w.xyz[i] = {x[i] * kAatoau, y[i] * kAatoau, z[i] * kAatoau};
    auto& grad = w.grad;
    auto charges = f.span(kAtom_charge);
    double e_ha = 0;
    try
    {
        e_ha = w.energy(*this, ctx, do_f);
    }
    catch (...)
    {
        clear_results_();
        throw;
    }
    std::ranges::copy(last_charges(), charges.data());
    internal_energy_ = e_ha * units::kHartreeInEv;
    set_energy_ev_((e_ha - w.width_ha * entropy_) * units::kHartreeInEv);
    accept_results_(f);
    f.meta.get(kEnergy) += energy_ev_();
    f.meta.get(kEnergyElectronic) += energy_ev_();

    if (do_f)
    {
        // F[eV/Å] = −(dE_Ha/dR_Bohr) * (Hartree/eV) / a0[Å]
        const double fac = units::kHartreeInEv * kAatoau;
        for (int a = 0; a < n_at; ++a)
        {
            fx[a] += static_cast<AccReal>(-grad[static_cast<std::size_t>(a)][0] * fac);
            fy[a] += static_cast<AccReal>(-grad[static_cast<std::size_t>(a)][1] * fac);
            fz[a] += static_cast<AccReal>(-grad[static_cast<std::size_t>(a)][2] * fac);
        }
    }
}

} // namespace ATV::cpu::semiempirical
