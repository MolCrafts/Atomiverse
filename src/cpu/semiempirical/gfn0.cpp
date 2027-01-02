/// @file src/cpu/semiempirical/gfn0.cpp
/// @brief GFN0-xTB evaluation, charge equilibration and analytic gradient (Pracht 2019).
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/path/internal/compensated_sum.h"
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
using basis_data::kXtbEvInHartree;
using internal::Gfn0Shell;
using internal::ShellOverlap;
using internal::ShellPolynomial;

constexpr double kSqrtPi = 1.7724538509055160273;
// Bohr radius of the reference gradient coordinates. The fitted
// Hamiltonian still uses its own kXtbEvInHartree energy scale.
constexpr double kAatoau = units::kAngstromInBohr;

} // namespace

// Assembly and response must use the same shell pairs, radial factors
// and primitive screening. Each row visits earlier centres only.
template <class Visit>
void GFN0::Basis::shell_pairs(const Rows& rows, const Gfn0Shell& u, Visit visit) const
{
    const auto& a = u.contraction->shell;
    for (const int j : rows.earlier(u.atom))
    {
        Grad3 d;
        const double r = internal::distance(xyz[u.atom], xyz[j], d.data());
        const auto first = shell_offsets[j];
        const auto count = shell_offsets[j + 1] - first;
        for (const auto& v : std::span(shells).subspan(first, count))
        {
            if (r * r > u.contraction->extent + v.contraction->extent)
                continue;
            const auto& b = v.contraction->shell;
            const ShellOverlap overlap(a, b, r * r, internal::kGfn0OverlapExponent);
            const ShellPolynomial poly(a, b, r);
            const double km = internal::hamiltonian_scale(u, v, elements[u.atom]->en_ham - elements[j]->en_ham);
            visit(v, overlap, poly, km, d.data(), r);
        }
    }
}

// J is symmetric. Both the charges and the band adjoint enter small
// force differences, so correct both solves with a compensated residual.
// Neither solve overlaps the density contraction that uses scaled_.
void GFN0::Basis::refine_eeq(GFN0& method, const double* rhs, double* solution) const
{
    const int ndim = static_cast<int>(eeq.shape(0));
    auto* correction = method.scaled_.data();
    for (int i = 0; i < ndim; ++i)
    {
        ATV::path::internal::CompensatedSum residual{rhs[i], 0.};
        for (int j = 0; j < ndim; ++j)
        {
            const double product = eeq(j, i) * solution[j];
            residual += -product;
            residual += std::fma(-eeq(j, i), solution[j], product);
        }
        correction[i] = residual.high;
    }
    if (cxxlapack::getrs('N', ndim, 1, method.eeq_lu_.data(), ndim, method.eeq_pivots_.data(), correction, ndim) != 0)
        throw std::runtime_error("GFN0: EEQ refinement failed");
    for (int i = 0; i < ndim; ++i)
        solution[i] += correction[i];
}

double GFN0::Basis::eeq_charges(GFN0& method, const Rows& rows, bool want_grad)
{
    const int n_at = static_cast<int>(elements.size());
    auto& qat = method.mutable_charges_();
    const int ndim = n_at + 1;
    auto& J = eeq;
    J.resize({elements.size() + 1, elements.size() + 1});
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
        for (const int j : rows.earlier(i))
        {
            const auto& ej = *elements[j];
            Grad3 d;
            const double r = internal::distance(xyz[i], xyz[j], d.data());
            const double gij = 1.0 / std::sqrt(ei.eeq_alp * ei.eeq_alp + ej.eeq_alp * ej.eeq_alp);
            J(i, j) = J(j, i) = std::erf(gij * r) / r;
        }
    }
    x(n_at) = static_cast<double>(method.charge());
    J(n_at, n_at) = 0.0;
    std::copy_n(J.data(), J.size(), method.eeq_lu_.data());
    linalg::RealVector q = x;
    if (cxxlapack::gesv(ndim, 1, method.eeq_lu_.data(), ndim, method.eeq_pivots_.data(), q.data(), ndim) != 0)
        throw std::runtime_error("GFN0: singular EEQ matrix");
    refine_eeq(method, x.data(), q.data());
    qat.resize(static_cast<std::size_t>(n_at));
    double e_ies = 0.;
    for (int i = 0; i < ndim; ++i)
    {
        if (i < n_at)
            qat[i] = q(i);
        // At stationarity Jq = x, including the charge constraint.
        e_ies -= .5 * q(i) * x(i);
    }
    return e_ies;
}

// Contract the electrostatic energy and the band adjoint on each bond.
// The charge constraint has no position derivative. For i != j, both
// symmetric entries vary together, with weight q_i q_j - lambda_i q_j - lambda_j q_i.
void GFN0::Basis::eeq_gradient(const Rows& rows, std::span<const double> q, std::span<const double> lambda)
{
    for (int i = 0; i < static_cast<int>(q.size()); ++i)
    {
        const double ai = elements[i]->eeq_alp;
        for (const int j : rows.earlier(i))
        {
            const double aj = elements[j]->eeq_alp;
            Grad3 d;
            const double r = internal::distance(xyz[i], xyz[j], d.data());
            const double gij = 1. / std::sqrt(ai * ai + aj * aj);
            const double t = gij * r;
            const double slope = (2. * gij * std::exp(-t * t) / kSqrtPi - std::erf(t) / r) / (r * r);
            const double weight = q[i] * q[j] - lambda[i] * q[j] - lambda[j] * q[i];
            for (int k = 0; k < 3; ++k)
            {
                const double component = weight * slope * d[k];
                grad[i][k] += component;
                grad[j][k] -= component;
            }
        }
    }
}

double GFN0::Basis::eht_energy(GFN0& method, const Rows& rows, internal::Gfn0Filling filling, bool want_grad)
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
        shell_pairs(rows, u,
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

    // Reflection through a molecular plane makes the normal force zero.
    // An eigensolver may mix the two reflection parities by roundoff.
    std::array<bool, 3> planar{};
    for (int k = 0; k < 3; ++k)
        planar[k] = std::ranges::all_of(xyz, [&](const Grad3& r) { return r[k] == xyz.front()[k]; });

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
        shell_pairs(rows, u,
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
                            const double component = planar[k] ? 0. : pair[k] + radial * d[k];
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
    auto* rhs = method.scaled_.data() + ndim;
    std::copy_n(dHdq, ndim, rhs);
    if (cxxlapack::getrs('T', ndim, 1, method.eeq_lu_.data(), ndim, method.eeq_pivots_.data(), dHdq, ndim) != 0)
        throw std::runtime_error("GFN0: EEQ adjoint solve failed");
    refine_eeq(method, rhs, dHdq);
    for (int moved = 0; moved < n_at; ++moved)
    {
        for (int k = 0; k < 3; ++k)
            grad[static_cast<std::size_t>(moved)][static_cast<std::size_t>(k)] += direct[3 * moved + k];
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
    basis_ = std::make_shared<Basis>();
    mutable_charges_().reserve(n);
    basis_->eeq.resize({n + 1, n + 1});
    basis_->cn.resize(n);
    basis_->cap.resize(n);
    basis_->dxdcn.resize(n);
    basis_->srb.resize(n);
    basis_->seen.resize(n);
    basis_->partners.resize(n * (n - 1));
    basis_->xyz.resize(n);
    basis_->wraps.reserve(n);
    basis_->grad.reserve(n);
    basis_->prepare_elements(n);
    basis_->prepare_orbitals(*this, n);
    // A driver phase can request forces at any launch.
    gradient_.resize(3 * n);
    cn_gradient_.resize(n);
    lambda_.resize(n + 1);
}

// Wrapping a small negative coordinate into a large cell loses low bits
// that cannot be recovered by adding the image vector to the stored value.
void GFN0::before_neighbor_wrap(const Frame& frame) const
{
    if (!basis_ || basis_->qm)
        return;
    auto& wraps = basis_->wraps;
    wraps.clear();
    const auto tags = frame.span(kAtom_tag);
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    const auto image = frame.span(kAtom_image);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const std::array flags{image(i, 0), image(i, 1), image(i, 2)};
        auto shifted = flags;
        Basis::Grad3 point{x[i], y[i], z[i]};
        frame.box.wrap_into(point[0], point[1], point[2], shifted.data());
        if (flags != shifted)
        {
            wraps.push_back({tags[i],
                             {x[i], y[i], z[i]},
                             {static_cast<StorageReal>(point[0]), static_cast<StorageReal>(point[1]),
                              static_cast<StorageReal>(point[2])},
                             flags,
                             shifted});
        }
    }
    std::ranges::sort(wraps, {}, &Basis::Wrap::tag);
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
    {
        const cpu::internal::OpenPositions open(f);
        for (int i = 0; i < n_at; ++i)
            w.xyz[i] = {x[i] * kAatoau, y[i] * kAatoau, z[i] * kAatoau};
    }
    if (!w.wraps.empty())
    {
        const auto& input = std::as_const(ctx.frame);
        const auto tags = input.span(kAtom_tag);
        const auto image = input.span(kAtom_image);
        const auto source_x = input.span(kAtom_x);
        const auto source_y = input.span(kAtom_y);
        const auto source_z = input.span(kAtom_z);
        const auto* parent = ctx.runtime.exec.inherited_units;
        const auto& source = parent ? *parent : ctx.runtime.units;
        const double angstrom =
            units::convert(1., source.physical().length(), units::PhysicalUnits::from_style("electronic").length());
        for (int i = 0; i < n_at; ++i)
        {
            // Sorting can move a row and integration can change its coordinates.
            const auto it = std::ranges::lower_bound(w.wraps, tags[i], {}, &Basis::Wrap::tag);
            if (it != w.wraps.end() && it->tag == tags[i] &&
                it->wrapped == std::array{source_x[i], source_y[i], source_z[i]} &&
                it->wrapped_image == std::array{image(i, 0), image(i, 1), image(i, 2)})
            {
                const auto offset = cpu::internal::image_offset(input.box, it->image.data(), 0);
                for (int d = 0; d < 3; ++d)
                    w.xyz[i][d] = (it->original[d] + offset[d]) * angstrom * kAatoau;
            }
        }
    }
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
