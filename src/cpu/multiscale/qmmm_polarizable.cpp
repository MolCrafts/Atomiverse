/// @file src/cpu/multiscale/qmmm_polarizable.cpp
#include "atomiverse/cpu/multiscale/qmmm_polarizable.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/induced_dipole.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/neighbor/nearest_pairs.h"
#include "atomiverse/potentials/internal/pim.h"

namespace ATV::cpu
{
namespace
{
using multiscale::internal::DipolePair;
using potentials::internal::pim_damping;

double dot(const double* u, const double* v) { return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]; }

DipolePair dipole_pair(int i, int j, const double* x, const double* y, double scale)
{
    const std::array<double, 3> d{x[0] - y[0], x[1] - y[1], x[2] - y[2]};
    const double r2 = dot(d.data(), d.data());
    if (!(r2 > 0) || !std::isfinite(r2))
        throw std::invalid_argument("Induced dipoles require positive finite MM separations");
    const double r = std::sqrt(r2);
    const auto damping = pim_damping(r, scale, 0);
    const double r3 = r * r2;
    return {i, j, d, 3 * damping.l5 / (r3 * r2), damping.l3 / r3};
}

// Applequist, Carl & Fung, JACS 94, 2952 (1972). Jacobi from zero,
// applying both symmetric blocks of each pair once per iteration.
double iterate(std::span<const DipolePair> pairs, std::span<const double> alpha, const double* field, double tol,
               int max_iter, std::vector<double>& mu, std::vector<double>& next, int& used)
{
    std::ranges::fill(mu, 0.);
    used = 0;
    while (used < max_iter)
    {
        std::copy_n(field, next.size(), next.begin());
        for (const auto& p : pairs)
        {
            const auto i = 3 * static_cast<std::size_t>(p.i);
            const auto* a = mu.data() + i;
            const auto j = 3 * static_cast<std::size_t>(p.j);
            const auto* b = mu.data() + j;
            const double u = p.longitudinal * dot(a, p.d.data());
            const double v = p.longitudinal * dot(b, p.d.data());
            for (int k = 0; k < 3; ++k)
            {
                next[i + k] += v * p.d[k] - p.isotropic * b[k];
                next[j + k] += u * p.d[k] - p.isotropic * a[k];
            }
        }
        double delta = 0;
        for (std::size_t i = 0; i < alpha.size(); ++i)
        {
            for (std::size_t k = 3 * i; k < 3 * i + 3; ++k)
            {
                next[k] *= alpha[i];
                if (!std::isfinite(next[k]))
                    throw std::runtime_error("solve_induced_dipoles: nonfinite dipole update");
                delta = std::max(delta, std::abs(next[k] - mu[k]));
            }
        }
        mu.swap(next);
        ++used;
        if (delta < tol)
            return -0.5 * std::inner_product(mu.begin(), mu.end(), field, 0.);
    }
    throw std::runtime_error("solve_induced_dipoles: SCC did not converge after " + std::to_string(used) +
                             " iterations");
}
} // namespace

double solve_induced_dipoles(int n, const double* pos, const double* alpha, const double* e_perm, double thole_a,
                             double tol, int max_iter, std::vector<double>& mu, int* iters_used)
{
    if (n < 0)
        throw std::invalid_argument("solve_induced_dipoles: n < 0");
    if (n == 0)
    {
        mu.clear();
        if (iters_used)
            *iters_used = 0;
        return 0.0;
    }
    if (!pos || !alpha || !e_perm)
        throw std::invalid_argument("solve_induced_dipoles: null pointer");
    if (!(tol > 0.0) || !std::isfinite(tol) || max_iter < 1 || !(thole_a >= 0) || !std::isfinite(thole_a))
        throw std::invalid_argument("solve_induced_dipoles: bad tol/max_iter/thole_a");

    const auto sites = static_cast<std::size_t>(n);
    std::vector<DipolePair> pairs;
    const double a3 = thole_a * thole_a * thole_a;
    for (int i = 0; i < n; ++i)
    {
        if (!(alpha[i] >= 0) || !std::isfinite(alpha[i]))
            throw std::invalid_argument("solve_induced_dipoles: alpha must be finite and >= 0");
        if (alpha[i] == 0)
            continue;
        for (int j = 0; j < i; ++j)
        {
            if (alpha[j] > 0)
            {
                pairs.push_back(dipole_pair(i, j, pos + 3 * static_cast<std::size_t>(i),
                                            pos + 3 * static_cast<std::size_t>(j),
                                            a3 / std::sqrt(alpha[i] * alpha[j])));
            }
        }
    }
    mu.resize(3 * sites);
    std::vector<double> next(mu.size());
    int used = 0;
    return iterate(pairs, {alpha, sites}, e_perm, tol, max_iter, mu, next, iters_used ? *iters_used : used);
}

QmmmPolarizable::QmmmPolarizable(const std::vector<LJTypeCoeff>& cross_lj, double lj_cutoff, double embed_cutoff)
    : vdw_(cross_lj, lj_cutoff)
{
    sub_.set_embed_cutoff(embed_cutoff);
}

void QmmmPolarizable::set_polarization(double alpha, double thole_a)
{
    if (!(alpha >= 0.0) || !std::isfinite(alpha))
        throw std::invalid_argument("QmmmPolarizable: alpha must be finite and >= 0");
    if (!(thole_a >= 0.0) || !std::isfinite(thole_a))
        throw std::invalid_argument("QmmmPolarizable: thole_a must be finite and >= 0");
    alpha_ = alpha;
    thole_a_ = thole_a;
}

void QmmmPolarizable::set_convergence(double tol)
{
    if (!(tol > 0.0) || !std::isfinite(tol))
        throw std::invalid_argument("QmmmPolarizable: tol must be finite and > 0");
    tol_ = tol;
}

void QmmmPolarizable::set_max_iter(int max_iter)
{
    if (max_iter < 1)
        throw std::invalid_argument("QmmmPolarizable: max_iter must be >= 1");
    max_iter_ = max_iter;
}

void QmmmPolarizable::build(const BuildContext& ctx)
{
    sub_.build(ctx, cpu::multi_rank_dd(ctx.runtime) ? ctx.runtime.mpi_size : 1, true);
    auto& atoms = ctx.frame.block("atoms");
    for (const auto& key : kAtomInducedDipole)
    {
        if (!atoms.contains(key.key))
            atoms.insert(key.key, kInducedDipoleColumn);
    }
    const auto n = static_cast<std::size_t>(ctx.frame.nlocal());
    const auto mm = n - sub_.qm_rows().size();
    seen_.resize(n);
    charges_.resize(n);
    polarizabilities_.resize(n);
    positions_.resize(n);
    field_.resize(3 * n);
    mu_.resize(3 * n);
    next_.resize(3 * n);
    if (mm > 1 && alpha_ > 0)
        tensors_.reserve(mm * (mm - 1) / 2);
}

void QmmmPolarizable::prepare_field_(const LaunchContext& ctx, const NearestPairs& pairs)
{
    const auto& f = ctx.frame;
    const auto& private_frame = *sub_.private_frame();
    if (private_frame.block("atoms").unset(kAtom_charge.key))
        throw std::runtime_error("QmmmPolarizable requires an engine that writes private QM charges");
    const auto sources = private_frame.span(kAtom_charge);
    const auto& rows = sub_.qm_rows();
    const auto qm = f.span(kAtomQm);
    const auto x = f.span(kAtom_x);
    const auto y = f.span(kAtom_y);
    const auto z = f.span(kAtom_z);
    const ImageInt* image =
        f.has("atoms", "image") && !f.block("atoms").unset("image") ? f.span(kAtom_image).data() : nullptr;
    const int n = f.nlocal();
    std::copy_n(f.span(kAtom_charge).data(), n, charges_.begin());
    for (std::size_t k = 0; k < rows.size(); ++k)
        charges_[rows[k]] = sub_.native_charge_to_run(sources[k]);
    for (int i = 0; i < n; ++i)
    {
        polarizabilities_[i] = qm[i] ? 0 : alpha_;
        if (qm[i])
            continue;
        const auto shift = image ? internal::image_offset(f.box, image, i) : Vec3::zeros();
        positions_[i] = {x[i] + shift[0], y[i] + shift[1], z[i] + shift[2]};
    }

    // Refresh geometry even if the neighbor list survived this displacement.
    const double scale = thole_a_ * thole_a_ * thole_a_ / alpha_;
    tensors_.clear();
    std::ranges::fill(field_, 0.);
    std::ranges::fill(seen_, -1);
    for (int i = 0; i < n; ++i)
    {
        if (qm[i])
            continue;
        int count = 0;
        pairs.for_each(i, [&](int j, double dx, double dy, double dz, double r2) {
            if (i == j || seen_[j] == i)
                throw std::runtime_error("QmmmPolarizable requires unique NeighborList partners");
            seen_[j] = i;
            ++count;
            if (!(r2 > 0) || !std::isfinite(r2))
                throw std::invalid_argument("QmmmPolarizable requires positive finite source separations");
            const double factor = charges_[j] / (r2 * std::sqrt(r2));
            const auto start = 3 * static_cast<std::size_t>(i);
            field_[start] += factor * dx;
            field_[start + 1] += factor * dy;
            field_[start + 2] += factor * dz;
            if (!qm[j] && j < i)
                tensors_.push_back(dipole_pair(i, j, positions_[i].data(), positions_[j].data(), scale));
        });
        if (count != n - 1)
        {
            throw std::runtime_error("QmmmPolarizable: increase the NeighborList cutoff to cover every MM atom "
                                     "and all its partners, excluding the skin");
        }
    }
}

// At stationary mu, F/K = mu·grad(E) + mu·grad(T)·mu/2. The permanent
// term is directed, the symmetric mutual term occurs once per unordered pair.
void QmmmPolarizable::add_forces_(Frame& frame, const NearestPairs& pairs, double coulomb) const
{
    const std::array<AccReal*, 3> force{frame.span(kAtom_fx).data(), frame.span(kAtom_fy).data(),
                                        frame.span(kAtom_fz).data()};
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        if (polarizabilities_[i] == 0)
            continue;
        const auto* mi = mu_.data() + 3 * static_cast<std::size_t>(i);
        pairs.for_each(i, [&](int j, double dx, double dy, double dz, double r2) {
            const double d[3]{dx, dy, dz};
            const double factor = coulomb * charges_[j] / (r2 * std::sqrt(r2));
            const double radial = 3 * dot(mi, d) / r2;
            for (int k = 0; k < 3; ++k)
            {
                const double value = factor * (mi[k] - radial * d[k]);
                force[k][i] += value;
                force[k][j] -= value;
            }
        });
    }
    const double scale = thole_a_ * thole_a_ * thole_a_ / alpha_;
    for (const auto& p : tensors_)
    {
        const auto* mi = mu_.data() + 3 * static_cast<std::size_t>(p.i);
        const auto* mj = mu_.data() + 3 * static_cast<std::size_t>(p.j);
        const auto* d = p.d.data();
        const double r2 = dot(d, d);
        const double r = std::sqrt(r2);
        const auto c = potentials::internal::pim_force_coefficients(pim_damping(r, scale, 0), r, r2, 0, 0, dot(mi, d),
                                                                    dot(mj, d), dot(mi, mj));
        for (int k = 0; k < 3; ++k)
        {
            const double value = coulomb * (c.radial * d[k] + c.ci * mi[k] + c.cj * mj[k]);
            force[k][p.i] += value;
            force[k][p.j] -= value;
        }
    }
}

void QmmmPolarizable::launch(const LaunchContext& ctx)
{
    auto& f = ctx.frame;
    e_pol_ = e_qm_ = e_vdw_ = 0;
    last_pol_iters_ = 0;
    const auto n = static_cast<std::size_t>(f.nlocal());
    if (n != charges_.size())
        throw std::runtime_error("QmmmPolarizable: rebuild after changing the atom count");
    for (const auto& key : kAtomInducedDipole)
        std::fill_n(f.span(key).data(), n, 0.);
    double qm_energy = 0;
    sub_.launch(ctx, qm_energy);
    const bool forces = ctx.forces_requested && ctx.runtime.exec.forces_requested;
    const double lj = vdw_.launch(ctx, sub_.qm_rows(), forces);
    const auto mm = n - sub_.qm_rows().size();
    if (alpha_ > 0 && mm > 0)
    {
        if (tensors_.capacity() < mm * (mm - 1) / 2)
            throw std::runtime_error("QmmmPolarizable: rebuild after enabling polarization");
        // The published cutoff excludes the skin. The embedding pass has
        // already required a full list, independently of the induction range.
        const NearestPairs pairs(ctx, NeighborListMode::Full, ctx.runtime.md.full_pair_list->cutoff, "QmmmPolarizable");
        prepare_field_(ctx, pairs);
        const double coulomb = ctx.runtime.units.coulomb_constant();
        int used = 0;
        const double energy =
            coulomb * iterate(tensors_, polarizabilities_, field_.data(), tol_, max_iter_, mu_, next_, used);
        if (forces)
            add_forces_(f, pairs, coulomb);
        for (std::size_t k = 0; k < 3; ++k)
        {
            auto values = f.span(kAtomInducedDipole[k]);
            for (std::size_t i = 0; i < n; ++i)
                values[i] = mu_[3 * i + k];
        }
        e_pol_ = energy;
        last_pol_iters_ = used;
    }
    e_qm_ = qm_energy;
    e_vdw_ = lj;
    f.meta.get(kEnergy) += lj + e_pol_;
}

} // namespace ATV::cpu
