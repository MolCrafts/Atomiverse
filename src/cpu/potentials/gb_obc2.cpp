#include "atomiverse/cpu/potentials/gb_obc2.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/resolve_view.h"
#include "atomiverse/potentials/internal/gb_obc2.h"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <optional>
#include <stdexcept>

namespace ATV::cpu {
GbObc2::GbObc2(std::vector<double> radii, std::vector<double> scales, Mode mode,
               double cutoff, double solute, double solvent, double gamma)
    : radii_(std::move(radii)), scales_(std::move(scales)), mode_(mode),
      cutoff_(cutoff), gamma_(gamma) {
    if (radii_.empty() || radii_.size() != scales_.size())
        throw std::invalid_argument(
            "GbObc2: supply a radius and screen for each type");
    for (const auto* table : {&radii_, &scales_})
        for (double value : *table)
            if (!std::isfinite(value) || value <= 0)
                throw std::invalid_argument(
                    "GbObc2: radii and screens must be finite and positive");
    if (!std::isfinite(solute) || solute <= 0 || !std::isfinite(solvent)
        || solvent <= 0 || !std::isfinite(gamma) || gamma < 0)
        throw std::invalid_argument("GbObc2: supply positive dielectrics and "
                                    "nonnegative surface tension");
    dielectric_difference_ = 1 / solvent - 1 / solute;
    if (!std::isfinite(cutoff)
        || (mode == Mode::NoCutoff ? cutoff != 0 : cutoff <= 0))
        throw std::invalid_argument(
            "GbObc2: use zero for NoCutoff or a positive cutoff");
}

void GbObc2::build(const BuildContext& ctx) {
    if (!ctx.frame.has("atoms", kAtom_type.key)
        || !ctx.frame.has("atoms", kAtom_charge.key))
        throw std::invalid_argument(
            "GbObc2: supply atoms.type and atoms.charge");
    const auto& units = ctx.runtime.units;
    const double nm = units.length_from_angstrom(10);
    const double gamma =
        gamma_ * 1000
        / (units::avogadro * units.physical().energy().scale * nm * nm);
    k_ = units.coulomb_constant() * dielectric_difference_;
    types_.resize(radii_.size());
    for (size_t i = 0; i < types_.size(); ++i) {
        const double a = radii_[i] - 0.009 * nm,
                     surface = radii_[i] + 0.14 * nm;
        if (!(a > 0))
            throw std::invalid_argument("GbObc2: radius must exceed 0.009 nm");
        types_[i] = {radii_[i], a, a * scales_[i],
                     4 * std::numbers::pi * gamma * surface * surface};
    }
    const int n = ctx.frame.nlocal();
    tags_.resize(n);
    born_.resize(n);
    chain_.resize(n);
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    if (auto* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(threads, n);
    partials_.resize(static_cast<size_t>(threads) * n);
}

void GbObc2::launch(const LaunchContext& ctx) {
    using namespace potentials::internal;
    auto& f = ctx.frame;
    const int n = f.nlocal();
    const auto* list = cutoff_ > 0 ? ctx.runtime.md.pair_list : nullptr;
    if (cutoff_ > 0 && !list)
        throw std::runtime_error("GbObc2: install a half neighbor list");
    if (mode_ == Mode::CutoffPeriodic)
        for (int d = 0; d < 3; ++d)
            if (!(f.box.face_height(d) >= 2 * cutoff_))
                throw std::invalid_argument(
                    "GbObc2: periodic cell width must cover twice the cutoff");
    md::ForcePass pass(ctx);
    const int team = pass.team(list ? list->total_pairs : n, list ? 256 : 16);
    if (tags_.size() != static_cast<size_t>(n)
        || partials_.size() < static_cast<size_t>(team) * n)
        throw std::runtime_error(
            "GbObc2: rebuild after changing atom or thread count");
    const auto type = f.span(kAtom_type);
    const auto tag = f.span(kAtom_tag);
    const auto q = f.span(kAtom_charge);
    const auto x = f.span(kAtom_x), y = f.span(kAtom_y), z = f.span(kAtom_z);
    for (int i = 0; i < n; ++i) {
        if (static_cast<size_t>(type[i]) >= types_.size()
            || !std::isfinite(q[i]))
            throw std::invalid_argument(
                "GbObc2: supply covered types and finite charges");
        tags_[i] = tag[i];
    }
    // Periodic images already carry shifted coordinates. Resolve just the
    // scalar endpoints to their owners, so no ghost-sized scratch is needed.
    std::optional<md::ResolveView> owners;
    if (mode_ == Mode::CutoffPeriodic) {
        owners.emplace(ctx);
        for (int i = 0; i < n; ++i)
            if (owners->resolve(tag[i]) != i)
                throw std::invalid_argument(
                    "GbObc2: supply unique atom tags for periodic images");
        for (int j = n; j < f.n_total(); ++j) {
            const int row = owners->resolve(tag[j]);
            if (row < 0 || row >= n)
                throw std::runtime_error("GbObc2: image has no local owner");
        }
    }
    const double inv_cutoff = list ? 1 / cutoff_ : 0;
    bool coincident = false;
    pass.open(team, team, n);
#pragma omp parallel num_threads(team) if (team > 1) reduction(|| : coincident)
    {
        int tid = 0, workers = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        workers = omp_get_num_threads();
#endif
        const auto force = pass.rows(tid);
        md::Voigt6 virial;
        double polar = 0, ace = 0;
        double* sums = partials_.data() + static_cast<size_t>(tid) * n;
        auto reduce = [&](int i) {
            double value = 0;
            for (int t = 0; t < workers; ++t)
                value += partials_[static_cast<size_t>(t) * n + i];
            return value;
        };
        auto pairs = [&](auto visit) {
            const int rows = list ? list->inum : n;
#pragma omp for schedule(static, 8)
            for (int row = 0; row < rows; ++row) {
                const int i = list ? list->ilist[row] : row;
                const int first = list ? list->firstneigh[i] : i + 1;
                const int end = list ? first + list->numneigh[i] : n;
                for (int entry = first; entry < end; ++entry) {
                    const int image = list ? list->neighbors[entry] : entry;
                    if (image >= n && !owners)
                        continue;
                    const double dx = x[i] - x[image], dy = y[i] - y[image],
                                 dz = z[i] - z[image];
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    if (!(r2 > 0)) {
                        coincident = true;
                        continue;
                    }
                    if (list && r2 > cutoff_ * cutoff_)
                        continue;
                    const int j =
                        image < n ? image : owners->resolve(tag[image]);
                    visit(i, j, r2, dx, dy, dz);
                }
            }
        };
        auto add = [&](int i, int j, double dx, double dy, double dz,
                       double factor) {
            const double fx = factor * dx, fy = factor * dy, fz = factor * dz;
            if (ctx.forces_requested) {
                force.fx[i] += fx;
                force.fy[i] += fy;
                force.fz[i] += fz;
                force.fx[j] -= fx;
                force.fy[j] -= fy;
                force.fz[j] -= fz;
            }
            if (ctx.stress_requested)
                virial.add_pair(dx, dy, dz, fx, fy, fz);
        };
        // The first reduction converts directed screening sums to B and dB/dsum.
        std::fill_n(sums, n, 0.);
        pairs([&](int i, int j, double r2, double, double, double) {
            const auto& a = types_[type[i]];
            const auto& b = types_[type[j]];
            const double r = std::sqrt(r2);
            sums[i] += obc_screen<false>(a.offset, b.scaled, r);
            sums[j] += obc_screen<false>(b.offset, a.scaled, r);
        });
#pragma omp for schedule(static)
        for (int i = 0; i < n; ++i) {
            const auto& a = types_[type[i]];
            const auto result = obc_radius(a.radius, a.offset, reduce(i));
            born_[i] = result.radius;
            chain_[i] = result.chain;
        }
        // Reuse the slots for dE/dB after the radius loop's implicit barrier.
        std::fill_n(sums, n, 0.);
        pairs([&](int i, int j, double r2, double dx, double dy, double dz) {
            const auto p =
                obc_pair(r2, born_[i] * born_[j], k_ * q[i] * q[j], inv_cutoff);
            polar += p.energy;
            sums[i] += born_[j] * p.d_product;
            sums[j] += born_[i] * p.d_product;
            add(i, j, dx, dy, dz, p.force);
        });
#pragma omp for schedule(static)
        for (int i = 0; i < n; ++i) {
            const auto& a = types_[type[i]];
            const double self = 0.5 * k_ * q[i] * q[i] / born_[i];
            const double surface = obc_ace(a.area_energy, a.radius / born_[i]);
            polar += self;
            ace += surface;
            chain_[i] *= reduce(i) - (self + 6 * surface) / born_[i];
        }
        if (ctx.forces_requested || ctx.stress_requested)
            pairs(
                [&](int i, int j, double r2, double dx, double dy, double dz) {
                    const auto& a = types_[type[i]];
                    const auto& b = types_[type[j]];
                    const double r = std::sqrt(r2);
                    add(i, j, dx, dy, dz,
                        (chain_[i] * obc_screen<true>(a.offset, b.scaled, r)
                         + chain_[j] * obc_screen<true>(b.offset, a.scaled, r))
                            / r);
                });
        pass.store(tid, polar, virial, ace);
    }
    if (coincident)
        throw std::invalid_argument("GbObc2: supply distinct finite positions");
    polar_ = pass.energy();
    ace_ = pass.extra();
    f.meta.get(kEnergy) += polar_ + ace_;
    f.meta.get(kEnergyPair) += polar_ + ace_;
    if (ctx.stress_requested)
        pass.virial().flush_to(f.meta.get(kStress));
}
} // namespace ATV::cpu
