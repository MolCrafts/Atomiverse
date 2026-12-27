#pragma once
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/resolve_view.h"
#include "atomiverse/potentials/internal/gb_obc2.h"
#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>

namespace ATV::cpu::internal {
struct ObcWalk {
    // OpenMM customgbforces.py GBSAOBC1Force (b399af4). Unlike OBC-II,
    // the integral omits 1/a-l under containment, so -dI/dr loses l².
    template <bool first_model, bool derivative>
    static double screen(double a, double b, double r) {
        if constexpr (!first_model)
            return potentials::internal::obc_screen<derivative>(a, b, r);
        if (a >= r + b)
            return 0;
        const double l = 1 / std::max(a, std::abs(r - b)), u = 1 / (r + b);
        const double diff = l * l - u * u, log_ratio = std::log(u / l);
        if constexpr (derivative)
            return (1 + b * b / (r * r)) * diff / 8 + log_ratio / (4 * r * r)
                   - (a < b - r ? l * l : 0);
        return (l - u) / 2 + ((b * b - r * r) * diff + 2 * log_ratio) / (8 * r);
    }

    template <bool first_model>
    static potentials::internal::ObcRadius radius(double R, double a,
                                                  double sum) {
        if constexpr (!first_model)
            return potentials::internal::obc_radius(R, a, sum);
        const double psi = a * sum, square = psi * psi;
        const double t = std::tanh(psi * (0.8 + 2.909125 * square));
        const double born = 1 / (1 / a - t / R);
        return {born,
                born * born * a * (1 - t * t) * (0.8 + 8.727375 * square) / R};
    }
    static void build(auto& self, const char* name, const BuildContext& ctx) {
        if (!ctx.frame.has("atoms", kAtom_type.key)
            || !ctx.frame.has("atoms", kAtom_charge.key))
            throw std::invalid_argument(
                std::string(name) + ": supply atoms.type and atoms.charge");
        const auto& units = ctx.runtime.units;
        self.k_ = units.coulomb_constant() * self.model_.dielectric_difference;
        self.types_ = self.model_.types(units, name);
        const int n = ctx.frame.nlocal();
        self.tags_.resize(n);
        self.born_.resize(n);
        self.chain_.resize(n);
        int threads = 1;
#ifdef _OPENMP
        threads = omp_get_max_threads();
#endif
        if (auto* arena = ctx.runtime.md.chunk_forces)
            arena->reserve(threads, n);
        self.partials_.resize(static_cast<size_t>(threads) * n);
    }

    template <bool first_model>
    static void launch(auto& self, const LaunchContext& ctx) {
        using namespace potentials::internal;
        using Mode = ObcModel::Mode;
        constexpr auto name = first_model ? "GbObc1" : "GbObc2";
        auto& f = ctx.frame;
        const int n = f.nlocal();
        const auto* list =
            self.model_.cutoff > 0 ? ctx.runtime.md.pair_list : nullptr;
        if (self.model_.cutoff > 0 && !list)
            throw std::runtime_error(std::string(name)
                                     + ": install a half neighbor list");
        if (self.model_.mode == Mode::CutoffPeriodic)
            for (int d = 0; d < 3; ++d)
                if (!(f.box.face_height(d) >= 2 * self.model_.cutoff))
                    throw std::invalid_argument(
                        std::string(name)
                        + ": periodic cell width must cover twice the cutoff");
        // The list excludes its outer radius. Only OBC-II includes the boundary.
        if (list) {
            const double outer = list->cutoff + ctx.runtime.md.neighbor_skin;
            if constexpr (first_model) {
                if (!(outer >= self.model_.cutoff))
                    throw std::invalid_argument(
                        "GbObc1: neighbor list must cover the cutoff");
            } else if (!(outer > self.model_.cutoff))
                throw std::invalid_argument(
                    "GbObc2: use a positive neighbor skin or a neighbor cutoff "
                    "larger than the OBC-II cutoff");
        }
        md::ForcePass pass(ctx);
        const int team =
            pass.team(list ? list->total_pairs : n, list ? 256 : 16);
        if (self.tags_.size() != static_cast<size_t>(n)
            || self.partials_.size() < static_cast<size_t>(team) * n)
            throw std::runtime_error(
                std::string(name)
                + ": rebuild after changing atom or thread count");
        const auto type = f.span(kAtom_type);
        const auto tag = f.span(kAtom_tag);
        const auto q = f.span(kAtom_charge);
        const auto x = f.span(kAtom_x), y = f.span(kAtom_y),
                   z = f.span(kAtom_z);
        for (int i = 0; i < n; ++i) {
            if (static_cast<size_t>(type[i]) >= self.types_.size()
                || !std::isfinite(q[i]))
                throw std::invalid_argument(
                    std::string(name)
                    + ": supply covered types and finite charges");
            self.tags_[i] = tag[i];
        }
        // Periodic images already carry shifted coordinates. Resolve just the
        // scalar endpoints to their owners, so no ghost-sized scratch is needed.
        std::optional<md::ResolveView> owners;
        if (self.model_.mode == Mode::CutoffPeriodic) {
            owners.emplace(ctx);
            for (int i = 0; i < n; ++i)
                if (owners->resolve(tag[i]) != i)
                    throw std::invalid_argument(
                        std::string(name)
                        + ": supply unique atom tags for periodic images");
            for (int j = n; j < f.n_total(); ++j) {
                const int row = owners->resolve(tag[j]);
                if (row < 0 || row >= n)
                    throw std::runtime_error(std::string(name)
                                             + ": image has no local owner");
            }
        }
        const double inv_cutoff = list ? 1 / self.model_.cutoff : 0;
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
            double* sums = self.partials_.data() + static_cast<size_t>(tid) * n;
            auto reduce = [&](int i) {
                double value = 0;
                for (int t = 0; t < workers; ++t)
                    value += self.partials_[static_cast<size_t>(t) * n + i];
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
                        const double rc2 =
                            self.model_.cutoff * self.model_.cutoff;
                        if (list && (first_model ? r2 >= rc2 : r2 > rc2))
                            continue;
                        const int j =
                            image < n ? image : owners->resolve(tag[image]);
                        // At half a cell both opposite images can be in the
                        // list. Keep the one selected from the owned rows, as
                        // in the CUDA walk, regardless of half-list orientation.
                        if (!first_model && owners && r2 == rc2) {
                            double mx = x[i] - x[j], my = y[i] - y[j],
                                   mz = z[i] - z[j];
                            f.box.min_image(mx, my, mz);
                            if (dx * mx + dy * my + dz * mz < 0)
                                continue;
                        }
                        visit(i, j, r2, dx, dy, dz);
                    }
                }
            };
            auto add = [&](int i, int j, double dx, double dy, double dz,
                           double factor) {
                const double fx = factor * dx, fy = factor * dy,
                             fz = factor * dz;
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
                const auto& a = self.types_[type[i]];
                const auto& b = self.types_[type[j]];
                const double r = std::sqrt(r2);
                sums[i] += screen<first_model, false>(a.offset, b.scaled, r);
                sums[j] += screen<first_model, false>(b.offset, a.scaled, r);
            });
#pragma omp for schedule(static)
            for (int i = 0; i < n; ++i) {
                const auto& a = self.types_[type[i]];
                const auto result =
                    radius<first_model>(a.radius, a.offset, reduce(i));
                self.born_[i] = result.radius;
                self.chain_[i] = result.chain;
            }
            // Reuse the slots for dE/dB after the radius loop's implicit barrier.
            std::fill_n(sums, n, 0.);
            pairs(
                [&](int i, int j, double r2, double dx, double dy, double dz) {
                    const auto p = obc_pair(r2, self.born_[i] * self.born_[j],
                                            self.k_ * q[i] * q[j], inv_cutoff);
                    polar += p.energy;
                    sums[i] += self.born_[j] * p.d_product;
                    sums[j] += self.born_[i] * p.d_product;
                    add(i, j, dx, dy, dz, p.force);
                });
#pragma omp for schedule(static)
            for (int i = 0; i < n; ++i) {
                const auto& a = self.types_[type[i]];
                const double self_energy =
                    0.5 * self.k_ * q[i] * q[i] / self.born_[i];
                const double surface =
                    obc_ace(a.area_energy, a.radius / self.born_[i]);
                polar += self_energy;
                ace += surface;
                self.chain_[i] *=
                    reduce(i) - (self_energy + 6 * surface) / self.born_[i];
            }
            if (ctx.forces_requested || ctx.stress_requested)
                pairs([&](int i, int j, double r2, double dx, double dy,
                          double dz) {
                    const auto& a = self.types_[type[i]];
                    const auto& b = self.types_[type[j]];
                    const double r = std::sqrt(r2);
                    add(i, j, dx, dy, dz,
                        (self.chain_[i]
                             * screen<first_model, true>(a.offset, b.scaled, r)
                         + self.chain_[j]
                               * screen<first_model, true>(b.offset, a.scaled,
                                                           r))
                            / r);
                });
            pass.store(tid, polar, virial, ace);
        }
        if (coincident)
            throw std::invalid_argument(std::string(name)
                                        + ": supply distinct finite positions");
        self.polar_ = pass.energy();
        self.ace_ = pass.extra();
        f.meta.get(kEnergy) += self.polar_ + self.ace_;
        f.meta.get(kEnergyPair) += self.polar_ + self.ace_;
        if (ctx.stress_requested)
            pass.virial().flush_to(f.meta.get(kStress));
    }
};
} // namespace ATV::cpu::internal
