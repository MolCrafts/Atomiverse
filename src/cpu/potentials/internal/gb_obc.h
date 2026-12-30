#pragma once
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/internal/gb_n.h"
#include "atomiverse/cpu/potentials/resolve_view.h"
#include "atomiverse/potentials/internal/gb_obc2.h"
#include "gb_n2.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace ATV::cpu
{
class GbN2;
} // namespace ATV::cpu

namespace ATV::cpu::internal
{
enum class GbModel
{
    Obc1,
    Obc2,
    Neck,
    Neck2,
    Hct
};

struct ObcWalk
{
    static void build(auto& self, const char* name, const BuildContext& ctx)
    {
        if (!ctx.frame.has("atoms", kAtom_type.key) || !ctx.frame.has("atoms", kAtom_charge.key))
            throw std::invalid_argument(std::string(name) + ": supply atoms.type and atoms.charge");
        const auto& units = ctx.runtime.units;
        if constexpr (std::is_same_v<std::remove_cvref_t<decltype(self)>, GbN2>)
        {
            self.k_ = units.coulomb_constant() * self.model_.dielectric_difference;
        }
        else
        {
            self.k_ = units.coulomb_constant() * self.model_.dielectric_difference();
            self.types_ = self.model_.types(units, name);
        }
        const int n = ctx.frame.nlocal();
        if (self.model_.mode != potentials::internal::ObcModel::Mode::CutoffPeriodic)
            self.offsets_.resize(n);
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

    template <GbModel model>
    // NOLINTNEXTLINE(readability-function-cognitive-complexity): the pair loops of one model, each reading the radii the last one made
    static void launch(auto& self, const LaunchContext& ctx)
    {
        using namespace potentials::internal;
        using Mode = ObcModel::Mode;
        constexpr bool neck = model == GbModel::Neck;
        constexpr bool gbn2 = model == GbModel::Neck2;
        constexpr bool hct = model == GbModel::Hct;
        constexpr bool obc = model == GbModel::Obc1 || model == GbModel::Obc2;
        constexpr bool obc2 = model == GbModel::Obc2;
        constexpr auto name = gbn2 ? "GbN2" : hct ? "GbHct" : neck ? "GbN" : obc2 ? "GbObc2" : "GbObc1";
        auto& f = ctx.frame;
        const int n = f.nlocal();
        if (self.tags_.size() != static_cast<size_t>(n))
            throw std::runtime_error(std::string(name) + ": rebuild after changing atom count");
        const double cutoff = self.neighbor_cutoff();
        const bool cut = self.model_.mode != Mode::NoCutoff;
        const auto* list = ctx.runtime.md.pair_list;
        if (!list)
            throw std::runtime_error(std::string(name) + ": install a half neighbor list");
        if constexpr (gbn2)
        {
            for (int d = 0; d < 3; ++d)
            {
                if (!cut && f.box.periodic()[d])
                    throw std::invalid_argument("GbN2: NoCutoff requires a nonperiodic cell");
            }
            // In an open box the half-list contract supplies distinct owned pairs only.
            if (!cut && (f.nghost() || list->total_pairs != static_cast<long long>(n) * (n - 1) / 2))
                throw std::invalid_argument("GbN2: use a half list spanning the entire open solute");
        }
        if (self.model_.mode == Mode::CutoffPeriodic)
        {
            for (int d = 0; d < 3; ++d)
            {
                if constexpr (hct || gbn2)
                {
                    if (!f.box.periodic()[d])
                    {
                        throw std::invalid_argument(std::string(name) +
                                                    ": CutoffPeriodic requires three periodic axes");
                    }
                }
                if (!(f.box.face_height(d) >= 2 * cutoff))
                {
                    throw std::invalid_argument(std::string(name) +
                                                ": periodic cell width must cover twice the cutoff");
                }
            }
        }
        // The list excludes its outer radius. Only OBC-II includes the boundary.
        if (cut)
        {
            const double outer = list->cutoff + ctx.runtime.md.neighbor_skin;
            if constexpr (!obc2)
            {
                if (!(list->cutoff >= cutoff))
                    throw std::invalid_argument(std::string(name) + ": neighbor list must cover the cutoff");
            }
            else if (!(outer > cutoff))
            {
                throw std::invalid_argument("GbObc2: use a positive neighbor skin or a neighbor cutoff "
                                            "larger than the OBC-II cutoff");
            }
        }
        // Without periodic images the solute stands in open space. The list
        // holds the wrapped atoms and all their images. Once a wrap tore the
        // solute, only the image that restores it counts.
        bool torn = false;
        double same_image_sq = 0;
        if (self.model_.mode != Mode::CutoffPeriodic && f.has("atoms", kAtom_image.key) &&
            !f.block("atoms").unset(kAtom_image.key))
        {
            const auto image = std::as_const(f).span(kAtom_image);
            for (int i = 0; i < n; ++i)
            {
                self.offsets_[i] = image_offset(f.box, image, i);
                torn |= self.offsets_[i].norm_squared() > 0;
            }
            double shortest = std::numeric_limits<double>::infinity();
            for (int d = 0; d < 3; ++d)
            {
                if (f.box.periodic()[d])
                    shortest = std::min(shortest, f.box.face_height(d));
            }
            same_image_sq = 0.25 * shortest * shortest;
        }
        md::ForcePass pass(ctx);
        const int team = pass.team(list->total_pairs, 256);
        if (self.partials_.size() < static_cast<size_t>(team) * n)
            throw std::runtime_error(std::string(name) + ": rebuild after changing atom or thread count");
        const auto* type = f.span(kAtom_type).data();
        const auto* tag = std::as_const(f).span(kAtom_tag).data();
        const auto* q = std::as_const(f).span(kAtom_charge).data();
        const auto* x = f.span(kAtom_x).data();
        const auto* y = f.span(kAtom_y).data();
        const auto* z = f.span(kAtom_z).data();
        for (int i = 0; i < n; ++i)
        {
            if (static_cast<size_t>(type[i]) >= self.types_.size() || !std::isfinite(q[i]))
                throw std::invalid_argument(std::string(name) + ": supply covered types and finite charges");
            if (!std::isfinite(x[i]) || !std::isfinite(y[i]) || !std::isfinite(z[i]))
                throw std::invalid_argument(std::string(name) + ": supply finite positions");
            self.tags_[i] = tag[i];
        }
        // Periodic images already carry shifted coordinates. Resolve just the
        // scalar endpoints to their owners, so no ghost-sized scratch is needed.
        std::optional<md::ResolveView> owners;
        if (self.model_.mode == Mode::CutoffPeriodic)
        {
            owners.emplace(ctx);
            for (int i = 0; i < n; ++i)
            {
                if (owners->resolve(tag[i]) != i)
                    throw std::invalid_argument(std::string(name) + ": supply unique atom tags for periodic images");
            }
            for (int j = n; j < f.n_total(); ++j)
            {
                const int row = owners->resolve(tag[j]);
                if (row < 0 || row >= n)
                    throw std::runtime_error(std::string(name) + ": image has no local owner");
            }
        }
        const int* image_owner = torn ? ctx.runtime.md.image_owner : nullptr;
        if (torn && f.nghost() > 0 && (!image_owner || ctx.runtime.md.image_owner_rows != f.n_total()))
            throw std::runtime_error(std::string(name) + ": needs all atoms on one process");
        const double inv_cutoff = cut ? 1 / cutoff : 0;
        double kappa = 0;
        double solvent = 0;
        if constexpr (obc)
        {
            kappa = self.kappa();
            solvent = ctx.runtime.units.coulomb_constant() / self.model_.solvent;
        }
        BigInt covered = 0;
        bool coincident = false;
        bool invalid_radius = false;
        pass.open(team, team, n);
#pragma omp parallel num_threads(team) if (team > 1) reduction(|| : coincident) reduction(+ : covered)
        {
            int tid = 0;
            int workers = 1;
#ifdef _OPENMP
            tid = omp_get_thread_num();
            workers = omp_get_num_threads();
#endif
            const auto force = pass.rows(tid);
            md::Voigt6 virial;
            double polar = 0;
            double ace = 0;
            double* sums = self.partials_.data() + static_cast<size_t>(tid) * n;
            auto reduce = [&](int i) {
                double value = 0;
                for (int t = 0; t < workers; ++t)
                    value += self.partials_[static_cast<size_t>(t) * n + i];
                return value;
            };
            auto pairs = [&](auto visit) {
                const int rows = list->inum;
#pragma omp for schedule(static, 8)
                for (int row = 0; row < rows; ++row)
                {
                    const int i = list->ilist[row];
                    const int first = list->firstneigh[i];
                    const int end = first + list->numneigh[i];
                    for (int entry = first; entry < end; ++entry)
                    {
                        const int image = list->neighbors[entry];
                        if (image >= n && !owners && !torn)
                            continue;
                        double dx = x[i] - x[image];
                        double dy = y[i] - y[image];
                        double dz = z[i] - z[image];
                        const int j = image < n ? image : torn ? image_owner[image] : owners->resolve(tag[image]);
                        if (torn)
                        {
                            const auto& a = self.offsets_[i];
                            const auto& b = self.offsets_[j];
                            const Vec3 whole{(x[i] + a[0]) - (x[j] + b[0]), (y[i] + a[1]) - (y[j] + b[1]),
                                             (z[i] + a[2]) - (z[j] + b[2])};
                            if ((whole - Vec3{dx, dy, dz}).norm_squared() > same_image_sq)
                                continue;
                            dx = whole[0];
                            dy = whole[1];
                            dz = whole[2];
                        }
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if (!(r2 > 0))
                        {
                            coincident = true;
                            continue;
                        }
                        const double rc2 = cutoff * cutoff;
                        if (cut && (obc2 ? r2 > rc2 : r2 >= rc2))
                            continue;
                        // At half a cell both opposite images can be in the
                        // list. Keep the one selected from the owned rows, as
                        // in the CUDA walk, regardless of half-list orientation.
                        if (obc2 && owners && r2 == rc2)
                        {
                            double mx = x[i] - x[j];
                            double my = y[i] - y[j];
                            double mz = z[i] - z[j];
                            f.box.min_image(mx, my, mz);
                            if (dx * mx + dy * my + dz * mz < 0)
                                continue;
                        }
                        visit(i, j, r2, dx, dy, dz);
                    }
                }
            };
            auto add = [&](int i, int j, double dx, double dy, double dz, double factor) {
                const double fx = factor * dx;
                const double fy = factor * dy;
                const double fz = factor * dz;
                if (ctx.forces_requested)
                {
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
            // Each direction has its own lower limit and neck parameters.
            auto screen = [&]<bool derivative>(int i, int j, double r, [[maybe_unused]] double r2) {
                const auto& a = self.types_[type[i]];
                const auto& b = self.types_[type[j]];
                const double inv_r = 1 / r;
                auto directed = [&](double offset, double scaled) {
                    if constexpr (gbn2)
                        return gbn2_screen<derivative>(offset, scaled, r);
                    const double lower = r - scaled;
                    if (lower < offset)
                        return obc_screen<derivative, !obc2>(offset, scaled, r);
                    // For disjoint spheres L = r - s and U = r + s. Substituting
                    // into the integral gives T = p/2 + log(L/U)/(4r), p = s/(LU).
                    // Its negative derivative is (T + s*p*p)/r.
                    const double upper = r + scaled;
                    const double p = scaled / (lower * upper);
                    const double integral = 0.5 * p + 0.25 * inv_r * std::log(lower / upper);
                    if constexpr (derivative)
                        return (integral + scaled * p * p) * inv_r;
                    return integral;
                };
                double ij = directed(a.offset, b.scaled);
                double ji = directed(b.offset, a.scaled);
                if constexpr (neck || gbn2)
                {
                    const auto& pair =
                        self.necks_[self.radius_ids_[type[i]] * self.stride_ + self.radius_ids_[type[j]]];
                    if (r2 <= pair.limit_sq)
                    {
                        ij += pair.ij.template term<derivative>(r, self.inv_angstrom_);
                        ji += pair.ji.template term<derivative>(r, self.inv_angstrom_);
                    }
                }
                return std::pair{ij, ji};
            };
            // The first reduction converts directed screening sums to B and dB/dsum.
            std::fill_n(sums, n, 0.);
            pairs([&](int i, int j, double r2, double, double, double) {
                if (!cut)
                    ++covered;
                const auto [ij, ji] = screen.template operator()<false>(i, j, std::sqrt(r2), r2);
                sums[i] += ij;
                sums[j] += ji;
            });
#pragma omp for schedule(static) reduction(|| : invalid_radius)
            for (int i = 0; i < n; ++i)
            {
                const auto& a = self.types_[type[i]];
                const double sum = reduce(i);
                ObcRadius result{};
                if constexpr (hct)
                {
                    // Hawkins, Cramer & Truhlar, J. Phys. Chem. 100, 19824 (1996).
                    // The inverse radius is linear in the screening sum, so dB/dI = B².
                    const double inverse = 1 / a.offset - sum;
                    if (!(inverse > 0) || !std::isfinite(inverse))
                    {
                        invalid_radius = true;
                        continue;
                    }
                    const double born = 1 / inverse;
                    const double chain = born * born;
                    if (!(chain > 0) || !std::isfinite(chain))
                    {
                        invalid_radius = true;
                        continue;
                    }
                    result = {born, chain};
                }
                else if constexpr (gbn2)
                {
                    result = gbn_radius(a.radius, a.offset, sum, a.alpha, a.beta, a.gamma);
                }
                else if constexpr (neck)
                {
                    result = gbn_radius(a.radius, a.offset, sum);
                }
                else
                {
                    result = obc_radius<model == GbModel::Obc1>(a.radius, a.offset, sum);
                }
                self.born_[i] = result.radius;
                self.chain_[i] = result.chain;
            }
            // The reduction barrier makes this decision common to the whole team.
            if (!invalid_radius)
            {
                // Reuse the slots for dE/dB after the radius loop's implicit barrier.
                std::fill_n(sums, n, 0.);
                auto energy = [&]<bool screened> {
                    pairs([&](int i, int j, double r2, double dx, double dy, double dz) {
                        const double qq = static_cast<double>(q[i]) * q[j];
                        if (qq == 0)
                            return;
                        const auto p = obc_pair<screened>(r2, self.born_[i] * self.born_[j], self.k_ * qq, inv_cutoff,
                                                          solvent * qq, kappa);
                        polar += p.energy;
                        sums[i] += self.born_[j] * p.d_product;
                        sums[j] += self.born_[i] * p.d_product;
                        add(i, j, dx, dy, dz, p.force);
                    });
#pragma omp for schedule(static)
                    for (int i = 0; i < n; ++i)
                    {
                        const auto& a = self.types_[type[i]];
                        const double born = self.born_[i];
                        const double qq = 0.5 * q[i] * q[i];
                        const auto single = obc_polar<screened>(born, self.k_ * qq, 0, solvent * qq, kappa);
                        const double surface = obc_ace(a.area_energy, a.radius / born);
                        polar += single.energy;
                        ace += surface;
                        self.chain_[i] *= reduce(i) - born * single.force - 6 * surface / born;
                    }
                };
                if constexpr (!obc)
                {
                    energy.template operator()<false>();
                }
                else if (kappa > 0)
                {
                    energy.template operator()<true>();
                }
                else
                {
                    energy.template operator()<false>();
                }
                if (ctx.forces_requested || ctx.stress_requested)
                {
                    pairs([&](int i, int j, double r2, double dx, double dy, double dz) {
                        const double r = std::sqrt(r2);
                        const auto [ij, ji] = screen.template operator()<true>(i, j, r, r2);
                        add(i, j, dx, dy, dz, (self.chain_[i] * ij + self.chain_[j] * ji) / r);
                    });
                }
            }
            pass.store(tid, polar, virial, ace);
        }
        if (coincident)
            throw std::invalid_argument(std::string(name) + ": supply distinct finite positions");
        // A half list supplies each physical image once. Missing even one
        // unwrapped pair invalidates NoCutoff, including pairs of neutral atoms.
        if (!cut && covered != static_cast<BigInt>(n) * (n - 1) / 2)
            throw std::invalid_argument(std::string(name) + ": enlarge the neighbor list to cover the whole solute");
        if (invalid_radius)
            throw std::invalid_argument("GbHct: screening must yield finite positive Born radii");
        self.polar_ = pass.energy();
        self.ace_ = pass.extra();
        f.meta.get(kEnergy) += self.polar_ + self.ace_;
        f.meta.get(kEnergyPair) += self.polar_ + self.ace_;
        if (ctx.stress_requested)
            pass.virial().flush_to(f.meta.get(kStress));
    }
};
} // namespace ATV::cpu::internal
