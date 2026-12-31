/// @file src/cpu/potentials/sw.cpp
/// @brief cpu::StillingerWeber — three-body force style.
///
/// Each thread owns its force buffer and walks a shortened neighbor list; the
/// radial and angular coefficients are fused per type triple.

#include "atomiverse/cpu/potentials/sw.h"

#include <atomic>
#include <cmath>
#include <format>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"

namespace ATV::cpu
{

SWPotential::SWPotential(molrs::Element element, std::string_view name)
{
    if (element == molrs::Element::Si && name == "stillinger-weber")
        return;
    throw std::out_of_range("SWPotential: no parameterization '" + std::string(name) +
                            "' for Z=" + std::to_string(static_cast<int>(element)));
}

StillingerWeber::StillingerWeber(SWPotential /*unused*/, bool threebody, const std::optional<AngleTables>& angle_tables)
    : table_(&potentials::internal::sw_si), threebody_(threebody)
{
    if (angle_tables)
        fit_angles(*angle_tables, std::array<std::string, 1>{"Si"});
}

StillingerWeber::StillingerWeber(std::string_view name, bool threebody, const std::optional<AngleTables>& angle_tables)
    : table_(&potentials::internal::sw_gan), threebody_(threebody)
{
    if (name != "GaN")
        throw std::out_of_range("StillingerWeber: expected 'GaN'");
    if (angle_tables)
        fit_angles(*angle_tables, std::array<std::string, 2>{"Ga", "N"});
}

void StillingerWeber::fit_angles(const AngleTables& tables, std::span<const std::string> labels)
{
    if (!threebody_)
        throw std::invalid_argument("StillingerWeber: angle_tables requires threebody");
    if (tables.size() != labels.size() * labels.size() * labels.size())
        throw std::invalid_argument("StillingerWeber: supply every ordered triple");
    grids_.reserve(tables.size());
    for (const auto& i : labels)
    {
        for (const auto& j : labels)
        {
            for (const auto& k : labels)
            {
                const auto row = tables.find({i, j, k});
                if (row == tables.end())
                {
                    throw std::invalid_argument(
                        std::format("StillingerWeber: missing angle table for {} {} {}", i, j, k));
                }
                grids_.emplace_back(row->second);
            }
        }
    }
}

void StillingerWeber::build(const cpu::BuildContext& ctx)
{
    if (std::string_view(ctx.runtime.units.name()) != "metal")
        throw std::invalid_argument("StillingerWeber: set units to metal");
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(threads, ctx.frame.capacity());
}

void StillingerWeber::launch(const cpu::LaunchContext& ctx)
{
    if (grids_.empty())
    {
        evaluate<false>(ctx);
    }
    else
    {
        evaluate<true>(ctx);
    }
}

template <bool Tabulated>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one hot loop over the triplet rows
void StillingerWeber::evaluate(const cpu::LaunchContext& ctx)
{
    std::atomic<bool> overlap{false};
    cpu::Frame& f = ctx.frame;
    const cpu::PairList* pl = ctx.runtime.md.full_pair_list;
    if (pl == nullptr)
        throw std::runtime_error("StillingerWeber: no neighbor list published");

    const int* species = nullptr;
    if (table_ == &potentials::internal::sw_gan)
    {
        species = std::as_const(f).span(kAtom_atomic_number).data();
        for (int i = 0; i < f.n_total(); ++i)
        {
            if (species[i] != 31 && species[i] != 7)
            {
                throw std::invalid_argument("StillingerWeber: set kAtom_atomic_number to 31 (Ga) or 7 "
                                            "(N)");
            }
        }
    }
    const int width = species ? 2 : 1;
    const auto index = [species](int i) { return static_cast<int>(species && species[i] == 7); };
    struct Leg
    {
        int atom, type;
        double x, y, z;
        potentials::internal::SWLeg leg;
    };
    const bool derivatives = ctx.forces_requested || ctx.stress_requested;

    // Resolve every schema column ONCE at the launch boundary; the triple
    // loop below (owners x neighbors x neighbors) touches nothing but these
    // raw pointers.
    const StorageReal* __restrict x_ptr = f.span(kAtom_x);
    const StorageReal* __restrict y_ptr = f.span(kAtom_y);
    const StorageReal* __restrict z_ptr = f.span(kAtom_z);
    const TagInt* __restrict tag_ptr = std::as_const(f).span(kAtom_tag);
    md::ForcePass forces(ctx);
    // One chunk per thread (static loop): thread t owns force slot t and sum
    // slot t, summed in slot order — deterministic per thread count.
    const int team = forces.team();
    forces.open(team);
#pragma omp parallel num_threads(team) if (team > 1)
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        const md::ForceRows force = forces.rows(tid);
        double e_total = 0.0;
        md::Voigt6 vir;
        double* v = vir.v;
        double* __restrict fx_ptr = force.fx;
        double* __restrict fy_ptr = force.fy;
        double* __restrict fz_ptr = force.fz;
        constexpr int batch = 64;
        Leg first[batch];
        Leg rest[batch];

        // Only owners supply vertices. Keep every short neighbor for the
        // angular term, even when the two-body ownership rule rejects a pair.
#pragma omp for schedule(static)
        for (int ii = 0; ii < pl->inum; ++ii)
        {
            const int i = pl->ilist[ii];
            const int off = pl->firstneigh[i];
            const int nn = pl->numneigh[i];
            const TagInt itag = tag_ptr[i];
            const double xi = x_ptr[i];
            const double yi = y_ptr[i];
            const double zi = z_ptr[i];
            double fix = 0.0;
            double fiy = 0.0;
            double fiz = 0.0;
            const int center = index(i);
            const auto& pairs = table_->pair[center];

            // Keep each image, even if the other center owns its pair.
            // Normally one batch suffices. For longer rows replay later
            // batches only for cross-batch angles, never for pair tallies.
            auto gather = [&](int& cursor, Leg* legs, bool tally) {
                int count = 0;
                while (cursor < nn && count < batch)
                {
                    const int j = pl->neighbors[off + cursor++];
                    const int type = index(j);
                    const auto& pair = pairs[type];
                    const double dx = xi - x_ptr[j];
                    const double dy = yi - y_ptr[j];
                    const double dz = zi - z_ptr[j];
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 >= pair.cutoff_sq)
                        continue;
                    if (!(r2 > 0))
                    {
                        overlap.store(true, std::memory_order_relaxed);
                        continue;
                    }
                    const double r = std::sqrt(r2);
                    if (r >= pair.cutoff)
                        continue;
                    if (threebody_)
                        legs[count++] = {j, type, -dx, -dy, -dz, pair.leg(r)};
                    if (!tally)
                        continue;
                    // Full-list Newton ownership. XOR gives the parity of
                    // itag+jtag without overflowing a signed TagInt. Equal tags
                    // use the unwrapped image coordinates.
                    const TagInt jtag = tag_ptr[j];
                    const bool odd = ((itag ^ jtag) & TagInt{1}) != 0;
                    if (itag > jtag)
                    {
                        if (!odd)
                            continue;
                    }
                    else if (itag < jtag)
                    {
                        if (odd)
                            continue;
                    }
                    else if (dz > 0 || (dz == 0 && dy > 0) || (dz == 0 && dy == 0 && dx > 0))
                    {
                        continue;
                    }

                    double derivative = 0.0;
                    e_total += pair.two_body(r, derivatives ? &derivative : nullptr);
                    if (!derivatives)
                        continue;
                    const double fpair = -derivative / r;
                    if (ctx.forces_requested)
                    {
                        fix += fpair * dx;
                        fiy += fpair * dy;
                        fiz += fpair * dz;
                        fx_ptr[j] -= fpair * dx;
                        fy_ptr[j] -= fpair * dy;
                        fz_ptr[j] -= fpair * dz;
                    }
                    if (ctx.stress_requested)
                    {
                        v[0] += dx * fpair * dx;
                        v[1] += dy * fpair * dy;
                        v[2] += dz * fpair * dz;
                        v[3] += dx * fpair * dy;
                        v[4] += dx * fpair * dz;
                        v[5] += dy * fpair * dz;
                    }
                }

                return count;
            };
            int next = 0;
            while (next < nn)
            {
                const int n = gather(next, first, true);
                if (!n)
                    break;
                int cursor = next;
                const Leg* second = first;
                int m = n;
                for (;;)
                {
                    for (int jj = 0; jj < n; ++jj)
                    {
                        const auto& a = first[jj];
                        const int j = a.atom;
                        const double ax = a.x;
                        const double ay = a.y;
                        const double az = a.z;
                        double fjx_sum = 0;
                        double fjy_sum = 0;
                        double fjz_sum = 0;
                        for (int kk = second == first ? jj + 1 : 0; kk < m; ++kk)
                        {
                            const auto& b = second[kk];
                            const int k = b.atom;
                            const double bx = b.x;
                            const double by = b.y;
                            const double bz = b.z;
                            // Order only the labels. Each radial factor and force stays with its own image.
                            const auto& angle = [&]() -> const auto& {
                                if constexpr (Tabulated)
                                {
                                    const bool reverse = tag_ptr[j] > tag_ptr[k];
                                    const int left = reverse ? b.type : a.type;
                                    const int right = reverse ? a.type : b.type;
                                    return grids_[(center * width + left) * width + right];
                                }
                                else
                                {
                                    return table_->angle[center][a.type][b.type];
                                }
                            }();
                            potentials::internal::SWAngle::Coefficients coeff{};
                            e_total += angle.three_body(ax * bx + ay * by + az * bz, a.leg, b.leg,
                                                        derivatives ? &coeff : nullptr);
                            if (!derivatives)
                                continue;

                            const double fjx = ax * coeff.left - bx * coeff.cross;
                            const double fjy = ay * coeff.left - by * coeff.cross;
                            const double fjz = az * coeff.left - bz * coeff.cross;
                            const double fkx = bx * coeff.right - ax * coeff.cross;
                            const double fky = by * coeff.right - ay * coeff.cross;
                            const double fkz = bz * coeff.right - az * coeff.cross;

                            if (ctx.forces_requested)
                            {
                                fjx_sum += fjx;
                                fjy_sum += fjy;
                                fjz_sum += fjz;
                                fx_ptr[k] += fkx;
                                fy_ptr[k] += fky;
                                fz_ptr[k] += fkz;
                                fix -= fjx + fkx;
                                fiy -= fjy + fky;
                                fiz -= fjz + fkz;
                            }
                            // Leg vectors point from i to j/k, as the
                            // three-body virial needs. Ghost forces use the
                            // existing reverse.
                            if (ctx.stress_requested)
                            {
                                v[0] += ax * fjx + bx * fkx;
                                v[1] += ay * fjy + by * fky;
                                v[2] += az * fjz + bz * fkz;
                                v[3] += ax * fjy + bx * fky;
                                v[4] += ax * fjz + bx * fkz;
                                v[5] += ay * fjz + by * fkz;
                            }
                        }
                        if (ctx.forces_requested)
                        {
                            fx_ptr[j] += fjx_sum;
                            fy_ptr[j] += fjy_sum;
                            fz_ptr[j] += fjz_sum;
                        }
                    }
                    if (cursor == nn)
                        break;
                    second = rest;
                    m = gather(cursor, rest, false);
                }
            }
            if (ctx.forces_requested)
            {
                fx_ptr[i] += fix;
                fy_ptr[i] += fiy;
                fz_ptr[i] += fiz;
            }
        }
        forces.store(tid, e_total, vir);
    } // chunk-owned Newton-on force accumulation
    if (overlap.load(std::memory_order_relaxed))
        throw std::invalid_argument("StillingerWeber: overlapping atoms in a radial leg");
    const double e_total = forces.energy();
    f.meta.get(kEnergy) += e_total;
    f.meta.get(kEnergyPair) += e_total;
    if (ctx.stress_requested)
        forces.virial().flush_to(f.meta.get(kStress));
}

} // namespace ATV::cpu
