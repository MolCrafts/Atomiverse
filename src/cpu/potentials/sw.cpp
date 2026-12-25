/// @file src/cpu/potentials/sw.cpp
/// @brief cpu::StillingerWeber — three-body force style.
///
/// Thread-owned force buffers and short-neighbor traversal ported from LAMMPS
/// `src/OPENMP/pair_sw_omp.cpp` and fused radial/angular coefficients from
/// `src/MANYBODY/pair_sw.cpp`, checkout
/// `a0e2bd6efb3d67a29c0c4e4de3b19556ffdb9d5b`.
/// Copyright (2003) Sandia Corporation. Under the terms of Contract
/// DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
/// certain rights in this software. Distributed under the GNU General
/// Public License (GPL-2.0-only).

#include "atomiverse/cpu/potentials/sw.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "atomiverse/cpu/component/owned_range.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/pair_list.h"

namespace ATV {
namespace cpu {

SWPotential::SWPotential(molrs::Element element, std::string_view name) {
    if (element == molrs::Element::Si && name == "stillinger-weber")
        return;
    throw std::out_of_range("SWPotential: no parameterization '"
                            + std::string(name) + "' for Z="
                            + std::to_string(static_cast<int>(element)));
}

StillingerWeber::StillingerWeber(SWPotential, bool threebody)
    : table_(&potentials::internal::sw_si), threebody_(threebody) {}

StillingerWeber::StillingerWeber(std::string_view name, bool threebody)
    : table_(&potentials::internal::sw_gan), threebody_(threebody) {
    if (name != "GaN")
        throw std::out_of_range("StillingerWeber: expected 'GaN'");
}

void StillingerWeber::build(const cpu::BuildContext& ctx) {
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    if (md::ChunkForces* arena = ctx.runtime.md.chunk_forces)
        arena->reserve(threads, ctx.frame.capacity());
}

void StillingerWeber::launch(const cpu::LaunchContext& ctx) {
    cpu::Frame& f = ctx.frame;
    const cpu::md::PairList* pl = ctx.runtime.md.full_pair_list;
    if (pl == nullptr)
        throw std::runtime_error("StillingerWeber: no neighbor list published");

    const int* species = nullptr;
    if (table_ == &potentials::internal::sw_gan) {
        species = std::as_const(f).span(kAtom_atomic_number).data();
        for (int i = 0; i < f.n_total(); ++i)
            if (species[i] != 31 && species[i] != 7)
                throw std::invalid_argument(
                    "StillingerWeber: set kAtom_atomic_number to 31 (Ga) or 7 "
                    "(N)");
    }
    const auto index = [species](int i) {
        return int(species && species[i] == 7);
    };
    struct Leg {
        int atom, type;
        double x, y, z, inv, g, radial;
    };
    const bool derivatives = ctx.forces_requested || ctx.stress_requested;

    // Resolve every schema column ONCE at the launch boundary; the triple
    // loop below (owners x neighbors x neighbors) touches nothing but these
    // raw pointers.
    const StorageReal* __restrict x_ptr = f.span(kAtom_x);
    const StorageReal* __restrict y_ptr = f.span(kAtom_y);
    const StorageReal* __restrict z_ptr = f.span(kAtom_z);
    const TagInt* __restrict tag_ptr = f.span(kAtom_tag);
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
        Leg first[batch], rest[batch];

        // Only owners supply vertices. Keep every short neighbor for the
        // angular term, even when the two-body ownership rule rejects a pair.
#pragma omp for schedule(static)
        for (int ii = 0; ii < pl->inum; ++ii) {
            const int i = pl->ilist[ii];
            const int off = pl->firstneigh[i];
            const int nn = pl->numneigh[i];
            const TagInt itag = tag_ptr[i];
            const double xi = x_ptr[i], yi = y_ptr[i], zi = z_ptr[i];
            double fix = 0.0, fiy = 0.0, fiz = 0.0;
            const int center = index(i);
            const auto& pairs = table_->pair[center];
            const auto& angles = table_->angle[center];

            // Keep each image, even if the other center owns its pair.
            // Normally one batch suffices. For longer rows replay later
            // batches only for cross-batch angles, never for pair tallies.
            auto gather = [&](int& cursor, Leg* legs, bool tally) {
                int count = 0;
                while (cursor < nn && count < batch) {
                    const int j = pl->neighbors[off + cursor++];
                    const int type = index(j);
                    const auto& pair = pairs[type];
                    const double dx = xi - x_ptr[j], dy = yi - y_ptr[j],
                                 dz = zi - z_ptr[j];
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 >= pair.cutoff_sq)
                        continue;
                    const double r = std::sqrt(r2);
                    if (r >= pair.cutoff)
                        continue;
                    if (threebody_) {
                        const double h = 1 / (r - pair.cutoff);
                        legs[count++] = {j,
                                         type,
                                         -dx,
                                         -dy,
                                         -dz,
                                         1 / r,
                                         std::exp(pair.gamma_sigma * h),
                                         pair.gamma_sigma * h * h / r};
                    }
                    if (!tally)
                        continue;
                    // LAMMPS full-list Newton ownership. XOR gives the parity of
                    // itag+jtag without overflowing a signed TagInt. Equal tags
                    // use the unwrapped image coordinates, as in pair_sw_omp.cpp.
                    const TagInt jtag = tag_ptr[j];
                    const bool odd = ((itag ^ jtag) & TagInt{1}) != 0;
                    if (itag > jtag) {
                        if (!odd)
                            continue;
                    } else if (itag < jtag) {
                        if (odd)
                            continue;
                    } else if (dz > 0 || (dz == 0 && dy > 0)
                               || (dz == 0 && dy == 0 && dx > 0)) {
                        continue;
                    }

                    double derivative;
                    e_total +=
                        pair.two_body(r, derivatives ? &derivative : nullptr);
                    if (!derivatives)
                        continue;
                    const double fpair = -derivative / r;
                    if (ctx.forces_requested) {
                        fix += fpair * dx;
                        fiy += fpair * dy;
                        fiz += fpair * dz;
                        fx_ptr[j] -= fpair * dx;
                        fy_ptr[j] -= fpair * dy;
                        fz_ptr[j] -= fpair * dz;
                    }
                    if (ctx.stress_requested) {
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
            while (next < nn) {
                const int n = gather(next, first, true);
                if (!n)
                    break;
                int cursor = next;
                const Leg* second = first;
                int m = n;
                for (;;) {
                    for (int jj = 0; jj < n; ++jj) {
                        const auto& a = first[jj];
                        const int j = a.atom;
                        const double ax = a.x, ay = a.y, az = a.z;
                        double fjx_sum = 0, fjy_sum = 0, fjz_sum = 0;
                        for (int kk = second == first ? jj + 1 : 0; kk < m;
                             ++kk) {
                            const auto& b = second[kk];
                            const int k = b.atom;
                            const double bx = b.x, by = b.y, bz = b.z;
                            const auto& angle = angles[a.type][b.type];
                            const double rinv12 = a.inv * b.inv;
                            const double cs =
                                (ax * bx + ay * by + az * bz) * rinv12;
                            const double delta = cs - angle.cosine;
                            const double prefactor =
                                angle.lambda_eps * a.g * b.g;
                            const double energy = prefactor * delta * delta;
                            e_total += energy;
                            if (!derivatives)
                                continue;

                            const double angular = 2.0 * prefactor * delta;
                            const double angular12 = rinv12 * angular;
                            const double csangular = cs * angular;
                            const double coeff1 =
                                energy * a.radial + csangular * a.inv * a.inv;
                            const double coeff2 =
                                energy * b.radial + csangular * b.inv * b.inv;
                            const double fjx = ax * coeff1 - bx * angular12;
                            const double fjy = ay * coeff1 - by * angular12;
                            const double fjz = az * coeff1 - bz * angular12;
                            const double fkx = bx * coeff2 - ax * angular12;
                            const double fky = by * coeff2 - ay * angular12;
                            const double fkz = bz * coeff2 - az * angular12;

                            if (ctx.forces_requested) {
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
                            // Leg vectors point from i to j/k, matching LAMMPS's
                            // three-body virial. Ghost forces use the existing reverse.
                            if (ctx.stress_requested) {
                                v[0] += ax * fjx + bx * fkx;
                                v[1] += ay * fjy + by * fky;
                                v[2] += az * fjz + bz * fkz;
                                v[3] += ax * fjy + bx * fky;
                                v[4] += ax * fjz + bx * fkz;
                                v[5] += ay * fjz + by * fkz;
                            }
                        }
                        if (ctx.forces_requested) {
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
            if (ctx.forces_requested) {
                fx_ptr[i] += fix;
                fy_ptr[i] += fiy;
                fz_ptr[i] += fiz;
            }
        }
        forces.store(tid, e_total, vir);
    } // chunk-owned Newton-on force accumulation
    const double e_total = forces.energy();
    f.meta.get(kEnergy) += e_total;
    f.meta.get(kEnergyPair) += e_total;
    if (ctx.stress_requested)
        forces.virial().flush_to(f.meta.get(kStress));
}

} // namespace cpu
} // namespace ATV
