/// Public MD virtual-site snapshots in the OpenMM deck's tag order.
#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/dynamics/virtual_sites.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#ifdef __CUDACC__
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/dynamics/virtual_sites.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
namespace backend = ATV::cuda;
#else
namespace backend = ATV::cpu;
#endif

#include <cmath>
#include <cstdio>
#include <stdexcept>

using namespace ATV;
namespace {
using Sites = backend::md::VirtualSites;
constexpr TagInt tags[] = {61,  8,   92,  17,  44,  73,  31,
                           107, 115, 169, 143, 188, 109, 121};
constexpr double parents[][3] = {
    {19.8, 4, 5},  {20.8, 4.3, 5.2}, {19.6, 5.1, 4.7},  {21.2, 5.4, 6.8},
    {19.5, 10, 6}, {20.4, 9.8, 6.4}, {19.7, 11.2, 6.1}, {20.9, 9.3, 7.9}};

void replay(bool tilted, bool split, int pair_site) {
    cpu::Frame f(14);
    auto cell = Mat3::diagonal(20, 22, 24);
    if (tilted) {
        cell(0, 1) = 2;
        cell(0, 2) = cell(1, 2) = 1;
    }
    f.box = cpu::Box(cell);
    for (int i = 0; i < 14; ++i) {
        const int r = split ? 13 - i : i;
        const bool site = i % 7 >= 4;
        f.span(kAtom_tag)[r] = tags[i];
        f.span(kAtom_mass)[r] = site ? 0 : 12;
        f.span(kAtom_type)[r] = i == pair_site ? 1 : i == 3 ? 2 : 0;
        double x = 8 + i * .1, y = 17, z = 13;
        if (!site) {
            const auto& p = parents[4 * (i / 7) + i % 7];
            x = p[0];
            y = p[1];
            z = p[2];
            f.box.wrap_into(x, y, z, &f.span(kAtom_image)(r, 0));
        }
        f.span(kAtom_x)[r] = x;
        f.span(kAtom_y)[r] = y;
        f.span(kAtom_z)[r] = z;
        f.span(kAtom_vx)[r] = f.span(kAtom_vy)[r] = f.span(kAtom_vz)[r] = 0;
    }
    f.rebuild_tag_index(0, 14);
    Sites sites;
    for (int i : {0, 7}) {
        sites.add_weighted3(tags[i + 4], tags[i], tags[i + 1], tags[i + 2], .4);
        for (int j : {5, 6})
            sites.add_out_of_plane3(tags[i + j], tags[i], tags[i + 1],
                                    tags[i + 2], .21, .32, j == 5 ? .46 : -.46);
        if (pair_site < 0) {
            f.add_bond(tags[i], tags[i + 3], 0);
            for (int j : {4, 5, 6})
                f.add_bond(tags[i + j], tags[i + 3], j - 3);
        }
    }
    Sites::Place place(sites);
    backend::md::MD sim;
    sim.set_units("metal");
    sim.enable_profiling(ProfileLevel::off);

    sim.set_integrator(backend::md::VelocityVerlet{.0005});
#ifdef __CUDACC__
    sim.set_thermo(1, {"press"});
    sim.set_neighbor(backend::NeighborList{4, .3});
#else
    sim.add_criterion(cpu::PressureConverged{0, 1e-12});
    sim.set_neighbor(
        cpu::md::NeighborList<>{4, .3, 1, 0, false}.set_atom_sort(1, 1.0));
#endif
    if (pair_site >= 0)
        sim.set_evaluator(backend::PairLJCut{{{1, 2, 1, 2}}, 4});
    else
        sim.set_evaluator(
            backend::BondHarmonic{{.7, 1.1, .9, 1.2}, {1.4, 1.3, 1.6, 1.1}});
#ifdef __CUDACC__
    sim.on(md::Phase::post_integrate).add_ref(place, 100);
    sim.on(md::Phase::pre_force).add_ref(place, 50);
    sim.on(md::Phase::post_force).add(Sites::Redistribute(sites), 50);
#else
    sim.set_observer_ref(place);
    sim.set_observer(Sites::Redistribute(sites));
#endif
    sim.build();
    if (pair_site >= 0) {
        sim.run(f, 0);
        // Only the selected site and anchor interact. Their initial separation
        // exceeds the neighbor radius until Place builds.
        auto lj = [](double r2) {
            double q = std::pow(4 / r2, 3);
            return 4 * q * (q - 1);
        };
        // Pin coordinates for the weighted center and the lone pair
        // across the positive x face from its first parent.
        const double r2 =
            pair_site == 4
                ? 1.24 * 1.24 + 1.12 * 1.12 + 1.82 * 1.82
                : 1.1114 * 1.1114 + 1.1046 * 1.1046 + 2.3876 * 2.3876;
        double expected = lj(r2) - lj(16);
        if (!(std::abs(f.meta.get(kEnergy) - expected) < 1e-12))
            throw std::runtime_error("initial site neighbor");
        return;
    }
    int last = 0;
    for (int step : {0, 1, 4}) {
        if (!split && step < 4)
            continue;
        sim.run(f, step - last);
        last = step;
        std::printf(
            "{\"case\":\"%s\",\"step\":%d,\"energy_eV\":%.17g,\"virial_eV\":[",
            tilted ? "tilted" : "orthogonal", step, f.meta.get(kEnergy));
        for (int d = 0; d < 6; ++d)
            std::printf("%s%.17g", d ? "," : "", f.meta.get(kStress)[d]);
        for (int field = 0; field < 3; ++field) {
            std::printf("],\"%s\":[", field == 0   ? "xyz_A"
                                      : field == 1 ? "force_eV_A"
                                                   : "velocity_A_ps");
            for (int i = 0; i < 14; ++i) {
                int r = 0;
                while (r < f.nlocal() && f.span(kAtom_tag)[r] != tags[i])
                    ++r;
                if (r == f.nlocal())
                    throw std::runtime_error("missing tag");
                double x = f.span(kAtom_x)[r], y = f.span(kAtom_y)[r],
                       z = f.span(kAtom_z)[r];
                if (field == 0) {
                    const auto& p = parents[4 * (i / 7)];
                    double dx = x - p[0];
                    y -= p[1];
                    z -= p[2];
                    f.box.min_image(dx, y, z);
                    x = p[0] + dx;
                    y += p[1];
                    z += p[2];
                } else if (field == 1) {
                    x = f.span(kAtom_fx)[r];
                    y = f.span(kAtom_fy)[r];
                    z = f.span(kAtom_fz)[r];
                } else {
                    x = f.span(kAtom_vx)[r];
                    y = f.span(kAtom_vy)[r];
                    z = f.span(kAtom_vz)[r];
                }
                std::printf("%s[%.17g,%.17g,%.17g]", i ? "," : "", x, y, z);
            }
        }
        std::puts("]}");
    }
}
} // namespace
int main() {
    replay(false, true, 4);
    replay(false, true, 6);
    for (bool tilted : {false, true})
        for (bool split : {true, false})
            replay(tilted, split, -1);
}
