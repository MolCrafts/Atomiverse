/// @file tests/cuda/dynamics/test_virtual_sites.cu
#include <gtest/gtest.h>

#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/dynamics/virtual_sites.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cuda/dynamics/fix_efield.cuh"
#include "atomiverse/cuda/dynamics/fix_lincs.cuh"
#include "atomiverse/cuda/dynamics/fix_rattle.cuh"
#include "atomiverse/cuda/dynamics/fix_shake.cuh"
#include "atomiverse/cuda/dynamics/fix_wall_lj.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/dynamics/virtual_sites.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "cuda/dynamics/virial_demand.cuh"
#include "cuda/precision_helpers.h"

namespace ATV {
namespace {
template <class Sites, class Driver, class Verlet, class Bond>
cpu::Frame snapshot() {
    cpu::Frame f(7);
    f.box = cpu::Box::cubic(12);
    constexpr double xyz[][3] = {
        {11.8, 4, 5}, {.8, 4.3, 5.2}, {11.6, 5.1, 4.7}, {1.2, 5.4, 6.8}};
    for (int i = 0; i < 7; ++i) {
        f.span(kAtom_tag)[i] = 20 - i;
        f.span(kAtom_type)[i] = i < 4 ? 0 : i == 4 ? 1 : 2;
        f.span(kAtom_mass)[i] = i < 4 ? 12 : 0;
        f.span(kAtom_x)[i] = i < 4 ? xyz[i][0] : 0;
        f.span(kAtom_y)[i] = i < 4 ? xyz[i][1] : 0;
        f.span(kAtom_z)[i] = i < 4 ? xyz[i][2] : 0;
        f.span(kAtom_vx)[i] = f.span(kAtom_vy)[i] = f.span(kAtom_vz)[i] = 0;
    }
    f.rebuild_tag_index(0, 7);
    for (int i : {0, 4, 5, 6})
        f.add_bond(20 - i, 17, 0);
    Sites sites;
    sites.add_weighted3(16, 20, 19, 18, .4);
    sites.add_out_of_plane3(15, 20, 19, 18, .21, .32, .46);
    sites.add_out_of_plane3(14, 20, 19, 18, .21, .32, -.46);
    typename Sites::Place place(sites);
    if constexpr (std::is_same_v<Driver, cuda::md::MD>) {
        EXPECT_EQ(place.as_constraint(), &place);
        EXPECT_EQ(place.n_constraints(f), 9);
        std::vector<BigInt> counts;
        place.count_constraints_by_type(f, counts);
        EXPECT_EQ(counts, (std::vector<BigInt>{0, 3, 6}));
    }
    Driver sim;
    sim.set_units("metal");
    sim.set_integrator(Verlet{.0005});
    sim.set_evaluator(Bond{{.7}, {1.4}});
    if constexpr (std::is_same_v<Driver, cpu::md::MD>)
        sim.add_criterion(cpu::PressureConverged{0, 1e-12});
    else
        sim.on(md::Phase::post_force).add(cuda_parity::VirialDemand{}, -50);
    sim.on(md::Phase::post_integrate).add_ref(place, 100);
    sim.on(md::Phase::pre_force).add_ref(place, 50);
    sim.set_observer(typename Sites::Redistribute(sites));
    sim.build();
    sim.run(f, 1);
    return f;
}

TEST(Redistribute, DefaultBindingsFollowLoadsAndPrecedeConstraints) {
    using namespace cuda::md;
    VirtualSites sites;
    const auto order = [](const cuda::Component& component) {
        for (const auto& b : component.default_bindings())
            if (b.phase == slot_of(ATV::md::Phase::post_force))
                return b.order;
        ADD_FAILURE() << component.name();
        return 0;
    };
    const int scatter = order(VirtualSites::Redistribute{sites});
    EXPECT_LT(order(FixEfield{1, 0, 0}), scatter);
    EXPECT_LT(order(FixWallLJ93{0, -1, 0, 1, 1, 3}), scatter);
    EXPECT_LT(order(FixWallLJ126{0, -1, 0, 1, 1, 3}), scatter);
    EXPECT_GT(order(FixLincs{.001}), scatter);
    EXPECT_GT(order(FixShake{.001}), scatter);
    EXPECT_GT(order(FixRattle{.001}), scatter);
}

TEST(VirtualSites, LaunchMatchesCpuWithSharedParentsAcrossPeriodicFace) {
    const auto host = snapshot<cpu::md::VirtualSites, cpu::md::MD,
                               cpu::md::VelocityVerlet, cpu::BondHarmonic>();
    const auto gpu = snapshot<cuda::md::VirtualSites, cuda::md::MD,
                              cuda::md::VelocityVerlet, cuda::BondHarmonic>();
    // FP32 bond distances subtract wrapped coordinates up to 12 A, then
    // contribute to four bonds and six force moments.
    auto compare = [](double x, double y) {
        EXPECT_NEAR(x, y,
                    atv_test::tolerance<cuda::force_t>(
                        x == 0 ? 1e-12 : 1e-9 * std::abs(x), 12 * 4 * 6));
    };
    compare(host.meta.get(kEnergy), gpu.meta.get(kEnergy));
    for (int d = 0; d < 6; ++d)
        compare(host.meta.get(kStress)[d], gpu.meta.get(kStress)[d]);
    for (int i = 0; i < 7; ++i) {
        double dx = gpu.span(kAtom_x)[i] - host.span(kAtom_x)[i];
        double dy = gpu.span(kAtom_y)[i] - host.span(kAtom_y)[i];
        double dz = gpu.span(kAtom_z)[i] - host.span(kAtom_z)[i];
        host.box.min_image(dx, dy, dz);
        for (double delta : {dx, dy, dz})
            compare(0, delta);
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz}) {
            compare(host.span(key)[i], gpu.span(key)[i]);
            if (i >= 4)
                EXPECT_EQ(gpu.span(key)[i], 0);
        }
        for (auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
            compare(host.span(key)[i], gpu.span(key)[i]);
    }
}
} // namespace
} // namespace ATV
