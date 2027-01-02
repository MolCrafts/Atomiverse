/// @file tests/cuda/semiempirical/test_ipea.cu
#include "atomiverse/cpu/semiempirical/ipea.h"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/semiempirical/ipea.cuh"
#include "cuda/open_space_helpers.h"
#include "support/reference.h"

#include <array>
#include <cmath>
#include <numeric>

namespace
{
using namespace ATV;
using cuda::semiempirical::IPEA;

TEST(IPEA, BuildRequiresNeighborList)
{
    cuda::Evaluate driver;
    driver.set_evaluator(IPEA{});
    EXPECT_THROW(driver.build(), std::runtime_error);
}

TEST(IPEA, ConstructorRejectsOpenShell) { EXPECT_THROW(IPEA(1, 2), std::invalid_argument); }

TEST(IPEA, LaunchRejectsIncompleteCoverageEvenInsideOneCluster)
{
    auto frame = atv_test::water_across_face(false);
    cuda::Evaluate driver;
    driver.set_units("metal");
    driver.set_neighbor(cuda::NeighborList{1., .1});
    driver.set_evaluator(IPEA{});
    driver.build();
    EXPECT_THROW(driver.run(frame), std::runtime_error);
}

TEST(IPEA, LaunchKeepsForcesAcrossTheCellFace)
{
    atv_test::check_molecule_across_face([](cuda::Evaluate& driver) {
        driver.set_neighbor(cuda::NeighborList{2., .1});
        driver.set_evaluator(IPEA{});
    });
}

TEST(IPEA, CalcEnergyRequiresAnEnergyDifferenceEvenForLooseChargeTolerance)
{
    auto frame = atv_test::water_across_face(false);
    IPEA method;
    method.set_convergence(10.);
    method.set_max_iter(1);
    EXPECT_THROW(method.calc_energy(frame), std::runtime_error);
    EXPECT_TRUE(method.last_charges().empty());
    EXPECT_TRUE(std::isnan(method.last_energy()));
}

// 216 orbitals exercise the large-matrix path. The paired sites have
// an isolated occupied band. At 24 Angstrom separation the 1s levels
// coincide and their thermal occupations are one electron each.
TEST(IPEA, CalcEnergyMatchesPairedAndDegenerateHydrogen)
{
    for (double distance : {0.76, 24.})
    {
        SCOPED_TRACE(distance);
        cpu::Frame frame(108);
        frame.box = cpu::Box::cubic(600.);
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            const int pair = i / 2;
            const int layer = pair / 18;
            frame.span(kAtom_tag)[i] = i + 1;
            frame.span(kAtom_atomic_number)[i] = 1;
            frame.span(kAtom_mass)[i] = 1.008;
            frame.span(kAtom_type)[i] = 0;
            frame.span(kAtom_x)[i] = 48. * (pair % 3) + distance * (i % 2);
            frame.span(kAtom_y)[i] = 24. * (pair / 3 % 6);
            frame.span(kAtom_z)[i] = 24. * layer;
        }
        cpu::semiempirical::IPEA host;
        IPEA device;
        host.calc_energy(frame);
        device.calc_energy(frame);
        EXPECT_NEAR(device.last_energy(), host.last_energy(), 1e-9 * std::abs(host.last_energy()));
        const auto q = device.last_charges();
        EXPECT_NEAR(std::accumulate(q.begin(), q.end(), 0.), 0., 1e-9);
    }
}

// xtb 6.8.0 --gfn 1 --grad --acc 0.01 with param_ipea-xtb.txt
// staged as param_gfn1-xtb.txt in XTBPATH,
// neutral singlets at 300 K. Archived xyz_angstrom, TOTAL ENERGY_Eh,
// charges_e and forces_eV_A from regressions/semiempirical/ipea-xtb/
// xtb-6.8.0.jsonl at 6c42ff186e. Water, ammonia, tilted water,
// formaldehyde, two waters at 49.975 Bohr and both methane controls.
struct Atom
{
    int z;
    std::array<double, 3> xyz;
    double charge;
    std::array<double, 3> force;
    void read(atv_test::Reference& in) { in(z, xyz, charge, force); }
};
struct Pin
{
    double energy;
    std::vector<Atom> atoms;
    void read(atv_test::Reference& in) { in(energy, atoms); }
};

TEST(IPEA, CalcForcesMatchesPolarGradientsAndConservesCharge)
{
    const auto pins = atv_test::Reference::load<std::array<Pin, 7>>("ipea_polar");
    for (const auto& pin : pins)
    {
        SCOPED_TRACE(pin.energy);
        const auto n = static_cast<int>(pin.atoms.size());
        cpu::Frame f(n);
        f.box = cpu::Box::cubic(80.);
        for (int i = 0; i < n; ++i)
        {
            const auto& a = pin.atoms[i];
            f.span(kAtom_tag)[i] = i + 1;
            f.span(kAtom_type)[i] = 0;
            f.span(kAtom_mass)[i] = 1.;
            f.span(kAtom_atomic_number)[i] = a.z;
            f.span(kAtom_x)[i] = a.xyz[0];
            f.span(kAtom_y)[i] = a.xyz[1];
            f.span(kAtom_z)[i] = a.xyz[2];
        }
        cpu::semiempirical::IPEA host;
        auto other = f;
        host.calc_forces(other);
        IPEA device;
        device.calc_forces(f);
        EXPECT_LT(device.last_scc_residual(), device.tol());
        EXPECT_NEAR(device.last_energy(), pin.energy * units::kHartreeInEv, .05);
        EXPECT_NEAR(device.last_energy(), host.last_energy(), 1e-9 * std::abs(host.last_energy()));
        const auto q = device.last_charges();
        ASSERT_EQ(q.size(), pin.atoms.size());
        EXPECT_NEAR(std::accumulate(q.begin(), q.end(), 0.), 0., 1e-9);
        // Relative infinity norm of each observable includes symmetry zeros.
        double scale = 0;
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        {
            for (int i = 0; i < n; ++i)
                scale = std::max(scale, std::abs(static_cast<double>(other.span(key)[i])));
        }
        for (int i = 0; i < n; ++i)
        {
            SCOPED_TRACE(i);
            EXPECT_NEAR(q[i], pin.atoms[i].charge, 2e-6);
            EXPECT_NEAR(q[i], host.last_charges()[i], 1e-9 * std::abs(host.last_charges()[i]));
            int axis = 0;
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            {
                // The normal component isolates the dispersion switch.
                EXPECT_NEAR(f.span(key)[i], pin.atoms[i].force[axis], n == 6 && axis == 2 ? 1e-7 : .001);
                EXPECT_NEAR(f.span(key)[i], other.span(key)[i], 1e-9 * scale);
                ++axis;
            }
        }
    }
}
} // namespace
