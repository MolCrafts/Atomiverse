/// @file tests/cpu/semiempirical/test_gfn2_third_period.cpp
/// @brief GFN2 reference energies, charges, forces and multipoles for phosphorus and sulfur compounds.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/semiempirical/gfn2.h"

#include "cpu/semiempirical/gfn2_helpers.h"
#include "support/reference.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;
using atv_test::semiempirical::gfn2::Molecule;

namespace
{
// xtb 6.8.0 (103e542), neutral singlets with XYZ coordinates in Å in gfn2_ps.npy.
// --gfn 2 --grad --chrg 0 --uhf 0 --etemp 0 --acc 0.0005 --iterations 250 --norestart --parallel 1 --json
// gradient SCF energy and negative derivatives (27.211386245988 eV/Eh,
// 1.8897261245650618 Bohr/Å), xtbout.json partial charges.
enum class Operation
{
    energy,
    forces,
    reordered,
    rotated
};

class GFN2Reference : public testing::TestWithParam<std::tuple<int, Operation>>
{
};

TEST_P(GFN2Reference, LaunchMatchesThirdPeriodMolecules)
{
    const auto [index, operation] = GetParam();
    auto molecule = atv_test::Reference::load<std::vector<Molecule>>("gfn2_ps").at(index);
    SCOPED_TRACE(molecule.name);
    if (operation == Operation::reordered)
        std::ranges::reverse(molecule.atoms);
    if (operation == Operation::rotated)
    {
        const Vec3 rotation[] = {{0.36, -0.8, 0.48}, {0.48, 0.6, 0.64}, {-0.8, 0, 0.6}};
        constexpr double shift[] = {2.2, -0.42, 1.81};
        for (auto& atom : molecule.atoms)
        {
            const auto original = atom;
            for (int k = 0; k < 3; ++k)
            {
                const auto& r = rotation[k];
                atom[1 + k] = r.dot({original[1], original[2], original[3]}) + shift[k];
                atom[5 + k] = r.dot({original[5], original[6], original[7]});
            }
        }
    }
    cpu::Frame frame(static_cast<LocalInt>(molecule.atoms.size()));
    frame.box = cpu::Box::cubic(60.);
    for (std::size_t i = 0; i < molecule.atoms.size(); ++i)
    {
        const auto& atom = molecule.atoms[i];
        frame.span(kAtom_atomic_number)[i] = static_cast<int>(atom[0]);
        frame.span(kAtom_x)[i] = static_cast<StorageReal>(atom[1]);
        frame.span(kAtom_y)[i] = static_cast<StorageReal>(atom[2]);
        frame.span(kAtom_z)[i] = static_cast<StorageReal>(atom[3]);
        frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
    }
    frame.meta.get(kEnergy) = 0;
    GFN2 method;
    method.set_max_iter(250);
    if (molecule.name == "ph3s")
        method.set_convergence(2e-9);
    auto positions = frame;
    positions.box = cpu::Box{};
    cpu::FramePairs pairs(positions, 12., cpu::NeighborListMode::Full);
    auto& context = pairs.context().runtime;
    method.build({context, frame});
    method.launch({context, frame, 0, 0, operation != Operation::energy});
    EXPECT_LT(method.last_scc_residual(), 1e-8);
    EXPECT_NEAR(method.last_energy(), molecule.energy, 1e-4);
    EXPECT_EQ(frame.meta.get(kEnergy), method.last_energy());
    ASSERT_EQ(method.last_charges().size(), molecule.atoms.size());
    double total = 0;
    for (std::size_t i = 0; i < molecule.atoms.size(); ++i)
    {
        const auto& atom = molecule.atoms[i];
        EXPECT_NEAR(method.last_charges()[i], atom[4], 1e-5);
        EXPECT_EQ(frame.span(kAtom_charge)[i], static_cast<StorageReal>(method.last_charges()[i]));
        total += method.last_charges()[i];
        if (operation != Operation::energy)
        {
            EXPECT_NEAR(frame.span(kAtom_fx)[i], atom[5], 1e-3);
            EXPECT_NEAR(frame.span(kAtom_fy)[i], atom[6], 1e-3);
            EXPECT_NEAR(frame.span(kAtom_fz)[i], atom[7], 1e-3);
        }
    }
    EXPECT_LT(std::abs(total), 1e-12);
    if (molecule.name == "ph3s")
    {
        // xtb 6.8.0 (103e542), ph3s from gfn2_ps.npy before and after the rigid motion above.
        // --gfn 2 --etemp 0 --acc 0.0001 --iterations 500 --norestart --json --parallel 1
        // Both "full" rows in atomic units before Fortran output rounding (2e-9 e SCC).
        const bool moved = operation == Operation::rotated;
        const auto dipole = moved ? std::array{-1.031368604747257, -1.279317378935511, -1.119837085892446}
                                  : std::array{-0.089495370884091, 0.057504456436513, -1.985722304332927};
        const auto quad = moved ? std::array{-4.720001223874460,  -11.206527120544655, 9.096254606502829,
                                             -16.218443770580844, -10.198814938186063, -4.376253382628368}
                                : std::array{4.446954214169057,  0.006786075385957, 4.565305167182277,
                                             -0.427360603368463, 0.298691088805529, -9.012259381351337};
        for (std::size_t k = 0; k < dipole.size(); ++k)
            EXPECT_NEAR(method.last_dipole()[k], dipole[k], 1e-4);
        for (std::size_t k = 0; k < quad.size(); ++k)
            EXPECT_NEAR(method.last_quadrupole()[k], quad[k], 1e-4);
    }
}

INSTANTIATE_TEST_SUITE_P(PhosphorusSulfur, GFN2Reference,
                         testing::Combine(testing::Range(0, 6),
                                          testing::Values(Operation::energy, Operation::forces, Operation::reordered,
                                                          Operation::rotated)));
} // namespace

// xtb 6.8.0 (103e542) mol.xyz --gfn 2 --chrg 0 --uhf 1 --etemp 0 --grad --acc 0.0001 --iterations 500 --norestart --json
// Z, x, y, z in Å, charge in e, negative gradient in eV/Å. Energy in eV.
TEST(GFN2, LaunchMatchesPhosphinoDoublet)
{
    const std::array<std::array<double, 8>, 3> atoms{{
        {15, 0, 0, 0, -0.12320132, 0.10576638909, 0.699068728279, 0.026016615637},
        {1, 1.40, 0.05, -0.03, 0.06697957, -0.14484678592, -0.004920853923, 0.003114120535},
        {1, -0.08, 1.43, 0.06, 0.05622176, 0.03908039683, -0.694147874356, -0.029130736172},
    }};
    cpu::Frame frame(3);
    frame.box = cpu::Box::cubic(60.);
    for (std::size_t i = 0; i < atoms.size(); ++i)
    {
        frame.span(kAtom_atomic_number)[i] = static_cast<int>(atoms[i][0]);
        frame.span(kAtom_x)[i] = static_cast<StorageReal>(atoms[i][1]);
        frame.span(kAtom_y)[i] = static_cast<StorageReal>(atoms[i][2]);
        frame.span(kAtom_z)[i] = static_cast<StorageReal>(atoms[i][3]);
        frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] = frame.span(kAtom_fz)[i] = 0;
    }
    GFN2 method{0, 2};
    method.set_max_iter(250);
    auto positions = frame;
    positions.box = cpu::Box{};
    cpu::FramePairs pairs(positions, 12., cpu::NeighborListMode::Full);
    auto& context = pairs.context().runtime;
    method.build({context, frame});
    method.launch({context, frame, 0, 0, true});
    EXPECT_NEAR(method.last_energy(), -94.54462298359586, 1e-4);
    ASSERT_EQ(method.last_charges().size(), atoms.size());
    for (std::size_t i = 0; i < atoms.size(); ++i)
    {
        EXPECT_NEAR(method.last_charges()[i], atoms[i][4], 1e-5);
        EXPECT_NEAR(frame.span(kAtom_fx)[i], atoms[i][5], 1e-3);
        EXPECT_NEAR(frame.span(kAtom_fy)[i], atoms[i][6], 1e-3);
        EXPECT_NEAR(frame.span(kAtom_fz)[i], atoms[i][7], 1e-3);
    }
}
