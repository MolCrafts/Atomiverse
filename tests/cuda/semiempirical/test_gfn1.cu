#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/semiempirical/gfn1.cuh"
#include "cpu/semiempirical/gfn1_field_helpers.h"
#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "cuda/open_space_helpers.h"
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <string>

namespace
{
using ATV::cuda::semiempirical::GFN1;
TEST(GFN1, LaunchKeepsAMoleculeAcrossTheCellFaceWhole)
{
    atv_test::check_molecule_across_face([](ATV::cuda::Evaluate& eval) {
        eval.set_neighbor(ATV::cuda::NeighborList{2., 0.});
        eval.set_evaluator(GFN1{});
    });
}

void compare_halide(ATV::cpu::Frame& frame, int orbitals)
{
    using namespace ATV;
    cpu::Frame reference(frame);
    cpu::semiempirical::GFN1 host(0, 1, 300);
    GFN1 device(0, 1, 300);
    host.set_convergence(1e-12);
    device.set_convergence(1e-12);
    host.calc_forces(reference);
    device.calc_forces(frame);
    const auto parity = [](double actual, double expected) {
        EXPECT_NEAR(actual, expected, 1e-9 * std::max(1., std::abs(expected)));
    };
    EXPECT_EQ(device.last_occupations().size(), static_cast<std::size_t>(orbitals));
    EXPECT_LT(device.last_scc_residual(), device.tol());
    parity(device.last_electron_count(), host.last_electron_count());
    parity(device.last_energy(), host.last_energy());
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        SCOPED_TRACE(i);
        for (auto key : {kAtom_charge, kAtom_fx, kAtom_fy, kAtom_fz})
            parity(frame.span(key)[i], reference.span(key)[i]);
    }
}

TEST(GFN1, CalcForcesMatchesMethylHalidesAt300K)
{
    using namespace ATV;
    // xtb 6.8.0 (103e542), molecule.xyz (Angstrom below), --gfn 1 --grad
    // --json --etemp 300 --acc 0.0001 --iterations 500 --chrg 0 --uhf 0 --norestart.
    // TOTAL ENERGY [Eh], partial charges [e], gradient [Eh/Bohr].
    struct Pin
    {
        int z, orbitals;
        double height, energy, charge[5], gradient[5][3];
    };
    constexpr Pin pins[] = {{9,
                             14,
                             1.39,
                             -8.868523601152,
                             {0.17808078, -0.28257120, 0.03444516, 0.03490069, 0.03514456},
                             {{-1.1025045699997E-02, -2.5629011030084E-03, -1.2398086423867E-02},
                              {6.5746737125303E-03, -4.8883547276175E-04, 2.2618006791433E-02},
                              {-1.4008771403621E-03, -1.0099668852621E-03, 4.1843492376261E-04},
                              {1.3890984708715E-03, -1.0487962682471E-03, -5.7602311050043E-03},
                              {4.4621506569572E-03, 5.1104997292793E-03, -4.8781241863243E-03}}},
                            {17,
                             19,
                             1.82,
                             -7.975840554545,
                             {0.03543887, -0.15628526, 0.03944781, 0.04044879, 0.04094979},
                             {{-7.8733646514398E-03, -3.3350328207272E-03, -1.4147821709046E-02},
                              {3.5316011487388E-03, 1.3062989862038E-04, 2.2529609368260E-02},
                              {2.1703551832569E-03, -8.7718643812950E-04, -6.9274548966192E-04},
                              {-5.1052134323702E-04, 1.9467846986254E-03, -3.6903646140308E-03},
                              {2.6819296626810E-03, 2.1348046616110E-03, -3.9986775555212E-03}}}};
    for (const auto& pin : pins)
    {
        SCOPED_TRACE(pin.z);
        auto frame = atv_test::semiempirical::make_ch4();
        frame.span(kAtom_atomic_number)[1] = pin.z;
        frame.span(kAtom_mass)[1] = pin.z == 9 ? 18.998 : 35.45;
        const double xyz[][3] = {
            {0, 0, 0}, {0.07, -0.05, pin.height}, {1.03, 0.02, -0.36}, {-0.52, 0.9, -0.33}, {-0.49, -0.88, -0.4}};
        for (int i = 0; i < 5; ++i)
        {
            frame.span(kAtom_x)[i] = xyz[i][0];
            frame.span(kAtom_y)[i] = xyz[i][1];
            frame.span(kAtom_z)[i] = xyz[i][2];
        }
        compare_halide(frame, pin.orbitals);
        EXPECT_NEAR(frame.meta.get(kEnergy), pin.energy * units::kHartreeInEv, 1e-4);
        for (int i = 0; i < 5; ++i)
        {
            EXPECT_NEAR(frame.span(kAtom_charge)[i], pin.charge[i], 1e-4);
            int k = 0;
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            {
                const double force = -pin.gradient[i][k++] * units::kHartreePerBohrInEvPerAngstrom;
                EXPECT_NEAR(frame.span(key)[i], force, 1e-3);
            }
        }
    }
}

TEST(GFN1, CalcForcesIncludesInteratomicDOverlap)
{
    using namespace ATV;
    auto frame = atv_test::semiempirical::make_h2();
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 17;
        frame.span(kAtom_mass)[i] = 35.45;
    }
    frame.span(kAtom_x)[1] = 1.74;
    frame.span(kAtom_y)[1] = 0.97;
    frame.span(kAtom_z)[1] = -0.43;
    compare_halide(frame, 18);
}

TEST(GFN1, CalcForcesRefinesCoupledChlorofluoromethaneBlocks)
{
    using namespace ATV;
    // Weak overlap between the two 21-orbital blocks changes both the
    // charges and forces. The isolated block estimate cannot pass parity.
    cpu::Frame frame(10);
    frame.box = cpu::Box::cubic(40.);
    constexpr int z[] = {6, 17, 9, 1, 1};
    constexpr double xyz[][3] = {{0, 0, 0}, {.07, -.05, 1.82}, {1.3, .05, -.46}, {-.52, .9, -.33}, {-.49, -.88, -.4}};
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const auto& r = xyz[i % 5];
        frame.span(kAtom_atomic_number)[i] = z[i % 5];
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_mass)[i] = 1.;
        frame.span(kAtom_x)[i] = r[0] + (i < 5 ? 0. : 4.7);
        frame.span(kAtom_y)[i] = r[1];
        frame.span(kAtom_z)[i] = i < 5 ? r[2] : -r[2];
    }
    compare_halide(frame, 42);
}

TEST(GFN1, CalcForcesMatchesCpuBeyondSharedMemoryJacobiRange)
{
    using namespace ATV;
    // Thirteen slightly different Cl2 molecules (234 orbitals).
    cpu::Frame frame(26);
    frame.box = cpu::Box::cubic(60.);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const int copy = i / 2;
        const int row = copy / 4;
        frame.span(kAtom_atomic_number)[i] = 17;
        frame.span(kAtom_mass)[i] = 35.45;
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_x)[i] = 4.7 * (copy % 4) + 0.15 * (i % 2);
        frame.span(kAtom_y)[i] = 4.8 * row - 0.09 * (i % 2);
        frame.span(kAtom_z)[i] = (1.94 + 0.01 * copy) * (i % 2);
    }
    compare_halide(frame, 234);
}

TEST(GFN1, CalcEnergyRejectsUnsupportedSpecies)
{
    auto frame = atv_test::semiempirical::make_h2();
    frame.span(ATV::kAtom_atomic_number)[1] = 35;
    GFN1 method;
    atv_test::semiempirical::expect_throw_has<std::invalid_argument>([&] { method.calc_energy(frame); },
                                                                     {"unsupported element Z=35"});
}

namespace qm = atv_test::semiempirical;

TEST(GFN1, BuildRequiresCompleteMolecularNeighborsInAField)
{
    for (bool forces : {false, true})
    {
        SCOPED_TRACE(forces);
        auto evaluate = [forces](double cutoff) {
            auto water = qm::make_water();
            GFN1 method;
            method.set_electric_field({0.002, 0., 0.});
            ATV::cuda::Evaluate eval(forces, false);
            eval.set_units("metal");
            if (cutoff > 0.)
                eval.set_neighbor(ATV::cuda::NeighborList{cutoff, 0.1});
            eval.set_evaluator_ref(method);
            eval.build();
            eval.run(water);
        };
        // The O-H distances are below 1 A. A 1.1 A list plus 0.1 A skin
        // misses the H-H pair at 1.52 A, including its field matrix elements.
        EXPECT_THROW(evaluate(0.), std::exception);
        EXPECT_THROW(evaluate(1.1), std::exception);
        EXPECT_NO_THROW(evaluate(4.));
    }
}

TEST(GFN1, CalcForcesKeepsCompleteFieldNeighborsInSkewBoxes)
{
    using namespace ATV;
    // Two isolated H2 molecules. At +4 Angstrom tilt the displacement
    // (5.8, -6.2, 0) has fractional coordinates (0.49, -0.51, 0).
    // Rounding the fractions gives (9.8, 9.8, 0) Angstrom in the mask,
    // longer than the molecular bounding diagonal even with the skin.
    cpu::Frame reference(4);
    reference.box = cpu::Box::cubic(16.);
    for (int i = 0; i < 4; ++i)
    {
        reference.span(kAtom_tag)[i] = i + 1;
        reference.span(kAtom_atomic_number)[i] = 1;
        reference.span(kAtom_mass)[i] = 1.008;
        reference.span(kAtom_x)[i] = i < 2 ? 6. : 11.8;
        reference.span(kAtom_y)[i] = i < 2 ? 12. : 5.8;
        reference.span(kAtom_z)[i] = i % 2 ? 2.74 : 2.;
    }
    auto compare = [](double actual, double expected) {
        EXPECT_NEAR(actual, expected, std::max(1e-10, 1e-9 * std::abs(expected)));
    };
    for (double sign : {0., 1., -1.})
    {
        SCOPED_TRACE(sign);
        const std::array<double, 3> field{sign * 0.0002, sign * -0.0014, sign * 0.0021};
        cpu::semiempirical::GFN1 host;
        host.set_convergence(1e-12);
        host.set_electric_field(field);
        host.calc_forces(reference);
        for (double tilt : {0., -4., 4.})
        {
            SCOPED_TRACE(tilt);
            auto frame = reference;
            auto cell = frame.box.cell();
            cell(0, 1) = cell(1, 0) = tilt;
            frame.box.set_cell(cell);
            GFN1 method;
            method.set_convergence(1e-12);
            method.set_electric_field(field);
            EXPECT_NO_THROW({
                method.calc_energy(frame);
                compare(method.last_energy(), host.last_energy());
            });
            EXPECT_NO_THROW({
                method.calc_forces(frame);
                compare(method.last_energy(), host.last_energy());
                for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                {
                    for (int i = 0; i < 4; ++i)
                        compare(frame.span(key)[i], reference.span(key)[i]);
                }
            });
        }
    }
}

TEST(GFN1, CalcForcesMatchesStaticFieldsAndCpu)
{
    using namespace ATV;
    auto water = qm::make_water();
    water.span(kAtom_z)[2] = 0.1;
    auto frame = water;
    cpu::semiempirical::GFN1 host;
    GFN1 method;
    // Converge below the FP64 comparison floor on both backends.
    host.set_convergence(1e-11);
    method.set_convergence(1e-11);
    host.calc_energy(water);
    method.calc_energy(frame);
    const double host_zero = host.last_energy();
    const double zero = method.last_energy();
    auto compare = [](double actual, double expected) {
        EXPECT_NEAR(actual, expected, std::max(1e-10, 1e-9 * std::abs(expected)));
    };
    compare(zero, host_zero);
    // Shared tblite 0.8.0 pins include both signs of the axial and oblique fields.
    for (const auto& ref : qm::gfn1_fields)
    {
        SCOPED_TRACE(::testing::PrintToString(ref.field));
        host.set_electric_field(ref.field);
        host.calc_forces(water);
        method.set_electric_field(ref.field);
        method.calc_forces(frame);
        compare(method.last_energy(), host.last_energy());
        compare(method.last_energy() - zero, host.last_energy() - host_zero);
        EXPECT_NEAR(method.last_energy() - zero, ref.shift, 1e-4);
        ASSERT_EQ(method.last_charges().size(), 3u);
        for (int a = 0; a < 3; ++a)
        {
            compare(method.last_charges()[a], host.last_charges()[a]);
            EXPECT_NEAR(method.last_charges()[a], ref.charge[a], 1e-4);
            int k = 0;
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            {
                compare(frame.span(key)[a], water.span(key)[a]);
                EXPECT_NEAR(frame.span(key)[a], ref.force[a][k], 1e-3);
                ++k;
            }
        }
    }
    method.set_electric_field({});
    method.calc_energy(frame);
    compare(method.last_energy(), zero);
}

TEST(GFN1, CalcForcesRefinesOccupiedSpaceInAField)
{
    using namespace ATV;
    // 28 water molecules, 224 orbitals. This exercises a partially filled
    // final Jacobi tile and the gapped, zero-temperature charge updates.
    const auto unit = qm::make_water();
    cpu::Frame chain(84);
    chain.box = cpu::Box::cubic(110.);
    for (int i = 0; i < chain.nlocal(); ++i)
    {
        chain.span(kAtom_tag)[i] = i + 1;
        chain.span(kAtom_atomic_number)[i] = unit.span(kAtom_atomic_number)[i % 3];
        chain.span(kAtom_mass)[i] = unit.span(kAtom_mass)[i % 3];
        const int molecule = i / 3;
        chain.span(kAtom_x)[i] = unit.span(kAtom_x)[i % 3] + 3.2 * molecule;
        chain.span(kAtom_y)[i] = unit.span(kAtom_y)[i % 3];
        chain.span(kAtom_z)[i] = unit.span(kAtom_z)[i % 3];
    }
    auto frame = chain;
    cpu::semiempirical::GFN1 host;
    GFN1 method;
    constexpr std::array<double, 3> field{0., 0.001, -0.002};
    host.set_electric_field(field);
    method.set_electric_field(field);
    host.set_convergence(1e-12);
    method.set_convergence(1e-12);
    host.calc_forces(chain);
    method.calc_forces(frame);
    auto compare = [](double actual, double expected) {
        EXPECT_NEAR(actual, expected, std::max(1e-10, 1e-9 * std::abs(expected)));
    };
    compare(method.last_energy(), host.last_energy());
    ASSERT_EQ(method.last_charges().size(), host.last_charges().size());
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        compare(method.last_charges()[i], host.last_charges()[i]);
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            compare(frame.span(key)[i], chain.span(key)[i]);
    }
}

TEST(GFN1, SetElectricFieldUsesInputOriginForHydroxide)
{
    using namespace ATV;
    auto frame = qm::make_h2(0.97);
    frame.span(kAtom_atomic_number)[0] = 8;
    frame.span(kAtom_mass)[0] = 15.999;
    GFN1 method{-1};
    method.set_electric_field({0., 0., 0.002});
    method.calc_energy(frame);
    const double initial = method.last_energy();
    // Translate OH- by 1 Angstrom along F. Delta E = -Q F dot displacement.
    frame.span(kAtom_z)[0] = frame.span(kAtom_z)[1] = 1.;
    method.calc_forces(frame);
    constexpr double net = -0.002 * units::kHartreePerBohrInEvPerAngstrom;
    EXPECT_NEAR(method.last_energy() - initial, -net, 1e-10);
    EXPECT_NEAR(frame.span(kAtom_fz)[0] + frame.span(kAtom_fz)[1], net, 1e-10);
}

TEST(GFN1, SetElectricFieldInvalidatesOnlyOnChange)
{
    auto water = qm::make_water();
    GFN1 method{0, 1, 10000};
    method.calc_energy(water);
    const double initial = method.last_energy();
    EXPECT_THROW(method.set_electric_field({0., std::numeric_limits<double>::infinity(), 0.}), std::invalid_argument);
    method.set_electric_field({});
    EXPECT_EQ(method.last_energy(), initial);
    method.set_electric_field({0., 0.001, 0.});
    EXPECT_TRUE(std::isnan(method.last_energy()));
    EXPECT_TRUE(std::isnan(method.last_internal_energy()));
    EXPECT_TRUE(method.last_charges().empty());
    EXPECT_TRUE(method.last_occupations().empty());
    EXPECT_EQ(method.last_scc_iterations(), 0);
    EXPECT_EQ(method.last_scc_residual(), 0.);
    EXPECT_EQ(method.last_electron_count(), 0.);
    EXPECT_EQ(method.last_entropy(), 0.);
}

TEST(GFN1, BuildRequiresRegisteredNeighbors)
{
    ATV::cuda::Evaluate eval;
    eval.set_units("metal");
    eval.set_evaluator(GFN1{});
    EXPECT_THROW(eval.build(), std::runtime_error);
}

TEST(GFN1, LaunchRejectsIncompleteCoverageEvenWithinSkin)
{
    for (double skin : {0., 1.})
    {
        auto frame = atv_test::water_across_face(false);
        ATV::cuda::Evaluate eval(false, false);
        eval.set_units("metal");
        eval.set_neighbor(ATV::cuda::NeighborList{1.2, skin});
        eval.set_evaluator(GFN1{});
        eval.build();
        try
        {
            eval.run(frame);
            FAIL() << "Missing H-H interaction accepted";
        }
        catch (const std::runtime_error& error)
        {
            EXPECT_NE(std::string(error.what()).find("neighbor"), std::string::npos);
        }
    }
}

TEST(GFN1, LaunchRefreshesMolecularRowsAfterMotionAndPermutation)
{
    using namespace ATV;
    auto frame = atv_test::water_across_face(false);
    cpu::semiempirical::GFN1 host{0, 1, 10000};
    GFN1 device{0, 1, 10000};
    host.set_convergence(1e-11);
    device.set_convergence(1e-11);
    cuda::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cuda::NeighborList{2., .3});
    eval.set_evaluator_ref(device);
    eval.build();
    // Same thermal SCC reference as the molecular CPU tests. Compare in
    // eV, e and eV/Angstrom with an absolute floor for components near zero.
    auto compare = [&] {
        auto reference = frame;
        host.calc_forces(reference);
        eval.run(frame);
        const auto tolerance = [](double x) { return 1e-9 * std::max(1., std::abs(x)); };
        EXPECT_NEAR(device.last_energy(), host.last_energy(), tolerance(host.last_energy()));
        ASSERT_EQ(device.last_charges().size(), 3u);
        for (int i = 0; i < 3; ++i)
        {
            const auto q = host.last_charges()[i];
            EXPECT_NEAR(device.last_charges()[i], q, tolerance(q));
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            {
                const double f = reference.span(key)[i];
                EXPECT_NEAR(frame.span(key)[i], f, tolerance(f));
            }
        }
    };
    compare();
    frame.span(kAtom_z)[1] += .25;
    compare();
    constexpr TagInt order[] = {3, 1, 2};
    ASSERT_TRUE(frame.restore_import_order(order, 3));
    compare();
    frame.span(kAtom_y)[0] += 2.;
    EXPECT_THROW(eval.run(frame), std::runtime_error);
    frame.span(kAtom_y)[0] -= 2.;
    compare();
}

TEST(GFN1, LaunchRefinesWeaklyCoupledBlocksAgainstFullOverlap)
{
    using namespace ATV;
    // Five polar molecules, 40 AOs. Interleaving the oxygens and
    // hydrogens in Frame order precludes cuts across the covalent bonds.
    const auto water = atv_test::water_across_face(false);
    cpu::Frame frame(15);
    frame.box = cpu::Box::cubic(80.);
    for (int i = 0; i < 15; ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_atomic_number)[i] = water.span(kAtom_atomic_number)[i % 3];
        frame.span(kAtom_mass)[i] = water.span(kAtom_mass)[i % 3];
        const int molecule = i / 3;
        frame.span(kAtom_x)[i] = 10. + 7. * molecule + water.span(kAtom_x)[i % 3];
        frame.span(kAtom_y)[i] = water.span(kAtom_y)[i % 3];
        frame.span(kAtom_z)[i] = water.span(kAtom_z)[i % 3];
    }
    cpu::semiempirical::GFN1 host{0, 1, 300};
    GFN1 device{0, 1, 300};
    host.set_convergence(1e-11);
    device.set_convergence(1e-11);
    cuda::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cuda::NeighborList{32., .3});
    eval.set_evaluator_ref(device);
    eval.build();
    for (bool interleave : {false, true})
    {
        if (interleave)
        {
            constexpr TagInt order[] = {1, 4, 7, 10, 13, 2, 5, 8, 11, 14, 3, 6, 9, 12, 15};
            ASSERT_TRUE(frame.restore_import_order(order, 15));
        }
        auto reference = frame;
        host.calc_forces(reference);
        eval.run(frame);
        ASSERT_LT(device.last_scc_residual(), device.tol());
        EXPECT_NEAR(device.last_energy(), host.last_energy(), 1e-9 * std::abs(host.last_energy()));
        for (int i = 0; i < 15; ++i)
        {
            EXPECT_NEAR(device.last_charges()[i], host.last_charges()[i], 1e-9);
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            {
                const double f = reference.span(key)[i];
                EXPECT_NEAR(frame.span(key)[i], f, 1e-9 * std::max(1., std::abs(f)));
            }
        }
    }
}
TEST(GFN1, LaunchMatchesCpuAfterMotionAndReordering)
{
    using namespace ATV;
    // Five waters span 40 orbitals. Move them apart,
    // then interleave their atoms in the same build.
    const auto water = atv_test::water_across_face(false);
    cpu::Frame frame(15);
    frame.box = cpu::Box::cubic(80.);
    for (int i = 0; i < 15; ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_atomic_number)[i] = water.span(kAtom_atomic_number)[i % 3];
        frame.span(kAtom_mass)[i] = water.span(kAtom_mass)[i % 3];
        const int molecule = i / 3;
        frame.span(kAtom_x)[i] = 10. + 4. * molecule + water.span(kAtom_x)[i % 3];
        frame.span(kAtom_y)[i] = water.span(kAtom_y)[i % 3];
        frame.span(kAtom_z)[i] = water.span(kAtom_z)[i % 3];
    }
    cpu::semiempirical::GFN1 host{0, 1, 300};
    GFN1 device{0, 1, 300};
    host.set_convergence(1e-11);
    device.set_convergence(1e-11);
    cuda::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cuda::NeighborList{32., .3});
    eval.set_evaluator_ref(device);
    eval.build();
    auto compare = [&] {
        auto reference = frame;
        host.calc_forces(reference);
        eval.run(frame);
        ASSERT_LT(host.last_scc_residual(), host.tol());
        ASSERT_LT(device.last_scc_residual(), device.tol());
        // FP64 parity with absolute floors in eV, e and eV/Angstrom.
        const auto tolerance = [](double x) { return 1e-9 * std::max(1., std::abs(x)); };
        EXPECT_NEAR(device.last_energy(), host.last_energy(), tolerance(host.last_energy()));
        ASSERT_EQ(device.last_charges().size(), 15u);
        for (int i = 0; i < 15; ++i)
        {
            SCOPED_TRACE(i);
            const double q = host.last_charges()[i];
            EXPECT_NEAR(device.last_charges()[i], q, tolerance(q));
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            {
                const double f = reference.span(key)[i];
                EXPECT_NEAR(frame.span(key)[i], f, tolerance(f));
            }
        }
    };
    compare();
    for (int i = 0; i < 15; ++i)
    {
        const int molecule = i / 3;
        frame.span(kAtom_x)[i] += 3. * molecule;
    }
    frame.span(kAtom_z)[1] += .125;
    compare();
    constexpr TagInt order[] = {1, 4, 7, 10, 13, 2, 5, 8, 11, 14, 3, 6, 9, 12, 15};
    ASSERT_TRUE(frame.restore_import_order(order, 15));
    compare();
}

TEST(GFN1, LaunchMatchesCpuForSeparatedWaterGroups)
{
    using namespace ATV;
    const auto water = atv_test::water_across_face(false);
    // Two groups separated by an 8 Angstrom O-O gap. Four waters give
    // 32 orbitals per group, five give 40.
    for (int count : {4, 5})
    {
        SCOPED_TRACE(count);
        cpu::Frame frame(6 * count);
        frame.box = cpu::Box::cubic(180.);
        for (int i = 0; i < 6 * count; ++i)
        {
            const int molecule = i / 3;
            const int group = molecule / count;
            frame.span(kAtom_tag)[i] = i + 1;
            frame.span(kAtom_atomic_number)[i] = water.span(kAtom_atomic_number)[i % 3];
            frame.span(kAtom_mass)[i] = water.span(kAtom_mass)[i % 3];
            frame.span(kAtom_x)[i] = 10. + 3. * molecule + 5. * group + water.span(kAtom_x)[i % 3];
            frame.span(kAtom_y)[i] = water.span(kAtom_y)[i % 3];
            frame.span(kAtom_z)[i] = water.span(kAtom_z)[i % 3];
        }
        cpu::semiempirical::GFN1 host{0, 1, 300};
        GFN1 device{0, 1, 300};
        host.set_convergence(1e-11);
        device.set_convergence(1e-11);
        cuda::Evaluate eval;
        eval.set_units("metal");
        eval.set_neighbor(cuda::NeighborList{60., .3});
        eval.set_evaluator_ref(device);
        eval.build();
        auto reference = frame;
        host.calc_forces(reference);
        eval.run(frame);
        ASSERT_LT(host.last_scc_residual(), host.tol());
        ASSERT_LT(device.last_scc_residual(), device.tol());
        const auto tolerance = [](double x) { return 1e-9 * std::max(1., std::abs(x)); };
        EXPECT_NEAR(device.last_energy(), host.last_energy(), tolerance(host.last_energy()));
        ASSERT_EQ(device.last_charges().size(), host.last_charges().size());
        for (int i = 0; i < 6 * count; ++i)
        {
            SCOPED_TRACE(i);
            const double q = host.last_charges()[i];
            EXPECT_NEAR(device.last_charges()[i], q, tolerance(q));
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            {
                const double f = reference.span(key)[i];
                EXPECT_NEAR(frame.span(key)[i], f, tolerance(f));
            }
        }
    }
}

TEST(GFN1, LaunchConvergesForStretchedHydrogenAtZeroTemperature)
{
    using namespace ATV;
    // The isolated singlet has equivalent sites even when the overlap
    // drops below the threshold for splitting the two atoms into blocks.
    cpu::Frame frame(2);
    frame.box = cpu::Box::cubic(32.);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_mass)[i] = 1.008;
        frame.span(kAtom_x)[i] = frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0.;
    }
    cpu::semiempirical::GFN1 host;
    GFN1 device;
    // The closing gap amplifies roundoff in the charges, so the residual
    // stalls near 5e-11 and the results agree less closely than it does.
    host.set_convergence(1e-10);
    device.set_convergence(1e-10);
    cuda::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cuda::NeighborList{10., .3});
    eval.set_evaluator_ref(device);
    eval.build();
    for (double distance : {.75, 4., 5., 6., 7., .75})
    {
        SCOPED_TRACE(distance);
        frame.span(kAtom_x)[1] = distance;
        auto reference = frame;
        host.calc_forces(reference);
        EXPECT_NO_THROW({
            eval.run(frame);
            EXPECT_LT(device.last_scc_residual(), device.tol());
            EXPECT_NEAR(device.last_energy(), host.last_energy(), 1e-9 * std::abs(host.last_energy()));
            for (int i = 0; i < 2; ++i)
            {
                EXPECT_NEAR(device.last_charges()[i], host.last_charges()[i], 1e-8);
                // Inversion and neutrality fix each site charge to zero.
                EXPECT_NEAR(host.last_charges()[i], 0., 1e-8);
                EXPECT_NEAR(device.last_charges()[i], 0., 1e-8);
                for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                {
                    const double f = reference.span(key)[i];
                    EXPECT_NEAR(frame.span(key)[i], f, 1e-8 * std::max(1., std::abs(f)));
                }
            }
        });
    }
}
} // namespace
