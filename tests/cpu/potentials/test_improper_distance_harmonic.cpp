#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/improper_distance_harmonic.h"
#include "support/reference.h"

#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <initializer_list>
#include <stdexcept>
#include <utility>

namespace
{
using namespace ATV;

struct ImproperDistanceHarmonic : testing::Test
{
    cpu::Frame frame{4};
    cpu::Context ctx;
    cpu::ImproperDistanceHarmonic pot{{2}, {0.5}};

    void SetUp() override
    {
        frame.box = cpu::Box::cubic(10);
        frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = 0.25;
        frame.span(kAtom_z)[0] = 1.5;
        frame.span(kAtom_x)[2] = 1;
        frame.span(kAtom_y)[3] = 1;
        frame.rebuild_tag_index(0, 4);
        frame.add_improper(0, 1, 2, 3, 0);
        pot.build({ctx, frame});
    }
    void TearDown() override { pot.destroy({ctx, frame}); }
};

TEST_F(ImproperDistanceHarmonic, ConstructorRejectsInvalidParameters)
{
    using Term = cpu::ImproperDistanceHarmonic;
    EXPECT_THROW(Term({}, {}), std::invalid_argument);
    EXPECT_THROW(Term({1}, {0, 1}), std::invalid_argument);
    EXPECT_THROW(Term({NAN}, {1}), std::invalid_argument);
    EXPECT_THROW(Term({1}, {INFINITY}), std::invalid_argument);
    EXPECT_THROW(Term({1}, {0}, static_cast<Term::Coordinate>(2)), std::invalid_argument);
}

// LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, atom_style full,
// newton on, periodic [0,32)^3, mass 1, pair_style zero 5. For distharm
// then sqdistharm, create_bonds single/improper uses the tuples below
// incremented by one. run 0 pre yes post no, thermo_modify norm no.
// Each record holds pe, eimp, gather_atoms f in ID order and compute
// pressure NULL improper times volume (xx yy zz xy xz yz).
struct Pin
{
    double energy, improper;
    std::array<std::array<double, 3>, 4> force;
    std::array<double, 6> virial;

    void read(atv_test::Reference& in) { in(energy, improper, force, virial); }
};

TEST_F(ImproperDistanceHarmonic, LaunchMatchesOrderedPlaneReferences)
{
    using Term = cpu::ImproperDistanceHarmonic;
    using Positions = std::array<std::array<double, 3>, 4>;
    using Tuple = std::array<int, 5>; // type, I, J, K, L
    constexpr Positions tilt{{{0.375, 4.625, 5.125}, {31.625, 4, 4}, {0.875, 4.25, 4.375}, {31.875, 5.5, 4.75}}};
    constexpr Positions flat{{{0.125, 4.25, 4}, {31.625, 4, 4}, {0.625, 4, 4}, {31.625, 5, 4}}};
    auto translated = tilt;
    for (auto& [x, y, z] : translated)
    {
        x = std::fmod(x + 8, 32);
        y += 1;
        z += 2;
    }
    auto equilibrium = flat;
    equilibrium[0][2] += 0.375;
    constexpr Tuple forward{0, 0, 1, 2, 3};
    constexpr Tuple reverse{0, 0, 1, 3, 2};
    constexpr Tuple second{1, 0, 1, 3, 2};

    const auto pins = atv_test::Reference::load<std::array<std::array<Pin, 6>, 2>>("improper_distance_harmonic");
    for (bool squared : {false, true})
    {
        SCOPED_TRACE(squared ? "sqdistharm" : "distharm");
        const auto& expected = squared ? pins[1] : pins[0];
        const auto check = [&](const Positions& xyz, std::initializer_list<Tuple> tuples, const Pin& pin) {
            SCOPED_TRACE(::testing::PrintToString(xyz));
            SCOPED_TRACE(::testing::PrintToString(tuples));
            cpu::Frame sample{4};
            sample.box = cpu::Box::cubic(32);
            // Keep the oracle ID order independent of both tags and storage rows.
            constexpr std::array<TagInt, 4> tags{31, 12, 87, 5};
            constexpr std::array<int, 4> rows{1, 3, 0, 2};
            for (int atom = 0; atom < 4; ++atom)
            {
                const int row = rows[atom];
                sample.span(kAtom_tag)[row] = tags[atom];
                sample.span(kAtom_x)[row] = xyz[atom][0];
                sample.span(kAtom_y)[row] = xyz[atom][1];
                sample.span(kAtom_z)[row] = xyz[atom][2];
            }
            sample.rebuild_tag_index(0, 4);
            for (const auto& [type, i, j, k, l] : tuples)
                sample.add_improper(tags[i], tags[j], tags[k], tags[l], type);
            Term term{{1.75, 2.25},
                      {squared ? 0.140625 : 0.375, squared ? 0.0625 : -0.25},
                      squared ? Term::Coordinate::squared_distance : Term::Coordinate::distance};
            term.build({ctx, sample});
            term.launch({ctx, sample, 0, 0, true, true});
            EXPECT_NEAR(sample.meta.get(kEnergy), pin.energy, 1e-8 * std::abs(pin.energy));
            EXPECT_NEAR(sample.meta.get(kEnergyImproper), pin.improper, 1e-8 * std::abs(pin.improper));
            for (int atom = 0; atom < 4; ++atom)
            {
                int axis = 0;
                for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                {
                    const double force = pin.force[atom][axis];
                    EXPECT_NEAR(sample.span(key)[rows[atom]], force, 1e-8 * std::abs(force))
                        << "atom " << atom << " axis " << axis;
                    ++axis;
                }
            }
            for (int n = 0; n < 6; ++n)
            {
                EXPECT_NEAR(sample.meta.get(kStress)[n], pin.virial[n], 1e-8 * std::abs(pin.virial[n]))
                    << "virial " << n;
            }
            term.destroy({ctx, sample});
        };
        check(tilt, {forward}, expected[0]);
        check(tilt, {reverse}, expected[1]);
        check(tilt, {forward, second}, expected[2]);
        check(translated, {forward, second}, expected[3]);
        check(flat, {forward}, expected[4]);
        check(equilibrium, {forward}, expected[5]);
    }
}

TEST_F(ImproperDistanceHarmonic, LaunchAddsIndependentForceAndStressRequests)
{
    // I projects onto the unit right triangle at barycentric weights
    // (1/2,1/4,1/4). dE/dd = 4 at d = 1.5, giving Wzz = -6.
    for (bool force : {false, true})
    {
        for (bool stress : {false, true})
        {
            frame.meta.get(kEnergy) = 1;
            frame.meta.get(kEnergyImproper) = 2;
            frame.meta.get(kStress).fill(7);
            for (int i = 0; i < 4; ++i)
                frame.span(kAtom_fz)[i] = 3;
            pot.launch({ctx, frame, 0, 0, force, stress});
            EXPECT_EQ(frame.meta.get(kEnergy), 3);
            EXPECT_EQ(frame.meta.get(kEnergyImproper), 4);
            EXPECT_EQ(frame.span(kAtom_fz)[0], force ? -1 : 3);
            EXPECT_EQ(frame.span(kAtom_fz)[1], force ? 5 : 3);
            EXPECT_EQ(frame.span(kAtom_fz)[2], force ? 4 : 3);
            EXPECT_EQ(frame.span(kAtom_fz)[3], force ? 4 : 3);
            for (int i = 0; i < 6; ++i)
                EXPECT_EQ(frame.meta.get(kStress)[i], stress && i == 2 ? 1 : 7);
        }
    }
}

TEST_F(ImproperDistanceHarmonic, LaunchKeepsPlanarRestoringForce)
{
    // At d=0 the signed law gives -dE/dd=2, balanced at the projection.
    frame.span(kAtom_z)[0] = 0;
    pot.launch({ctx, frame, 0, 0, true, true});
    EXPECT_EQ(frame.span(kAtom_fz)[0], 2);
    EXPECT_EQ(frame.span(kAtom_fz)[1], -1);
    EXPECT_EQ(frame.span(kAtom_fz)[2], -0.5);
    EXPECT_EQ(frame.span(kAtom_fz)[3], -0.5);
    for (double value : frame.meta.get(kStress))
        EXPECT_EQ(value, 0);
}

TEST_F(ImproperDistanceHarmonic, LaunchImagesPlaneEdgesIndependently)
{
    // K=(1,4,0), L=(1,-4,0) give KL=(0,2,0), hence d=+1.5.
    // Forming KL from J-relative images would reverse the normal.
    frame.span(kAtom_y)[2] = 4;
    frame.span(kAtom_x)[3] = 1;
    frame.span(kAtom_y)[3] = -4;
    // Only zz strain changes this height. Wzz = -d dE/dd gives -6
    // for the signed law and -4 K d² (d² - target) = -36 for the squared law.
    pot.launch({ctx, frame});
    EXPECT_EQ(frame.meta.get(kEnergyImproper), 2);
    for (int i = 0; i < 6; ++i)
        EXPECT_EQ(frame.meta.get(kStress)[i], i == 2 ? -6 : 0);

    using Term = cpu::ImproperDistanceHarmonic;
    Term squared{{2}, {0.25}, Term::Coordinate::squared_distance};
    squared.build({ctx, frame});
    frame.meta.get(kStress).fill(0);
    squared.launch({ctx, frame, 0, 0, false, true});
    for (int i = 0; i < 6; ++i)
        EXPECT_EQ(frame.meta.get(kStress)[i], i == 2 ? -36 : 0);
    squared.destroy({ctx, frame});
}

TEST_F(ImproperDistanceHarmonic, LaunchPreservesSmallNonzeroPlanes)
{
    frame.span(kAtom_y)[3] = 1.0 / 4096;
    pot.launch({ctx, frame});
    EXPECT_EQ(frame.meta.get(kEnergyImproper), 2);
}

TEST_F(ImproperDistanceHarmonic, LaunchRejectsUndefinedPlane)
{
    frame.span(kAtom_y)[3] = 0;
    EXPECT_THROW(pot.launch({ctx, frame}), std::runtime_error);
    frame.span(kAtom_y)[3] = NAN;
    EXPECT_THROW(pot.launch({ctx, frame}), std::runtime_error);
}

TEST_F(ImproperDistanceHarmonic, LaunchRetriesInvalidTypesAndMissingPartners)
{
    frame.span(kAtom_improper_type)(1, 0) = 1;
    EXPECT_THROW(pot.launch({ctx, frame}), std::runtime_error);
    frame.span(kAtom_improper_type)(1, 0) = 0;
    frame.span(kAtom_improper_atom)(1, 2) = 99;
    EXPECT_THROW(pot.launch({ctx, frame}), std::runtime_error);
    EXPECT_THROW(pot.launch({ctx, frame}), std::runtime_error);
    frame.span(kAtom_improper_atom)(1, 2) = 3;
    pot.launch({ctx, frame});
    EXPECT_EQ(frame.meta.get(kEnergyImproper), 2);
}

TEST_F(ImproperDistanceHarmonic, LaunchResolvesMovedRowsByTag)
{
    pot.launch({ctx, frame});
    auto tags = frame.span(kAtom_tag);
    std::swap(tags[2], tags[3]);
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, 4);
    frame.meta.get(kEnergyImproper) = 0;
    pot.launch({ctx, frame});
    // K and L now occupy each other's positions, so d=-1.5.
    EXPECT_EQ(frame.meta.get(kEnergyImproper), 8);
}
} // namespace
