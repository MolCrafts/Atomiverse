#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/improper_distance.h"
#include "support/reference.h"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>

namespace
{
using namespace ATV;

struct ImproperDistance : testing::Test
{
    cpu::Frame frame{4};
    cpu::Context ctx;
    cpu::ImproperDistance term{{0, 2.75}, {0, 1.125}};

    static constexpr double axial[][3] = {{.25, 1.25, 2.5}, {11.75, 1, 2}, {.75, 1, 2}, {11.75, 2, 2}};

    static void set_atoms(cpu::Frame& f, const double xyz[][3])
    {
        f.box = cpu::Box::orthorhombic(12, 13, 14);
        for (int i = 0; i < f.nlocal(); ++i)
        {
            f.span(kAtom_tag)[i] = i + 1;
            f.span(kAtom_x)[i] = xyz[i][0];
            f.span(kAtom_y)[i] = xyz[i][1];
            f.span(kAtom_z)[i] = xyz[i][2];
            f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
        }
        f.rebuild_tag_index(0, f.nlocal());
    }

    void SetUp() override
    {
        set_atoms(frame, axial);
        frame.add_improper(1, 2, 3, 4, 1);
        term.build({ctx, frame});
    }
};

TEST_F(ImproperDistance, ConstructorRejectsInvalidCoefficients)
{
    EXPECT_THROW(cpu::ImproperDistance({}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::ImproperDistance({1}, {1, 2}), std::invalid_argument);
    EXPECT_THROW(cpu::ImproperDistance({NAN}, {1}), std::invalid_argument);
    EXPECT_THROW(cpu::ImproperDistance({1}, {INFINITY}), std::invalid_argument);
}

TEST_F(ImproperDistance, LaunchMatchesPeriodicDistance)
{
    // LAMMPS 22 Jul 2025 Update 4, periodic LJ units, pair_style zero 4,
    // improper_style distance, improper_coeff 1 2.75 1.125 and 2 0.625 3.25.
    // run 0 pre yes post no, thermo_modify norm no. Each row holds pe, eimp,
    // volume times pxx pyy pzz pxy pxz pyz at rest, then gather_atoms f by
    // tag, padded to five atoms.
    struct Pin
    {
        double energy, improper;
        std::array<double, 6> virial;
        std::array<std::array<double, 3>, 5> forces;
        void read(atv_test::Reference& in) { in(energy, improper, virial, forces); }
    };
    const auto pins = atv_test::Reference::load<std::array<Pin, 6>>("improper_distance");
    constexpr double tilted[][3] = {{11.890625, .984375, .453125},
                                    {11.75, 1, 13.75},
                                    {1, 1.25, .25},
                                    {11.5, 2.5, .5},
                                    {11.8515625, 1.9140625, 13.9453125}};
    const auto check = [](double actual, double expected) {
        if (expected == 0)
        {
            EXPECT_EQ(actual, 0);
        }
        else
        {
            EXPECT_NEAR(actual, expected, 1e-8 * std::abs(expected));
        }
    };
    enum class Row
    {
        Plus,
        Minus,
        Reverse,
        Mixed,
        Flat,
        Axial
    };
    using enum Row;
    for (const auto row : {Plus, Minus, Reverse, Mixed, Flat, Axial})
    {
        const auto index = static_cast<std::size_t>(row);
        SCOPED_TRACE(index);
        cpu::Frame f(row == Mixed ? 5 : 4);
        set_atoms(f, row == Flat || row == Axial ? axial : tilted);
        if (row == Minus)
        {
            f.span(kAtom_x)[0] = .171875;
            f.span(kAtom_y)[0] = 1.515625;
            f.span(kAtom_z)[0] = 13.484375;
        }
        if (row == Flat)
            f.span(kAtom_z)[0] = 2;
        if (row == Reverse)
        {
            f.add_improper(1, 2, 4, 3, 1);
        }
        else
        {
            f.add_improper(1, 2, 3, 4, 1);
        }
        if (row == Mixed)
            f.add_improper(5, 2, 3, 4, 2);

        cpu::ImproperDistance distance({0, 2.75, .625}, {0, 1.125, 3.25});
        distance.build({ctx, f});
        f.meta.get(kEnergy) = f.meta.get(kEnergyImproper) = 0;
        f.meta.get(kStress).fill(0);
        distance.launch({ctx, f, 0, 0, true, true});
        const auto& pin = pins[index];
        check(f.meta.get(kEnergy), pin.energy);
        check(f.meta.get(kEnergyImproper), pin.improper);
        for (std::size_t j = 0; j < pin.virial.size(); ++j)
        {
            SCOPED_TRACE(j);
            check(f.meta.get(kStress)[j], pin.virial[j]);
        }
        constexpr auto keys = std::array{kAtom_fx, kAtom_fy, kAtom_fz};
        for (std::size_t axis = 0; axis < keys.size(); ++axis)
        {
            SCOPED_TRACE(axis);
            const auto force = f.span(keys[axis]);
            for (int i = 0; i < f.nlocal(); ++i)
            {
                SCOPED_TRACE(i);
                check(force[i], pin.forces[i][axis]);
            }
            if (row == Plus || row == Minus)
            {
                // The projection of A on BCD has the same barycentric weights on either side.
                constexpr double weights[] = {5.0 / 8, .25, .125};
                for (int i = 0; i < 3; ++i)
                    check(force[i + 1], -weights[i] * force[0]);
            }
        }
        distance.destroy({ctx, f});
    }
}

TEST_F(ImproperDistance, LaunchAccumulatesOnlyRequestedOutputs)
{
    // LAMMPS 22 Jul 2025 Update 4, LJ units, pair_style zero 4, improper_style
    // distance, improper_coeff 1 2.75 1.125, coordinates and tags in SetUp.
    // run 0, thermo_modify norm no: pe, eimp, fz by tag, pzz * vol at rest.
    constexpr double fz[] = {-3.3125, .828125, 1.65625, .828125};
    for (bool forces : {false, true})
    {
        for (bool stress : {false, true})
        {
            frame.meta.get(kEnergy) = 1;
            frame.meta.get(kEnergyImproper) = 0;
            frame.meta.get(kStress).fill(2);
            for (int i = 0; i < 4; ++i)
                frame.span(kAtom_fz)[i] = 3;
            term.launch({ctx, frame, 0, 0, forces, stress});
            EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 1.7578125);
            EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyImproper), .7578125);
            EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[2], stress ? .34375 : 2);
            for (int i = 0; i < 4; ++i)
                EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[i], 3 + (forces ? fz[i] : 0));
        }
    }
}

TEST_F(ImproperDistance, LaunchImagesVirialLegsIndependently)
{
    // Relative to B the projection of A on BC has weight -5.5.
    // The C-A image is -5.5 instead of +6.5, so W_xz = -12 F_Cz.
    frame.span(kAtom_x)[0] = 6.25;
    frame.meta.get(kStress).fill(0);
    term.launch({ctx, frame, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[4], 12 * 5.5 * 3.3125);
}

TEST_F(ImproperDistance, LaunchRejectsUnknownType)
{
    frame.span(kAtom_improper_type)(1, 0) = 2;
    EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
}

TEST_F(ImproperDistance, LaunchRejectsInvalidCount)
{
    frame.span(kAtom_num_improper)[1] = -1;
    EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
}

TEST_F(ImproperDistance, LaunchRebuildsAfterMissingTagOnAnotherFrame)
{
    term.launch({ctx, frame});
    cpu::Frame broken(frame);
    broken.span(kAtom_improper_atom)(1, 2) = 42;
    EXPECT_THROW(term.launch({ctx, broken}), std::runtime_error);
    frame.meta.get(kEnergy) = 0;
    term.launch({ctx, frame});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), .7578125);
}

TEST_F(ImproperDistance, LaunchResolvesMovedPartners)
{
    term.launch({ctx, frame});
    std::swap(frame.span(kAtom_tag)[0], frame.span(kAtom_tag)[2]);
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        std::swap(frame.span(key)[0], frame.span(key)[2]);
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, 4);
    frame.span(kAtom_fz)[2] = 0;
    term.launch({ctx, frame});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fz)[2], -3.3125);
}

TEST_F(ImproperDistance, LaunchRejectsCollinearPlaneEvenForEnergyOnly)
{
    frame.span(kAtom_y)[3] = 1;
    frame.span(kAtom_x)[3] = 1.75;
    EXPECT_THROW(term.launch({ctx, frame, 0, 0, false, false}), std::runtime_error);
}

TEST_F(ImproperDistance, LaunchRejectsNonfinitePlane)
{
    frame.span(kAtom_y)[3] = INFINITY;
    EXPECT_THROW(term.launch({ctx, frame}), std::runtime_error);
}
} // namespace
