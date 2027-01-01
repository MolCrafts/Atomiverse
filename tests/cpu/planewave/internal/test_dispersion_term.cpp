/// @file tests/cpu/planewave/internal/test_dispersion_term.cpp
/// @brief Unit tests of the PW dispersion-term helpers (cpu/planewave/
///        internal/dispersion_term.h): lattice images, frame species,
///        validation and host publication. Suites `DispersionGeometry`,
///        `FrameSpecies` and `DispersionTerm` (free functions).
#include <gtest/gtest.h>

#include <array>
#include <cmath>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/planewave/internal/dispersion_term.h"

using namespace ATV;
using namespace ATV::cpu::pw::internal;

namespace
{
/// Skew-cell water molecule; the first H lies outside the cell.
cpu::Frame skew_water()
{
    cpu::Frame frame(3);
    Mat3 cell{};
    cell(0, 0) = 5.4;
    cell(1, 1) = 5.2;
    cell(2, 2) = 5.1;
    cell(0, 1) = .31;
    cell(0, 2) = .23;
    cell(1, 2) = .18;
    frame.box.set_cell(cell);
    const double positions[3][3] = {{7.95, 1.57, 1.67}, {1.43, 1.20, 1.29}, {1.09, 2.04, 1.75}};
    for (int atom = 0; atom < 3; ++atom)
    {
        frame.span(kAtom_atomic_number)[atom] = atom == 1 ? 8 : 1;
        frame.span(kAtom_x)[atom] = positions[atom][0];
        frame.span(kAtom_y)[atom] = positions[atom][1];
        frame.span(kAtom_z)[atom] = positions[atom][2];
    }
    return frame;
}
} // namespace

TEST(DispersionGeometry, ConstructorCentresOddTranslationGrids)
{
    const auto frame = skew_water();
    const DispersionGeometry geometry(frame, std::sqrt(9000.), 40);
    int images = 1;
    int capacity = 1;
    for (int axis = 0; axis < 3; ++axis)
    {
        EXPECT_EQ(geometry.pair_extent[axis] % 2, 1);
        EXPECT_EQ(geometry.coordination_extent[axis] % 2, 1);
        EXPECT_LE(geometry.coordination_extent[axis], geometry.pair_extent[axis]);
        images *= geometry.pair_extent[axis];
        capacity *= geometry.coordination_extent[axis];
    }
    ASSERT_EQ(int(geometry.shifts.size()), images);
    EXPECT_EQ(geometry.capacity, capacity);
    EXPECT_EQ(geometry.shifts[images / 2].norm_squared(), 0);
    // The first H is wrapped back into the cell.
    EXPECT_LT(geometry.positions[0][0] * units::kBohrInAngstrom, 6.0);
    // Without coordination cutoff only translation zero is in that grid; the
    // pair grid follows its own cutoff.
    const DispersionGeometry pairs_only(frame, 17.3, 0);
    EXPECT_EQ(pairs_only.capacity, 1);
    EXPECT_LT(pairs_only.shifts.size(), geometry.shifts.size());
}

TEST(DispersionGeometry, ConstructorCoversEveryImageWithinTheCutoff)
{
    // Brute force over a wider grid: no image of any pair within the cutoff
    // lies outside the pair grid of the wrapped sites.
    const auto frame = skew_water();
    constexpr double cutoff = 9.4;
    const DispersionGeometry geometry(frame, cutoff, 0);
    const auto cell = frame.box.cell();
    const auto& sites = geometry.positions;
    for (int left = 0; left < 3; ++left)
    {
        for (int right = 0; right < 3; ++right)
        {
            int inside = 0;
            int brute = 0;
            for (const auto& shift : geometry.shifts)
                inside += static_cast<int>((sites[right] - sites[left] + shift).norm_squared() <= cutoff * cutoff);
            for (int a = -12; a <= 12; ++a)
            {
                for (int b = -12; b <= 12; ++b)
                {
                    for (int c = -12; c <= 12; ++c)
                    {
                        const Vec3 shift =
                            cell * Vec3{static_cast<double>(a), static_cast<double>(b), static_cast<double>(c)} *
                            units::kAngstromInBohr;
                        brute +=
                            static_cast<int>((sites[right] - sites[left] + shift).norm_squared() <= cutoff * cutoff);
                    }
                }
            }
            EXPECT_EQ(inside, brute) << left << ' ' << right;
        }
    }
}

TEST(DispersionGeometry, ConstructorRejectsCellWithoutVolumeOrCutoff)
{
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 1;
    EXPECT_THROW(DispersionGeometry(frame, 10, 0), std::invalid_argument);
    frame.box = cpu::Box::cubic(5);
    EXPECT_THROW(DispersionGeometry(frame, 0, 0), std::invalid_argument);
}

TEST(FrameSpecies, ConstructorIndexesElementsInFirstAppearanceOrder)
{
    const FrameSpecies index(skew_water());
    EXPECT_EQ(index.elements, (std::vector<int>{1, 8}));
    EXPECT_EQ(index.species, (std::vector<int>{0, 1, 0}));
}

TEST(DispersionTerm, ValidateDispersionRequiresPbeForD3)
{
    const pw::D3 d3{pw::D3Damping::bj, false};
    EXPECT_NO_THROW(validate_dispersion(d3, cpu::xc::XCType::PBE));
    EXPECT_NO_THROW(validate_dispersion({}, cpu::xc::XCType::LSDA));
    EXPECT_THROW(validate_dispersion(d3, cpu::xc::XCType::LSDA), std::invalid_argument);
    EXPECT_THROW(validate_dispersion(d3, cpu::xc::XCType::PBEsol), std::invalid_argument);
}

TEST(DispersionTerm, ValidateDispersionRejectsInvalidD2Parameters)
{
    const pw::D2 valid{pw::kD2PbeScale, pw::kD2DefaultCutoffBohr, {{1, {6, 2.1}}}};
    // D2 carries no functional-specific table: any functional is accepted.
    EXPECT_NO_THROW(validate_dispersion(valid, cpu::xc::XCType::LSDA));
    auto invalid = [&](auto edit) {
        pw::D2 model = valid;
        edit(model);
        return model;
    };
    for (const auto& model :
         {invalid([](pw::D2& m) { m.scale = -0.1; }), invalid([](pw::D2& m) { m.scale = std::nan(""); }),
          invalid([](pw::D2& m) { m.cutoff_bohr = 0; }), invalid([](pw::D2& m) { m.elements[87] = {1, 1}; }),
          invalid([](pw::D2& m) { m.elements[1] = {-1, 2}; }), invalid([](pw::D2& m) { m.elements[1] = {6, 0}; })})
        EXPECT_THROW(validate_dispersion(model, cpu::xc::XCType::PBE), std::invalid_argument);
}

TEST(DispersionTerm, AddDispersionEnergyUpdatesHartreeAndRydberg)
{
    cpu::pw::PWResult result;
    result.energy_ha = -10;
    result.energy = -20;
    add_dispersion_energy(-0.25, result);
    EXPECT_DOUBLE_EQ(result.energy_ha, -10.25);
    EXPECT_DOUBLE_EQ(result.energy, -20.5);
}

TEST(DispersionTerm, AddDispersionDerivativesConvertsToFrameUnits)
{
    const std::vector<double> forces_ha_bohr{1, 0, -2, 0.5, 0, 0};
    const std::array<double, 6> virial{1, 2, 3, 4, 5, 6};
    std::vector<std::array<double, 3>> forces(2, {1, 1, 1});
    std::array<double, 6> stress{};
    add_dispersion_derivatives(8, forces_ha_bohr.data(), virial.data(), &forces, &stress);
    const double f = units::kHartreePerBohrInEvPerAngstrom;
    EXPECT_DOUBLE_EQ(forces[0][0], 1 + f);
    EXPECT_DOUBLE_EQ(forces[0][2], 1 - 2 * f);
    EXPECT_DOUBLE_EQ(forces[1][0], 1 + 0.5 * f);
    for (int lane = 0; lane < 6; ++lane)
        EXPECT_DOUBLE_EQ(stress[lane], virial[lane] * units::kHartreeInEv / 8);
    // Null outputs are skipped.
    add_dispersion_derivatives(8, nullptr, nullptr, nullptr, nullptr);
}

TEST(DispersionTerm, ValidateDispersionRejectsInvalidTsSettings)
{
    EXPECT_THROW(validate_dispersion(pw::TS{}, cpu::xc::XCType::LSDA), std::invalid_argument);
    EXPECT_THROW(validate_dispersion(pw::TS{0}, cpu::xc::XCType::PBE), std::invalid_argument);
}

TEST(DispersionTerm, AddDispersionDerivativesAcceptsStressWithoutForces)
{
    const std::array<double, 6> virial{1, -2, 3, -4, 5, -6};
    std::array<double, 6> stress{1, 1, 1, 1, 1, 1};
    add_dispersion_derivatives(8, nullptr, virial.data(), nullptr, &stress);
    for (int lane = 0; lane < 6; ++lane)
        EXPECT_DOUBLE_EQ(stress[lane], 1 + virial[lane] * units::kHartreeInEv / 8);
}
