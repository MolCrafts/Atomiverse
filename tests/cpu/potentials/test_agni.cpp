#include "../neighbor/periodic_neighbor_fixture.h"
#include "atomiverse/cpu/device/team.h"
#include "atomiverse/cpu/potentials/agni.h"
#include <gtest/gtest.h>
#include <xsimd/xsimd.hpp>

namespace
{
using namespace ATV;
using cpu::AGNI;

const std::string model = R"(generation 1
n_elements 1
element Al
interaction Al
Rc 5
eta 0.125 0.6
sigma 1
b 0
n_train 3
endVar
0 0.5 0 0 1
1 -0.5 0 0 -1
2 0 0 0 0
)";

TEST(AGNI, LaunchAddsOnlyThePeriodicCentreForce)
{
    // LAMMPS 22 Jul 2025 Update 4, units metal, pair_style agni, model above,
    // Al at (0.5,4,5) and (18,4,5) in a periodic 20 A cube, run 0, gather_atoms("f",1,3).
    constexpr double pin = 0.1972101751046894;
    AGNI term(model, {{13, "Al"}});
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(20);
    for (int i = 0; i < 2; ++i)
    {
        f.span(kAtom_atomic_number)[i] = 13;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_x)[i] = i ? 18 : .5;
        f.span(kAtom_y)[i] = 4;
        f.span(kAtom_z)[i] = 5;
        f.span(kAtom_fx)[i] = 1;
    }
    test::ListedFrame fixture(f, 5);
    auto& ctx = fixture.context;
    ctx.units = units::from_style("metal");
    term.build({ctx, f});
    term.launch({ctx, f, 0, 0, false, true});
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 1);
    term.launch({ctx, f, 0, 0, true, true});
    for (int i = 0; i < 2; ++i)
    {
        EXPECT_NEAR(f.span(kAtom_fx)[i] - 1, i ? -pin : pin, 1e-8 * pin);
        EXPECT_EQ(f.span(kAtom_fy)[i], 0);
        EXPECT_EQ(f.span(kAtom_fz)[i], 0);
    }
    term.destroy({ctx, f});
}

TEST(AGNI, ConstructorRejectsMalformedHeadersAndRows)
{
    EXPECT_THROW(AGNI(model, {}), std::invalid_argument);
    EXPECT_THROW(AGNI(model, {{13, "Al"}, {14, "Si"}}), std::invalid_argument);
    EXPECT_THROW(AGNI(model, {{0, "Al"}}), std::invalid_argument);
    EXPECT_THROW(AGNI(model, {{13, "Si"}}), std::invalid_argument);
    EXPECT_THROW(AGNI("# UNITS: real\n" + model, {{13, "Al"}}), std::invalid_argument);
    EXPECT_THROW(AGNI(model + "3 0 0 0 0\n", {{13, "Al"}}), std::invalid_argument);
    const std::pair<std::string, std::string> invalid[] = {{"generation 1", "generation 0"},
                                                           {"generation 1", "generation 2"},
                                                           {"n_elements 1", "n_elements 2"},
                                                           {"interaction Al", "interaction Cu"},
                                                           {"Rc 5", "Rc 0"},
                                                           {"eta 0.125 0.6", "eta -1 0.6"},
                                                           {"sigma 1", "sigma nan"},
                                                           {"sigma 1", "sigma 0"},
                                                           {"b 0", "b 0\nb 1"},
                                                           {"b 0", ""},
                                                           {"n_train 3", "n_train 4"},
                                                           {"n_train 3", "n_train -1"},
                                                           {"endVar", ""},
                                                           {"2 0 0 0 0", "0 0 0"},
                                                           {"1 -0.5 0 0 -1", "1 -0.5 0 0 inf"}};
    for (const auto& [key, value] : invalid)
    {
        auto text = model;
        text.replace(text.find(key), key.size(), value);
        EXPECT_THROW(AGNI(text, {{13, "Al"}}), std::invalid_argument) << key;
    }
}

TEST(AGNI, MemoryBytesIncludesModelAndThreadScratch)
{
    auto shifted = model;
    shifted.replace(0, shifted.find('\n'), "generation 2\ngwidth 0.45");
    AGNI term(shifted, {{13, "Al"}});
    const auto fitted = term.memory_bytes();
    // Two centres and normalizations, then two features and a weight per SIMD-padded row.
    constexpr std::size_t features = 2;
    constexpr auto lanes = xsimd::batch<double>::size;
    constexpr auto rows = ((3 + lanes - 1) / lanes) * lanes;
    EXPECT_GE(fitted, (2 * features + rows * (features + 1)) * sizeof(double));

    cpu::Context ctx;
    ctx.units = units::from_style("metal");
    cpu::Frame frame(1);
    term.build({ctx, frame});
    EXPECT_GE(term.memory_bytes(), fitted + 3 * features * sizeof(double) * cpu::device::max_team());
    term.destroy({ctx, frame});
}

TEST(AGNI, ProvidesForceWithoutEnergy)
{
    const AGNI term("# UNITS: metal\n" + model, {{13, "Al"}});
    EXPECT_TRUE(term.provides_force());
    EXPECT_FALSE(term.provides_energy());
    EXPECT_EQ(term.neighbor_list_mode(), cpu::NeighborListMode::Full);
    EXPECT_DOUBLE_EQ(term.neighbor_cutoff(), 5);
}
} // namespace
