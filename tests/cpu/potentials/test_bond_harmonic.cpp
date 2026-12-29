/// @file tests/cpu/potentials/test_bond_harmonic.cpp
/// @brief Unit tests of `cpu::BondHarmonic` (cpu/potentials/bond_harmonic.h):
///        closed-form energy of one stretched bond, the bit-reproducibility
///        of the threaded launch (`force_determinism_helpers.h`) and the per-term
///        energy bookkeeping (`energy_term_helpers.h`).

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"

#include "cpu/potentials/alkane_chain_helpers.h"
#include "cpu/potentials/energy_term_helpers.h"
#include "cpu/potentials/force_determinism_helpers.h"

using namespace ATV;

namespace pot_test = atv_test::potentials;

TEST(BondHarmonic, ConstructorRequiresEqualTableLengths)
{
    EXPECT_THROW(cpu::BondHarmonic({3}, {}), std::invalid_argument);
    EXPECT_THROW(cpu::BondHarmonic({}, {1}), std::invalid_argument);
    EXPECT_NO_THROW(cpu::BondHarmonic({}, {}));
}

TEST(BondHarmonic, LaunchRejectsCountsOutsideBondStorage)
{
    auto frame = pot_test::jittered_chain(2, 1., 12.);
    cpu::Context ctx;
    cpu::BondHarmonic bond({1.}, {1.});
    for (int count : {-1, static_cast<int>(frame.meta.get(kBondPerAtom)) + 1})
    {
        frame.span(kAtom_num_bond)[0] = count;
        bond.build({ctx, frame});
        EXPECT_THROW(bond.launch({ctx, frame}), std::runtime_error);
        bond.destroy({ctx, frame});
    }
}

TEST(BondHarmonic, LaunchRejectsUnrepresentedTypesBeforeAccumulation)
{
    for (int type : {-1, 1, 17, 0})
    {
        SCOPED_TRACE(type);
        auto f = pot_test::jittered_chain(3, 1.0, 12.0);
        f.span(kAtom_bond_type)(1, 0) = type;
        // Type zero is missing only when both tables are empty.
        std::vector<double> table(type == 0 ? 0 : 1, 1.0);
        cpu::BondHarmonic bond(table, table);
        cpu::Context ctx;
        cpu::md::ChunkForces arena;
        ctx.md.chunk_forces = &arena;
        bond.build({ctx, f});
        f.meta.get(kEnergy) = 7;
        f.meta.get(kEnergyBond) = 2;
        for (int k = 0; k < 6; ++k)
            f.meta.get(kStress)[k] = k + 1;
        for (int i = 0; i < 3; ++i)
            f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 5;
        for (int attempt = 0; attempt < 2; ++attempt)
        {
            EXPECT_THROW(bond.launch({ctx, f, 0, 0, true, true}), std::invalid_argument);
            EXPECT_FALSE(arena.pending());
            EXPECT_EQ(f.meta.get(kEnergy), 7);
            EXPECT_EQ(f.meta.get(kEnergyBond), 2);
            for (int k = 0; k < 6; ++k)
                EXPECT_EQ(f.meta.get(kStress)[k], k + 1);
            for (int i = 0; i < 3; ++i)
            {
                EXPECT_EQ(f.span(kAtom_fx)[i], 5);
                EXPECT_EQ(f.span(kAtom_fy)[i], 5);
                EXPECT_EQ(f.span(kAtom_fz)[i], 5);
            }
        }
        bond.destroy({ctx, f});
    }
}

TEST(BondHarmonic, LaunchEnergyMatchesClosedFormForStretchedBond)
{
    cpu::Frame fresh = pot_test::make_all_trans_alkane(20, 50.0);

    // Move END atom 0 along (atom0 - atom1), the bond extension direction.
    // Atom 0 only participates in bond 0-1; moving it along this line
    // preserves angle 0-1-2 (the apex 1→0 direction is unchanged) and
    // keeps atom 0 inside the 0-1-2 plane (so dihedral 0-1-2-3 is also
    // preserved). Only the 0-1 bond length changes, by exactly Δr.
    const double dr = 0.05;
    const double dx0 = fresh.span(kAtom_x)[0] - fresh.span(kAtom_x)[1];
    const double dy0 = fresh.span(kAtom_y)[0] - fresh.span(kAtom_y)[1];
    const double dz0 = fresh.span(kAtom_z)[0] - fresh.span(kAtom_z)[1];
    const double r0_len = std::sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0);
    fresh.span(kAtom_x)[0] += dr * dx0 / r0_len;
    fresh.span(kAtom_y)[0] += dr * dy0 / r0_len;
    fresh.span(kAtom_z)[0] += dr * dz0 / r0_len;

    cpu::Context ctx;
    cpu::BuildContext bctx{ctx, fresh};
    cpu::LaunchContext lctx{ctx, fresh, 0, 0};
    cpu::BondHarmonic bond_only({pot_test::alkane_bond_K_eV()}, {pot_test::kAlkaneBondR0});
    bond_only.build(bctx);
    fresh.meta.get(kEnergy) = 0;
    bond_only.launch(lctx);
    bond_only.destroy({ctx, fresh});

    const double v_expected = pot_test::alkane_bond_K_eV() * dr * dr;
    EXPECT_NEAR(fresh.meta.get(kEnergy), v_expected, 1.0e-9)
        << "end-atom shifted by " << dr << " Å along bond axis should give K*Δr² = " << v_expected;
}

TEST(BondHarmonic, LaunchResolvesPermutedAndSparsePartnerTags)
{
    auto frame = pot_test::jittered_chain(4, 1.0, 20.0);
    const TagInt tags[] = {10, 12, 11, 99};
    for (int i = 0; i < 4; ++i)
    {
        frame.span(kAtom_tag)[i] = tags[i];
        frame.span(kAtom_x)[i] = i;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0;
        if (i < 3)
            frame.span(kAtom_bond_atom)(i, 0) = tags[i + 1];
    }
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, 4);

    cpu::Context ctx;
    cpu::md::ChunkForces arena;
    ctx.md.chunk_forces = &arena;
    cpu::BondHarmonic bond({1.0}, {0.5});
    bond.build({ctx, frame});
    const auto result = pot_test::evaluate_with_arena(bond, ctx, arena, frame);
    EXPECT_EQ(result.fx, (std::vector<double>{1, 0, 0, -1}));
    EXPECT_EQ(result.energy, 0.75);
    bond.destroy({ctx, frame});
}

TEST(BondHarmonic, LaunchUsesNearestImageAcrossTiltedFace)
{
    for (double tilt : {4.0, 14.0})
    {
        auto f = pot_test::jittered_chain(3, 1.0, 20.0);
        auto cell = Mat3::diagonal(20, 20, 20);
        cell(0, 1) = tilt;
        f.box.set_cell(cell);
        // The first bond is interior. Subtracting b from the second gives (0,-3,0).
        for (int i = 0; i < 3; ++i)
        {
            f.span(kAtom_x)[i] = i == 2 ? 2 + tilt : 2 * i;
            f.span(kAtom_y)[i] = i == 2 ? 17 : 0;
            f.span(kAtom_z)[i] = 0;
        }
        cpu::Context ctx;
        cpu::BondHarmonic bond({2.0}, {1.0});
        cpu::BuildContext build{ctx, f};
        cpu::LaunchContext launch{ctx, f, 0, 0};
        bond.build(build);
        f.meta.get(kEnergy) = 0;
        bond.launch(launch);
        bond.destroy({ctx, f});
        EXPECT_NEAR(f.meta.get(kEnergy), 2 * (1 + 4), 1e-12);
    }
}

TEST(BondHarmonic, LaunchCoincidentBondPreservesAdjacentZeroRestForceAndVirial)
{
    for (double rest : {0.0, 1.2})
    {
        auto f = pot_test::jittered_chain(3, 1.0, 12.0);
        f.span(kAtom_bond_type)(1, 0) = 1;
        for (int i = 0; i < 2; ++i)
            f.span(kAtom_x)[i] = f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 4;
        f.span(kAtom_x)[2] = 4.75;
        f.span(kAtom_y)[2] = 4.5;
        f.span(kAtom_z)[2] = 4.25;

        cpu::Context ctx;
        cpu::md::ChunkForces arena;
        ctx.md.chunk_forces = &arena;
        cpu::BondHarmonic bond({2, 3}, {rest, 0});
        bond.build({ctx, f});
        f.meta.get(kEnergyBond) = 0;
        const auto result = pot_test::evaluate_with_arena(bond, ctx, arena, f);
        bond.destroy({ctx, f});

        EXPECT_DOUBLE_EQ(result.energy, 2 * rest * rest + 2.625);
        EXPECT_EQ(f.meta.get(kEnergyBond), result.energy);
        EXPECT_EQ(result.fx, (std::vector<double>{0, 4.5, -4.5}));
        EXPECT_EQ(result.fy, (std::vector<double>{0, 3, -3}));
        EXPECT_EQ(result.fz, (std::vector<double>{0, 1.5, -1.5}));
        const double virial[] = {-3.375, -1.5, -0.375, -2.25, -1.125, -0.75};
        for (int i = 0; i < 6; ++i)
            EXPECT_EQ(result.stress[i], virial[i]);
    }
}

TEST(BondHarmonic, LaunchIncludesPartnersOutsideEachOwnerRange)
{
    constexpr int n = 2 * cpu::md::ForcePass::kMinTermsPerThread + 1;
    auto frame = pot_test::jittered_chain(n, 1.0, 2 * n);
    for (int i = 0; i < n; ++i)
    {
        frame.span(kAtom_x)[i] = i;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0;
    }
    // The chain is at rest. The extra bond reaches back from the last
    // owner to the first row, outside the last chunk's owner range.
    frame.add_bond(n - 1, 0, 0);
    cpu::Context ctx;
    cpu::md::ChunkForces arena;
    ctx.md.chunk_forces = &arena;
    cpu::BondHarmonic bond({1.0}, {1.0});
    bond.build({ctx, frame});
    const auto result = pot_test::evaluate_with_arena(bond, ctx, arena, frame);
    EXPECT_EQ(result.fx.front(), 2 * (n - 2));
    EXPECT_EQ(result.fx.back(), -2 * (n - 2));
    bond.destroy({ctx, frame});
}

TEST(BondHarmonic, LaunchIsBitReproduciblePerThreadCount)
{
    // 40,000 bonds: enough to thread (ForcePass::kMinTermsPerThread).
    constexpr int kAtoms = 40001;
    cpu::Frame f = pot_test::jittered_chain(kAtoms, 1.0, 500.0);
    cpu::Context ctx;
    pot_test::expect_launch_bit_reproducible([] { return cpu::BondHarmonic({2.5}, {0.9}); }, f, ctx);
}

TEST(BondHarmonic, LaunchBooksEnergyToItsOwnTerm)
{
    // Constants of the MSU-PE Dreiding-UA set-up, chosen so the style returns
    // a non-trivial energy on the off-equilibrium fragment.
    cpu::BondHarmonic c{{350.0 / 23.060547830619026 * 0.5}, {1.54}};
    pot_test::expect_energy_booked_to_term(c, kEnergyBond);
}

TEST(BondHarmonic, ProfileCategoryIsBond)
{
    EXPECT_EQ(cpu::BondHarmonic({1.0}, {1.5}).profile_category(), ProfileCategory::bond);
}
