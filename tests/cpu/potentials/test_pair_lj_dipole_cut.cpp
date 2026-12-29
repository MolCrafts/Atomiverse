/// @file tests/cpu/potentials/test_pair_lj_dipole_cut.cpp
/// @brief Independent cutoff, torque and accumulation checks for permanent point dipoles.
#include "atomiverse/cpu/component/zero.h"
#include "atomiverse/cpu/potentials/pair_lj_dipole_cut.h"
#include "cpu/neighbor/all_pairs_list.h"
#include "cpu/potentials/force_determinism_helpers.h"
#include <gtest/gtest.h>

using namespace ATV;

namespace
{
struct PairLJDipoleCut : ::testing::Test
{
    cpu::Frame frame{2};
    cpu::PairList list = atv_test::all_pairs_half(2);
    cpu::Context ctx;

    void SetUp() override
    {
        ctx.md.pair_list = &list;
        for (auto key : cpu::kPointMoments)
            frame.block("atoms").insert(key.key, cpu::kMomentColumn);
        frame.span(kAtom_tag)[0] = 1;
        frame.span(kAtom_tag)[1] = 2;
        frame.span(kAtom_type)[0] = 0;
        frame.span(kAtom_type)[1] = 1;
        frame.span(kAtom_x)[1] = 2;
        frame.span(kAtom_charge)[0] = 1;
        frame.span(kAtom_charge)[1] = -1;
    }
};

TEST_F(PairLJDipoleCut, ConstructorDerivesElectrostaticCutoffAndAdvertisesLongestRow)
{
    cpu::PairLJDipoleCut pair({{0, 0, 1, 1, 4}}, 2);
    EXPECT_EQ(pair.cut_coul(), 2);
    EXPECT_EQ(pair.neighbor_cutoff(), 4);
    EXPECT_FALSE(pair.energy_shift());
    EXPECT_THROW(cpu::PairLJDipoleCut({{0, 0, 1, 1}}, 2, 0), std::invalid_argument);
    EXPECT_THROW(cpu::PairLJDipoleCut({{0, 0, 1, 1}}, 2, std::numeric_limits<double>::infinity()),
                 std::invalid_argument);
}

TEST_F(PairLJDipoleCut, BuildRejectsIntegerMomentComponents)
{
    auto& atoms = frame.block("atoms");
    atoms.erase("mux");
    atoms.insert("mux", {ColDType::Int, 1, ColGroup::Core, 0, kColState, kDynamicFieldId});
    cpu::PairLJDipoleCut pair({{0, 1, 1, 1}}, 3);
    EXPECT_THROW(pair.build({ctx, frame}), cpu::column_error);
}

TEST_F(PairLJDipoleCut, LaunchUsesStrictIndependentCutoffsAndShiftedMixedWell)
{
    // Lorentz–Berthelot gives sigma=1 and epsilon=1. At r=2,
    // U_LJ = 4(2^-12 - 2^-6), U_qq = -1/2 in reduced units.
    for (double lj : {2., 4.})
    {
        for (double el : {2., 3.})
        {
            cpu::PairLJDipoleCut pair({{0, 0, 0.25, 0.5}, {1, 1, 4, 1.5}}, lj, el);
            pair.set_energy_shift(true);
            pair.build({ctx, frame});
            cpu::ZeroEnergy{}.launch({ctx, frame});
            pair.launch({ctx, frame});
            const double shifted = 4. * (1. / 4096 - 1. / 64 - 1. / 16777216 + 1. / 4096);
            EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), (lj > 2 ? shifted : 0) - (el > 2 ? 0.5 : 0));
        }
    }
}

TEST_F(PairLJDipoleCut, LaunchScalesBondedElectrostaticsAndLJSeparately)
{
    frame.rebuild_tag_index(0, 2);
    frame.add_bond(1, 2, 0);
    frame.build_special_list();
    frame.span(cpu::kPointMoments[1])[1] = 1;
    cpu::PairLJDipoleCut pair({{0, 1, 1, 1}}, 3);
    pair.set_special_bonds(.25, 1, 1, .5, 1, 1);
    pair.build({ctx, frame});
    pair.launch({ctx, frame});
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), 1. / 4096 - 1. / 64 - .25);
    // q_i creates a +x field of magnitude 1/4 at j. mu_j = +y.
    EXPECT_DOUBLE_EQ(frame.span(cpu::kPointTorques[2])[1], -.125);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], -.0625);
}

TEST_F(PairLJDipoleCut, LaunchRejectsActiveOverlapButAllowsExcludedPair)
{
    frame.span(kAtom_x)[1] = 0;
    frame.rebuild_tag_index(0, 2);
    frame.add_bond(1, 2, 0);
    frame.build_special_list();
    cpu::PairLJDipoleCut pair({{0, 1, 1, 1}}, 3);
    pair.build({ctx, frame});
    pair.launch({ctx, frame});
    EXPECT_EQ(frame.meta.get(kEnergy), 0);
    pair.destroy({ctx, frame});
    pair.set_special_bonds(0, 0, 0, 1, 1, 1);
    pair.build({ctx, frame});
    EXPECT_THROW(pair.launch({ctx, frame}), std::runtime_error);
}

TEST_F(PairLJDipoleCut, LaunchRequiresCoveringList)
{
    cpu::PairLJDipoleCut pair({{0, 1, 1, 1}}, 2, 3);
    pair.build({ctx, frame});
    list.cutoff = 2;
    EXPECT_THROW(pair.launch({ctx, frame}), std::runtime_error);
    ctx.md.pair_list = nullptr;
    EXPECT_THROW(pair.launch({ctx, frame}), std::runtime_error);
}

TEST_F(PairLJDipoleCut, LaunchAccumulatesRequestedForcesAndUnsymmetrizedVirialIndependently)
{
    // q_i=1, q_j=-1, mu_j=y, d=-2x. F_i=(1/4,-1/8,0), tau_j=-z/4.
    frame.span(cpu::kPointMoments[1])[1] = 1;
    cpu::PairLJDipoleCut pair({{0, 1, 0, 1}}, 3);
    pair.build({ctx, frame});
    pair.launch({ctx, frame, 0, 0, false, true});
    EXPECT_EQ(frame.span(kAtom_fy)[0], 0);
    EXPECT_EQ(frame.span(cpu::kPointTorques[2])[1], 0);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[3], .25);
    pair.launch({ctx, frame, 0, 0, true, false});
    pair.launch({ctx, frame, 0, 0, true, false});
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fy)[0], -.25);
    EXPECT_DOUBLE_EQ(frame.span(cpu::kPointTorques[2])[1], -.5);
    EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[3], .25);
    EXPECT_DOUBLE_EQ(frame.meta.get(kEnergyPair), -1.5);
    EXPECT_DOUBLE_EQ(frame.meta.get(kPointEnergies[1]), -1.5);
}

#ifdef _OPENMP
TEST_F(PairLJDipoleCut, LaunchReducesChunkTorquesInDeterministicOrder)
{
    using namespace atv_test::potentials;
    constexpr int n = 144;
    auto chain = jittered_chain(n, 1.2, 20);
    chain.build_special_list();
    for (auto key : cpu::kPointMoments)
    {
        chain.block("atoms").insert(key.key, cpu::kMomentColumn);
        std::fill_n(chain.span(key).data(), n, 0.2);
    }
    auto pairs = atv_test::all_pairs_half(n);
    ctx.md.pair_list = &pairs;
    const int previous = omp_get_max_threads();
    std::vector<double> serial;
    for (int threads : {1, 4})
    {
        omp_set_num_threads(threads);
        cpu::md::ChunkForces arena;
        ctx.md.chunk_forces = &arena;
        cpu::PairLJDipoleCut pair({{0, 0, 1, 1}}, 3);
        pair.build({ctx, chain});
        const auto run = [&] {
            cpu::ZeroForces{}.launch({ctx, chain});
            const auto result = evaluate_with_arena(pair, ctx, arena, chain);
            EXPECT_EQ(result.threaded, threads > 1);
            std::vector<double> values{result.energy};
            for (auto key :
                 {kAtom_fx, kAtom_fy, kAtom_fz, cpu::kPointTorques[0], cpu::kPointTorques[1], cpu::kPointTorques[2]})
            {
                const auto* col = chain.span(key).data();
                values.insert(values.end(), col, col + n);
            }
            return values;
        };
        const auto first = run();
        EXPECT_EQ(first, run());
        if (threads == 1)
        {
            serial = first;
        }
        else
        {
            for (std::size_t i = 0; i < first.size(); ++i)
                EXPECT_NEAR(first[i], serial[i], 1e-12 * std::max(1., std::abs(serial[i])));
        }
        pair.destroy({ctx, chain});
        ctx.md.chunk_forces = nullptr;
    }
    omp_set_num_threads(previous);
}
#endif
} // namespace
