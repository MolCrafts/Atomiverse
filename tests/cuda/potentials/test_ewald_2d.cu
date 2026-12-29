#include "atomiverse/cpu/potentials/ewald_2d.h"
#include "atomiverse/cuda/potentials/ewald_2d.cuh"
#include "cuda/potentials/pair_energy_term_helpers.h"

using namespace ATV;
using namespace atv_test::potentials;

TEST(Ewald2D, LaunchMatchesCpuAcrossPlanarAndOpenBoundaries)
{
    const auto c = run_cpu(lattice_frame(), cpu::Ewald2D{kAlpha, kCut});
    auto translated = lattice_frame();
    // Nearest layers remain neighbors across the storage boundary.
    for (int i = 0; i < translated.nlocal(); ++i)
    {
        auto& z = translated.span(kAtom_z)[i];
        z += 4;
        if (z >= kPairBox)
        {
            z -= kPairBox;
            translated.span(kAtom_image)(i, 2) = 1;
        }
    }
    auto check = [&](const cpu::Frame& g) {
        expect_only_term(g, c, kEnergyPair, kParity);
        auto compare = [](double actual, double expected) {
            EXPECT_NEAR(actual, expected, atv_test::tolerance<ATV::cuda::force_t>(1e-9 * std::abs(expected), 64));
        };
        compare(g.meta.get(kEnergy), c.meta.get(kEnergy));
        compare(g.meta.get(kEnergyPair), c.meta.get(kEnergyPair));
        for (int d = 0; d < 6; ++d)
            compare(g.meta.get(kStress)[d], c.meta.get(kStress)[d]);
        for (int i = 0; i < c.nlocal(); ++i)
        {
            int j = 0;
            while (j < g.nlocal() && g.span(kAtom_tag)[j] != c.span(kAtom_tag)[i])
                ++j;
            ASSERT_LT(j, g.nlocal());
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                compare(g.span(key)[j], c.span(key)[i]);
        }
    };
    check(run_cuda(lattice_frame(), ATV::cuda::Ewald2D{kAlpha, kCut}));
    check(run_cpu(translated, cpu::Ewald2D{kAlpha, kCut}));
    check(run_cuda(std::move(translated), ATV::cuda::Ewald2D{kAlpha, kCut}));
}

// A second run on a changed frame against a fresh evaluation.
TEST(Ewald2D, InvalidateInputsFollowsChangedChargesAndCell)
{
    ATV::cuda::Evaluate eval;
    eval.set_neighbor(ATV::cuda::NeighborList{kCut, kSkin});
    eval.set_evaluator(ATV::cuda::Ewald2D{kAlpha, kCut});
    eval.build();
    auto frame = lattice_frame();
    eval.run(frame);
    const double first = frame.meta.get(kEnergy);
    auto expect_fresh = [&](const char* what) {
        eval.run(frame);
        const auto fresh = run_cuda(frame, ATV::cuda::Ewald2D{kAlpha, kCut});
        const double energy = fresh.meta.get(kEnergy);
        EXPECT_NEAR(frame.meta.get(kEnergy), energy,
                    atv_test::tolerance<ATV::cuda::force_t>(1e-9 * std::abs(energy), 64))
            << what;
        EXPECT_GT(std::abs(energy - first), 1e-3 * std::abs(first)) << what;
    };
    for (int i = 0; i < frame.nlocal(); ++i)
        frame.span(kAtom_charge)[i] *= 1.5;
    expect_fresh("charges");
    auto cell = frame.box.cell();
    cell(0, 0) *= 1.05;
    frame.box.set_cell(cell);
    expect_fresh("cell");
}
