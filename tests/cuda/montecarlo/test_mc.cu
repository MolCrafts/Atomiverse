#include <gtest/gtest.h>

#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cuda/component/zero.cuh"
#include "atomiverse/cuda/device/compat/thrust/device_vector.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/montecarlo/mc.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"

namespace {
using namespace ATV;
using Trial = ATV::cuda::mc::internal::Trial;

struct Replay final : ATV::cuda::mc::TranslateMove {
    Replay() : TranslateMove(0.5) {}

    // Empty trial, downhill across x, then reject the reverse crossing.
    Trial sequence[3] = {
        {-1, {}, 0}, {1, {0.5, 0, 0}, 0.9}, {1, {-0.5, 0, 0}, 0.9}};
    std::span<const Trial> trials() const override { return sequence; }
};

// Check the slots published to the final reader, where the trial itself
// has just triggered a rebuild on the opposite side of the boundary.
struct SlotReader final : ATV::cuda::Component {
    thrust::device_vector<ATV::cuda::fixed_t> words;
    thrust::device_vector<SystemScalars> results;
    void build(const ATV::cuda::BuildContext&) override {
        words.resize(12);
        results.resize(2);
    }
    const ATV::cuda::PairList* list = nullptr;
    std::string name() const override { return "slots"; }
    Role role() const override { return role_bit(RoleFlag::FrameImmutable); }
    void launch(const ATV::cuda::LaunchContext& ctx) override {
        list = ctx.runtime.md.pair_list;
        if (ctx.step == 0)
            return;
        // Compare device words immediately after commit and after rollback.
        const auto stream = static_cast<cudaStream_t>(ctx.runtime.stream);
        const auto& a = ctx.frame.atoms;
        auto* dst = thrust::raw_pointer_cast(words.data()) + 6 * (ctx.step - 1);
        for (auto* src : {a.fx, a.fy, a.fz}) {
            ATV_CUDA_CHECK(cudaMemcpyAsync(dst, src, 2 * sizeof(*src),
                                           cudaMemcpyDeviceToDevice, stream));
            dst += 2;
        }
        ATV_CUDA_CHECK(cudaMemcpyAsync(thrust::raw_pointer_cast(results.data())
                                           + ctx.step - 1,
                                       ctx.frame.scalars, sizeof(SystemScalars),
                                       cudaMemcpyDeviceToDevice, stream));
    }
    void on_retrieve(const ATV::cuda::BuildContext&) override {
        ATV::cuda::fixed_t force[12];
        SystemScalars state[2];
        ATV_CUDA_CHECK(cudaMemcpy(force, thrust::raw_pointer_cast(words.data()),
                                  sizeof(force), cudaMemcpyDeviceToHost));
        ATV_CUDA_CHECK(cudaMemcpy(state,
                                  thrust::raw_pointer_cast(results.data()),
                                  sizeof(state), cudaMemcpyDeviceToHost));
        for (int i = 0; i < 6; ++i) {
            EXPECT_EQ(force[i], force[6 + i]);
            EXPECT_EQ(state[0].stress[i], state[1].stress[i]);
        }
        EXPECT_EQ(state[0].energy, state[1].energy);
        EXPECT_EQ(state[0].energy_pair, state[1].energy_pair);
        ASSERT_NE(list, nullptr);
        ASSERT_EQ(list->num_clusters, 1);
        int rows[ATV::cuda::kOpenmmClusterSize];
        ATV::cuda::pos_t x[ATV::cuda::kOpenmmClusterSize];
        ATV_CUDA_CHECK(cudaMemcpy(rows, list->cl_orig_index, sizeof(rows),
                                  cudaMemcpyDeviceToHost));
        ATV_CUDA_CHECK(
            cudaMemcpy(x, list->cl_x, sizeof(x), cudaMemcpyDeviceToHost));
        auto* row = std::find(std::begin(rows), std::end(rows), 1);
        ASSERT_NE(row, std::end(rows));
        EXPECT_EQ(x[row - rows], 0.25);
    }
};

TEST(MC, RunRestoresLastCommitAfterRejectedRebuild) {
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(12);
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_x)[i] = i ? 11.75 : 1.25;
        f.span(kAtom_y)[i] = 4 + 0.5 * i;
        f.span(kAtom_z)[i] = 4 + 0.25 * i;
    }
    f.span(kAtom_image)(1, 0) = -1;
    cpu::Frame accepted(f);
    accepted.span(kAtom_x)[1] = 0.25;
    accepted.span(kAtom_image)(1, 0) = 0;
    cpu::Evaluate eval;
    eval.set_units("lj");
    eval.set_neighbor(cpu::md::NeighborList<>{3, 0.3, 1, 0, true});
    eval.set_evaluator(cpu::PairLJCut{1, 1, 3});
    eval.build();
    eval.run(accepted);

    ATV::cuda::mc::MC chain(0.5, 17);
    chain.set_units("lj");
    chain.set_neighbor(ATV::cuda::NeighborList{3, 0.3});
    chain.set_evaluator(ATV::cuda::PairLJCut{1, 1, 3});
    chain.set_mover(Replay{});
    chain.on(sampling::Phase::end_of_step).add(SlotReader{});
    chain.build();
    EXPECT_EQ(chain.run(f, 3), 3);
    EXPECT_EQ(chain.attempts(), 3);
    EXPECT_EQ(chain.accepts(), 1);
    constexpr double tol = sizeof(ATV::cuda::force_t) == 8 ? 1e-9 : 2e-5;
    auto compare = [](double got, double ref) {
        EXPECT_NEAR(got, ref, ref == 0 ? 1e-12 : tol * std::abs(ref));
    };
    EXPECT_EQ(f.nlocal(), 2);
    EXPECT_EQ(f.nghost(), 0);
    compare(f.meta.get(kEnergy), accepted.meta.get(kEnergy));
    compare(chain.current_energy(), accepted.meta.get(kEnergy));
    compare(f.meta.get(kEnergyPair), accepted.meta.get(kEnergyPair));
    for (int i = 0; i < 2; ++i) {
        EXPECT_EQ(f.span(kAtom_tag)[i], i + 1);
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            EXPECT_EQ(f.span(key)[i], accepted.span(key)[i]);
        for (int k = 0; k < 3; ++k)
            EXPECT_EQ(f.span(kAtom_image)(i, k),
                      accepted.span(kAtom_image)(i, k));
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            compare(f.span(key)[i], accepted.span(key)[i]);
    }
    for (int k = 0; k < 6; ++k)
        compare(f.meta.get(kStress)[k], accepted.meta.get(kStress)[k]);
}

TEST(MC, RunRejectsInvalidReplayBeforeDispatch) {
    struct FinalReader final : ATV::cuda::Component {
        BigInt last = -1;
        int samples = 0;
        std::string name() const override { return "final"; }
        Role role() const override {
            return role_bit(RoleFlag::FrameImmutable);
        }
        int frequency() const override { return 10; }
        bool samples_final_step() const override { return true; }
        void launch(const ATV::cuda::LaunchContext& ctx) override {
            last = ctx.step;
            ++samples;
        }
    } reader;
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(12);
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_x)[i] = 1 + 2 * i;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 4;
    }
    Replay replay;
    ATV::cuda::mc::MC chain(0.5, 17);
    chain.set_neighbor(ATV::cuda::NeighborList{3, 0.3});
    chain.set_evaluator(ATV::cuda::PairLJCut{1, 1, 3});
    chain.set_mover_ref(replay);
    chain.on(sampling::Phase::end_of_step).add_ref(reader);
    chain.build();
    EXPECT_THROW(chain.run(f, 2), std::invalid_argument);
    replay.sequence[0].row = 2;
    EXPECT_THROW(chain.run(f, 3), std::invalid_argument);
    replay.sequence[0] = {-1, {}, 1};
    EXPECT_THROW(chain.run(f, 3), std::invalid_argument);
    EXPECT_EQ(chain.attempts(), 0);
    EXPECT_EQ(reader.samples, 0);
    replay.sequence[0].uniform = 0;
    chain.run(f, 3);
    EXPECT_EQ(reader.samples, 2);
    EXPECT_EQ(reader.last, 2);
    chain.run(f, 3);
    EXPECT_EQ(reader.samples, 3);
    EXPECT_EQ(reader.last, 5);
}

TEST(MC, BuildRequiresTranslation) {
    ATV::cuda::mc::MC chain(1, 1);
    chain.set_neighbor(ATV::cuda::NeighborList{3, 0.3});
    chain.set_evaluator(ATV::cuda::PairLJCut{1, 1, 3});
    EXPECT_THROW(chain.build(), std::invalid_argument);
    chain.set_mover(ATV::cuda::mc::TranslateMove{0.1});
    ASSERT_NO_THROW(chain.build());
    EXPECT_THROW(chain.unfix("zero_energy"), std::invalid_argument);
    chain.on(sampling::Phase::energy).add(ATV::cuda::ZeroForces{}, -999);
    EXPECT_THROW(chain.build(), std::invalid_argument);

    ATV::cuda::mc::MC late(1, 1);
    late.set_mover(ATV::cuda::mc::TranslateMove{0.1});
    late.set_neighbor(ATV::cuda::NeighborList{3, 0.3});
    late.set_evaluator(ATV::cuda::PairLJCut{1, 1, 3});
    EXPECT_THROW(late.unfix("zero_energy"), std::invalid_argument);
    late.on(sampling::Phase::energy).add(ATV::cuda::ZeroEnergy{}, 1);
    EXPECT_THROW(late.build(), std::invalid_argument);

    ATV::cuda::mc::MC typed(1, 1);
    typed.set_mover(ATV::cuda::mc::TranslateMove{0.1});
    typed.set_neighbor(ATV::cuda::NeighborList{3, 0.3});
    typed.set_evaluator(ATV::cuda::PairLJCut{{{0, 0, 1, 1, 3.2}}, 3});
    EXPECT_THROW(typed.build(), std::invalid_argument);
}
} // namespace
