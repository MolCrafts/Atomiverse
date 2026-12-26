#include <gtest/gtest.h>

#include "atomiverse/cuda/component/zero.cuh"
#include "atomiverse/cuda/device/compat/thrust/device_vector.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/frame/force_codec.h"
#include "atomiverse/cuda/montecarlo/internal/mc.cuh"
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

TEST(MC, ResolvePublishesCommittedWordsAfterRollback) {
    using ATV::cuda::fixed_t;
    using ATV::cuda::mc::internal::Transaction;
    using thrust::raw_pointer_cast;
    fixed_t expected[6];
    for (int i = 0; i < 6; ++i)
        ASSERT_TRUE(ATV::cuda::encode_force((i - 3.5) / 7, expected[i]));
    thrust::device_vector<fixed_t> live(expected, expected + 6), saved(6);
    ATV::cuda::Frame::Atoms atoms{};
    atoms.fx = raw_pointer_cast(live.data());
    atoms.fy = atoms.fx + 2;
    atoms.fz = atoms.fy + 2;
    SystemScalars accepted{};
    accepted.energy = -7;
    accepted.energy_pair = -3;
    for (int k = 0; k < 6; ++k)
        accepted.stress[k] = k + 1;
    thrust::device_vector<SystemScalars> scalars(1, accepted);
    Transaction state{};
    state.commit = true;
    state.move.row = -1;
    thrust::device_vector<Transaction> tx(1, state);
    auto* device = raw_pointer_cast(tx.data());
    auto* frame = raw_pointer_cast(scalars.data());
    auto* snapshot = raw_pointer_cast(saved.data());
    ATV::cuda::mc::internal::resolve<<<1, 32>>>(device, atoms, frame, snapshot,
                                                2);
    ATV_CUDA_CHECK(cudaGetLastError());
    state = tx[0];
    EXPECT_EQ(state.accepted.energy, accepted.energy);
    state.commit = false;
    tx[0] = state;
    scalars[0] = SystemScalars{};
    ATV_CUDA_CHECK(cudaMemset(atoms.fx, 0, sizeof(expected)));
    ATV::cuda::mc::internal::resolve<<<1, 32>>>(device, atoms, frame, snapshot,
                                                2);
    ATV_CUDA_CHECK(cudaGetLastError());
    // Read the live Frame slots an end-of-step observer sees.
    fixed_t observed[6];
    ATV_CUDA_CHECK(cudaMemcpy(observed, atoms.fx, sizeof(observed),
                              cudaMemcpyDeviceToHost));
    const SystemScalars result = scalars[0];
    EXPECT_EQ(result.energy, accepted.energy);
    EXPECT_EQ(result.energy_pair, accepted.energy_pair);
    for (int k = 0; k < 6; ++k) {
        EXPECT_EQ(observed[k], expected[k]);
        EXPECT_EQ(result.stress[k], accepted.stress[k]);
    }
}

TEST(MC, RunRejectsInvalidReplayBeforeDispatch) {
    struct Reader final : ATV::cuda::Component {
        int samples = 0;
        std::string name() const override { return "reader"; }
        Role role() const override {
            return role_bit(RoleFlag::FrameImmutable);
        }
        void launch(const ATV::cuda::LaunchContext&) override { ++samples; }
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
