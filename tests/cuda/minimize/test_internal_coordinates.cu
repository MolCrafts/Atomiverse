#include "../../../src/cuda/minimize/internal_coordinates.cuh"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cpu/minimize/internal_coordinates.h"
#include "atomiverse/cuda/frame/force_codec.h"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/minimize/internal_coordinates.cuh"
#include <atomiverse/cuda/device/compat/thrust/device_vector.h>
#include <cstring>
#include <gtest/gtest.h>
namespace {
using namespace ATV::cuda::minimizer::internal;
using ATV::cuda::Box;
using WilsonMatrix = ATV::cuda::minimizer::internal::WilsonBlock<>;

struct Data {
    WilsonLayout layout;
    thrust::device_vector<WilsonRow> rows;
    thrust::device_vector<int> offsets, incidence;
    thrust::device_vector<double> jacobian, scratch, cartesian, primitive;

    Data(int atoms, std::vector<WilsonRow> input, std::vector<int> fixed = {})
        : layout(atoms, input, fixed), rows(layout.rows),
          offsets(layout.offsets), incidence(layout.incidence),
          jacobian(12 * input.size()), scratch(layout.workspace),
          cartesian(15 * atoms), primitive(4 * input.size()) {}
    WilsonStorage storage() {
        return {rows.data().get(),      offsets.data().get(),
                incidence.data().get(), jacobian.data().get(),
                scratch.data().get(),   cartesian.data().get(),
                primitive.data().get()};
    }
};

TEST(WilsonLayout, ConstructorPreservesOrderAndRejectsInvalidIndices) {
    WilsonLayout layout(
        5, std::vector<WilsonRow>{{2, {2, 0}}, {2, {1, 3}}, {2, {0, 2}}}, {});
    EXPECT_EQ(layout.atoms, (std::vector<int>{0, 2, 1, 3, 4}));
    EXPECT_EQ(layout.incidence, (std::vector<int>{1, 4, 0, 5, 0, 1}));
    EXPECT_THROW(Data(2, {{2, {0, 2}}}), std::invalid_argument);
    EXPECT_THROW(Data(2, {{1, {0}}}), std::invalid_argument);
    EXPECT_THROW(Data(2, {}, {1}), std::invalid_argument);
}

__global__ void measure(WilsonStorage storage, Fragment f, bool singular) {
    auto s = storage.view(f);
    if (threadIdx.x == 0) {
        double chain[] = {0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1};
        for (int i = 0; i < 12; ++i)
            s.origin[i] = singular ? (i % 3 == 0 ? i / 3 : 0) : chain[i];
    }
    __syncthreads();
    bool ok = s.matrix.update(Box{}, s.origin, s.q);
    if (threadIdx.x == 0) {
        s.x[0] = ok;
        s.x[1] = s.matrix.rows[5].residual(6.4);
        s.x[2] = s.matrix.rows[3].residual(6.4);
    }
}

Data chain() {
    return Data(4, {{2, {0, 1}},
                    {2, {1, 2}},
                    {2, {2, 3}},
                    {3, {0, 1, 2}},
                    {3, {1, 2, 3}},
                    {4, {0, 1, 2, 3}},
                    {2, {0, 2}}});
}

TEST(WilsonRow, ResidualWrapsOnlyTorsions) {
    auto data = chain();
    measure<<<1, WilsonMatrix::threads>>>(data.storage(),
                                          data.layout.fragments[0], false);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_NEAR(double(data.cartesian[37]), 6.4 - 2 * acos(-1.), 1e-14);
    EXPECT_EQ(double(data.cartesian[38]), 6.4);
}

__global__ void project(WilsonStorage storage, Fragment f, bool solve) {
    auto s = storage.view(f);
    auto& b = s.matrix;
    if (!b.update(Box{}, s.origin, s.q))
        return;
    if (solve) {
        if (!b.solve(false, s.rhs, s.dx))
            return;
        b.apply(false, s.dx, s.dq);
    } else {
        b.apply(false, s.g, s.dq);
        b.apply(true, s.rhs, s.dx);
    }
    if (!threadIdx.x)
        s.x[0] = 1;
}

class WilsonBlock : public ::testing::Test {
  protected:
    Data data = chain();
    std::vector<double> rhs = {2, 1, 4, 6, 3, 8, -4},
                        v = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    void run(bool solve) {
        measure<<<1, WilsonMatrix::threads>>>(data.storage(),
                                              data.layout.fragments[0], false);
        thrust::copy(v.begin(), v.end(), data.cartesian.begin() + 12);
        thrust::copy(rhs.begin(), rhs.end(), data.primitive.begin() + 21);
        data.cartesian[36] = 0;
        project<<<1, WilsonMatrix::threads>>>(data.storage(),
                                              data.layout.fragments[0], solve);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(double(data.cartesian[36]), 1);
    }
};

TEST_F(WilsonBlock, UpdateRejectsCollinearLegs) {
    measure<<<1, WilsonMatrix::threads>>>(data.storage(),
                                          data.layout.fragments[0], true);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(double(data.cartesian[36]), 0);
}

TEST_F(WilsonBlock, ApplySatisfiesAdjointAndCosineLaw) {
    run(false);
    double a = 0, b = 0;
    for (int i = 0; i < 12; ++i)
        a += v[i] * double(data.cartesian[24 + i]);
    for (int i = 0; i < 7; ++i)
        b += rhs[i] * double(data.primitive[7 + i]);
    EXPECT_NEAR(a, b, 1e-12);
    EXPECT_NEAR(double(data.primitive[13]),
                (double(data.primitive[7]) + double(data.primitive[8])
                 + double(data.primitive[10]))
                    / sqrt(2.),
                1e-13);
}

TEST_F(WilsonBlock, SolveProjectsOntoRankSixSubspace) {
    run(true);
    // Project off the sole left-null vector from the cosine law.
    double normal[] = {1, 1, 0, 1, 0, 0, -sqrt(2.)};
    double coefficient = (2 + 1 + 6 + 4 * sqrt(2.)) / 5;
    for (int i = 0; i < 7; ++i)
        EXPECT_NEAR(double(data.primitive[7 + i]),
                    rhs[i] - coefficient * normal[i], 1e-11);
    for (int d = 0; d < 3; ++d) {
        double translation = 0;
        for (int i = 0; i < 4; ++i)
            translation += double(data.cartesian[24 + 3 * i + d]);
        EXPECT_NEAR(translation, 0, 1e-11);
    }
}

__global__ void displace(WilsonStorage storage, const Fragment* fragments,
                         double cap) {
    auto s = storage.view(fragments[blockIdx.x]);
    if (!threadIdx.x) {
        if (s.matrix.m) {
            s.origin[0] = 9.5;
            s.origin[3] = 0.5;
            s.g[3] = 2;
        } else
            s.g[0] = 1;
    }
    __syncthreads();
    Box box{};
    box.cell[0] = 10;
    box.inv_l[0] = 0.1;
    double peak = 0;
    bool valid = s.direction(box, peak);
    // Save conjugate forces before the correction loop reuses rhs.
    if (s.matrix.m == 2 && !threadIdx.x) {
        s.correction[2] = s.rhs[0];
        s.correction[3] = s.rhs[1];
    }
    __syncthreads();
    if (valid)
        valid = s.transform(box, 0.1, cap);
    if (!threadIdx.x) {
        s.correction[0] = valid;
        s.correction[1] = peak;
    }
}

TEST(WilsonStep, DirectionSplitsDuplicateRowsAndRetainsIsolatedDescent) {
    Data data(3, {{2, {0, 2}}, {2, {0, 2}}}, {1, 0, 0});
    thrust::device_vector<Fragment> fragments = data.layout.fragments;
    displace<<<2, WilsonMatrix::threads>>>(data.storage(),
                                           fragments.data().get(), 0.3);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(double(data.cartesian[24]), 1);
    EXPECT_EQ(double(data.cartesian[25]), 2);
    EXPECT_EQ(double(data.cartesian[18]), 9.5);
    EXPECT_NEAR(double(data.cartesian[21]), 0.4, 1e-13);
    EXPECT_NEAR(double(data.cartesian[26]), 1, 1e-13);
    EXPECT_NEAR(double(data.cartesian[27]), 1, 1e-13);
    EXPECT_EQ(double(data.cartesian[42]), 1);
    EXPECT_NEAR(double(data.cartesian[39]), -0.1, 1e-13);
}

TEST(WilsonStep, TransformRejectsOversizedDisplacement) {
    Data data(2, {{2, {0, 1}}}, {1, 0});
    thrust::device_vector<Fragment> fragments = data.layout.fragments;
    displace<<<1, WilsonMatrix::threads>>>(data.storage(),
                                           fragments.data().get(), 0.05);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(double(data.cartesian[25]), 2);
    EXPECT_EQ(double(data.cartesian[24]), 0);
}

TEST(WilsonLayout, TopologyReadsOrderedLegsAfterTagResolution) {
    using namespace ATV;
    cpu::Frame host(4);
    host.box = cpu::Box::cubic(10);
    TagInt tags[] = {17, 3, 9, 42};
    for (int i = 0; i < 4; ++i) {
        host.span(kAtom_tag)[i] = tags[i];
        host.span(kAtom_type)[i] = 0;
        host.span(kAtom_mass)[i] = 12;
    }
    host.clear_tag_index();
    host.rebuild_tag_index(0, 4);
    host.add_bond(17, 3, 0);
    host.add_angle(17, 3, 9, 0);
    host.add_dihedral(17, 3, 9, 42, 0);
    host.build_special_list();
    auto frame = cpu::to_cuda(host);
    auto rows = WilsonLayout::topology(frame);
    ATV::cuda::destroy(frame);
    ASSERT_EQ(rows.size(), 3);
    for (int i = 0; i < 3; ++i) {
        ASSERT_EQ(rows[i].count, i + 2);
        for (int j = 0; j < i + 2; ++j)
            EXPECT_EQ(rows[i].atom[j], j);
    }
}

__global__ void tangent(WilsonStorage storage, Fragment f) {
    auto s = storage.view(f);
    if (!threadIdx.x) {
        s.origin[3] = 1;
        s.g[4] = 1;
    }
    __syncthreads();
    double peak;
    bool valid = s.direction(Box{}, peak) && s.transform(Box{}, 0.1, 0.2);
    if (!threadIdx.x) {
        s.g[0] = valid;
        s.g[1] = s.matrix.iterations;
    }
}

TEST(WilsonStep, TransformCorrectsTangentMotionBackToUnitSphere) {
    Data data(2, {{2, {0, 1}}}, {1, 0});
    tangent<<<1, WilsonMatrix::threads>>>(data.storage(),
                                          data.layout.fragments[0]);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(double(data.cartesian[6]), 1);
    EXPECT_GT(double(data.cartesian[7]), 0);
    EXPECT_NEAR(double(data.cartesian[21]), 1 / sqrt(1.01), 1e-13);
    EXPECT_NEAR(double(data.cartesian[22]), -0.1 / sqrt(1.01), 1e-13);
}

__global__ void search_cases(int* results) {
    WilsonSearch s{1, 1};
    results[0] = !s.needs_force(false, -1, 1) && !s.needs_force(true, 1, 1)
                 && s.step == 0.25;
    results[1] = s.needs_force(true, -1, 1);
    s.judge(0.99, -1, 1);
    s.retry();
    s.judge(2, -1, 1);
    results[2] = s.accepted && !s.active() && s.step == 0.25 && s.attempt == 2;
    WilsonSearch tiny{1, 1};
    tiny.judge(1, -1e-16, 1e-16);
    results[3] = !tiny.accepted && tiny.attempt == 1;
    tiny.judge(1, -1e-16, -1e-16);
    results[4] = tiny.accepted;
    WilsonSearch exhausted{1, 1};
    for (int i = 0; i < 25; ++i)
        exhausted.judge(2, -1, 1);
    results[5] =
        exhausted.attempt == 24 && !exhausted.active() && !exhausted.accepted;
    WilsonSearch stalled{1, 1};
    results[6] = !stalled.needs_force(true, 0, 0) && !stalled.active()
                 && stalled.attempt == 0;
}

TEST(WilsonSearch, JudgePreservesFirstAcceptanceAndEnforcesTrialLimit) {
    thrust::device_vector<int> results(7);
    search_cases<<<1, 1>>>(results.data().get());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    for (int i = 0; i < 7; ++i)
        EXPECT_EQ(int(results[i]), 1) << i;
}

struct TrialFrame {
    ATV::cpu::Frame host{3};
    ATV::cuda::Frame frame;
    thrust::device_vector<int> fixed{1, 0, 0};
    Box box{};
    TrialFrame(bool bond = false) {
        using namespace ATV;
        host.box = cpu::Box::cubic(10);
        double cell[] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
        box.assign_cell(cell);
        for (int i = 0; i < 3; ++i) {
            host.span(kAtom_mass)[i] = 12;
            host.span(kAtom_tag)[i] = i + 1;
            host.span(kAtom_type)[i] = 0;
            host.span(kAtom_x)[i] = i;
        }
        host.span(kAtom_image)(2, 0) = 4;
        host.meta.get(kEnergy) = 5;
        host.meta.get(kEnergyBond) = 5;
        host.meta.get(kStress)[3] = 6;
        if (bond) {
            host.clear_tag_index();
            host.rebuild_tag_index(0, 3);
            host.add_bond(1, 2, 0);
            host.build_special_list();
        }
        frame = cpu::to_cuda(host);
        // Multiples of 2048 encode exactly even in the one-word force modes.
        thrust::device_vector<double> fx{16384., -4096., 2048.}, zero(3);
        ATV::cuda::store_forces(frame, fx.data().get(), zero.data().get(),
                                zero.data().get(), 3, nullptr);
    }
    ~TrialFrame() { ATV::cuda::destroy(frame); }
    TrialState read(const WilsonTrials& trials) {
        TrialState state;
        ATV_CUDA_CHECK(cudaMemcpy(&state, trials.device(), sizeof(state),
                                  cudaMemcpyDeviceToHost));
        return state;
    }
};
TEST(WilsonTrials, ConstructorRejectsMigration) {
    TrialFrame data;
    auto migrating = data.frame;
    migrating.row_counts = data.fixed.data().get();
    EXPECT_THROW(WilsonTrials(migrating, nullptr, nullptr),
                 std::invalid_argument);
}
TEST(WilsonTrials, DirectionRejectsNonfiniteOriginAndReorderedTags) {
    TrialFrame data;
    WilsonTrials trials(data.frame, nullptr, nullptr);
    double bad = NAN;
    ATV_CUDA_CHECK(cudaMemcpy(data.frame.scalars, &bad, sizeof(bad),
                              cudaMemcpyHostToDevice));
    trials.direction(data.box, 1, 1, nullptr);
    EXPECT_TRUE(data.read(trials).invalid);
    ATV_CUDA_CHECK(cudaMemset(data.frame.scalars, 0, sizeof(double)));
    ATV_CUDA_CHECK(
        cudaMemset(data.frame.atoms.tag, 0, 3 * sizeof(std::int64_t)));
    trials.direction(data.box, 1, 1, nullptr);
    EXPECT_TRUE(data.read(trials).invalid);
}
TEST(WilsonTrials, DirectionIgnoresAllFixedReactions) {
    TrialFrame data(true);
    data.fixed[1] = data.fixed[2] = 1;
    WilsonTrials trials(data.frame, data.fixed.data().get(), nullptr);
    trials.direction(data.box, 1, 1, nullptr);
    auto t = data.read(trials);
    EXPECT_FALSE(t.invalid);
    EXPECT_EQ(t.search.step, 0);
    EXPECT_EQ(t.iterations, 0);
}
TEST(WilsonTrials, ProposeUsesOneScaleAndOneSlopeWithoutTopology) {
    TrialFrame data;
    WilsonTrials trials(data.frame, data.fixed.data().get(), nullptr);
    trials.direction(data.box, 1, 0.5, nullptr);
    trials.propose(data.box, 0.5, nullptr);
    auto t = data.read(trials);
    EXPECT_TRUE(t.evaluate);
    EXPECT_DOUBLE_EQ(t.search.step, 0.25 / 2048);
    EXPECT_DOUBLE_EQ(t.slope, -1.25 * 2048);
}
TEST(WilsonTrials, ProposeWithholdsEveryFragmentUntilSingularBondRecovers) {
    using namespace ATV;
    TrialFrame data(true);
    WilsonTrials trials(data.frame, data.fixed.data().get(), nullptr);
    trials.direction(data.box, 1, 1, nullptr);
    trials.propose(data.box, 1, nullptr);
    auto t = data.read(trials);
    EXPECT_FALSE(t.evaluate);
    EXPECT_EQ(t.search.attempt, 1);
    ATV::cuda::to_cpu(data.frame, data.host);
    EXPECT_EQ(data.host.span(kAtom_x)[2], 2);
    trials.propose(data.box, 1, nullptr);
    EXPECT_TRUE(data.read(trials).evaluate);
    ATV::cuda::to_cpu(data.frame, data.host);
    EXPECT_DOUBLE_EQ(data.host.span(kAtom_x)[1], 0.5);
    EXPECT_DOUBLE_EQ(data.host.span(kAtom_x)[2], 2.25);
}
TEST(WilsonTrials, RestorePreservesFirstAcceptance) {
    using namespace ATV;
    TrialFrame data;
    WilsonTrials trials(data.frame, data.fixed.data().get(), nullptr);
    trials.direction(data.box, 1, 0.5, nullptr);
    trials.propose(data.box, 0.5, nullptr);
    ATV_CUDA_CHECK(cudaMemset(data.frame.scalars, 0, sizeof(SystemScalars)));
    trials.judge(nullptr);
    trials.propose(data.box, 0.5, nullptr);
    trials.restore(nullptr);
    auto t = data.read(trials);
    EXPECT_TRUE(t.search.accepted);
    EXPECT_FALSE(t.evaluate);
    ATV::cuda::to_cpu(data.frame, data.host);
    EXPECT_EQ(data.host.meta.get(kEnergy), 0);
    EXPECT_EQ(data.host.span(kAtom_x)[1], 0.5);
}
TEST(WilsonTrials, RestoreRecoversImagesForcesSharesAndVirialAfterRejection) {
    using namespace ATV;
    TrialFrame data;
    WilsonTrials trials(data.frame, data.fixed.data().get(), nullptr);
    // Check the exact device representation, including the fixed reaction.
    // Host transfer multiplies by a rounded reciprocal when decoding.
    ATV::cuda::fixed_t before[9], after[9];
    ATV_CUDA_CHECK(cudaMemcpy(before, data.frame.atoms.fx, sizeof(before),
                              cudaMemcpyDeviceToHost));
    trials.direction(data.box, 9, 18, nullptr);
    trials.propose(data.box, 18, nullptr);
    ATV::cuda::to_cpu(data.frame, data.host);
    EXPECT_EQ(data.host.span(kAtom_image)(2, 0), 5);
    SystemScalars uphill{};
    uphill.energy = 10;
    ATV_CUDA_CHECK(cudaMemcpy(data.frame.scalars, &uphill, sizeof(uphill),
                              cudaMemcpyHostToDevice));
    ATV_CUDA_CHECK(
        cudaMemset(data.frame.atoms.fx, 0, 9 * sizeof(ATV::cuda::fixed_t)));
    trials.judge(nullptr);
    EXPECT_EQ(data.read(trials).search.attempt, 1);
    trials.restore(nullptr);
    ATV::cuda::to_cpu(data.frame, data.host);
    EXPECT_EQ(data.host.span(kAtom_image)(2, 0), 4);
    EXPECT_EQ(data.host.span(kAtom_x)[2], 2);
    ATV_CUDA_CHECK(cudaMemcpy(after, data.frame.atoms.fx, sizeof(after),
                              cudaMemcpyDeviceToHost));
    EXPECT_EQ(std::memcmp(before, after, sizeof(before)), 0);
    EXPECT_NEAR((ATV::cuda::decode_force<double, true>(after[0])), 16384,
                1e-12);
    EXPECT_NEAR((ATV::cuda::decode_force<double, true>(after[1])), -4096,
                1e-12);
    EXPECT_EQ(data.host.meta.get(kEnergy), 5);
    EXPECT_EQ(data.host.meta.get(kEnergyBond), 5);
    EXPECT_EQ(data.host.meta.get(kStress)[3], 6);
}
} // namespace

TEST(InternalCoordinates, ConstructorRequiresFinitePositiveScales) {
    using ATV::cuda::minimizer::InternalCoordinates;
    for (double bad : {0., -1., double(NAN), double(INFINITY)}) {
        EXPECT_THROW(InternalCoordinates{bad}, std::invalid_argument);
        EXPECT_THROW(InternalCoordinates(1, bad), std::invalid_argument);
    }
    InternalCoordinates original(0.8);
    InternalCoordinates moved(std::move(original));
    EXPECT_EQ(moved.inner_iterations(), 0);
}

TEST(WilsonTrials, ProposeGatesForceReplayAndPreservesTerminalState) {
    TrialFrame data(true);
    WilsonTrials trials(data.frame, data.fixed.data().get(), nullptr);
    thrust::device_vector<State> batch(1);
    trials.direction(data.box, 1, 1, nullptr, batch.data().get());
    trials.propose(data.box, 1, nullptr);
    State result = batch[0];
    EXPECT_EQ(result.enabled, 0);
    trials.propose(data.box, 1, nullptr);
    result = batch[0];
    EXPECT_EQ(result.enabled, 1);
    result.decision.stopped = true;
    result.enabled = 0;
    batch[0] = result;
    trials.restore(nullptr);
    trials.direction(data.box, 1, 1, nullptr, batch.data().get());
    EXPECT_TRUE(data.read(trials).evaluate);
    ATV::cuda::to_cpu(data.frame, data.host);
    EXPECT_EQ(data.host.span(ATV::kAtom_x)[1], 0.5);
}

TEST(WilsonTrials, ProposeAlignsMetricOriginWithImageAndRestoresIt) {
    TrialFrame data;
    WilsonTrials trials(data.frame, data.fixed.data().get(), nullptr);
    trials.direction(data.box, 9, 18, nullptr);
    trials.propose(data.box, 18, nullptr);
    ATV::cuda::mixed_t previous[3];
    ATV_CUDA_CHECK(cudaMemcpy(previous, trials.previous(), sizeof(previous),
                              cudaMemcpyDeviceToHost));
    EXPECT_EQ(previous[1], 21);
    EXPECT_EQ(previous[2], -8);
    trials.restore(nullptr);
    ATV_CUDA_CHECK(cudaMemcpy(previous, trials.previous(), sizeof(previous),
                              cudaMemcpyDeviceToHost));
    EXPECT_EQ(previous[1], 1);
    EXPECT_EQ(previous[2], 2);
}

TEST(WilsonTrials, ProposeMatchesCpuBondTranslationAndIsolatedMotion) {
    using namespace ATV;
    TrialFrame data(true);
    // Both bond ends are mobile. The unequal forces drive bond compression
    // and translation, while the disconnected third site moves independently.
    ATV::cuda::to_cpu(data.frame, data.host);
    constexpr double inverse = 1.0 / 32768;
    cpu::Context ctx;
    cpu::minimizer::InternalCoordinates reference(inverse, 1);
    reference.build({ctx, data.host});
    for (auto phase :
         {minimizer::Phase::search_direction, minimizer::Phase::line_search})
        reference.launch({ctx, data.host, slot_of(phase), 0});

    WilsonTrials trials(data.frame, nullptr, nullptr);
    trials.direction(data.box, inverse, 1, nullptr);
    trials.propose(data.box, 1, nullptr);
    ASSERT_TRUE(data.read(trials).evaluate);
    cpu::Frame actual(3);
    ATV::cuda::to_cpu(data.frame, actual);
    for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        for (int i = 0; i < 3; ++i)
            EXPECT_DOUBLE_EQ(actual.span(key)[i], data.host.span(key)[i]);
}

TEST(WilsonTrials,
     ProposeMatchesCpuAcrossCooperativeTilesAndSkipsAcceptedRetry) {
    using namespace ATV;
    constexpr int n = 84;
    constexpr double inverse = 1.0 / 8192;
    cpu::Frame host(n);
    host.box = cpu::Box::cubic(100);
    std::vector<double> force(n);
    for (int i = 0; i < n; ++i) {
        host.span(kAtom_mass)[i] = 12;
        host.span(kAtom_tag)[i] = i + 1;
        host.span(kAtom_type)[i] = 0;
        host.span(kAtom_x)[i] = i + 1;
        // A nonzero eigenmode of the chain Laplacian with eigenvalue two.
        force[i] = (i % 4 == 0 || i % 4 == 3) ? 2048 : -2048;
    }
    host.meta.get(kEnergy) = 5;
    host.clear_tag_index();
    host.rebuild_tag_index(0, n);
    for (int i = 1; i < n; ++i)
        if (i != 68)
            host.add_bond(i, i + 1, 0);
    host.build_special_list();
    auto frame = cpu::to_cuda(host);
    thrust::device_vector<double> fx(force), zero(n);
    ATV::cuda::store_forces(frame, fx.data().get(), zero.data().get(),
                            zero.data().get(), n, nullptr);
    ATV::cuda::to_cpu(frame, host);
    cpu::Context ctx;
    cpu::minimizer::InternalCoordinates reference(inverse, 1);
    reference.build({ctx, host});
    for (auto phase :
         {minimizer::Phase::search_direction, minimizer::Phase::line_search})
        reference.launch({ctx, host, slot_of(phase), 0});

    Box box{};
    double cell[] = {100, 0, 0, 0, 100, 0, 0, 0, 100};
    box.assign_cell(cell);
    cudaStream_t stream;
    ATV_CUDA_CHECK(cudaStreamCreate(&stream));
    {
        WilsonTrials trials(frame, nullptr, stream);
        thrust::device_vector<State> batch(1);
        trials.prepare(box, 1, stream);
        trials.direction(box, inverse, 1, stream, batch.data().get());
        trials.propose(box, 1, stream);
        ATV_CUDA_CHECK(
            cudaMemsetAsync(frame.scalars, 0, sizeof(SystemScalars), stream));
        trials.judge(stream);
        trials.propose(box, 1, stream);
        trials.judge(stream);
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
        TrialState result;
        ATV_CUDA_CHECK(cudaMemcpy(&result, trials.device(), sizeof(result),
                                  cudaMemcpyDeviceToHost));
        EXPECT_TRUE(result.search.accepted);
        EXPECT_FALSE(result.evaluate);
        EXPECT_GT(result.iterations, 0);
        EXPECT_EQ(State(batch[0]).enabled, 0);
        cpu::Frame actual(n);
        ATV::cuda::to_cpu(frame, actual);
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            for (int i = 0; i < n; ++i)
                EXPECT_NEAR(actual.span(key)[i], host.span(key)[i],
                            1e-9 * std::abs(host.span(key)[i]));
    }
    ATV_CUDA_CHECK(cudaStreamDestroy(stream));
    ATV::cuda::destroy(frame);
}
