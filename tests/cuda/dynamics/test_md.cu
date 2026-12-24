/// @file tests/cuda/dynamics/test_md.cu
/// @brief Unit tests of `cuda::md::MD` (cuda/dynamics/md.cuh): the preset's
///        `install_defaults` attaches no termination criterion, and `run`
///        recovers from an outgrown neighbor reserve exactly (the faulting
///        step is finished from the frozen state, frames captured while
///        frozen are void).
#include <gtest/gtest.h>

#include <cmath>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/asynchronous/async_consumer.cuh"
#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/component/potential.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"

namespace {

/// @brief The real `cuda::md::VelocityVerlet`, the integrator
///        `cuda::md::MD::validate_components()` accepts.
class StubIntegrator : public ATV::cuda::md::VelocityVerlet {
  public:
    StubIntegrator() : ATV::cuda::md::VelocityVerlet(/*dt [fs]=*/1.0) {}
};

class StubForceEvaluator : public ATV::cuda::Potential {
  public:
    std::string name() const override { return "stub_force"; }
    void launch(const ATV::cuda::LaunchContext&) override {}
};

// Argon-like LJ liquid in `units metal` started from a simple cubic lattice
// at 240 K: the lattice melts, Hilbert clusters loosen and the cluster-pair
// count of later rebuilds outgrows the count of the first one.
constexpr double kEps = 0.0104, kSigma = 3.4, kCutoff = 8.5; // eV, Å, Å
constexpr double kDt = 0.002;                                // ps
constexpr double kMass = 39.948;                             // g/mol

ATV::cpu::Frame melting_lattice(int side) {
    using namespace ATV;
    const units::UnitSystem metal = units::from_style("metal");
    const int n = side * side * side;
    const double box = std::cbrt(double(n) / 0.0177);
    const double spacing = box / side;
    cpu::Frame frame(n);
    std::mt19937_64 rng(20261224);
    std::normal_distribution<double> normal(0.0, 1.0);
    const double sigma_v = std::sqrt(metal.boltzmann_constant() * 240.0
                                     / (metal.kinetic_energy.scale() * kMass));
    int i = 0;
    for (int ix = 0; ix < side; ++ix)
        for (int iy = 0; iy < side; ++iy)
            for (int iz = 0; iz < side; ++iz, ++i) {
                frame.span(kAtom_x)[i] = (ix + 0.5) * spacing;
                frame.span(kAtom_y)[i] = (iy + 0.5) * spacing;
                frame.span(kAtom_z)[i] = (iz + 0.5) * spacing;
                frame.span(kAtom_mass)[i] = kMass;
                frame.span(kAtom_type)[i] = 0;
                frame.span(kAtom_tag)[i] = i + 1;
                frame.span(kAtom_vx)[i] = normal(rng) * sigma_v;
                frame.span(kAtom_vy)[i] = normal(rng) * sigma_v;
                frame.span(kAtom_vz)[i] = normal(rng) * sigma_v;
            }
    frame.box = cpu::Box::cubic(box);
    return frame;
}

/// Records the labels of the frames it consumes.
class StepProbe : public ATV::cuda::AsyncObserver {
  public:
    std::string name() const override { return "step_probe"; }
    int frequency() const override { return 10; }
    ATV::CaptureColumns capture_columns() const override {
        ATV::CaptureColumns c;
        c.positions = true;
        return c;
    }
    std::mutex mtx;
    std::vector<ATV::BigInt> steps;

  protected:
    void consume(const ATV::cuda::CaptureView& v) override {
        const std::lock_guard<std::mutex> lock(mtx);
        steps.push_back(v.step);
    }
};

/// Positions after @p steps steps of the melting lattice with a neighbor
/// list of @p reserve cluster-pair entries (0: the default estimate).
std::vector<double> melt(int steps, int reserve, int* final_entries,
                         StepProbe* probe) {
    using namespace ATV;
    auto frame = melting_lattice(12);
    cuda::NeighborList neighbor{kCutoff, -1.0, reserve};
    cuda::md::MD sim;
    sim.set_units("metal");
    sim.set_neighbor_ref(neighbor);
    sim.set_evaluator(cuda::PairLJCut{kEps, kSigma, kCutoff});
    sim.set_integrator(cuda::md::VelocityVerlet{kDt});
    if (probe)
        sim.on(md::Phase::end_of_step).add_ref(*probe, +20);
    sim.build();
    sim.run(frame, steps);
    if (final_entries)
        *final_entries = neighbor.candidate_tiles();
    std::vector<double> x;
    for (int i = 0; i < frame.nlocal(); ++i)
        for (const auto field : {kAtom_x, kAtom_y, kAtom_z, kAtom_vx})
            x.push_back(frame.span(field)[i]);
    return x;
}

} // namespace

/// An outgrown CSR reserve is regrown at the fault boundary and the faulting
/// step finished from the frozen state: the run is bitwise the run that
/// never overflowed, and no frame captured while frozen is delivered.
TEST(MD, RunRegrowsAnOutgrownNeighborReserveExactly) {
    int initial = 0;
    melt(0, 0, &initial, nullptr); // the first rebuild's exact entry count
    ASSERT_GT(initial, 0);
    constexpr int kSteps = 400;
    int grown = 0;
    StepProbe probe;
    const auto recovered = melt(kSteps, initial, &grown, &probe);
    ASSERT_GT(grown, initial)
        << "the melting lattice must outgrow its first rebuild's reserve";
    const auto ample = melt(kSteps, 0, nullptr, nullptr);
    ASSERT_EQ(recovered.size(), ample.size());
    for (std::size_t k = 0; k < ample.size(); ++k)
        ASSERT_EQ(recovered[k], ample[k]) << "component " << k;
    std::vector<ATV::BigInt> want;
    for (int s = 0; s <= kSteps; s += 10)
        want.push_back(s);
    EXPECT_EQ(probe.steps, want);
}

/// A time budget is not a policy: MD attaches no default handler.
TEST(MD, BuildAttachesNoDefaultCriterion) {
    using namespace ATV;
    cuda::md::MD d;
    StubIntegrator integ;
    StubForceEvaluator force;
    d.on(md::Phase::initial_integrate).add_ref(integ);
    d.on(md::Phase::force).add_ref(force);
    d.build();
    EXPECT_FALSE(d.has_criterion());
}

TEST(MD, SetRespaStoresValidatedLevelSchedule) {
    ATV::cuda::md::MD driver;
    EXPECT_EQ(driver.respa(), nullptr);
    driver.set_respa(ATV::md::Respa({4}));
    ASSERT_NE(driver.respa(), nullptr);
    EXPECT_EQ(driver.respa()->loop(0), 4);
    ATV::md::Respa invalid({4});
    invalid.set_level(ATV::md::RespaTerm::bond, 2)
        .set_level(ATV::md::RespaTerm::pair, 1);
    EXPECT_THROW(driver.set_respa(invalid), std::invalid_argument);
    EXPECT_EQ(driver.respa()->loop(0), 4);
}
