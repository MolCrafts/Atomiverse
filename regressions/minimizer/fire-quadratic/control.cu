/// Standalone CUDA regression for trace delivery and first-stop semantics.
#include "atomiverse/cuda/asynchronous/async_consumer.cuh"
#include "atomiverse/cuda/minimize/cg.cuh"
#include "atomiverse/cuda/minimize/lbfgs.cuh"
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/minimize/sd.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include <algorithm>
#include <iostream>
#include <stdexcept>

using namespace ATV;
namespace {
void require(bool valid, const char* message) {
    if (!valid)
        throw std::runtime_error(message);
}

constexpr int kN = 10;
constexpr double kEps = 0.0104; // [eV]
constexpr double kSigma = 3.4;  // [Å]
constexpr double kCutoff = 6.0; // [Å]
constexpr double kSkin = 0.3;   // [Å]
/// @brief Ten argon atoms on a compressed, slightly sheared 3.5 Å lattice:
///        far from the minimum, so every iteration moves the geometry.
cpu::Frame make_frame() {
    cpu::Frame frame(kN);
    for (int i = 0; i < kN; ++i) {
        frame.span(kAtom_x)[i] =
            8.0 + 3.5 * static_cast<double>(i % 5) + 0.05 * (i / 5);
        frame.span(kAtom_y)[i] = 10.0 + 3.5 * static_cast<double>(i / 5);
        frame.span(kAtom_z)[i] = 15.0 + 0.1 * static_cast<double>(i % 3);
        frame.span(kAtom_mass)[i] = 39.948;
        frame.span(kAtom_type)[i] = 18;
        frame.span(kAtom_atomic_number)[i] = 18;
        frame.span(kAtom_tag)[i] = static_cast<TagInt>(i + 1);
    }
    frame.box = cpu::Box::cubic(30.0);
    return frame;
}

__global__ void stop_after(BigInt completed, BigInt limit, const int* enabled,
                           Verdict* result) {
    if (*enabled)
        *result = completed >= limit ? Verdict::Stop : Verdict::Continue;
}

/// @brief Stop after `n` iterations (any LAMMPS stop condition but MAXITER).
class StopAfter : public cuda::Criterion {
  public:
    struct ProbeComplete {};
    bool inject_failure = false;
    explicit StopAfter(BigInt n) : n_(n) {}
    DevicePolicy device_policy() const override {
        return [this, limit = n_](const ConvergenceMetrics*, BigInt iteration,
                                  const int* enabled, Verdict* vote,
                                  void* stream) {
            // Inject a submission error after three complete transfers.
            if (inject_failure && iteration == 96)
                throw ProbeComplete{};
            require(iteration == submissions, "nonconsecutive submission");
            ++submissions;
            stop_after<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
                iteration + 1, limit, enabled, vote);
        };
    }
    mutable BigInt submissions = 0;
    std::string name() const override { return "stop_after"; }
    Verdict verdict(const cuda::LoopState& s) override {
        return s.iteration + 1 >= n_ ? Verdict::Stop : Verdict::Continue;
    }

  private:
    BigInt n_;
};

void check_trace(BigInt budget, BigInt limit, bool inject = false) {
    const BigInt moves = std::min(budget, limit);
    auto frame = make_frame();
    cuda::minimizer::Minimize min;
    cuda::minimizer::LBFGS optimizer{5, 0.01, 10};
    min.set_optimizer_ref(optimizer);
    min.set_neighbor(cuda::NeighborList{kCutoff, kSkin});
    min.set_evaluator(cuda::PairLJCut{kEps, kSigma, kCutoff});
    min.add_criterion(cuda::ForceConverged{0, 0, 0, 0, 0});
    StopAfter stop{limit};
    stop.inject_failure = inject;
    min.add_criterion_ref(stop);
    min.build();
    for (int repeat = 0; repeat < 2; ++repeat) {
        frame = make_frame();
        stop.submissions = 0;
        try {
            require(min.run(frame, budget) == moves, "move count");
            require(!inject, "missing injected failure");
        } catch (const StopAfter::ProbeComplete&) {
            require(inject && stop.submissions == 96, "injected failure");
            require(optimizer.trace().size() == 96, "trace before failure");
            require(optimizer.trace().back().step == 96, "last delivered step");
            break;
        }
        // The terminal callback can race admission of one more chunk.
        // Only the budget can truncate either chunk.
        const BigInt end = 32 * ((limit + 31) / 32);
        if (budget <= end)
            require(stop.submissions == budget, "incomplete budget tail");
        else
            require(stop.submissions == end
                        || stop.submissions == std::min(budget, end + 32),
                    "invalid chunk submission count");
        std::cout << "stop=" << limit << " budget=" << budget
                  << " submissions=" << stop.submissions << '\n';
        require(min.stop_reason() == (limit <= budget ? "stop_after" : ""),
                "min.stop_reason()");
        require(!min.converged(), "unexpected convergence");
        require(optimizer.trace().size() == static_cast<size_t>(moves),
                "optimizer.trace().size()");
        require(optimizer.trace().back().step == moves,
                "optimizer.trace().back().step");
        require(optimizer.trace().back().energy == frame.meta.get(kEnergy),
                "optimizer.trace().back().energy");
        require(optimizer.trace().back().max_force == optimizer.max_force(),
                "optimizer.trace().back().max_force");
    }
}

void check_precedence() {
    struct HostOverride final : cuda::ForceConverged {
        BigInt polls = 0;
        Verdict verdict(const cuda::LoopState& state) override {
            require(state.iteration == polls++, "state.iteration");
            return Verdict::Converged;
        }
    };
    for (bool host : {false, true}) {
        auto frame = make_frame();
        HostOverride derived;
        cuda::minimizer::Minimize min;
        min.set_optimizer(cuda::minimizer::LBFGS{5, 0.01, 10});
        min.set_neighbor(cuda::NeighborList{kCutoff, kSkin});
        min.set_evaluator(cuda::PairLJCut{kEps, kSigma, kCutoff});
        min.add_criterion(StopAfter{2});
        min.add_criterion(cuda::ForceConverged{1e9, 1e9, 1e9, 1e9, 1e9});
        if (host)
            min.add_criterion_ref(derived);
        min.build();
        require(min.run(frame, 8) == 2, "move count");
        require(derived.polls == (host ? 2 : 0), "derived.polls");
        require(min.stop_reason() == "stop_after", "min.stop_reason()");
        require(!min.converged(), "unexpected convergence");
    }
}

void check_capture(int cadence) {
    struct Probe final : cuda::AsyncObserver {
        std::vector<BigInt> steps;
        std::string name() const override { return "speculative"; }
        int every;
        int frequency() const override { return every; }
        CaptureColumns capture_columns() const override {
            CaptureColumns columns;
            columns.positions = columns.velocities = columns.tags = true;
            return columns;
        }
        void consume(const cuda::CaptureView& view) override {
            steps.push_back(view.step);
        }
    };
    Probe probe;
    probe.every = cadence;
    auto frame = make_frame();
    cuda::minimizer::Minimize min;
    if (cadence == 1)
        min.set_optimizer(cuda::minimizer::CG{0.001});
    else
        min.set_optimizer(cuda::minimizer::SteepestDescent{0.001});
    min.set_neighbor(cuda::NeighborList{kCutoff, kSkin});
    min.set_evaluator(cuda::PairLJCut{kEps, kSigma, kCutoff});
    min.add_criterion(cuda::ForceConverged{1e10, 1e10, 1e10, 1e10, 1e10});
    min.on(minimizer::Phase::end_of_step).add_ref(probe);
    min.build();
    require(min.run(frame, BigInt{1} << 40) == 2, "move count");
    const std::vector<BigInt> expected =
        cadence == 1 ? std::vector<BigInt>{0, 1, 2} : std::vector<BigInt>{0, 2};
    require(probe.steps == expected, "probe.steps");
}

} // namespace

int main() {
    constexpr BigInt wide = BigInt{1} << 40;
    constexpr BigInt budgets[] = {35, 67, 96, 99, 100, wide};
    for (BigInt budget : budgets) {
        for (BigInt limit : {31, 32, 33, 35, 63, 64, 65, 96, 99})
            if (limit <= budget)
                check_trace(budget, limit);
        // A continuing policy must submit every move, including partial tails.
        if (budget != wide)
            check_trace(budget, budget + 1);
    }
    check_trace(wide, 100, true);
    check_precedence();
    check_capture(1);
    check_capture(3);
    std::cout
        << "PASS resident trace, stop precedence and capture retirement\n";
}
