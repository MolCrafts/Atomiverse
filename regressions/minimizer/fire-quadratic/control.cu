/// Standalone CUDA regression for trace delivery and first-stop semantics.
#include "atomiverse/cuda/asynchronous/async_consumer.cuh"
#include "atomiverse/cuda/minimize/cg.cuh"
#include "atomiverse/cuda/minimize/lbfgs.cuh"
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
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
    bool probe_wide_budget = false;
    explicit StopAfter(BigInt n) : n_(n) {}
    DevicePolicy device_policy() const override {
        return [this, limit = n_](const ConvergenceMetrics*, BigInt iteration,
                                  const int* enabled, Verdict* vote,
                                  void* stream) {
            // Inject a submission error after three complete transfers.
            // This bounds the wide probe without inspecting a device vote.
            if (probe_wide_budget && iteration == 96)
                throw ProbeComplete{};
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

void check_trace(BigInt budget, bool probe = false) {
    for (BigInt limit : {31, 32, 33, 35}) {
        auto frame = make_frame();
        cuda::minimizer::Minimize min;
        cuda::minimizer::LBFGS optimizer{5, 0.01, 10};
        min.set_optimizer_ref(optimizer);
        min.set_neighbor(cuda::NeighborList{kCutoff, kSkin});
        min.set_evaluator(cuda::PairLJCut{kEps, kSigma, kCutoff});
        min.add_criterion(cuda::ForceConverged{0, 0, 0, 0, 0});
        StopAfter stop{limit};
        stop.probe_wide_budget = probe;
        min.add_criterion_ref(stop);
        min.build();
        for (int repeat = 0; repeat < 2; ++repeat) {
            frame = make_frame();
            stop.submissions = 0;
            try {
                require(min.run(frame, budget) == limit, "move count");
                require(!probe, "wide budget fell back to polling");
            } catch (const StopAfter::ProbeComplete&) {
                require(probe && stop.submissions == 96, "wide submissions");
                require(optimizer.trace().size() == static_cast<size_t>(limit),
                        "wide trace prefix");
                require(optimizer.trace().back().step == limit, "wide stop");
                break;
            }
            // A host poll at the old 32-move boundary would truncate submission.
            require(stop.submissions == budget, "stop.submissions");
            require(min.stop_reason() == "stop_after", "min.stop_reason()");
            require(!min.converged(), "unexpected convergence");
            require(optimizer.trace().size() == static_cast<size_t>(limit),
                    "optimizer.trace().size()");
            require(optimizer.trace().back().step == limit,
                    "optimizer.trace().back().step");
            require(optimizer.trace().back().energy == frame.meta.get(kEnergy),
                    "optimizer.trace().back().energy");
            require(optimizer.trace().back().max_force == optimizer.max_force(),
                    "optimizer.trace().back().max_force");
        }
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

void check_capture() {
    struct Probe final : cuda::AsyncObserver {
        std::vector<BigInt> steps;
        std::string name() const override { return "speculative"; }
        int frequency() const override { return 1; }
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
    auto frame = make_frame();
    cuda::minimizer::Minimize min;
    min.set_optimizer(cuda::minimizer::CG{0.001});
    min.set_neighbor(cuda::NeighborList{kCutoff, kSkin});
    min.set_evaluator(cuda::PairLJCut{kEps, kSigma, kCutoff});
    min.add_criterion(cuda::ForceConverged{1e10, 1e10, 1e10, 1e10, 1e10});
    min.on(minimizer::Phase::end_of_step).add_ref(probe);
    min.build();
    require(min.run(frame, 12) == 2, "move count");
    require(probe.steps == (std::vector<BigInt>{0, 1, 2}), "probe.steps");
}

} // namespace

int main(int argc, char** argv) {
    check_trace(96);
    check_trace(99);
    check_trace(BigInt{1} << 40, true);
    check_precedence();
    check_capture();
    if (argc == 2 && std::string(argv[1]) == "--wide")
        check_trace(BigInt{1} << 40);
    std::cout
        << "PASS resident trace, stop precedence and capture retirement\n";
}
