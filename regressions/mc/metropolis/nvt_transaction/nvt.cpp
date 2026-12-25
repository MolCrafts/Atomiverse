// Standalone public driver client. See REFERENCE.md for inputs and tolerances.
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>

#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/montecarlo/mc.h"
#include "atomiverse/cpu/montecarlo/translate_move.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

#ifdef NVT_CUDA
#include "atomiverse/cuda/montecarlo/mc.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include "replay_trace.cuh"
#endif

namespace {
using namespace ATV;
using cpu::mc::MC;
using Verb = cpu::mc::Transaction::Verb;

// LAMMPS 20250722: PE, forces by tag, xx yy zz xy xz yz.
using Pin = std::array<double, 13>;
constexpr Pin A{-0.9811964043045759,   -0.933541898537903, 0.4667709492689515,
                0.23338547463447576,   0.933541898537903,  -0.4667709492689515,
                -0.23338547463447576,  -0.933541898537903, -0.23338547463447568,
                -0.058346368658618974, 0.4667709492689515, 0.23338547463447576,
                -0.11669273731723784};
constexpr Pin B{
    -0.21811413559932,     -0.7356844290438856, 0.24522814301462856,
    0.12261407150731428,   0.7356844290438856,  -0.24522814301462856,
    -0.12261407150731428,  -1.1035266435658286, -0.12261407150731417,
    -0.030653517876828514, 0.3678422145219429,  0.18392110726097144,
    -0.061307035753657084};
constexpr Pin outside{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                      0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
constexpr double temperature = 0.5;
const double probability = std::exp((A[0] - B[0]) / temperature);

void require(bool ok, const char* what) {
    if (!ok)
        throw std::runtime_error(what);
}

void check(double value, double ref) {
    if (!(std::abs(value - ref) <= (ref == 0 ? 1e-12 : 1e-8 * std::abs(ref)))) {
        std::fprintf(stderr, "got %.17g, expected %.17g\n", value, ref);
        throw std::runtime_error("LAMMPS mismatch");
    }
}

void initialize(cpu::Frame& f) {
    f.box = cpu::Box::cubic(f.nlocal() == 2 ? 12 : 24);
    for (int i = 0; i < f.nlocal(); ++i) {
        const int cell = i / 2;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_x)[i] = 1.25 - i % 2 + 6 * (cell % 4);
        f.span(kAtom_y)[i] = 4 + 0.5 * (i % 2) + 6 * ((cell / 4) % 4);
        f.span(kAtom_z)[i] = 4 + 0.25 * (i % 2) + 6 * (cell / 16);
    }
}

void configure(auto& driver) {
    driver.set_units("lj");
    driver.set_neighbor(cpu::md::NeighborList<>{3, 0.3, 1, 0, true});
    driver.set_evaluator(cpu::PairLJCut{1, 1, 3});
    driver.build();
}

// Only the first dimer changes. Other copies are outside its interaction range.
void resolved(const MC& mc, const cpu::Frame& f, const Pin& first,
              const cpu::Frame* device = nullptr) {
    if (device)
        require(device->nlocal() == f.nlocal() && device->nghost() == 0,
                "device ownership");
    cpu::Frame expected(f.nlocal());
    initialize(expected);
    if (first == B) {
        expected.span(kAtom_x)[1] = f.nlocal() == 2 ? 11.75 : 23.75;
        expected.span(kAtom_image)(1, 0) = -1;
    } else if (first == outside) {
        expected.span(kAtom_x)[1] = 5;
    }
    for (int i = 0; i < f.nlocal(); ++i) {
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            require(f.span(key)[i] == expected.span(key)[i], "CPU position");
        for (int k = 0; k < 3; ++k)
            require(f.span(kAtom_image)(i, k)
                        == expected.span(kAtom_image)(i, k),
                    "CPU image");
        require(f.span(kAtom_tag)[i] == i + 1, "CPU tag order");
        if (device)
            require(device->span(kAtom_tag)[i] == i + 1, "CUDA tag order");
    }
    const int extra = f.nlocal() / 2 - 1;
    const double energy = first[0] + extra * A[0];
    check(mc.current_energy(), energy);
    check(f.meta.get(kEnergy), energy);
    check(f.meta.get(kEnergyPair), energy);
    cpu::Frame copy(f);
    cpu::Evaluate eval;
    configure(eval);
    eval.run(copy);
    check(copy.meta.get(kEnergy), energy);
    if (device) {
        auto same = [](double got, double ref) {
            require(std::abs(got - ref)
                        <= (ref == 0 ? 1e-12 : 1e-9 * std::abs(ref)),
                    "backend mismatch");
        };
        same(device->meta.get(kEnergy), mc.current_energy());
        same(device->meta.get(kEnergyPair), f.meta.get(kEnergyPair));
        for (int i = 0; i < f.nlocal(); ++i) {
            for (auto key : {kAtom_x, kAtom_y, kAtom_z})
                require(device->span(key)[i] == f.span(key)[i],
                        "backend position");
            for (int k = 0; k < 3; ++k)
                require(device->span(kAtom_image)(i, k)
                            == f.span(kAtom_image)(i, k),
                        "backend image");
            // Evaluate sorts its copy spatially. Both MC frames keep
            // the original dense tag order throughout the transaction.
            const auto tag = copy.span(kAtom_tag)[i];
            require(tag > 0 && tag <= device->nlocal(), "Evaluate tag");
            const auto row = static_cast<std::size_t>(tag - 1);
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                same(device->span(key)[row], copy.span(key)[i]);
        }
        for (int k = 0; k < 6; ++k)
            same(device->meta.get(kStress)[k], copy.meta.get(kStress)[k]);
    }
    for (int i = 0; i < copy.nlocal(); ++i) {
        const int atom = copy.span(kAtom_tag)[i] - 1;
        const auto& pin = atom < 2 ? first : A;
        const int k = 1 + 3 * (atom % 2);
        check(copy.span(kAtom_fx)[i], pin[k]);
        check(copy.span(kAtom_fy)[i], pin[k + 1]);
        check(copy.span(kAtom_fz)[i], pin[k + 2]);
    }
    for (int k = 0; k < 6; ++k)
        check(copy.meta.get(kStress)[k], first[7 + k] + extra * A[7 + k]);
}

struct Toggle final : cpu::Mover {
    bool empty = false;
    std::string name() const override { return "toggle"; }
    void launch(const cpu::LaunchContext& ctx) override {
        if (empty)
            return; // MC starts each trial with Verb::None.
        auto& f = ctx.frame;
        auto& tx = *ctx.runtime.mc.proposal;
        tx.begin(Verb::Displace, f);
        tx.log_proposal_ratio = 0;
        tx.record_touch(f, 1);
        double x = f.span(kAtom_x)[1];
        x += x == 0.25 ? -0.5 : 0.5;
        double y = f.span(kAtom_y)[1], z = f.span(kAtom_z)[1];
        f.box.wrap_into(x, y, z, f.span(kAtom_image).data() + 3);
        f.span(kAtom_x)[1] = x;
    }
};

#ifdef NVT_CUDA
using Trial = ATV::cuda::mc::internal::Trial;
struct Replay final : ATV::cuda::mc::TranslateMove {
    Replay() : TranslateMove(0.5) {}
    std::vector<Trial> steps;
    std::span<const Trial> trials() const override { return steps; }
};

void configure(ATV::cuda::mc::MC& driver) {
    driver.set_units("lj");
    driver.set_neighbor(ATV::cuda::NeighborList{3, 0.3});
    driver.set_evaluator(ATV::cuda::PairLJCut{1, 1, 3});
    driver.build();
}
#endif

struct Decisions final : cpu::Component {
    static constexpr int samples = 100000;
    std::mt19937_64 replay{99};
    bool at_b = false;
    bool empty = false;
#ifdef NVT_CUDA
    Replay proposals;
    std::vector<ReplayTrace::State> expected;
#endif
    double previous = 0;
    int uphill = 0, hits = 0, attempts = 0, accepts = 0;
    std::string name() const override { return "decisions"; }
    void launch(const cpu::LaunchContext& ctx) override {
        ++attempts;
        const double u = empty || at_b
                             ? 0
                             : std::uniform_real_distribution<double>{}(replay);
#ifdef NVT_CUDA
        proposals.steps.push_back(
            {empty ? -1 : 1, {at_b ? 0.5 : -0.5, 0, 0}, u});
#endif
        const bool before = at_b;
        if (!empty) {
            const bool commit = at_b || u < probability;
            if (!at_b && ++uphill <= samples)
                hits += commit;
            if (commit) {
                at_b = !at_b;
                ++accepts;
            }
        }
        const auto& f = ctx.frame;
        const double box = f.nlocal() == 2 ? 12 : 24;
        require(f.span(kAtom_x)[1] == (at_b ? box - 0.25 : 0.25)
                    && f.span(kAtom_y)[1] == 4.5 && f.span(kAtom_z)[1] == 4.25,
                "unresolved position");
        for (int axis = 0; axis < 3; ++axis)
            require(f.span(kAtom_image)(1, axis)
                        == (at_b && axis == 0 ? -1 : 0),
                    "unresolved image");
        const double energy = (at_b ? B : A)[0] + (f.nlocal() / 2 - 1) * A[0];
        const double delta = (at_b ? B : A)[0] - (before ? B : A)[0];
        check(f.meta.get(kEnergy) - previous, delta);
        previous = f.meta.get(kEnergy);
#ifdef NVT_CUDA
        expected.push_back({f.span(kAtom_x)[1], previous,
                            f.meta.get(kEnergyPair),
                            f.span(kAtom_image)(1, 0)});
#endif
        check(f.meta.get(kEnergy), energy);
        check(f.meta.get(kEnergyPair), energy);
    }
};

void crossings(int pairs) {
    cpu::Frame f(2 * pairs), far(2);
    initialize(f);
    initialize(far);
    far.span(kAtom_x)[1] = 5;
    Toggle mover;
    Decisions trace;
    if (pairs > 1) {
        // Start at B so a rejected uphill return must restore A, not the
        // bootstrap state. The first move exceeds half the neighbor skin.
        trace.at_b = true;
        f.span(kAtom_x)[1] = 23.75;
        f.span(kAtom_image)(1, 0) = -1;
    }
    // Score the two distinct candidates independently, before MC adds ghosts.
    std::array<double, 2> scores;
    for (int b = 0; b < 2; ++b) {
        cpu::Frame candidate(f);
        candidate.span(kAtom_x)[1] = b ? (pairs == 1 ? 11.75 : 23.75) : 0.25;
        candidate.span(kAtom_image)(1, 0) = -b;
        cpu::Evaluate eval;
        configure(eval);
        eval.run(candidate);
        scores[b] = candidate.meta.get(kEnergy);
    }
    check(scores[1] - scores[0], B[0] - A[0]);
    check(scores[0] - scores[1], A[0] - B[0]);
    std::mt19937_64 draws{99};
    MC mc;
    mc.set_outcome(cpu::Metropolis{temperature, draws});
    mc.on(sampling::Phase::propose).add_ref(mover);
    mc.on(sampling::Phase::end_of_step).add_ref(trace);
    configure(mc);
#ifdef NVT_CUDA
    // Copy both inputs before CPU scoring appends periodic ghosts.
    cpu::Frame g(f), distant(far);
    ReplayTrace reader;
    trace.expected.reserve(2 * Decisions::samples);
    trace.proposals.steps.reserve(2 * Decisions::samples);
    ATV::cuda::mc::MC gpu(temperature, 99);
    gpu.set_mover_ref(trace.proposals);
    gpu.on(sampling::Phase::end_of_step).add_ref(reader);
    configure(gpu);
#endif
    auto advance = [&](int count) {
        require(mc.run(f, count) == count, "incomplete run");
        require(mc.attempts() == trace.attempts && mc.accepts() == trace.accepts
                    && draws == trace.replay,
                "decision counts or stream");
        const cpu::Frame* device = nullptr;
#ifdef NVT_CUDA
        double prior = gpu.current_energy();
        double prior_x = g.span(kAtom_x)[1];
        reader.offset = gpu.attempts();
        reader.states.resize(count);
        require(gpu.run(g, count) == count && gpu.attempts() == mc.attempts()
                    && gpu.accepts() == mc.accepts(),
                "CUDA decisions");
        for (int i = 0; i < count; ++i) {
            const auto& actual = reader.states[i];
            const auto& ref = trace.expected[i];
            require(actual.x == ref.x && actual.image == ref.image,
                    "CUDA replay decision");
            require(std::abs(actual.energy - ref.energy)
                            <= 1e-9 * std::abs(ref.energy)
                        && std::abs(actual.pair - ref.pair)
                               <= 1e-9 * std::abs(ref.pair),
                    "CUDA replay energy");
            const double delta =
                ref.x == prior_x ? 0
                                 : (ref.x == 0.25 ? A[0] - B[0] : B[0] - A[0]);
            check(actual.energy - prior, delta);
            prior = actual.energy;
            prior_x = ref.x;
        }
        trace.expected.clear();
        trace.proposals.steps.clear();
        device = &g;
#endif
        resolved(mc, f, trace.at_b ? B : A, device);
    };
    advance(0);
    trace.previous = mc.current_energy();
    for (int i = 0; i < 32; ++i) {
        trace.empty = mover.empty = i == 3;
        advance(1);
        if (i == 1)
            require(mc.accepts() == (pairs == 1 ? 0 : 1),
                    "missing forced rejection");
    }
    require(mc.attempts(Verb::None) == 1 && mc.accepts(Verb::None) == 0
                && trace.hits > 0,
            "missing empty or uphill case");
    if (pairs == 1) {
        advance(2 * Decisions::samples - 32);
        const double rate = double(trace.hits) / Decisions::samples;
        require(trace.uphill >= Decisions::samples
                    && std::abs(rate - probability) <= std::sqrt(
                           std::log(4e6) / (2 * Decisions::samples)),
                "uphill frequency");
        std::printf("uphill %d/%d, expected %.12g\n", trace.hits,
                    Decisions::samples, probability);
    }
    require(mc.run(far, 0) == 0, "zero budget");
#ifdef NVT_CUDA
    reader.states.clear();
    gpu.run(distant, 0);
    resolved(mc, far, outside, &distant);
    std::printf("CUDA matched %lld attempts, %lld commits, %d dimers\n",
                static_cast<long long>(gpu.attempts()),
                static_cast<long long>(gpu.accepts()), pairs);
#else
    resolved(mc, far, outside);
#endif
}

struct RecordingMove final : cpu::Mover {
    cpu::mc::TranslateMove move{0.35};
    std::array<std::array<double, 4>, 64> trials{};
    std::string name() const override { return "record_translation"; }
    void launch(const cpu::LaunchContext& ctx) override {
        move.launch(ctx);
        const int i = ctx.runtime.mc.proposal->touched(0);
        trials.at(ctx.step) = {double(i), ctx.frame.span(kAtom_x)[i],
                               ctx.frame.span(kAtom_y)[i],
                               ctx.frame.span(kAtom_z)[i]};
    }
};

void translations() {
    cpu::Frame f(2), g(2);
    initialize(f);
    initialize(g);
    RecordingMove a, b;
    MC whole(temperature, 17), split(temperature, 17);
    whole.on(sampling::Phase::propose).add_ref(a);
    split.on(sampling::Phase::propose).add_ref(b);
    configure(whole);
    configure(split);
    whole.run(f, 64);
    split.run(g, 23);
    split.run(g, 41);
    require(a.trials == b.trials && whole.attempts() == 64
                && split.attempts() == 64 && whole.accepts() == split.accepts()
                && whole.accepts() > 0 && whole.accepts() < 64
                && whole.current_energy() == split.current_energy(),
            "split trajectory");
    for (int i = 0; i < 2; ++i) {
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            require(f.span(key)[i] == g.span(key)[i], "split position");
        for (int axis = 0; axis < 3; ++axis)
            require(f.span(kAtom_image)(i, axis)
                        == g.span(kAtom_image)(i, axis),
                    "split image");
    }
#ifdef NVT_CUDA
    cpu::Frame x(2), y(2);
    initialize(x);
    initialize(y);
    ATV::cuda::mc::MC first(temperature, 17), second(temperature, 17);
    for (auto* chain : {&first, &second}) {
        chain->set_mover(ATV::cuda::mc::TranslateMove{0.35});
        configure(*chain);
    }
    first.run(x, 64);
    second.run(y, 23);
    second.run(y, 41);
    require(first.accepts() == second.accepts()
                && first.attempts() == second.attempts()
                && first.current_energy() == second.current_energy(),
            "CUDA split trajectory");
    for (int i = 0; i < 2; ++i) {
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            require(x.span(key)[i] == y.span(key)[i], "CUDA split position");
        for (int k = 0; k < 3; ++k)
            require(x.span(kAtom_image)(i, k) == y.span(kAtom_image)(i, k),
                    "CUDA split image");
    }
    std::printf("CUDA translations %lld/64\n",
                static_cast<long long>(first.accepts()));
#endif
    std::printf("translations %lld/64\n", whole.accepts());
}
} // namespace

int main() {
    crossings(1);
    crossings(17);
    translations();
}
