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
void resolved(const MC& mc, const cpu::Frame& f, const Pin& first) {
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

struct Decisions final : cpu::Component {
    static constexpr int samples = 100000;
    std::mt19937_64 replay{99};
    bool at_b = false;
    bool empty = false;
    int uphill = 0, hits = 0, attempts = 0, accepts = 0;
    std::string name() const override { return "decisions"; }
    void launch(const cpu::LaunchContext& ctx) override {
        ++attempts;
        if (!empty) {
            const bool commit =
                at_b
                || std::uniform_real_distribution<double>{}(replay)
                       < probability;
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
    std::mt19937_64 draws{99};
    MC mc;
    mc.set_outcome(cpu::Metropolis{temperature, draws});
    mc.on(sampling::Phase::propose).add_ref(mover);
    mc.on(sampling::Phase::end_of_step).add_ref(trace);
    configure(mc);
    auto advance = [&](int count) {
        require(mc.run(f, count) == count, "incomplete run");
        require(mc.attempts() == trace.attempts && mc.accepts() == trace.accepts
                    && draws == trace.replay,
                "decision counts or stream");
        resolved(mc, f, trace.at_b ? B : A);
    };
    advance(0);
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
    resolved(mc, far, outside);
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
    std::printf("translations %lld/64\n", whole.accepts());
}
} // namespace

int main() {
    crossings(1);
    crossings(17);
    translations();
}
