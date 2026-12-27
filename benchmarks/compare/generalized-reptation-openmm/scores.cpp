// Time actual transfers and emit their edits after the timed region.
#include "atomiverse/cpu/montecarlo/mc.h"
#include "atomiverse/cpu/montecarlo/polymer_moves.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include <chrono>
#include <iomanip>
#include <iostream>
using namespace ATV;
using Clock = std::chrono::steady_clock;
namespace {
struct Trial {
    int donor, recipient;
    double x, y, z, energy;
};

struct Transfers : cpu::OutcomePolicy {
    std::vector<Trial> trials;
    Clock::time_point start, end;
    const char* name() const override { return "Transfers"; }
    void on_start(const cpu::LoopState&) override {
        trials.reserve(20);
        start = Clock::now();
    }
    Outcome after_stages(const cpu::LoopState& state) override {
        const auto& txn = *state.runtime.mc.proposal;
        if (!txn.connectivity_changed)
            throw std::runtime_error("Expected a terminal transfer");
        const auto& f = state.frame;
        const int d = txn.touched(0);
        trials.push_back({d, static_cast<int>(f.span(kAtom_special)(d, 0)),
                          f.span(kAtom_x)[d], f.span(kAtom_y)[d],
                          f.span(kAtom_z)[d], f.meta.get(kEnergy)});
        end = Clock::now();
        return Outcome::Commit;
    }
};
} // namespace
int main() {
    std::cin.exceptions(std::ios::failbit);
    std::cout << std::setprecision(17);
    int n, m, a;
    double length, k, r0, ka, theta;
    std::cin >> n >> m >> a >> length >> k >> r0 >> ka >> theta;
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(length);
    for (int i = 0; i < n; ++i) {
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_type)[i] = 0;
        std::cin >> f.span(kAtom_x)[i] >> f.span(kAtom_y)[i]
            >> f.span(kAtom_z)[i];
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, n);
    for (int i = 0; i < m; ++i) {
        int x, y;
        std::cin >> x >> y;
        f.add_bond(x, y, 0);
    }
    for (int i = 0; i < a; ++i) {
        int x, y, z;
        std::cin >> x >> y >> z;
        f.add_angle(x, y, z, 0);
    }
    f.build_special_list();
    cpu::mc::MC mc(1., 191);
    mc.set_units("lj");
    mc.set_evaluator(cpu::BondHarmonic({k}, {r0}));
    mc.set_evaluator(cpu::AngleHarmonic({ka}, {theta}));
    mc.set_mover(cpu::mc::GeneralizedReptationMove(1.));
    auto& transfers = mc.set_outcome(Transfers{});
    mc.build();
    mc.run(f, 20);
    std::cout << "scores "
              << std::chrono::duration<double>(transfers.end - transfers.start)
                     .count()
              << '\n';
    for (const auto& t : transfers.trials)
        std::cout << "trial " << t.donor << " " << t.recipient << " " << t.x
                  << " " << t.y << " " << t.z << " " << t.energy << '\n';
}
