// Replay a table of completed two-bead trials in MC's energy-only stage.
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>

#include "atomiverse/cpu/montecarlo/mc.h"
#include "atomiverse/cpu/montecarlo/transaction.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

using namespace ATV;
namespace {
struct Replay : cpu::Mover {
    std::array<std::array<double, 6>, 8> trials;
    std::array<double, 8> energies;
    double seconds = 0;
    std::string name() const override { return "trial_replay"; }
    std::vector<DefaultBinding> default_bindings() const override {
        return {make_binding(sampling::Phase::propose, 0)};
    }
    void launch(const cpu::LaunchContext& ctx) override {
        if (ctx.step < 0)
            return;
        auto& f = ctx.frame;
        auto& txn = *ctx.runtime.mc.proposal;
        txn.begin(cpu::mc::Transaction::Verb::Displace, f, 2);
        txn.record_touch(f, 1);
        txn.record_touch(f, 2);
        const auto start = std::chrono::steady_clock::now();
        for (std::size_t j = 0; j < trials.size(); ++j) {
            const auto saved = f.resolution_window();
            f.begin_resolution_window(cpu::kResolveBudgetPerLaunch);
            for (int i = 0; i < 2; ++i) {
                f.span(kAtom_x)[i + 1] = trials[j][3 * i];
                f.span(kAtom_y)[i + 1] = trials[j][3 * i + 1];
                f.span(kAtom_z)[i + 1] = trials[j][3 * i + 2];
            }
            f.end_resolution_window("trial replay");
            f.restore_resolution_window(saved);
            energies[j] = (*ctx.runtime.mc.evaluate_trial)();
        }
        seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()
                                                - start)
                      .count();
        txn.log_proposal_ratio = -std::numeric_limits<double>::infinity();
    }
};
} // namespace
int main() {
    int n, m;
    double length, k, r0, eps, sigma, cutoff;
    std::cin.exceptions(std::ios::failbit);
    std::cin >> n >> m >> length >> k >> r0 >> eps >> sigma >> cutoff;
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(length);
    for (int i = 0; i < n; ++i) {
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_mass)[i] = 1;
        std::cin >> f.span(kAtom_x)[i] >> f.span(kAtom_y)[i]
            >> f.span(kAtom_z)[i];
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, n);
    for (int i = 0; i < m; ++i) {
        int a, b;
        std::cin >> a >> b;
        f.add_bond(a, b, 0);
    }
    f.build_special_list();
    Replay replay;
    for (auto& trial : replay.trials)
        for (auto& x : trial)
            std::cin >> x;
    cpu::mc::MC mc(1., 191);
    mc.set_units("lj");
    mc.set_mover_ref(replay);
    mc.set_evaluator(cpu::BondHarmonic({k}, {r0}));
    mc.set_evaluator(
        cpu::PairLJCut(eps, sigma, cutoff).set_energy_shift(false));
    mc.set_neighbor(cpu::md::NeighborList<>(cutoff, 0.4, 1, 0, true));
    mc.build();
    for (int i = 0; i < 6; ++i) {
        if (i) {
            int next;
            std::cin >> next;
        }
        mc.run(f, 1);
        std::cout << std::setprecision(17) << "scores " << replay.seconds;
        for (double e : replay.energies)
            std::cout << ' ' << e;
        std::cout << std::endl;
    }
}
