// Warm energy-only MC queries for a completed transfer graph.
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
struct Replay : cpu::Mover {
    std::string name() const override { return "score"; }
    std::vector<DefaultBinding> default_bindings() const override {
        return {make_binding(sampling::Phase::propose, 0)};
    }
    void launch(const cpu::LaunchContext& ctx) override {
        if (ctx.step < 0)
            return;
        auto& txn = *ctx.runtime.mc.proposal;
        txn.begin(cpu::mc::Transaction::Verb::Displace, ctx.frame, 1);
        txn.record_touch(ctx.frame, 0);
        txn.log_proposal_ratio = 0;
        double energy = 0;
        auto start = Clock::now();
        for (int i = 0; i < 20; ++i)
            energy += (*ctx.runtime.mc.evaluate_trial)();
        std::cout << "scores "
                  << std::chrono::duration<double>(Clock::now() - start).count()
                  << " " << energy / 20 << std::endl;
    }
};
} // namespace
int main() {
    std::cin.exceptions(std::ios::failbit);
    std::cout << std::setprecision(17);
    int n, m, a, runs;
    double length, k, r0, ka, theta;
    std::cin >> n >> m >> a >> length >> k >> r0 >> ka >> theta >> runs;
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
    mc.set_mover(Replay{});
    mc.build();
    for (int i = 0; i <= runs; ++i) {
        if (i) {
            int next;
            std::cin >> next;
        }
        mc.run(f, 1);
    }
    cpu::mc::MC chain(1., 191);
    chain.set_units("lj");
    chain.set_evaluator(cpu::BondHarmonic({k}, {r0}));
    chain.set_evaluator(cpu::AngleHarmonic({ka}, {theta}));
    chain.set_mover(cpu::mc::GeneralizedReptationMove(1.));
    chain.build();
    auto start = Clock::now();
    chain.run(f, 20);
    std::cout << "chain "
              << std::chrono::duration<double>(Clock::now() - start).count()
              << std::endl;
}
