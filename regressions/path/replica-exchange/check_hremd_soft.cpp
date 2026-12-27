// Standalone public-driver replay for a soft-core Lennard-Jones ladder.
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/path/hremd.h"
#include "atomiverse/cpu/potentials/pair_lj_soft.h"
#include <iostream>

using namespace ATV;

namespace {
void configure(auto& driver, double lambda) {
    cpu::PairLJSoft soft(0.0104, 3.4, 8.5);
    soft.lambda = lambda;
    driver.set_evaluator(std::move(soft));
    driver.set_neighbor(cpu::md::NeighborList<>{8.5, 0.3});
}
} // namespace

int main() {
    cpu::Frame f(2);
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_x)[i] = 4.0 * i;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
        f.span(kAtom_mass)[i] = 39.948;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_tag)[i] = i + 1;
    }
    f.box = cpu::Box::cubic(30.0);

    cpu::path::HRemd h({0., 1.}, 300., 1., 5, 3);
    h.set_program_builder(
        [](cpu::md::MD& md, double lambda, void*) { configure(md, lambda); });
    h.set_energy_fn([](const cpu::Frame& frame, double lambda, void*) {
        cpu::Frame copy = frame;
        cpu::Evaluate eval;
        configure(eval, lambda);
        eval.build();
        eval.run(copy);
        return copy.meta.get(kEnergy);
    });
    h.run(f, 4);
    std::cout << "attempts=" << h.exchange_attempts() << " atoms=" << f.nlocal()
              << '\n';
    return h.exchange_attempts() >= 2 && f.nlocal() == 2 ? 0 : 1;
}
