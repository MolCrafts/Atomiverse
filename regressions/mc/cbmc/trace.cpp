// Feed independently scored trial energies to the production mover. Print every coordinate
// before returning a score so the consumer can check the pool order.
#include <iomanip>
#include <iostream>
#include <random>

#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/montecarlo/polymer_moves.h"
#include "atomiverse/cpu/montecarlo/transaction.h"

using namespace ATV;
int main() {
    std::cin.exceptions(std::ios::failbit);
    std::cout << std::setprecision(17);
    double length, sigma, bias;
    int n, m, l, seed;
    std::cin >> length >> sigma >> bias >> seed >> n >> m >> l;
    cpu::Frame frame(n);
    frame.box = cpu::Box::cubic(length);
    for (int i = 0; i < n; ++i)
        std::cin >> frame.span(kAtom_tag)[i] >> frame.span(kAtom_x)[i]
            >> frame.span(kAtom_y)[i] >> frame.span(kAtom_z)[i];
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, n);
    for (int i = 0; i < m; ++i) {
        TagInt a, b;
        std::cin >> a >> b;
        frame.add_bond(a, b, 0);
    }
    std::vector<TagInt> path(l);
    for (auto& tag : path)
        std::cin >> tag;
    cpu::Context context;
    cpu::mc::Transaction txn;
    std::mt19937_64 rng(seed);
    context.mc.rng = &rng;
    context.mc.proposal = &txn;
    const std::function<AccReal()> score = [&]() {
        for (int i = 0; i < n; ++i)
            std::cout << frame.span(kAtom_x)[i] << ' ' << frame.span(kAtom_y)[i]
                      << ' ' << frame.span(kAtom_z)[i] << ' ';
        std::cout << '\n';
        double energy;
        std::cin >> energy;
        return energy;
    };
    context.mc.evaluate_trial = &score;
    cpu::LaunchContext launch{context, frame, 0, 0};
    if (l == 3)
        cpu::mc::CBMCMove({path}, 2, sigma, bias).launch(launch);
    else
        cpu::mc::ExtendedCBMCMove({path}, 2, sigma, bias).launch(launch);
    std::cout << txn.require_log_proposal_ratio() << '\n';
}
