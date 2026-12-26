#pragma once
#include "../harness/perf.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include <cmath>
namespace {
using namespace ATV;
using namespace atv_perf;
constexpr double kLjCutoff = 2.5, kLjSkin = 0.3;
const double kFccA = std::cbrt(4.0 / 0.8); // fcc at reduced density 0.8
constexpr double kFccBasis[4][3] = {
    {0, 0, 0}, {0, .5, .5}, {.5, 0, .5}, {.5, .5, 0}};

cpu::Frame lj_frame(int side) {
    const int n = 4 * side * side * side;
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(side * kFccA);
    for (int i = 0; i < n; ++i) {
        const int cell = i / 4, b = i % 4;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 1;
        f.span(kAtom_mass)[i] = 1.0;
        f.span(kAtom_x)[i] = (cell / (side * side) + kFccBasis[b][0] + 0.25
                              + 0.04 * std::sin(i * 1.7))
                             * kFccA;
        f.span(kAtom_y)[i] = ((cell / side) % side + kFccBasis[b][1] + 0.25
                              + 0.04 * std::sin(i * 2.3))
                             * kFccA;
        f.span(kAtom_z)[i] =
            (cell % side + kFccBasis[b][2] + 0.25 + 0.04 * std::sin(i * 3.1))
            * kFccA;
    }
    return f;
}

double lj_energy(cpu::Frame f) {
    cpu::Evaluate eval;
    eval.set_evaluator(cpu::PairLJCut{1.0, 1.0, kLjCutoff});
    eval.set_neighbor(cpu::md::NeighborList<>{kLjCutoff, kLjSkin, 1, 0, true});
    eval.build();
    eval.run(f);
    return f.meta.get(kEnergy);
}

template <class Gradient, class Criterion>
void measure_distance(auto& s, auto& opt) {
    const int side = s.size(23);
    if (side < 4 || side > 812)
        throw UsageError("Use an FCC side between 4 and 812");
    const BigInt steps = s.steps(10);
    auto initial = lj_frame(side);
    const int n = initial.nlocal();
    initial.clear_tag_index();
    initial.rebuild_tag_index(0, n);
    // Traverse successive cells along z, joining nearest FCC sites.
    const bool tree = s.variant() == "tree";
    const int length = tree ? 4 * side : 2;
    auto site = [tree](int i) {
        constexpr int order[]{0, 3, 2, 1};
        return tree ? i - i % 4 + order[i % 4] : i;
    };
    for (int i = 1; i < n; ++i)
        if (i % length)
            initial.add_bond(site(i - 1) + 1, site(i) + 1, 1);
    initial.build_special_list();
    const double distance = kFccA / std::sqrt(2.);
    opt.set_units("lj");
    opt.set_optimizer(Gradient({{1, distance}}, 0.002));
    opt.add_criterion(Criterion{1e-10});
    opt.build();
    s.instrument(opt);
    auto run = [&](cpu::Frame& f) {
        if (opt.run(f, steps) != steps)
            throw std::runtime_error("Distance run stopped before budget");
    };
    s.warmup([&] {
        auto f = initial;
        run(f);
    });
    std::vector<cpu::Frame> frames(s.repeats(), initial);
    size_t next = 0;
    s.measure(steps, "iteration", [&] { run(frames[next++]); });
    const auto& f = frames.back();
    const auto x = f.span(kAtom_x), y = f.span(kAtom_y), z = f.span(kAtom_z);
    double residual = 0;
    for (int k = 1; k < n; ++k) {
        if (!(k % length))
            continue;
        int i = site(k - 1), j = site(k);
        double dx = x[i] - x[j], dy = y[i] - y[j], dz = z[i] - z[j];
        f.box.min_image(dx, dy, dz);
        residual =
            std::max(residual, std::abs(std::hypot(dx, dy, dz) / distance - 1));
    }
    s.metric("atoms", n, "count");
    s.metric("constraints", n - n / length, "count");
    s.check_invariant("distance_residual", residual, 1e-12, "1",
                      "Maximum relative bond length error");
    s.check_cpu_twin("final_energy", f.meta.get(kEnergy), lj_energy(f), 1e-10,
                     1e-10, "epsilon", "Fresh Evaluate with rebuilt neighbors");
}

} // namespace
