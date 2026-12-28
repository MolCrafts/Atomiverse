#pragma once
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "cell_lj.h"
#include <cmath>
namespace atv_perf::minimize
{
using namespace ATV;
using namespace atv_perf;
inline double lj_energy(cpu::Frame f)
{
    cpu::Evaluate eval;
    eval.set_evaluator(cpu::PairLJCut{1.0, 1.0, kLjCutoff});
    eval.set_neighbor(cpu::md::NeighborList<>{kLjCutoff, kLjSkin, 1, 0, true});
    eval.build();
    eval.run(f);
    return f.meta.get(kEnergy);
}

template <class Gradient, class Criterion>
void measure_distance(auto& s, auto& opt)
{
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
    {
        if (i % length)
            initial.add_bond(site(i - 1) + 1, site(i) + 1, 1);
    }
    initial.build_special_list();
    const double distance = kFccA / std::numbers::sqrt2;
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
    const auto x = f.span(kAtom_x);
    const auto y = f.span(kAtom_y);
    const auto z = f.span(kAtom_z);
    double residual = 0;
    for (int k = 1; k < n; ++k)
    {
        if (!(k % length))
            continue;
        int i = site(k - 1);
        int j = site(k);
        double dx = x[i] - x[j];
        double dy = y[i] - y[j];
        double dz = z[i] - z[j];
        f.box.min_image(dx, dy, dz);
        residual = std::max(residual, std::abs(std::hypot(dx, dy, dz) / distance - 1));
    }
    s.metric("atoms", n, "count");
    const int groups = n / length;
    s.metric("constraints", n - groups, "count");
    s.check_invariant("distance_residual", residual, 1e-12, "1", "Maximum relative bond length error");
    s.check_cpu_twin("final_energy", f.meta.get(kEnergy), lj_energy(f), 1e-10, 1e-10, "epsilon",
                     "Fresh Evaluate with rebuilt neighbors");
}

} // namespace atv_perf::minimize
