/// @file main.cpp
/// @brief One mesh, two weak forms, two solvers. A bar is pulled, u = F L / (E A),
///        and a bar is heated, ΔT = q L / k.

#include <cstdio>
#include <memory>
#include <utility>

#include "bar_mesh.h"
#include "static_problem.h"

using namespace fem_example;

int main() {
    const Bar bar{.length = 1, .width = 0.1, .along = 20, .across = 2};
    const std::pair<const char*, std::shared_ptr<const LinearSolver>>
        solvers[] = {
            {"conjugate gradient",
             std::make_shared<ConjugateGradient>(1e-12, 1000)},
            {"band Cholesky", std::make_shared<BandCholesky>()},
        };

    StaticProblem problem;
    for (const auto& [name, solver] : solvers) {
        problem.set_solver(solver);

        const auto& u = LinearElasticity::kUnknowns;
        ATV::cpu::Frame pulled = bar.mesh(u);
        for (int axis = 0; axis < 3; ++axis)
            bar.hold(pulled, u[axis], axis, 0);
        bar.load_end(pulled, u[0], 70e6); // [Pa]
        problem.set_weak_form(std::make_shared<LinearElasticity>(70e9, 0.33));
        problem.run(pulled);

        const auto& t = HeatConduction::kUnknowns[0];
        ATV::cpu::Frame heated = bar.mesh(HeatConduction::kUnknowns);
        bar.hold(heated, t, 0, 300);    // [K]
        bar.load_end(heated, t, 23700); // [W/m²]
        problem.set_weak_form(std::make_shared<HeatConduction>(237));
        problem.run(heated);

        const int end = pulled.block("nodes").rows() - 1;
        std::printf("%-20s elongation %.9f mm (exact 1), "
                    "end temperature %.7f K (exact 400)\n",
                    name, 1e3 * pulled.span(u[0].value)[end],
                    heated.span(t.value)[end]);
    }
}
