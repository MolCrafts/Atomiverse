/// @file main.cpp
/// @brief A cantilever: clamped at one end, loaded sideways at the other. Beam
///        theory gives the deflection F L³ / (3 E I) + F L / (κ G A).

#include <cstdio>
#include <memory>
#include <utility>

#include "bar_mesh.h"
#include "static_problem.h"

using namespace fem_example;

int main() {
    // Beam theory ignores the sideways contraction that a clamp prevents, so
    // Poisson's ratio is zero here.
    constexpr double youngs = 70e9, poisson = 0; // [Pa]
    constexpr double length = 1, width = 0.1;    // [m]
    constexpr double force = 1000;               // [N]

    const double area = width * width, inertia = area * area / 12;
    const double shear = youngs / (2 * (1 + poisson));
    const double kappa = 10 * (1 + poisson) / (12 + 11 * poisson);
    const double beam =
        force * length * length * length / (3 * youngs * inertia)
        + force * length / (kappa * shear * area);
    std::printf("beam theory: %.4f mm\n\n", 1e3 * beam);

    const std::pair<const char*, std::shared_ptr<const Element>> elements[] = {
        {"linear", std::make_shared<LinearTetrahedron>()},
        {"quadratic", std::make_shared<QuadraticTetrahedron>()},
    };
    StaticProblem problem;
    problem.set_weak_form(std::make_shared<LinearElasticity>(youngs, poisson));
    problem.set_solver(std::make_shared<BandCholesky>());

    std::printf("%-10s %8s %8s %12s %8s\n", "element", "elements", "nodes",
                "deflection", "error");
    for (const auto& [name, element] : elements) {
        problem.set_element(element);
        for (const int across : {1, 2, 4}) {
            const Bar bar{length, width, 10 * across, across};
            const auto& u = LinearElasticity::kUnknowns;
            ATV::cpu::Frame frame = bar.mesh(*element, u);
            for (const Unknown& unknown : u)
                bar.hold(frame, unknown, 0, 0);
            bar.load_end(frame, *element, u[2], force / area);
            problem.run(frame);

            const int nodes = frame.block("nodes").rows();
            const double tip = frame.span(u[2].value)[nodes - 1];
            std::printf("%-10s %8d %8d %9.4f mm %+7.2f%%\n", name,
                        frame.block("elements").rows(), nodes, 1e3 * tip,
                        100 * (tip / beam - 1));
        }
    }
}
