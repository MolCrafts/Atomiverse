/// @file checks.cpp
/// @brief Exact solutions and refused inputs, for every solver.

#include <cmath>
#include <cstdio>
#include <functional>

#include "bar_mesh.h"
#include "static_problem.h"

using namespace fem_example;

namespace {

int failures = 0;

void report(bool passed, const std::string& what) {
    std::printf("%s  %s\n", passed ? "PASS" : "FAIL", what.c_str());
    failures += !passed;
}

using Solver = std::shared_ptr<const LinearSolver>;
constexpr Bar kBar{.length = 1, .width = 0.1, .along = 8, .across = 2};
constexpr double kYoungs = 70e9, kPoisson = 0.33, kTraction = 70e6;
constexpr const auto& kU = LinearElasticity::kUnknowns;
constexpr const auto& kT = HeatConduction::kUnknowns[0];

StaticProblem elasticity(const Solver& solver) {
    StaticProblem problem;
    problem.set_weak_form(
        std::make_shared<LinearElasticity>(kYoungs, kPoisson));
    problem.set_solver(solver);
    return problem;
}

/// Pulled bar whose root plane is held at `root` [m].
ATV::cpu::Frame pulled_bar(double root) {
    ATV::cpu::Frame frame = kBar.mesh(kU);
    for (int axis = 0; axis < 3; ++axis)
        kBar.hold(frame, kU[axis], axis, axis == 0 ? root : 0);
    kBar.load_end(frame, kU[0], kTraction);
    return frame;
}

/// Largest distance of an unknown from a field that is linear in position.
double error(const ATV::cpu::Frame& frame, const Unknown& unknown, int axis,
             double at_zero, double slope) {
    double largest = 0;
    for (int n = 0; n < frame.block("nodes").rows(); ++n)
        largest = std::max(largest,
                           std::abs(frame.span(unknown.value)[n] - at_zero
                                    - slope * frame.span(kPosition[axis])[n]));
    return largest;
}

void exact_solutions(const std::string& name, const Solver& solver) {
    const double strain = kTraction / kYoungs;
    for (const double root : {0.0, 5e-4}) {
        ATV::cpu::Frame frame = pulled_bar(root);
        const double residual = elasticity(solver).run(frame);
        const double worst =
            std::max({error(frame, kU[0], 0, root, strain),
                      error(frame, kU[1], 1, 0, -kPoisson * strain),
                      error(frame, kU[2], 2, 0, -kPoisson * strain)});
        report(worst < 1e-9 * strain && residual < 1e-10,
               name + ": pulled bar, root held at " + std::to_string(1e3 * root)
                   + " mm");
    }
    ATV::cpu::Frame frame = kBar.mesh(HeatConduction::kUnknowns);
    kBar.hold(frame, kT, 0, 300);
    kBar.load_end(frame, kT, 23700);
    StaticProblem problem;
    problem.set_weak_form(std::make_shared<HeatConduction>(237));
    problem.set_solver(solver);
    problem.run(frame);
    report(error(frame, kT, 0, 300, 100) < 1e-7, name + ": heated bar");
}

void refuses(const std::string& what, const std::string& reason,
             const Solver& solver,
             const std::function<void(ATV::cpu::Frame&)>& spoil) {
    ATV::cpu::Frame frame = pulled_bar(0);
    spoil(frame);
    std::string message = "no error";
    try {
        elasticity(solver).run(frame);
    } catch (const std::exception& e) {
        message = e.what();
    }
    report(message.find(reason) != std::string::npos, what + ": " + message);
}

} // namespace

int main() {
    const Solver cg = std::make_shared<ConjugateGradient>(1e-13, 2000);
    const Solver cholesky = std::make_shared<BandCholesky>();
    exact_solutions("conjugate gradient", cg);
    exact_solutions("band Cholesky", cholesky);

    refuses("inverted element", "element 40 has volume", cg, [](auto& frame) {
        const auto nodes = frame.span(kElementNodes);
        std::swap(nodes(40, 0), nodes(40, 1));
    });
    refuses("unknown node", "element 3 names node 9999", cg,
            [](auto& frame) { frame.span(kElementNodes)(3, 2) = 9999; });
    refuses("loose node", "node 81 belongs to no element", cg,
            [](auto& frame) { frame.block("nodes").set_rows(82); });
    refuses("nothing held along x", "no node holds 'ux'", cg, [](auto& frame) {
        for (int n = 0; n < frame.block("nodes").rows(); ++n)
            frame.span(kU[0].held)[n] = 0;
    });
    // A solver that returns numbers without solving the system.
    struct Broken final : LinearSolver {
        Vector solve(const SparseMatrix&, const Vector& f) const override {
            return f;
        }
    };
    refuses("wrong solution", "relative residual", std::make_shared<Broken>(),
            [](auto&) {});
    return failures == 0 ? 0 : 1;
}
