/// @file checks.h
/// @brief Exact solutions and refused inputs, for every element, weak
///        form and linear solver.

#pragma once

#include <cmath>
#include <cstdio>
#include <functional>
#include <utility>

#include "bar.h"
#include "static_problem.h"

namespace fem_example::checks {

inline int failures = 0;

inline void report(bool passed, const std::string& what) {
    std::printf("%s  %s\n", passed ? "PASS" : "FAIL", what.c_str());
    failures += !passed;
}

using ElementPtr = std::shared_ptr<const Element>;
using LinearSolverPtr = std::shared_ptr<const LinearSolver>;
constexpr Bar kBar{.length = 1, .width = 0.1, .along = 8, .across = 2};
constexpr double kYoungs = 70e9, kPoisson = 0.33, kTraction = 70e6;
constexpr const auto& kDisplacement = Elasticity::kUnknowns;
constexpr const auto& kTemperature = Conduction::kUnknowns;

inline StaticProblem elasticity(const ElementPtr& element,
                                const LinearSolverPtr& linear_solver) {
    StaticProblem problem;
    problem.set_element(element);
    problem.set_weak_form(std::make_shared<Elasticity>(kYoungs, kPoisson));
    problem.set_linear_solver(linear_solver);
    return problem;
}

/// Pulled bar whose root plane is held at `root` [m].
inline ATV::cpu::Frame pulled_bar(const Element& element, double root) {
    ATV::cpu::Frame frame = kBar.mesh(element, kDisplacement);
    for (int axis = 0; axis < 3; ++axis)
        kBar.hold(frame, kDisplacement[axis], axis, axis == 0 ? root : 0);
    kBar.load(frame, element, kDisplacement[0], kTraction);
    return frame;
}

/// Largest distance of an unknown from a field that is linear in position.
inline double error(const ATV::cpu::Frame& frame, const Unknown& unknown,
                    int axis, double at_zero, double slope) {
    double largest = 0;
    for (int n = 0; n < frame.block("nodes").rows(); ++n)
        largest = std::max(
            largest, std::abs(frame.span(unknown.value)[n] - at_zero
                              - slope * frame.span(kNodePosition[axis])[n]));
    return largest;
}

inline void exact_solutions(const std::string& name, const ElementPtr& element,
                            const LinearSolverPtr& linear_solver) {
    const double strain = kTraction / kYoungs;
    for (const double root : {0.0, 5e-4}) {
        ATV::cpu::Frame frame = pulled_bar(*element, root);
        const double residual = elasticity(element, linear_solver).run(frame);
        const double worst = std::max(
            {error(frame, kDisplacement[0], 0, root, strain),
             error(frame, kDisplacement[1], 1, 0, -kPoisson * strain),
             error(frame, kDisplacement[2], 2, 0, -kPoisson * strain)});
        report(worst < 1e-9 * strain && residual < 1e-10,
               name + ": pulled bar, root held at " + std::to_string(1e3 * root)
                   + " mm");
    }
    ATV::cpu::Frame frame = kBar.mesh(*element, kTemperature);
    kBar.hold(frame, kTemperature[0], 0, 300);
    kBar.load(frame, *element, kTemperature[0], 23700);
    StaticProblem problem;
    problem.set_element(element);
    problem.set_weak_form(std::make_shared<Conduction>(237));
    problem.set_linear_solver(linear_solver);
    problem.run(frame);
    report(error(frame, kTemperature[0], 0, 300, 100) < 1e-7,
           name + ": heated bar");
}

/// Move the inner corners off the regular grid, where even linear elements
/// happen to be exact at the nodes for a quadratic field. Edges stay straight.
inline void distort(ATV::cpu::Frame& frame, const Element& element) {
    const auto moved = [](Vec p) {
        const double bubble = 64 * p[0] * (kBar.length - p[0]) * p[1]
                              * (kBar.width - p[1]) * p[2] * (kBar.width - p[2])
                              / std::pow(kBar.length * kBar.area(), 2);
        return Vec{p[0] + 0.02 * bubble * std::sin(20 * p[0]),
                   p[1] + 0.01 * bubble, p[2] - 0.008 * bubble}; // [m]
    };
    const auto nodes = frame.span(kElementNodes);
    const ATV::cpu::Frame regular = frame;
    for (int e = 0; e < frame.block("elements").rows(); ++e) {
        std::array<Vec, 4> corner;
        for (int c = 0; c < 4; ++c) {
            for (int d = 0; d < 3; ++d)
                corner[c][d] = regular.span(kNodePosition[d])[nodes(e, c)];
            corner[c] = moved(corner[c]);
        }
        for (int a = 0; a < nodes.cols(); ++a) {
            const Vec& at = element.nodes()[a];
            for (int d = 0; d < 3; ++d)
                frame.span(kNodePosition[d])[nodes(e, a)] =
                    (1 - at[0] - at[1] - at[2]) * corner[0][d]
                    + at[0] * corner[1][d] + at[1] * corner[2][d]
                    + at[2] * corner[3][d];
        }
    }
}

/// Pure bending to radius R = 100 m, a displacement quadratic in position. The
/// surface is held at the exact field and the inside is solved for.
/// @return Largest error of an inner node, relative to the largest deflection.
inline double bending_error(const ElementPtr& element,
                            const LinearSolverPtr& linear_solver) {
    const auto exact = [](const Vec& p) {
        const auto [x, y, z] = p;
        return Vec{x * z / 100, -kPoisson * y * z / 100,
                   -(x * x + kPoisson * (z * z - y * y)) / 200};
    };
    ATV::cpu::Frame frame = kBar.mesh(*element, kDisplacement);
    distort(frame, *element);
    const int nodes = frame.block("nodes").rows();
    const auto position = [&](int n) {
        return Vec{frame.span(kNodePosition[0])[n],
                   frame.span(kNodePosition[1])[n],
                   frame.span(kNodePosition[2])[n]};
    };
    for (int n = 0; n < nodes; ++n) {
        const Vec p = position(n), u = exact(p);
        const bool surface = p[0] == 0 || p[0] == kBar.length || p[1] == 0
                             || p[1] == kBar.width || p[2] == 0
                             || p[2] == kBar.width;
        for (int d = 0; surface && d < 3; ++d) {
            frame.span(kDisplacement[d].held)[n] = 1;
            frame.span(kDisplacement[d].value)[n] = u[d];
        }
    }
    elasticity(element, linear_solver).run(frame);
    double largest = 0;
    for (int n = 0; n < nodes; ++n)
        for (int d = 0; d < 3; ++d)
            largest =
                std::max(largest, std::abs(frame.span(kDisplacement[d].value)[n]
                                           - exact(position(n))[d]));
    return largest * 200;
}

inline void refuses(const std::string& what, const std::string& reason,
                    const LinearSolverPtr& linear_solver,
                    const std::function<void(ATV::cpu::Frame&)>& spoil) {
    ATV::cpu::Frame frame = pulled_bar(LinearTetrahedron{}, 0);
    spoil(frame);
    std::string message = "no error";
    try {
        elasticity(std::make_shared<LinearTetrahedron>(), linear_solver)
            .run(frame);
    } catch (const std::exception& e) {
        message = e.what();
    }
    report(message.find(reason) != std::string::npos, what + ": " + message);
}

/// @return Process exit code.
inline int run() {
    const LinearSolverPtr cg = std::make_shared<ConjugateGradient>(1e-13, 2000);
    const LinearSolverPtr cholesky = std::make_shared<BandCholesky>();
    const ElementPtr linear = std::make_shared<LinearTetrahedron>();
    const ElementPtr quadratic = std::make_shared<QuadraticTetrahedron>();
    for (const auto& [name, element] :
         {std::pair{"linear", linear}, std::pair{"quadratic", quadratic}}) {
        exact_solutions(std::string(name) + ", conjugate gradient", element,
                        cg);
        exact_solutions(std::string(name) + ", band Cholesky", element,
                        cholesky);
    }
    report(bending_error(quadratic, cholesky) < 1e-10,
           "quadratic: pure bending is exact");
    // The same test tells a linear element apart, so it can fail.
    report(bending_error(linear, cholesky) > 1e-5,
           "linear: pure bending is not exact");

    refuses("inverted element", "element 40 is flat or inverted", cg,
            [](auto& frame) {
                const auto nodes = frame.span(kElementNodes);
                std::swap(nodes(40, 0), nodes(40, 1));
            });
    refuses("unknown node", "element 3 names node 9999", cg,
            [](auto& frame) { frame.span(kElementNodes)(3, 2) = 9999; });
    refuses("mesh of other elements", "10 nodes per element", cg,
            [](auto& frame) {
                frame = kBar.mesh(QuadraticTetrahedron{}, kDisplacement);
                for (int axis = 0; axis < 3; ++axis)
                    kBar.hold(frame, kDisplacement[axis], axis, 0);
            });
    refuses("loose node", "node 81 belongs to no element", cg,
            [](auto& frame) { frame.block("nodes").set_rows(82); });
    refuses("nothing held along x", "no node holds 'ux'", cg, [](auto& frame) {
        for (int n = 0; n < frame.block("nodes").rows(); ++n)
            frame.span(kDisplacement[0].held)[n] = 0;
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

} // namespace fem_example::checks
