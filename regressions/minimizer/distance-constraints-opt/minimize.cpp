// Public fixed-cell KKT replay. Pass any argument to perturb the targets.
#ifdef __CUDACC__
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
namespace backend = ATV::cuda;
#else
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/minimize/projected_gradient.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
namespace backend = ATV::cpu;
#endif
#include "atomiverse/core/fixed_atoms.h"
#include <cmath>
#include <cstdio>

using namespace ATV;
namespace {
bool close(double actual, double exact) {
    return std::abs(actual - exact)
           <= (exact == 0 ? 1e-10 : 1e-9 * std::abs(exact));
}
bool check(int n, double d, bool control, bool tilted = false) {
    cpu::Frame f(2 * n);
    f.box = cpu::Box::cubic(24);
    f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0,
                                      kColNone, kDynamicFieldId});
    const double pair[][3] = {{7.6, 7.5, 7.3}, {8.7, 9, 9}};
    const double chain[][3] = {{7.1, 6.5, 6.3}, {8.2, 8, 8.1}, {9.2, 10, 10}};
    const double u[] = {1. / 3, 2. / 3, 2. / 3};
    const ColKey<StorageReal> pos[] = {kAtom_x, kAtom_y, kAtom_z};
    const ColKey<AccReal> forces[] = {kAtom_fx, kAtom_fy, kAtom_fz};
    for (int i = 0; i < 2 * n; ++i) {
        f.span(kAtom_tag)[i] = 7 * i + 3;
        f.span(kAtom_mass)[i] = 12;
        f.span(kAtom_type)[i] = 0;
        f.span(minimizer::kAtomFixed)[i] = i >= n;
        for (int a = 0; a < 3; ++a) {
            double start = n == 2 ? pair[i % n][a] : chain[i % n][a];
            if (tilted)
                start = 8 + (a == 0 ? 2 * i - 1 : 0);
            f.span(pos[a])[i] =
                i < n ? start : 8 + 3 * (i - n - (n - 1) * 0.5) * u[a];
        }
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, 2 * n);
    for (int i = 0; i < n; ++i) {
        f.add_bond(7 * i + 3, 7 * (i + n) + 3, 0);
        if (i)
            f.add_bond(7 * (i - 1) + 3, 7 * i + 3, 1);
    }
    f.build_special_list();
    backend::minimizer::ProjectedGradient method(
        {{1, d + (control ? 0.01 : 0)}}, 0.5);
    backend::minimizer::Minimize driver;
    driver.set_units("metal");
    driver.set_optimizer_ref(method);
    driver.set_evaluator(backend::BondHarmonic{{0.5, 0}, {0, 0}});
    driver.add_criterion(backend::minimizer::DistanceConverged{1e-11});
    driver.build();
    const auto start = f;
    bool projection_ok = true;
    if (n == 2 && !tilted) {
        projection_ok = driver.run(f, 0) == 0 && !driver.converged();
        // Reference.applyConstraints, openmm.jsonl lines 2 and 6.
        const double projected[][3] = {
            {7.713478315427099, 7.654743157400591, 7.475375578387336},
            {8.5865216845729, 8.84525684259941, 8.824624421612665},
            {7.2769566308542, 7.059486314801183, 6.800751156774673},
            {9.0230433691458, 9.440513685198816, 9.499248843225327}};
        for (int i = 0; i < 2; ++i)
            for (int a = 0; a < 3; ++a) {
                double q = projected[i + (d == 2 ? 0 : 2)][a];
                projection_ok &=
                    close(f.span(pos[a])[i], q)
                    && close(f.span(forces[a])[i], f.span(pos[a])[i + n] - q);
            }
        projection_ok &=
            close(f.meta.get(kEnergy),
                  d == 2 ? 0.38121578700295405 : 0.40493157400591206);
        std::printf("initial d=%g E=%.17g %s\n", d, f.meta.get(kEnergy),
                    projection_ok ? "PASS" : "FAIL");
    }
    f = start;
    const auto steps = driver.run(f, tilted ? 0 : 500);
    if (tilted)
        projection_ok &= steps == 0 && !driver.converged();
    else if (!control) {
        if (steps < 1 || !driver.converged()
            || driver.stop_reason() != "distance_converged")
            return false;
        for (BigInt budget : {steps - 1, steps, BigInt{1} << 40}) {
            auto prefix = start;
            auto moves = driver.run(prefix, budget);
            bool terminal = budget >= steps;
            projection_ok &= moves == std::min(budget, steps)
                             && driver.converged() == terminal;
            std::printf("budget=%lld moves=%lld terminal=%d\n",
                        (long long)budget, (long long)moves,
                        driver.converged());
            if (!terminal)
                continue;
            projection_ok &=
                driver.stop_reason() == "distance_converged"
                && close(prefix.meta.get(kEnergy), f.meta.get(kEnergy));
            for (int k = 0; k < 6; ++k)
                projection_ok &=
                    close(prefix.meta.get(kStress)[k], f.meta.get(kStress)[k]);
            for (int i = 0; i < 2 * n; ++i)
                for (int a = 0; a < 3; ++a) {
                    projection_ok &=
                        close(prefix.span(pos[a])[i], f.span(pos[a])[i])
                        && close(prefix.span(forces[a])[i],
                                 f.span(forces[a])[i]);
                    for (auto key : {minimizer::kDistanceReaction,
                                     minimizer::kProjectedGradient})
                        projection_ok &=
                            close(prefix.span(key)(i, a), f.span(key)(i, a));
                }
        }
    }
    const double energy = f.meta.get(kEnergy);
    const double expected =
        tilted ? 2.25 : (n == 2 ? 0.25 : 1) * (3 - d) * (3 - d);
    bool ok = projection_ok && (tilted || driver.converged())
              && close(energy, expected);
    std::printf("n=%d d=%g steps=%lld E=%.17g\n", n, d, (long long)steps,
                energy);
    double residual = 0, max_grad = 0;
    for (int i = 0; i < 2 * n; ++i) {
        double t = i % n - (n - 1) * 0.5, q = 0, g2 = 0;
        for (int a = 0; a < 3; ++a) {
            double offset = tilted ? (a == 0 ? 2 * t : 0) : t * d * u[a];
            double force = 3 * t * u[a] - offset;
            double r = tilted ? (a == 0 ? -force : 0) : -force;
            double x = f.span(pos[a])[i], v = f.span(forces[a])[i],
                   reaction = f.span(minimizer::kDistanceReaction)(i, a),
                   gradient = f.span(minimizer::kProjectedGradient)(i, a);
            ok &= close(x, 8 + (i < n ? offset : 3 * t * u[a]))
                  && close(v, i < n ? force : -force)
                  && close(reaction, i < n ? r : 0)
                  && close(gradient, i < n ? -force - r : 0);
            if (i >= n)
                ok &= x == 8 + 3 * t * u[a];
            if (i > 0 && i < n) {
                double dx = x - f.span(pos[a])[i - 1];
                q += dx * dx;
            }
            g2 += gradient * gradient;
            std::printf("i=%d a=%d x=%.17g F=%.17g R=%.17g grad=%.17g\n", i, a,
                        x, v, reaction, gradient);
        }
        if (i > 0 && i < n)
            residual = std::max(residual, std::abs(std::sqrt(q) / d - 1));
        max_grad = std::max(max_grad, std::sqrt(g2));
    }
    ok &= residual <= 1e-12 && (tilted || max_grad <= 1e-10);
    int k = 0;
    for (auto [a, b] :
         {std::pair{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}}) {
        const double tilted_force[] = {0.5, -1, -1};
        double target = tilted
                            ? -2 * tilted_force[a] * tilted_force[b]
                                  + (a == 0 && b == 0 ? 1 : 0)
                            : -(n == 2 ? 0.5 : 2) * 3 * (3 - d) * u[a] * u[b];
        double w = f.meta.get(kStress)[k++];
        ok &= close(w, target);
        std::printf(" W=%.17g", w);
    }
    std::printf(" residual=%g max_grad=%g %s\n", residual, max_grad,
                ok ? "PASS" : "FAIL");
    return ok;
}
} // namespace
int main(int argc, char**) {
    bool control = argc > 1;
    bool ok = check(2, 2, control);
    ok &= check(2, 4, control);
    ok &= check(3, 2, control);
    ok &= check(2, 2, control, true);
    return ok ? 0 : 1;
}
