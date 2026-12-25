// Public FP64 client for the quadratics in REFERENCE.md.
#ifdef __CUDACC__
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/minimize/cg.cuh"
#include "atomiverse/cuda/minimize/fire.cuh"
#include "atomiverse/cuda/minimize/lbfgs.cuh"
#include "atomiverse/cuda/minimize/sd.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
namespace backend = ATV::cuda;
#else
#include "atomiverse/cpu/minimize/cg.h"
#include "atomiverse/cpu/minimize/fire.h"
#include "atomiverse/cpu/minimize/lbfgs.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
namespace backend = ATV::cpu;
#endif
#include "atomiverse/core/fixed_atoms.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <string>

using namespace ATV;

template <class Optimizer>
bool check(Optimizer&& optimizer, bool coupled, bool periodic = false) {
    const int n = coupled ? 4 : 3;
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(16);
    const double shift = periodic ? 16 : 0;
    const TagInt tags[] = {17, 3, 9, 42};
    const double xyz[][3] = {
        {1, 2, 3}, {2.5, 2.5, 2.25}, {3.5, 3.25, 1.75}, {5, 4, 1}};
    const double single[] = {4.0625, 3.46875, 1.546875};
    const double delta[] = {4, 2, -2};
    const ColKey<StorageReal> pos[] = {kAtom_x, kAtom_y, kAtom_z};
    const ColKey<StorageReal> vel[] = {kAtom_vx, kAtom_vy, kAtom_vz};
    const ColKey<AccReal> force[] = {kAtom_fx, kAtom_fy, kAtom_fz};
    f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0,
                                      kColNone, kDynamicFieldId});
    for (int i = 0; i < n; ++i) {
        const int row = i == n - 1 ? 3 : i;
        f.span(kAtom_tag)[i] = tags[row];
        f.span(kAtom_mass)[i] = 12;
        f.span(kAtom_type)[i] = 0;
        f.span(minimizer::kAtomFixed)[i] = i == 0 || i == n - 1;
        for (int d = 0; d < 3; ++d) {
            f.span(pos[d])[i] =
                (!coupled && i == 1 ? single[d] : xyz[row][d]) + shift;
            f.span(vel[d])[i] = (3 * i + d + 1) * 0.125;
            f.span(kAtom_image)(i, d) = i + d;
        }
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, n);
    for (int i = 0; i < n - 1; ++i)
        f.add_bond(f.span(kAtom_tag)[i], f.span(kAtom_tag)[i + 1],
                   coupled ? 0 : i);
    f.build_special_list();
    const cpu::Frame input = f;
    backend::minimizer::Minimize opt;
    opt.set_optimizer_ref(optimizer);
    opt.set_evaluator(
        backend::BondHarmonic{{coupled ? 0.25 : 0.125, 0.375}, {0, 0}});
    opt.add_criterion(
        backend::ForceConverged{1e-10, 1e-10, 1e-10, 1e-10, 1e-12});
    opt.build();
    const auto start = std::chrono::steady_clock::now();
    const auto steps = opt.run(f, 1000);
    const std::chrono::duration<double> elapsed =
        std::chrono::steady_clock::now() - start;
    std::printf("t_s=%.9g\n", elapsed.count());
    const std::string reason = opt.stop_reason();
    const double energy = f.meta.get(kEnergy);
    std::printf(
        "%s coupled=%d periodic=%d steps=%lld converged=%d reason=%s E=%.17g\n",
        optimizer.name().c_str(), coupled, periodic, (long long)steps,
        opt.converged(), reason.c_str(), energy);
    const double target = coupled ? 2 : 2.25;
    bool ok = opt.converged()
              && reason.find("force_converged") != std::string::npos
              && std::abs(energy - target) <= 1e-9 * target;
    const double scale = coupled ? 1. / 6 : 3. / 16;
    for (int i = 0; i < n; ++i) {
        const bool fixed = i == 0 || i == n - 1;
        const auto tag = f.span(kAtom_tag)[i];
        ok &= tag == tags[i == n - 1 ? 3 : i];
        std::printf("tag=%lld", (long long)tag);
        for (int d = 0; d < 3; ++d) {
            const double x = f.span(pos[d])[i], v = f.span(force[d])[i];
            const double fraction = coupled ? i / 3. : (i == 1 ? 0.75 : i / 2.);
            const double expected = xyz[0][d] + fraction * delta[d] + shift;
            const double reaction = (i == 0       ? 1
                                     : i == n - 1 ? -1
                                                  : 0)
                                    * scale * delta[d];
            ok &= std::abs(x - expected) <= (fixed ? 0 : 1e-9);
            ok &= std::abs(v - reaction)
                  <= 1e-9 * (fixed ? std::abs(reaction) : 1);
            const auto image = f.span(kAtom_image)(i, d);
            ok &= f.span(vel[d])[i] == input.span(vel[d])[i];
            if (fixed) {
                ok &= x == input.span(pos[d])[i];
                ok &= image == input.span(kAtom_image)(i, d);
            }
            std::printf(" x%d=%.17g f%d=%.17g image=%d", d, x, d, v,
                        int(image));
        }
        std::puts("");
    }
    int k = 0;
    for (auto [a, b] :
         {std::pair{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}}) {
        const double w = f.meta.get(kStress)[k++];
        const double expected = -scale * delta[a] * delta[b];
        std::printf(" W=%.17g", w);
        ok &= std::abs(w - expected) <= 1e-9 * std::abs(expected);
    }
    std::puts(ok ? " PASS" : " FAIL");
    return ok;
}

// Signed spring separations come from pin_fire.py. A negative mask omits
// the column, otherwise bit i fixes row i.
template <class Optimizer>
bool checkpoint(Optimizer&& optimizer, int mask, int budget,
                std::initializer_list<double> separations, double initial = 2) {
    const int n = 2 * separations.size();
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(32);
    const ColKey<StorageReal> pos[] = {kAtom_x, kAtom_y, kAtom_z};
    const ColKey<StorageReal> vel[] = {kAtom_vx, kAtom_vy, kAtom_vz};
    const ColKey<AccReal> force[] = {kAtom_fx, kAtom_fy, kAtom_fz};
    if (mask >= 0)
        f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0,
                                          kColNone, kDynamicFieldId});
    for (int i = 0; i < n; ++i) {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 0;
        f.span(kAtom_mass)[i] = 12;
        if (mask >= 0)
            f.span(minimizer::kAtomFixed)[i] = (mask >> i) & 1;
        f.span(kAtom_x)[i] = 8 + initial * (i % 2);
        f.span(kAtom_y)[i] = 8 + 4 * (i / 2);
        f.span(kAtom_z)[i] = 8;
        for (int d = 0; d < 3; ++d) {
            f.span(vel[d])[i] = (3 * i + d + 1) * 0.125;
            f.span(kAtom_image)(i, d) = i + d + 1;
        }
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, n);
    for (int i = 0; i < n; i += 2)
        f.add_bond(i + 1, i + 2, i / 2);
    f.build_special_list();
    const cpu::Frame input = f;
    backend::minimizer::Minimize opt;
    opt.set_optimizer_ref(optimizer);
    opt.set_evaluator(backend::BondHarmonic{{0.5, 1}, {0, 0}});
    opt.add_criterion(backend::ForceConverged{});
    opt.build();
    const auto steps = opt.run(f, budget);
    const bool all_fixed = mask == (1 << n) - 1;
    bool ok = all_fixed
                  ? opt.converged() && opt.stop_reason() == "force_converged"
                  : !opt.converged() && steps == budget;
    std::printf("%s mask=%d steps=%lld E=%.17g\n", optimizer.name().c_str(),
                mask, (long long)steps, f.meta.get(kEnergy));
    double energy = 0;
    int i = 0;
    for (double q : separations) {
        const double reaction = (1 + i / 2) * q;
        energy += 0.5 * q * reaction;
        const double left = mask > 0 ? 8 : 8 + (initial - q) / 2;
        for (int sign : {1, -1}) {
            const bool fixed = mask > 0 && (mask & (1 << i));
            const double xyz[] = {sign == 1 ? left : left + q, 8. + 4 * (i / 2),
                                  8};
            ok &= f.span(kAtom_tag)[i] == i + 1;
            for (int d = 0; d < 3; ++d) {
                const double x = f.span(pos[d])[i];
                const double expected = d == 0 ? sign * reaction : 0;
                const double actual = f.span(force[d])[i];
                ok &= fixed ? x == input.span(pos[d])[i]
                            : std::abs(x - xyz[d]) <= 1e-9;
                ok &= std::abs(actual - expected)
                      <= 1e-9 * (expected == 0 ? 1 : std::abs(expected));
                ok &= f.span(vel[d])[i] == input.span(vel[d])[i];
                ok &=
                    f.span(kAtom_image)(i, d) == input.span(kAtom_image)(i, d);
                std::printf(" row=%d d=%d x=%.17g F=%.17g image=%d\n", i, d, x,
                            actual, int(f.span(kAtom_image)(i, d)));
            }
            ++i;
        }
    }
    ok &= std::abs(f.meta.get(kEnergy) - energy) <= 1e-9 * energy;
    for (int k = 0; k < 6; ++k) {
        const double w = f.meta.get(kStress)[k];
        ok &= std::abs(w + (k == 0 ? 2 * energy : 0))
              <= 1e-9 * (k == 0 ? 2 * energy : 1);
        std::printf(" W=%.17g", w);
    }
    std::puts(ok ? " PASS" : " FAIL");
    return ok;
}

int main() {
    bool ok = true;
    for (bool coupled : {false, true}) {
#ifdef __CUDACC__
        ok &= check(backend::minimizer::CG{0.75}, coupled);
        ok &= check(backend::minimizer::LBFGS{5, 1.0}, coupled);
        ok &= check(backend::minimizer::SteepestDescent{9.0}, coupled);
#else
        ok &= check(cpu::minimizer::CG{}, coupled);
        ok &= check(cpu::minimizer::LBFGS{}, coupled);
#endif
        ok &= check(backend::minimizer::FIRE{}, coupled);
    }
#ifndef __CUDACC__
    ok &= check(cpu::minimizer::CG{}, false, true);
    ok &= checkpoint(backend::minimizer::CG{}, 3, 10, {2});
    ok &= checkpoint(backend::minimizer::LBFGS{}, 3, 10, {2});
    // Fresh fixed-step CG has beta=0, matching a reduced-unit SD move.
    for (double initial : {2., 0.5}) {
        cpu::minimizer::CG cg(0.75);
        cg.line_search(cpu::minimizer::LineSearchMode::Fixed);
        ok &= checkpoint(cg, 1, 1, {initial / 4}, initial);
    }
#endif
    backend::minimizer::FIRE fire;
    fire.dt0 = fire.dt_max = 0.5;
    fire.alpha0 = 0.5;
    fire.max_step = 0;
    ok &= checkpoint(fire, 1, 1, {1.5});
    ok &= checkpoint(fire, 1, 2, {0.625});
    ok &= checkpoint(fire, 5, 2, {0.5395898033750315, -0.44721359549995787});
    ok &= checkpoint(fire, 3, 10, {2});
#ifdef __CUDACC__
    ok &= fire.max_force() == 0;
#else
    ok &= !fire.trace().empty();
    for (const auto& rec : fire.trace())
        ok &= rec.max_force == 0 && rec.rms_force == 0
              && rec.max_displacement == 0 && rec.rms_displacement == 0;
#endif
    for (int mask : {-1, 0}) {
        ok &= checkpoint(fire, mask, 1, {1});
        ok &= checkpoint(fire, mask, 2, {-0.5});
    }
    return ok ? 0 : 1;
}
