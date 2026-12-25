// Public FP64 client for the two reduced quadratics in REFERENCE.md.
#ifdef __CUDACC__
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/minimize/cg.cuh"
#include "atomiverse/cuda/minimize/lbfgs.cuh"
#include "atomiverse/cuda/minimize/sd.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
namespace backend = ATV::cuda;
#else
#include "atomiverse/cpu/minimize/cg.h"
#include "atomiverse/cpu/minimize/fire.h"
#include "atomiverse/cpu/minimize/lbfgs.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/minimize/sd.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
namespace backend = ATV::cpu;
#endif
#include "atomiverse/core/fixed_atoms.h"
#include <chrono>
#include <cmath>
#include <cstdio>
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
            f.span(kAtom_image)(i, d) = i + d;
        }
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, n);
    for (int i = 0; i < n - 1; ++i)
        f.add_bond(f.span(kAtom_tag)[i], f.span(kAtom_tag)[i + 1],
                   coupled ? 0 : i);
    f.build_special_list();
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
            if (fixed)
                ok &= image == i + d;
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
        ok &= check(cpu::minimizer::FIRE{}, coupled);
        ok &= check(cpu::minimizer::SteepestDescent{9.0}, coupled);
#endif
    }
#ifndef __CUDACC__
    ok &= check(cpu::minimizer::CG{}, false, true);
#endif
    return ok ? 0 : 1;
}
