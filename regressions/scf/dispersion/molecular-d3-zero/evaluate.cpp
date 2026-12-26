#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/d3_zero.h"
#include "atomiverse/cpu/scf/dftd3.h"
#ifdef __CUDACC__
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/scf/d3_zero.cuh"
#endif
#include <iomanip>
#include <iostream>
#include <string_view>

// One geometry on stdin: N followed by N rows of Z x y z (Angstrom).
int main(int argc, char** argv) {
    using namespace ATV;
    log_init({.console = false});
    int n;
    if (!(std::cin >> n) || n <= 0)
        return 2;
    cpu::Frame f(n);
    f.box = cpu::Box::cubic(100);
    for (int i = 0; i < n; ++i) {
        int z;
        double x, y, zz;
        if (!(std::cin >> z >> x >> y >> zz))
            return 2;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_atomic_number)[i] = z;
        f.span(kAtom_x)[i] = x;
        f.span(kAtom_y)[i] = y;
        f.span(kAtom_z)[i] = zz;
    }
#ifdef __CUDACC__
    cuda::Evaluate eval(true, false);
    eval.set_neighbor(cuda::NeighborList{32, 0.5});
    eval.set_evaluator(cuda::scf::D3Zero{});
#else
    cpu::Evaluate eval;
#endif
    eval.set_units("metal");
    eval.enable_profiling(ProfileLevel::off);
    const bool single = argc == 2 && std::string_view(argv[1]) == "single";
#ifdef __CUDACC__
    if (argc != 1 && !single)
        return 2;
#else
    if (argc == 2 && std::string_view(argv[1]) == "bj")
        eval.set_evaluator(cpu::scf::D3BJ{});
    else if (argc == 1 || single)
        eval.set_evaluator(cpu::scf::D3Zero{});
    else
        return 2;
#endif
    eval.build();
    std::cout << std::setprecision(17);
    for (int pass = 0; pass < (single ? 1 : 2); ++pass) {
        if (pass)
            for (int i = 0; i < n; ++i)
                f.span(kAtom_y)[i] += 1.25;
        eval.run(f);
        std::cout << '[' << f.meta.get(kEnergy) * units::kEvInHartree;
        for (int i = 0; i < n; ++i)
            for (auto k : {kAtom_fx, kAtom_fy, kAtom_fz})
                std::cout << ','
                          << f.span(k)[i]
                                 * units::kEvPerAngstromInHartreePerBohr;
        std::cout << "]\n";
    }
}
