#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/core/log.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/d3_zero.h"
#include "atomiverse/cpu/scf/dftd3.h"
#ifdef __CUDACC__
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/scf/d3_zero.cuh"
#include "atomiverse/cuda/scf/dftd3.cuh"
#endif
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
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
    const bool single =
        argc > 1 && std::string_view(argv[argc - 1]) == "single";
    if (single)
        --argc;
    const bool bj = argc > 1 && std::string_view(argv[1]) == "bj";
    if (bj ? (argc != 2 && argc != 8) : argc != 1)
        return 2;
    double cutoff = 32.0; // Round the default 60 Bohr up in Angstrom.
    constexpr double skin = 0.5, translation = 1.25;
#ifdef __CUDACC__
    namespace method = ATV::cuda::scf;
    cuda::Evaluate eval(true, false);
#else
    namespace method = ATV::cpu::scf;
    cpu::Evaluate eval;
#endif
    if (!bj)
        eval.set_evaluator(method::D3Zero{});
    else if (argc == 2)
        eval.set_evaluator(method::D3BJ{});
    else {
        std::array<double, 6> p;
        for (int i = 0; i < 6; ++i) {
            const std::string_view arg(argv[i + 2]);
            const auto end = arg.data() + arg.size();
            auto [ptr, ec] = std::from_chars(arg.data(), end, p[i]);
            if (ec != std::errc{} || ptr != end)
                return 2;
        }
        eval.set_evaluator(method::D3BJ{p[0], p[1], p[2], p[3], p[4], p[5]});
        cutoff = std::ceil(std::max(p[4], p[5]) * units::kBohrInAngstrom);
    }
#ifdef __CUDACC__
    eval.set_neighbor(cuda::NeighborList{cutoff, skin});
#endif
    auto extent = [&](auto key) {
        auto values = f.span(key);
        auto [lo, hi] = std::minmax_element(values.data(), values.data() + n);
        return 2 * (*hi - *lo) + 2 * (cutoff + skin + translation);
    };
    f.box = cpu::Box::orthorhombic(extent(kAtom_x), extent(kAtom_y),
                                   extent(kAtom_z));
    eval.set_units("metal");
    eval.enable_profiling(ProfileLevel::off);
    eval.build();
    std::cout << std::setprecision(17);
    for (int pass = 0; pass < (single ? 1 : 2); ++pass) {
        if (pass)
            for (int i = 0; i < n; ++i)
                f.span(kAtom_y)[i] += translation;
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
