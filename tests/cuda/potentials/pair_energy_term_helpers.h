/// @file tests/cuda/potentials/pair_energy_term_helpers.h
/// @brief Pair and reciprocal styles for the per-term energy check of
///        energy_term_helpers.h, driven through Evaluate on both backends on
///        a charged two-type lattice. Reciprocal-space self/mesh/background
///        and LJ tail energies count as pair energy, as on CPU.
#pragma once

#include <cmath>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/lj_type_coeff.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "cuda/potentials/energy_term_helpers.h"

namespace atv_test::potentials
{

inline constexpr double kPairBox = 12.0;
inline constexpr double kCut = 5.0;
inline constexpr double kSkin = 0.5;
inline constexpr double kAlpha = 0.32;

/// 64 atoms on a jittered 4×4×4 lattice (spacing 3 Å), two LJ types,
/// alternating ±0.4 e (neutral).
inline ATV::cpu::Frame lattice_frame()
{
    using namespace ATV;
    constexpr int side = 4;
    constexpr int n = side * side * side;
    cpu::Frame f(n);
    int i = 0;
    for (int a = 0; a < side; ++a)
    {
        for (int b = 0; b < side; ++b)
        {
            for (int c = 0; c < side; ++c, ++i)
            {
                const double j = 0.18 * std::sin(1.7 * i + 0.3);
                f.span(kAtom_x)[i] = 0.4 + 3.0 * a + j;
                f.span(kAtom_y)[i] = 0.7 + 3.0 * b - 0.8 * j;
                f.span(kAtom_z)[i] = 1.1 + 3.0 * c + 0.5 * j;
                f.span(kAtom_charge)[i] = ((a + b + c) % 2) ? -0.4 : 0.4;
                f.span(kAtom_type)[i] = (a + c) % 2;
                f.span(kAtom_mass)[i] = 10.0;
                f.span(kAtom_tag)[i] = i;
            }
        }
    }
    f.box = cpu::Box::cubic(kPairBox);
    f.clear_tag_index();
    f.rebuild_tag_index(0, n);
    f.build_special_list();
    return f;
}

inline std::vector<ATV::LJTypeCoeff> lj_rows() { return {{0, 0, 0.012, 2.9}, {1, 1, 0.020, 3.2}, {0, 1, 0.015, 3.05}}; }

/// CPU Evaluate over the given styles (moved in).
template <class... Styles>
ATV::cpu::Frame run_cpu(ATV::cpu::Frame f, Styles&&... styles)
{
    using namespace ATV;
    cpu::Evaluate eval;
    eval.set_neighbor(cpu::md::NeighborList<>{kCut, kSkin, 1, 0, true});
    (eval.set_evaluator(std::forward<Styles>(styles)), ...);
    eval.enable_profiling(ATV::ProfileLevel::off);
    eval.build();
    eval.run(f);
    return f;
}

/// CUDA Evaluate over the given styles (moved in).
template <class... Styles>
ATV::cpu::Frame run_cuda(ATV::cpu::Frame f, Styles&&... styles)
{
    using namespace ATV;
    cuda::Evaluate eval;
    eval.set_neighbor(cuda::NeighborList{kCut, kSkin});
    (eval.set_evaluator(std::forward<Styles>(styles)), ...);
    eval.build();
    eval.run(f);
    return f;
}

} // namespace atv_test::potentials
