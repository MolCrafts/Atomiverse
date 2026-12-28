#pragma once
#include "atomiverse/cpu/scf/internal/ccsd_spatial.h"
namespace ATV::cpu::scf::internal {

// Both channels consume W1 in the singles-to-doubles block before
// adding W2 for the doubles-to-doubles block.
struct ChargedIntermediates {
    ChargedIntermediates(const xt::xtensor<double, 4>& e,
                         const xt::xtensor<double, 2>& s,
                         const xt::xtensor<double, 4>& doubles,
                         const xt::xtensor<double, 1>& eps);
    void complete(const xt::xtensor<double, 4>& e,
                  const xt::xtensor<double, 2>& s);
    int o, v;
    xt::xtensor<double, 2> loo, lvv, f;
    xt::xtensor<double, 4> h, a, b;
};
} // namespace ATV::cpu::scf::internal
