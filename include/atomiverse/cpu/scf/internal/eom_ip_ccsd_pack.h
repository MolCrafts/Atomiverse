#pragma once
#include "atomiverse/cpu/scf/internal/ccsd_spatial.h"
namespace ATV::cpu::scf::internal
{

// The IP, EA and singlet channels consume W1 in the singles-to-doubles block before
// adding W2 for the doubles-to-doubles block.
struct ChargedIntermediates
{
    ChargedIntermediates(const xt::xtensor<double, 4>& e, const xt::xtensor<double, 2>& s,
                         const xt::xtensor<double, 4>& doubles, const xt::xtensor<double, 1>& eps);
    using Tensor = xt::xtensor<double, 4>;
    using Matrix = xt::xtensor<double, 2>;
    // Hole and particle ladders and couplings, before complete() dresses a and b.
    void holes(const Tensor& e, const Matrix& s, const Tensor& t, Tensor& w, Tensor& q) const;
    void particles(const Tensor& e, const Matrix& s, const Tensor& t, Tensor& w, Tensor& up, Tensor& down,
                   Tensor& g) const;
    void complete(const xt::xtensor<double, 4>& e, const xt::xtensor<double, 2>& s);
    int o, v;
    xt::xtensor<double, 2> loo, lvv, f;
    xt::xtensor<double, 4> h, a, b;
};
} // namespace ATV::cpu::scf::internal
