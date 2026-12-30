#pragma once
#include "atomiverse/cpu/scf/internal/dhf_jk.h"
#include "atomiverse/cpu/scf/internal/x2c.h"
#include "atomiverse/cpu/scf/rys_eri.h"
#include "rys_pair.h"
#include <cmath>

namespace ATV::cpu::scf::internal
{
namespace dhf_pair
{
constexpr double scale = .25 / (kLightSpeedAU * kLightSpeedAU);

// Each derivative of an s or p component is one raised function plus
// a lower s term only for a matching p axis. The original primitive
// normalization stays in both contractions.
inline int shifted(int l, int component, int axis, bool lower)
{
    if (lower)
        return component == axis ? 0 : -1;
    if (!l)
        return axis;
    constexpr int index[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
    return index[component][axis];
}

// Coulomb norm of the largest shifted AO product. Sum the four
// raised/lowered bounds by the triangle inequality before screening.
inline double product_bound(const native::ShellBlock& a, const native::ShellBlock& b)
{
    constexpr int largest = n_cart_of(2) * n_cart_of(2);
    double values[largest * largest]{};
    native::rys_eri_block(a, b, a, b, values);
    double maximum = 0;
    const int width = a.n_cart * b.n_cart;
    for (int i = 0; i < width; ++i)
        maximum = std::max(maximum, std::abs(values[static_cast<std::size_t>(i) * (width + 1)]));
    return std::sqrt(maximum);
}

} // namespace dhf_pair

struct DhfJK::Gaunt
{
    Gaunt(const DhfJK& jk, std::size_t cache_bytes);
    void contract(DhfJK& jk);

  private:
    friend class DhfJK;
    ComplexMatrix jls, kll, kss;
    // X = s I + i σ·v. Both s and v are complex for a general spin density.
    struct Spin
    {
        std::complex<double> s;
        std::complex<double> v[3];
    };
    static Spin read_spin(const ComplexMatrix& p, int n, int i, int j);
    static void add_spin(ComplexMatrix& p, int n, int i, int j, const Spin& x);
    std::vector<Spin> psl, pss, pll, direct_ls, exchange_ls, exchange_ll, exchange_ss;
    struct Current
    {
        std::vector<RysPair> shifts;
        double bound = 0.;
        int width = 0;
    };
    struct Quartet
    {
        int i, j, k, l;
        double d[3][3];
    };
    void row(std::size_t index, std::vector<Quartet>& out) const;
    std::vector<Current> currents;
    std::vector<std::vector<Quartet>> cache;
    std::vector<Quartet> scratch;
};
} // namespace ATV::cpu::scf::internal
