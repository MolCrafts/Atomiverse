#pragma once
#include "dhf_pair.h"

namespace ATV::cpu::scf::internal
{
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
