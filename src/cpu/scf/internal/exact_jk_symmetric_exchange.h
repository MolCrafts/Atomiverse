#pragma once

namespace ATV::cpu::scf::internal::exact_jk_detail
{

inline void exchange_same_pair(int n, const double* p, double* k, double w, int a, int b)
{
    k[a + a * n] += w * p[b + b * n];
    if (a != b)
    {
        k[b + b * n] += w * p[a + a * n];
        k[a + b * n] += w * p[b + a * n];
    }
}

} // namespace ATV::cpu::scf::internal::exact_jk_detail
