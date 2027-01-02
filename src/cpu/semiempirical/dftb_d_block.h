// Slater-Koster rotation shared by mio and 3ob. The radial table supplies
// sd sigma, pd sigma/pi and dd sigma/pi/delta in its native units.
#pragma once

#include <array>
#include <numbers>
#include <utility>

namespace ATV::cpu::semiempirical::internal
{
// One scalar and its gradient in the directed bond vector. Keeping the
// product rule here lets the same rotation supply both H/S and their forces.
struct BondScalar
{
    double value = 0.;
    std::array<double, 3> gradient{};
};

inline BondScalar operator+(BondScalar a, const BondScalar& b)
{
    a.value += b.value;
    for (int k = 0; k < 3; ++k)
        a.gradient[k] += b.gradient[k];
    return a;
}

inline BondScalar operator*(const BondScalar& a, const BondScalar& b)
{
    BondScalar result{a.value * b.value};
    for (int k = 0; k < 3; ++k)
        result.gradient[k] = a.value * b.gradient[k] + b.value * a.gradient[k];
    return result;
}

constexpr BondScalar minus{-1.};

struct DProjections
{
    using Vector = std::array<BondScalar, 3>;
    Vector n;
    BondScalar sigma[5]{};
    Vector pi[5];

    DProjections(double r, const double* dir)
    {
        // Real d harmonics xy, yz, z2, xz, x2-y2. For unit bond n and
        // traceless quadrupole Q the sigma projection is n.Q.n and the two
        // pi projections form the transverse vector 2 (Q.n - sigma n)/sqrt(3).
        // This avoids choosing a local frame even on the polar axis.
        for (int i = 0; i < 3; ++i)
        {
            n[i].value = dir[i];
            for (int k = 0; k < 3; ++k)
                n[i].gradient[k] = ((i == k ? 1. : 0.) - dir[i] * dir[k]) / r;
        }
        const auto& [x, y, z] = n;
        constexpr BondScalar half{std::numbers::sqrt3 / 2.};
        constexpr BondScalar scale{2. / std::numbers::sqrt3};
        const Vector qn[] = {{half * y, half * x, {}},
                             {BondScalar{}, half * z, half * y},
                             {BondScalar{-.5} * x, BondScalar{-.5} * y, z},
                             {half * z, {}, half * x},
                             {half * x, minus * half * y, {}}};
        for (int i = 0; i < 5; ++i)
        {
            for (int k = 0; k < 3; ++k)
                sigma[i] = sigma[i] + n[k] * qn[i][k];
            for (int k = 0; k < 3; ++k)
                pi[i][k] = scale * (qn[i][k] + minus * sigma[i] * n[k]);
        }
    }
};

template <bool Derivative, class Table, class Write>
void d_block(const Table& ab, const Table& ba, int na, int nb, double r, const double* dir, Write write)
{
    if (na < 9 && nb < 9)
        return;

    const auto& [n, sigma, pi] = DProjections(r, dir);
    auto radial = [&](const Table& table, int m, int channel) {
        BondScalar v{table.template d_channel<false>(m, channel, r)};
        if constexpr (Derivative)
        {
            const double slope = table.template d_channel<true>(m, channel, r);
            for (int k = 0; k < 3; ++k)
                v.gradient[k] = slope * dir[k];
        }
        return v;
    };
    auto cross = [&](const Table& table, int m, int count, bool reverse) {
        auto put = [&](int i, int j, const BondScalar& value) {
            if (reverse)
                std::swap(i, j);
            write(m, i, j, value);
        };
        const auto sd = radial(table, m, 0);
        for (int j = 0; j < 5; ++j)
            put(0, j + 4, sd * sigma[j]);
        if (count == 1)
            return;
        // The odd p orbital changes sign when interchanging centres.
        const BondScalar sign{reverse ? -1. : 1.};
        const auto pds = sign * radial(table, m, 1);
        const auto pdp = sign * radial(table, m, 2);
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 5; ++j)
                put(i + 1, j + 4, pds * n[i] * sigma[j] + pdp * pi[j][i]);
        }
    };
    for (int m = 0; m < 2; ++m)
    {
        if (nb == 9)
            cross(ab, m, na, false);
        if (na == 9)
            cross(ba, m, nb, true);
        if (na != 9 || nb != 9)
            continue;
        // The delta projector completes the identity in the d subspace.
        const auto delta = radial(ab, m, 5);
        const auto ds = radial(ab, m, 3) + minus * delta;
        const auto dp = radial(ab, m, 4) + minus * delta;
        for (int i = 0; i < 5; ++i)
        {
            for (int j = 0; j < 5; ++j)
            {
                BondScalar dot{};
                for (int k = 0; k < 3; ++k)
                    dot = dot + pi[i][k] * pi[j][k];
                write(m, i + 4, j + 4, ds * sigma[i] * sigma[j] + dp * dot + (i == j ? delta : BondScalar{}));
            }
        }
    }
}
} // namespace ATV::cpu::semiempirical::internal
