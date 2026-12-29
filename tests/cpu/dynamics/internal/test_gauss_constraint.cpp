/// @file tests/cpu/dynamics/internal/test_gauss_constraint.cpp
/// @brief Unit tests of `cpu::md::internal::GaussConstraint`
///        (cpu/dynamics/internal/gauss_constraint.h): the Gaussian kinetic
///        multiplier of `multiplier()` on the peculiar velocities of
///        `peculiar()` against Petravic & Delhommelle, JCP 118, 7477
///        (2003), eqs. 9–11.
#include <cmath>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/dynamics/gauss_thermostat.h"
#include "atomiverse/cpu/dynamics/internal/gauss_constraint.h"

using namespace ATV;
using cpu::md::GaussKind;
using cpu::md::internal::GaussConstraint;

namespace
{

/// Random two-species data with zero total momentum, as the paper assumes.
struct Ions
{
    int n = 0;
    std::vector<double> mass, q, v[3], force[3];
    std::vector<int> type;
};

Ions random_ions(int n, unsigned seed)
{
    std::mt19937 rng(seed);
    std::normal_distribution<double> g(0.0, 1.0);
    Ions s;
    s.n = n;
    s.mass.resize(n);
    s.q.resize(n);
    s.type.resize(n);
    for (int d = 0; d < 3; ++d)
    {
        s.v[d].resize(n);
        s.force[d].resize(n);
    }
    double p[3] = {0, 0, 0};
    double m_sum = 0;
    for (int i = 0; i < n; ++i)
    {
        const bool na = i % 2 == 0;
        s.type[i] = na ? 0 : 1;
        s.mass[i] = na ? 22.99 : 35.45;
        s.q[i] = na ? 1.0 : -1.0;
        m_sum += s.mass[i];
        for (int d = 0; d < 3; ++d)
        {
            // A species drift along x, as a field builds one.
            s.v[d][i] = g(rng) + (d == 0 ? (na ? 0.7 : -0.4) : 0.0);
            s.force[d][i] = 3.0 * g(rng);
            p[d] += s.mass[i] * s.v[d][i];
        }
    }
    for (int d = 0; d < 3; ++d)
    {
        for (int i = 0; i < n; ++i)
            s.v[d][i] -= p[d] / m_sum;
    }
    return s;
}

/// α the way the paper writes it: momenta p = m v, interaction force F,
/// field E along x acting on charge q.
double paper_alpha(const Ions& s, GaussKind kind, double E)
{
    double num = 0;
    double den = 0;
    if (kind == GaussKind::Kinetic)
    { // eq. (9)
        for (int i = 0; i < s.n; ++i)
        {
            const double m = s.mass[i];
            for (int d = 0; d < 3; ++d)
            {
                const double p = m * s.v[d][i];
                num += p * s.force[d][i] / m;
                den += p * p / m;
            }
            num += E * s.q[i] * m * s.v[0][i] / m;
        }
    }
    else if (kind == GaussKind::Flow)
    { // eqs. (3), (10)
        double mom[2] = {0, 0};
        double count[2] = {0, 0};
        double fx[2] = {0, 0};
        for (int i = 0; i < s.n; ++i)
        {
            mom[s.type[i]] += s.mass[i] * s.v[0][i];
            fx[s.type[i]] += s.force[0][i];
            count[s.type[i]] += 1;
        }
        for (int i = 0; i < s.n; ++i)
        {
            const int nu = s.type[i];
            const double m = s.mass[i];
            const double u = mom[nu] / (count[nu] * m); // eq. (3)
            const double pi_x = m * s.v[0][i] - m * u;
            const double phi_x = s.force[0][i] - fx[nu] / count[nu];
            const double py = m * s.v[1][i];
            const double pz = m * s.v[2][i];
            num += (pi_x * phi_x + py * s.force[1][i] + pz * s.force[2][i]) / m;
            den += (pi_x * pi_x + py * py + pz * pz) / m;
        }
    }
    else
    { // eq. (11)
        for (int i = 0; i < s.n; ++i)
        {
            const double m = s.mass[i];
            const double py = m * s.v[1][i];
            const double pz = m * s.v[2][i];
            num += (py * s.force[1][i] + pz * s.force[2][i]) / m;
            den += (py * py + pz * pz) / m;
        }
    }
    return num / den;
}

/// Mass-weighted mean of `col` over the rows of `type` (−1: all rows).
double group_mean(const std::vector<double>& mass, const double* col, const std::vector<int>& types, int type)
{
    double m = 0;
    double p = 0;
    for (std::size_t i = 0; i < mass.size(); ++i)
    {
        if (type < 0 || types[i] == type)
        {
            m += mass[i];
            p += mass[i] * col[i];
        }
    }
    return p / m;
}

} // namespace

TEST(GaussConstraint, MultiplierMatchesPetravicDelhommelleEquationsNineToEleven)
{
    constexpr double kField = 0.8; // along x [force/charge]
    const Ions s = random_ions(40, 11);
    for (const GaussKind kind : {GaussKind::Kinetic, GaussKind::Flow, GaussKind::Transverse})
    {
        GaussConstraint c(kind, /*axis=*/0);
        c.bind(s.n, s.type.data());
        std::vector<double> w[3];
        std::vector<double> a[3];
        std::vector<double> vdot[3];
        for (int d = 0; d < 3; ++d)
        {
            w[d].resize(s.n);
            a[d].resize(s.n);
            vdot[d].resize(s.n);
            for (int i = 0; i < s.n; ++i)
                a[d][i] = (s.force[d][i] + (d == 0 ? kField * s.q[i] : 0.0)) / s.mass[i];
        }
        c.peculiar(s.n, s.mass.data(), s.type.data(), {s.v[0].data(), s.v[1].data(), s.v[2].data()},
                   {w[0].data(), w[1].data(), w[2].data()});
        const double alpha = GaussConstraint::multiplier(s.n, s.mass.data(), {w[0].data(), w[1].data(), w[2].data()},
                                                         {a[0].data(), a[1].data(), a[2].data()});
        const double want = paper_alpha(s, kind, kField);
        EXPECT_NEAR(alpha, want, 1e-12 * std::fabs(want)) << "kind " << static_cast<int>(kind);

        // v̇ = a − α w leaves the unconstrained motion to the forces alone.
        for (int d = 0; d < 3; ++d)
        {
            for (int i = 0; i < s.n; ++i)
                vdot[d][i] = a[d][i] - alpha * w[d][i];
        }
        for (int d = 0; d < 3; ++d)
        {
            const double com_a = group_mean(s.mass, a[d].data(), s.type, -1);
            EXPECT_NEAR(group_mean(s.mass, vdot[d].data(), s.type, -1), com_a, 1e-12) << "centre of mass, axis " << d;
        }
        if (kind == GaussKind::Flow)
        {
            for (int nu = 0; nu < 2; ++nu)
            {
                EXPECT_NEAR(group_mean(s.mass, vdot[0].data(), s.type, nu), group_mean(s.mass, a[0].data(), s.type, nu),
                            1e-12)
                    << "species flow " << nu;
            }
        }
        if (kind == GaussKind::Transverse)
        {
            for (int i = 0; i < s.n; ++i)
                EXPECT_EQ(vdot[0][i], a[0][i]) << "field axis, atom " << i;
        }
    }
}
