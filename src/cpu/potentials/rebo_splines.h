/// @file rebo_splines.h
/// @brief Second-generation C/H spline data, Brenner et al., JPCM 14, 783
/// (2002), doi:10.1088/0953-8984/14/4/312, 2018-07-03 REBO2 parameter set.
#pragma once

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <numbers>

namespace ATV::cpu::internal::rebo
{
constexpr double tolerance = 1e-9;

struct Switch
{
    double value, slope;
};

inline Switch taper(double x, double start, double end)
{
    if (x <= start)
        return {1, 0};
    if (x >= end)
        return {0, 0};
    const double scale = std::numbers::pi / (end - start);
    const double phase = scale * (x - start);
    return {0.5 * (1 + std::cos(phase)), -0.5 * scale * std::sin(phase)};
}

struct Fit
{
    double value, dx, dy, dq;

    void add(double coefficient, Switch x, Switch y, Switch q = {1, 0})
    {
        value += coefficient * x.value * y.value * q.value;
        dx += coefficient * x.slope * y.value * q.value;
        dy += coefficient * x.value * y.slope * q.value;
        dq += coefficient * x.value * y.value * q.slope;
    }
};

// G(cos theta,N). Carbon's two coordination regimes differ only in the last interval.
inline Fit angular(bool hydrogen, double x, double n)
{
    static constexpr double coefficients[][6] = {
        {.281695, 1.062743, 2.1363075, 2.5334145, 1.5544035, .3862485},
        {.282739, 1.071877, 2.1681365, 2.588571, 1.60191, .402516},
        {.690025, 5.46016, 23.0108, 54.90864, 68.6124, 34.705152},
        {.2718560918, .4892740137, -.4328177539, -.5616817383, 1.2708702246, -.0375008379},
        {.3754514434, 1.4072691309, 2.2551320117, 2.0288747461, 1.4269207324, .5063519355},
        {270.4568000026, 1549.6358000143, 3781.7719000316, 4582.1544000348, 2721.4308000191, 630.6336000042},
        {16.953440625, -21.0823875, -102.4683, -210.6432299999, -229.8471299999, -94.99464},
        {19.0650249321, 2.017756284, -2.5664219198, 3.2913322346, -2.6535615062, .8376699753}};
    auto polynomial = [x](int index) {
        const auto& c = coefficients[index];
        double value = c[5];
        double slope = 0;
        for (int k = 4; k >= 0; --k)
        {
            slope = x * slope + value;
            value = x * value + c[k];
        }
        return Fit{value, slope, 0, 0};
    };
    if (hydrogen)
        return polynomial(x < -.8333333333 ? 5 : x < -.5 ? 6 : 7);
    if (x < -.3333333333)
        return polynomial(x < -.6666666667 ? 0 : x < -.5 ? 1 : 2);
    if (n <= 3.2)
        return polynomial(3);
    if (n >= 3.7)
        return polynomial(4);
    const auto low = polynomial(3);
    const auto high = polynomial(4);
    const auto s = taper(n, 3.2, 3.7);
    return {high.value + s.value * (low.value - high.value), high.dx + s.value * (low.dx - high.dx),
            s.slope * (low.value - high.value), 0};
}

// Hermite basis for the value and the first derivative at each end of a unit interval.
// Each switch carries the basis polynomial and its derivative at t.
struct Hermite
{
    Switch basis[2], tangent[2];

    explicit Hermite(double t)
    {
        const double v = t * t * (3 - 2 * t);
        const double dv = 6 * t * (1 - t);
        basis[0] = {1 - v, -dv};
        basis[1] = {v, dv};
        tangent[0] = {t * (t - 1) * (t - 1), (3 * t - 1) * (t - 1)};
        tangent[1] = {t * t * (t - 1), t * (3 * t - 2)};
    }
};

// P(N_C,N_H) at a carbon centre. The C-C (2,0) knot is exactly zero.
inline Fit correction(bool bonded_h, double x, double y)
{
    static constexpr double p[2][5][5] = {
        {{0, 0, .007860700254745, .016125364564267}, {0, .003026697473481, .006326248241119}, {0, .003179530830731}},
        {{0, .209336732825038, -.064449615432525, -.303927546346162},
         {.010, -.125123400628709, -.298905245783},
         {-.1220421462782555, -.3005291724067579},
         {-.307584705066}}};
    x = std::clamp(x, 0., 4.);
    y = std::clamp(y, 0., 4.);
    int i = static_cast<int>(x);
    int j = static_cast<int>(y);
    const auto& table = p[bonded_h];
    if (x - i < tolerance && y - j < tolerance)
        return {table[i][j], 0, 0, 0};
    i = std::min(i, 3);
    j = std::min(j, 3);
    const Hermite u(x - i);
    const Hermite v(y - j);
    Fit result{};
    for (int a = 0; a < 2; ++a)
    {
        for (int b = 0; b < 2; ++b)
            result.add(table[i + a][j + b], u.basis[a], v.basis[b]);
    }
    return result;
}

// Rows indexed by the larger and smaller endpoint coordination, respectively.
// Each sequence starts at q=1 and continues at its final value through q=9.
struct Knots
{
    Fit point[5][5][10]{};

    constexpr Knots()
    {
        auto series = [this](int i, int j, std::initializer_list<double> values) {
            int q = 1;
            for (double value : values)
                point[i][j][q++].value = value;
            for (; q <= 9; ++q)
                point[i][j][q].value = point[i][j][q - 1].value;
        };
        series(0, 0, {0, 0, .0049586079});
        series(1, 0, {.021693495, .0049586079});
        series(1, 1, {.0525, -.00208875, -.0080428});
        series(2, 0, {.02469883185, -.0059713345, .0049586079});
        series(2, 1, {.0048247849, .015, -.010, -.0116889387, -.0133778774, -.015066816});
        series(2, 2,
               {.047224785, .011, .019852935, .0165441125, .01323529, .00992646749999, .006617644999, .0033088225, 0});
        series(3, 0, {-.0598994675, -.0598994675, .0049586079});
        series(3, 1, {0, -.062418376});
        series(3, 2, {-.0223546915});
        point[2][1][1].dx = -.02625;
        point[3][1][2].dy = .0187723882;
        point[1][1][2].dq = -.0302715;
        for (int q = 1; q <= 9; ++q)
        {
            if (q >= 5)
                point[2][1][q].dx = -.027188;
            if (q >= 2)
                point[3][2][q].dy = .031209;
            if (q == 4 || q == 5)
                point[2][1][q].dq = -.010022;
            if (q >= 4 && q <= 8)
                point[2][2][q].dq = -.003309;
            for (int j = 0; j < 4; ++j)
                point[4][j][q].value = point[3][j][q].value;
            for (int i = 1; i <= 4; ++i)
            {
                for (int j = 0; j < i; ++j)
                {
                    const auto& f = point[i][j][q];
                    point[j][i][q] = {f.value, f.dy, f.dx, f.dq};
                }
            }
        }
    }
};

enum class Surface
{
    CC,
    CH,
    HH,
    Dihedral
};

inline Fit knot(Surface surface, int i, int j, int q)
{
    static constexpr Knots carbon;
    if (surface == Surface::CC)
        return carbon.point[i][j][q];
    double value = 0;
    if (surface == Surface::Dihedral && i == 2 && j == 2)
        value = q == 1 ? -.03514 : -.004048;
    if (surface == Surface::HH && i == 1 && j == 1 && q == 1)
        value = .124915958;
    if (surface == Surface::CH)
    {
        const int a = std::min(3, std::max(i, j));
        const int b = std::min(i, j);
        if (a == 1 && b == 1)
            value = q == 3 ? -.30 : -.05;
        if (a == 2 && b == 0 && q >= 5)
            value = -.004523893758064;
        if (a == 2 && b == 1 && (q == 2 || q == 3))
            value = -.25;
        if (a == 3 && b == 1)
            value = q == 2 || q == 3 ? -.125 : -.10;
    }
    return {value, 0, 0, 0};
}

inline Fit spline(Surface surface, double x, double y, double q)
{
    x = std::clamp(x, 0., 4.);
    y = std::clamp(y, 0., 4.);
    q = std::clamp(q, 1., 9.);
    int i = static_cast<int>(x);
    int j = static_cast<int>(y);
    int k = static_cast<int>(q);
    if (x - i < tolerance && y - j < tolerance && q - k < tolerance)
        return knot(surface, i, j, k);
    i = std::min(i, 3);
    j = std::min(j, 3);
    k = std::min(k, 8);
    // Mixed derivatives vanish at knots only. Differentiate every tensor
    // product, including each slope term along its two transverse axes.
    const Hermite u(x - i);
    const Hermite v(y - j);
    const Hermite w(q - k);
    Fit result{};
    for (int a = 0; a < 2; ++a)
    {
        for (int b = 0; b < 2; ++b)
        {
            for (int c = 0; c < 2; ++c)
            {
                const auto f = knot(surface, i + a, j + b, k + c);
                result.add(f.value, u.basis[a], v.basis[b], w.basis[c]);
                result.add(f.dx, u.tangent[a], v.basis[b], w.basis[c]);
                result.add(f.dy, u.basis[a], v.tangent[b], w.basis[c]);
                result.add(f.dq, u.basis[a], v.basis[b], w.tangent[c]);
            }
        }
    }
    return result;
}
} // namespace ATV::cpu::internal::rebo
