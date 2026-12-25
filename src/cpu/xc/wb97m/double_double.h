/// @file
/// @brief Minimal double-double arithmetic for the omegaB97M kernel.
///
/// A value is an unevaluated sum hi + lo with |lo| <= ulp(hi)/2, carried by
/// the Dekker/Knuth error-free transforms (two_sum, fma-based two_prod). The
/// elementary functions follow the QD library (Hida, Li and Bailey): exp by
/// ln2 and 2^-9 reduction plus Taylor series, log and log1p by one Newton
/// step from the binary64 value. Accuracy is about 2^-104 relative, except
/// erf, which enters only the attenuated exchange and is binary64-accurate.
/// Requires strict IEEE evaluation: no FP contraction, no fast-math.
#pragma once

#include <cmath>

namespace ATV::cpu::xc::internal::wb97m::double_double {

struct dd {
    double hi = 0, lo = 0;
    constexpr dd() = default;
    constexpr dd(double x) : hi(x) {}
    constexpr dd(double h, double l) : hi(h), lo(l) {}
    explicit constexpr operator bool() const { return hi != 0; }
    /// hi is the binary64 rounding of hi + lo.
    explicit constexpr operator double() const { return hi; }
};

inline dd two_sum(double a, double b) {
    const double s = a + b, v = s - a;
    return {s, (a - (s - v)) + (b - v)};
}
inline dd quick_two_sum(double a, double b) {
    const double s = a + b;
    return {s, b - (s - a)};
}
inline dd two_prod(double a, double b) {
    const double p = a * b;
    return {p, std::fma(a, b, -p)};
}

inline dd operator-(dd a) { return {-a.hi, -a.lo}; }
inline dd operator+(dd a, dd b) {
    dd s = two_sum(a.hi, b.hi);
    const dd t = two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = quick_two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return quick_two_sum(s.hi, s.lo);
}
inline dd operator-(dd a, dd b) { return a + -b; }
inline dd operator*(dd a, dd b) {
    dd p = two_prod(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return quick_two_sum(p.hi, p.lo);
}
inline dd operator/(dd a, dd b) {
    const double q1 = a.hi / b.hi;
    dd r = a - b * q1;
    const double q2 = r.hi / b.hi;
    r = r - b * q2;
    const double q3 = r.hi / b.hi;
    return quick_two_sum(q1, q2) + q3;
}
inline dd& operator+=(dd& a, dd b) { return a = a + b; }
inline dd& operator-=(dd& a, dd b) { return a = a - b; }
inline dd& operator*=(dd& a, dd b) { return a = a * b; }
inline dd& operator/=(dd& a, dd b) { return a = a / b; }

inline bool operator<(dd a, dd b) {
    return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo);
}
inline bool operator>(dd a, dd b) { return b < a; }
inline bool operator<=(dd a, dd b) { return !(b < a); }
inline bool operator>=(dd a, dd b) { return !(a < b); }
inline bool operator==(dd a, dd b) { return a.hi == b.hi && a.lo == b.lo; }

inline dd ldexp(dd a, int k) {
    return {std::ldexp(a.hi, k), std::ldexp(a.lo, k)};
}

inline dd sqrt(dd a) {
    if (!(a.hi > 0))
        return std::sqrt(a.hi);
    const double x = std::sqrt(a.hi);
    return dd(x) + (a - two_prod(x, x)) * (0.5 / x);
}
inline dd cbrt(dd a) {
    if (a.hi == 0 || !std::isfinite(a.hi))
        return std::cbrt(a.hi);
    const dd x = std::cbrt(a.hi);
    return x - (x * x * x - a) / (3.0 * (x * x));
}

/// expm1 of a reduced argument |r| <= ln2/2: Taylor series of r/512 (nine
/// terms reach 2^-110), then nine doublings e(2r) = e(r) (e(r) + 2).
inline dd expm1_reduced(dd r) {
    r = ldexp(r, -9);
    dd term = r, sum = r;
    for (int n = 2; n <= 9; ++n) {
        term = term * r / double(n);
        sum += term;
    }
    for (int i = 0; i < 9; ++i)
        sum = ldexp(sum, 1) + sum * sum;
    return sum;
}
inline constexpr dd kLn2{6.931471805599452862e-01, 2.319046813846299558e-17};

inline dd exp(dd a) {
    if (a.hi > 709.8)
        return HUGE_VAL;
    if (a.hi < -745.2)
        return 0.0;
    const double k = std::nearbyint(a.hi / kLn2.hi);
    return ldexp(expm1_reduced(a - kLn2 * k) + 1.0, int(k));
}
inline dd expm1(dd a) {
    if (std::abs(a.hi) > 0.3)
        return exp(a) - 1.0;
    return expm1_reduced(a);
}
inline dd log(dd a) {
    if (!(a.hi > 0) || !std::isfinite(a.hi))
        return std::log(a.hi);
    const dd x = std::log(a.hi);
    return x + a * exp(-x) - 1.0;
}
inline dd log1p(dd a) {
    if (!(std::abs(a.hi) < 0.5))
        return log(a + 1.0);
    const dd y = std::log1p(a.hi);
    const dd e = expm1(y);
    return y - (e - a) / (e + 1.0);
}
inline dd pow(dd a, dd b) {
    if (a.hi == 0)
        return std::pow(0.0, b.hi);
    return exp(b * log(a));
}
inline dd erf(dd a) {
    constexpr double two_over_sqrt_pi = 1.1283791670955126;
    return two_sum(std::erf(a.hi),
                   a.lo * two_over_sqrt_pi * std::exp(-a.hi * a.hi));
}
inline dd hypot(dd a, dd b) { return sqrt(a * a + b * b); }

} // namespace ATV::cpu::xc::internal::wb97m::double_double
