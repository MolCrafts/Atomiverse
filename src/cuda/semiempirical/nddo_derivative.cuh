/// @file cuda/semiempirical/nddo_derivative.cuh
/// @brief Bounded device-only forward differentiation of NDDO pair laws.
#pragma once
#include <cmath>
#include <type_traits>
namespace ATV::cuda::semiempirical::internal::detail
{
using ::exp;
using ::fabs;
using ::pow;
using ::sqrt;
// Trivial default construction permits statically allocated shared storage.
// Constants have zero derivatives; no tape, heap, or SCF differentiation.
template <int N>
struct Derivative
{
    double value;
    double gradient[N];
    __device__ Derivative() = default;
    // NOLINTNEXTLINE(cppcoreguidelines-explicit-constructor,misc-explicit-constructor): a number is a constant
    __device__ Derivative(double v) : value(v), gradient{} {}
    __device__ Derivative& operator+=(const Derivative& b)
    {
        value += b.value;
        for (int d = 0; d < N; ++d)
            gradient[d] += b.gradient[d];
        return *this;
    }
    __device__ Derivative& operator-=(const Derivative& b)
    {
        value -= b.value;
        for (int d = 0; d < N; ++d)
            gradient[d] -= b.gradient[d];
        return *this;
    }
    __device__ Derivative& operator*=(const Derivative& b)
    {
        for (int d = 0; d < N; ++d)
            gradient[d] = gradient[d] * b.value + value * b.gradient[d];
        value *= b.value;
        return *this;
    }
    __device__ Derivative& operator/=(const Derivative& b)
    {
        const double q = value / b.value;
        for (int d = 0; d < N; ++d)
            gradient[d] = (gradient[d] - q * b.gradient[d]) / b.value;
        value = q;
        return *this;
    }
    // Friends of the class also take a number on either side.
    __device__ friend Derivative operator+(Derivative a, const Derivative& b) { return a += b; }
    __device__ friend Derivative operator-(Derivative a, const Derivative& b) { return a -= b; }
    __device__ friend Derivative operator*(Derivative a, const Derivative& b) { return a *= b; }
    __device__ friend Derivative operator/(Derivative a, const Derivative& b) { return a /= b; }
    __device__ friend Derivative operator-(Derivative a) { return a *= -1.0; }
    __device__ friend bool operator<(const Derivative& a, const Derivative& b) { return a.value < b.value; }
    __device__ friend bool operator<=(const Derivative& a, const Derivative& b) { return a.value <= b.value; }
    __device__ friend bool operator>=(const Derivative& a, const Derivative& b) { return a.value >= b.value; }
    __device__ friend Derivative sqrt(const Derivative& a)
    {
        Derivative out(::sqrt(a.value));
        for (int d = 0; d < N; ++d)
            out.gradient[d] = a.gradient[d] == 0.0 ? 0.0 : a.gradient[d] / (2 * out.value);
        return out;
    }
    __device__ friend Derivative exp(const Derivative& a)
    {
        Derivative out(::exp(a.value));
        for (int d = 0; d < N; ++d)
            out.gradient[d] = out.value * a.gradient[d];
        return out;
    }
    __device__ friend Derivative fabs(const Derivative& a) { return a.value < 0 ? -a : a; }
    __device__ friend Derivative pow(const Derivative& a, int n)
    {
        Derivative out(::pow(a.value, n));
        const double slope = n == 0 ? 0.0 : n * ::pow(a.value, n - 1);
        for (int d = 0; d < N; ++d)
            out.gradient[d] = slope * a.gradient[d];
        return out;
    }
    __device__ friend bool finite(const Derivative& a)
    {
        bool all = isfinite(a.value);
        for (int d = 0; d < N; ++d)
            all = all && isfinite(a.gradient[d]);
        return all;
    }
};
using RadialDerivative = Derivative<1>; // Along the distance of the pair.
using PairDerivative = Derivative<3>;   // Along the position of the first atom.
static_assert(std::is_trivially_default_constructible_v<PairDerivative>);
static_assert(sizeof(PairDerivative) == 4 * sizeof(double));
// Chain rule from the distance to the position.
__device__ inline PairDerivative along(const RadialDerivative& a, const PairDerivative& r)
{
    PairDerivative out(a.value);
    for (int d = 0; d < 3; ++d)
        out.gradient[d] = a.gradient[0] * r.gradient[d];
    return out;
}
} // namespace ATV::cuda::semiempirical::internal::detail
