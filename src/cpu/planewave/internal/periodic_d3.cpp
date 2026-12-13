#include "atomiverse/cpu/planewave/internal/periodic_d3.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"

namespace ATV::cpu::pw::internal {
namespace {
struct Element {
    double covalent, moment;
    int count;
    double reference[3];
};

const Element& element(int number) {
    static constexpr Element hydrogen{0.80628308, 2.00734898, 2, {0.9118, 0}};
    static constexpr Element oxygen{
        1.58736983, 2.59361680, 3, {0, 0.9925, 1.9887}};
    if (number == 1)
        return hydrogen;
    if (number == 8)
        return oxygen;
    throw std::invalid_argument("PW D3 requires H or O atomic numbers");
}

struct Edge {
    int other;
    Vec3 delta;
    double squared, slope;
};

struct PairData {
    PeriodicD3::Coefficient coefficient;
    double radius, root, inverse;
};

struct TriangleSum {
    explicit TriangleSum(int count) : force(count), lambda(count) {}
    double energy = 0;
    std::vector<std::array<double, 3>> force;
    std::array<double, 6> virial{};
    std::vector<double> lambda;
};

double cube(double value) { return value * value * value; }

std::size_t key(std::size_t left, std::size_t right) {
    return right * (right + 1) / 2 + left;
}
} // namespace

PeriodicD3::Coefficient
PeriodicD3::interpolate(int left, int right, double cn_left, double cn_right) {
    if (left > right) {
        auto result = interpolate(right, left, cn_right, cn_left);
        std::swap(result.first, result.second);
        return result;
    }
    constexpr double hh[] = {3.0267, 4.7379, 4.7379, 7.5916};
    constexpr double ho[] = {6.7180, 6.0575, 5.3717, 10.2371, 9.1812, 8.0848};
    constexpr double oo[] = {15.5059, 14.0764, 12.6277, 14.0764, 12.8161,
                             11.5009, 12.6277, 11.5009, 10.3708};
    const auto& lhs = element(left);
    const auto& rhs = element(right);
    const auto* values = left == 8 ? oo : right == 8 ? ho : hh;
    double nearest = std::numeric_limits<double>::infinity(), fallback = 0;
    Coefficient total{}, weight{};
    for (int row = 0; row < lhs.count; ++row) {
        for (int col = 0; col < rhs.count; ++col) {
            const double dx = cn_left - lhs.reference[row];
            const double dy = cn_right - rhs.reference[col];
            const double distance = dx * dx + dy * dy;
            const double value = values[row * rhs.count + col];
            if (distance < nearest) {
                nearest = distance;
                fallback = value;
            }
            const double factor = std::exp(-4 * distance);
            weight.value += factor;
            weight.first -= 8 * dx * factor;
            weight.second -= 8 * dy * factor;
            total.value += factor * value;
            total.first -= 8 * dx * factor * value;
            total.second -= 8 * dy * factor * value;
        }
    }
    if (weight.value < 1e-99)
        return {fallback, 0, 0};
    const double value = total.value / weight.value;
    return {value, (total.first - value * weight.first) / weight.value,
            (total.second - value * weight.second) / weight.value};
}

PeriodicD3::Term PeriodicD3::pair(D3Damping damping, double squared,
                                  double radius, double ratio) {
    const double sixth = cube(squared), eighth = sixth * squared;
    if (damping == D3Damping::bj) {
        const double length = 0.4289 * std::sqrt(ratio) + 4.4407;
        const double shift = length * length;
        const double inv6 = 1 / (sixth + cube(shift));
        const double inv8 = 1 / (eighth + cube(shift) * shift);
        const double scale = 0.7875 * ratio;
        return {-inv6 - scale * inv8,
                {(3 * sixth * inv6 * inv6 + 4 * scale * eighth * inv8 * inv8)
                 / squared}};
    }
    const double base = radius * radius / squared;
    const double scaled = base * 1.217 * 1.217;
    const double fourth = base * cube(base);
    const double damp6 = 1 / (1 + 6 * scaled * cube(scaled) * cube(scaled));
    const double damp8 = 1 / (1 + 6 * fourth * fourth);
    const double term6 = damp6 / sixth, term8 = 0.722 * ratio * damp8 / eighth;
    return {-term6 - term8,
            {(term6 * (7 * damp6 - 4) + term8 * (8 * damp8 - 4)) / squared}};
}

PeriodicD3::Term PeriodicD3::triangle(double first, double second, double third,
                                      double radius_product) {
    const double product = first * second * third;
    const double scale = 1 / (product * std::sqrt(product));
    const double ratio =
        radius_product * radius_product / (product * cube(0.75 * 0.75));
    const double power = ratio * ratio * std::cbrt(ratio * ratio);
    const double damping = 1 / (1 + 6 * power);
    const double edges[] = {first, second, third};
    const double opposite[] = {second + third - first, first + third - second,
                               first + second - third};
    const double numerator = opposite[0] * opposite[1] * opposite[2];
    const double angle = 1 + 0.375 * numerator / product;
    Term result{scale * damping * angle, {}};
    for (int axis = 0; axis < 3; ++axis) {
        const double other = opposite[(axis + 1) % 3];
        const double last = opposite[(axis + 2) % 3];
        const double slope = opposite[axis] * (other + last) - other * last;
        result.derivative[axis] =
            scale * damping
            * (0.375 * (slope - numerator / edges[axis]) / product
               + angle * ((8.0 / 3) * (1 - damping) - 1.5) / edges[axis]);
    }
    return result;
}

PeriodicD3::PeriodicD3(const Frame& frame, D3Damping damping, bool three_body)
    : forces_ha_bohr(frame.nlocal()) {
    const int count = frame.nlocal();
    const auto numbers = frame.span(kAtom_atomic_number);
    const auto& box = frame.box;
    if (!(box.volume() > 0))
        throw std::invalid_argument("PW D3 requires a periodic cell");
    std::vector<Vec3> positions(count);
    for (int atom = 0; atom < count; ++atom) {
        element(numbers[atom]);
        auto frac = box.to_fractional({frame.span(kAtom_x)[atom],
                                       frame.span(kAtom_y)[atom],
                                       frame.span(kAtom_z)[atom]});
        for (int axis = 0; axis < 3; ++axis)
            frac[axis] -= std::floor(frac[axis]);
        positions[atom] = box.to_cartesian(frac) * units::kAngstromInBohr;
    }
    int bounds[3];
    for (int axis = 0; axis < 3; ++axis)
        bounds[axis] = std::ceil(std::sqrt(9000.) * units::kBohrInAngstrom
                                 / box.face_height(axis));
    std::vector<Vec3> shifts;
    for (int first = -bounds[0]; first <= bounds[0]; ++first)
        for (int second = -bounds[1]; second <= bounds[1]; ++second)
            for (int third = -bounds[2]; third <= bounds[2]; ++third)
                shifts.push_back(
                    box.to_cartesian(
                        {double(first), double(second), double(third)})
                    * units::kAngstromInBohr);

    std::vector<double> cn(count), lambda(count);
    std::vector<std::vector<Edge>> neighbors(count);
    std::vector<PairData> pairs(key(0, count));
    auto accumulate = [](auto& forces, auto& virial, int left, int right,
                         const Vec3& delta, double radial) {
        if (left != right)
            for (int axis = 0; axis < 3; ++axis) {
                forces[left][axis] += radial * delta[axis];
                forces[right][axis] -= radial * delta[axis];
            }
        constexpr int row[] = {0, 1, 2, 0, 0, 1}, col[] = {0, 1, 2, 1, 2, 2};
        for (int axis = 0; axis < 6; ++axis)
            virial[axis] -= radial * delta[row[axis]] * delta[col[axis]];
    };
    for (int left = 0; left < count; ++left) {
        for (int right = left; right < count; ++right) {
            const auto& lhs = element(numbers[left]);
            const auto& rhs = element(numbers[right]);
            const double covalent = lhs.covalent + rhs.covalent;
            auto& data = pairs[key(left, right)];
            data.radius = (numbers[left] == numbers[right]
                               ? (numbers[left] == 1 ? 2.1823 : 2.4817)
                               : 2.1768)
                          / 0.52917726;
            const Vec3 offset = positions[right] - positions[left];
            const auto begin = left == right ? shifts.size() / 2 + 1 : 0;
            for (auto image = begin; image < shifts.size(); ++image) {
                const auto delta = offset + shifts[image];
                const double squared = delta.norm_squared();
                if (squared > 1600)
                    continue;
                if (squared == 0)
                    throw std::invalid_argument("PW D3: coincident atoms");
                const double distance = std::sqrt(squared);
                const double value =
                    1 / (1 + std::exp(-16 * (covalent / distance - 1)));
                cn[left] += value;
                cn[right] += value;
                neighbors[left].push_back({right, delta, squared,
                                           -16 * covalent * value * (1 - value)
                                               / (squared * distance)});
            }
        }
    }
    for (int left = 0; left < count; ++left) {
        for (int right = left; right < count; ++right) {
            auto& data = pairs[key(left, right)];
            data.coefficient =
                interpolate(numbers[left], numbers[right], cn[left], cn[right]);
            const double value = data.coefficient.value;
            data.root = std::sqrt(value);
            data.inverse = 0.5 / value;
            double adjoint = 0;
            const double ratio = 3 * element(numbers[left]).moment
                                 * element(numbers[right]).moment;
            const Vec3 offset = positions[right] - positions[left];
            const auto begin = left == right ? shifts.size() / 2 + 1 : 0;
            for (auto image = begin; image < shifts.size(); ++image) {
                const auto delta = offset + shifts[image];
                const double squared = delta.norm_squared();
                if (squared > 9000)
                    continue;
                const auto term = pair(damping, squared, data.radius, ratio);
                energy_ha += value * term.energy;
                adjoint += term.energy;
                accumulate(forces_ha_bohr, virial_ha, left, right, delta,
                           2 * value * term.derivative[0]);
            }
            lambda[left] += adjoint * data.coefficient.first;
            lambda[right] += adjoint * data.coefficient.second;
        }
    }
    if (three_body) {
        for (int left = 0; left < count; ++left) {
            const auto& list = neighbors[left];
            const int tiles = list.size() > 256 ? 16 : 1;
            std::vector<TriangleSum> partial(tiles, TriangleSum(count));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (tiles > 1)
#endif
            for (int tile = 0; tile < tiles; ++tile) {
                auto& sum = partial[tile];
                auto edge = [&](int from, int to, const Vec3& delta,
                                const PairData& data, double energy,
                                double radial) {
                    const double adjoint = energy * data.inverse;
                    sum.lambda[from] += adjoint * data.coefficient.first;
                    sum.lambda[to] += adjoint * data.coefficient.second;
                    accumulate(sum.force, sum.virial, from, to, delta, radial);
                };
                for (std::size_t first = tile; first < list.size();
                     first += tiles) {
                    const auto& side = list[first];
                    auto& base = pairs[key(left, side.other)];
                    for (std::size_t second = first + 1; second < list.size();
                         ++second) {
                        const auto& next = list[second];
                        const auto closing = next.delta - side.delta;
                        const double squared = closing.norm_squared();
                        if (squared > 1600)
                            continue;
                        auto& alt = pairs[key(left, next.other)];
                        auto& last = pairs[key(side.other, next.other)];
                        const double factor = base.root * alt.root * last.root;
                        const auto term =
                            triangle(side.squared, next.squared, squared,
                                     base.radius * alt.radius * last.radius);
                        const double energy = factor * term.energy;
                        sum.energy += energy;
                        edge(left, side.other, side.delta, base, energy,
                             2 * factor * term.derivative[0]);
                        edge(left, next.other, next.delta, alt, energy,
                             2 * factor * term.derivative[1]);
                        edge(side.other, next.other, closing, last, energy,
                             2 * factor * term.derivative[2]);
                    }
                }
            }
            for (const auto& sum : partial) {
                energy_ha += sum.energy;
                for (int axis = 0; axis < 6; ++axis)
                    virial_ha[axis] += sum.virial[axis];
                for (int atom = 0; atom < count; ++atom) {
                    lambda[atom] += sum.lambda[atom];
                    for (int axis = 0; axis < 3; ++axis)
                        forces_ha_bohr[atom][axis] += sum.force[atom][axis];
                }
            }
        }
    }
    for (int left = 0; left < count; ++left)
        for (const auto& edge : neighbors[left])
            accumulate(forces_ha_bohr, virial_ha, left, edge.other, edge.delta,
                       edge.slope * (lambda[left] + lambda[edge.other]));
}
} // namespace ATV::cpu::pw::internal
