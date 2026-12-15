#include "atomiverse/cpu/planewave/internal/periodic_d3.h"

#include <algorithm>
#include <cmath>
#include <climits>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"

namespace ATV::cpu::pw::internal {
namespace {
namespace math = ATV::pw::internal::d3;
using math::element;

struct Edge {
    int other;
    Vec3 delta;
    double squared, slope;
};

struct PairData {
    math::Coefficient coefficient;
    double radius, root, inverse;
};

struct TriangleSum {
    explicit TriangleSum(int count) : force(count), lambda(count) {}
    double energy = 0;
    std::vector<std::array<double, 3>> force;
    std::array<double, 6> virial{};
    std::vector<double> lambda;
};

std::size_t key(std::size_t left, std::size_t right) {
    return right * (right + 1) / 2 + left;
}
} // namespace

D3Geometry::D3Geometry(const Frame& frame) : positions(frame.nlocal()) {
    const int count = frame.nlocal();
    const auto numbers = frame.span(kAtom_atomic_number);
    const auto& box = frame.box;
    if (!(box.volume() > 0))
        throw std::invalid_argument("PW D3 requires a periodic cell");
    for (int atom = 0; atom < count; ++atom) {
        element(numbers[atom]);
        auto frac = box.to_fractional({frame.span(kAtom_x)[atom],
                                       frame.span(kAtom_y)[atom],
                                       frame.span(kAtom_z)[atom]});
        for (int axis = 0; axis < 3; ++axis)
            frac[axis] -= std::floor(frac[axis]);
        positions[atom] = box.to_cartesian(frac) * units::kAngstromInBohr;
    }
    int bounds[3], images = 1;
    for (int axis = 0; axis < 3; ++axis) {
        const double inverse = units::kBohrInAngstrom / box.face_height(axis);
        const double bound = std::ceil(std::sqrt(math::pair_cutoff2) * inverse);
        if (!(bound > 0 && (2 * bound + 1) * images < INT_MAX / 2))
            throw std::length_error("PW D3 image bounds exceeded");
        bounds[axis] = int(bound);
        pair_extent[axis] = 2 * bounds[axis] + 1;
        coordination_extent[axis] =
            2 * int(std::ceil(math::coordination_cutoff * inverse)) + 1;
        images *= pair_extent[axis];
        capacity *= coordination_extent[axis];
    }
    shifts.reserve(images);
    for (int first = -bounds[0]; first <= bounds[0]; ++first)
        for (int second = -bounds[1]; second <= bounds[1]; ++second)
            for (int third = -bounds[2]; third <= bounds[2]; ++third)
                shifts.push_back(
                    box.to_cartesian(
                        {double(first), double(second), double(third)})
                    * units::kAngstromInBohr);

}

PeriodicD3::PeriodicD3(const Frame& frame, D3Damping damping, bool three_body)
    : forces_ha_bohr(frame.nlocal()) {
    const int count = frame.nlocal();
    const auto numbers = frame.span(kAtom_atomic_number);
    const D3Geometry geometry(frame);
    const auto& positions = geometry.positions;
    const auto& shifts = geometry.shifts;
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
            data.radius =
                math::radius(numbers[left], numbers[right]);
            const Vec3 offset = positions[right] - positions[left];
            const auto begin = left == right ? shifts.size() / 2 + 1 : 0;
            for (auto image = begin; image < shifts.size(); ++image) {
                const auto delta = offset + shifts[image];
                const double squared = delta.norm_squared();
                if (squared > math::coordination_cutoff2)
                    continue;
                if (squared == 0)
                    throw std::invalid_argument("PW D3: coincident atoms");
                const auto term = math::coordination(covalent, squared);
                cn[left] += term.weight;
                cn[right] += term.weight;
                neighbors[left].push_back({right, delta, squared, term.slope});
            }
        }
    }
    for (int left = 0; left < count; ++left) {
        for (int right = left; right < count; ++right) {
            auto& data = pairs[key(left, right)];
            data.coefficient = math::interpolate(numbers[left], numbers[right],
                                                 cn[left], cn[right]);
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
                if (squared > math::pair_cutoff2)
                    continue;
                const auto term = math::pair(damping, squared, data.radius, ratio);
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
                        if (squared > math::coordination_cutoff2)
                            continue;
                        auto& alt = pairs[key(left, next.other)];
                        auto& last = pairs[key(side.other, next.other)];
                        const double factor = base.root * alt.root * last.root;
                        const auto term = math::triangle(
                            side.squared, next.squared, squared,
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
