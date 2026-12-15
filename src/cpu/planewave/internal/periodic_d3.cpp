/// @file cpu/planewave/internal/periodic_d3.cpp
/// @brief Host periodic PBE-D3 (see the header and core/planewave/internal/
///        d3.h for the oracle and the kernels).

#include "atomiverse/cpu/planewave/internal/periodic_d3.h"

#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "atomiverse/core/dispersion/dftd3_parameters.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"

namespace ATV::cpu::pw::internal {
namespace {
namespace math = ATV::pw::internal::d3;

/// One forward coordination neighbour of a site (`right >= left`).
struct Edge {
    int other;      ///< Neighbour atom.
    Vec3 delta;     ///< Displacement from the site to the image [Bohr].
    double squared; ///< |delta|² [Bohr²].
    double slope;   ///< Coordination slope (1/r) dw/dr [Bohr⁻²].
};

/// Interpolated C6 of one atom pair and the factors ATM needs.
struct PairData {
    math::Coefficient coefficient; ///< C6 and its CN derivatives.
    double root;                   ///< √C6.
    double inverse;                ///< 1/(2 C6): ∂√C6/∂C6 / √C6.
};

/// Energy, forces, virial and CN adjoints of one partial sum.
struct Sum {
    explicit Sum(int count) : force(count), lambda(count) {}
    double energy = 0;
    std::vector<std::array<double, 3>> force;
    std::array<double, 6> virial{};
    std::vector<double> lambda; ///< ∂E/∂CN per atom.
};

/// Packed index of the unordered pair `left <= right`.
std::size_t key(std::size_t left, std::size_t right) {
    return right * (right + 1) / 2 + left;
}

/// Radial derivative `radial` = (1/r) ∂E/∂r along `delta` (left → right):
/// +radial·delta on the left atom, −radial·delta on the right one, and
/// −radial·delta⊗delta on the virial, self images included.
void accumulate(std::vector<std::array<double, 3>>& forces,
                std::array<double, 6>& virial, int left, int right,
                const Vec3& delta, double radial) {
    if (left != right)
        for (int axis = 0; axis < 3; ++axis) {
            forces[left][axis] += radial * delta[axis];
            forces[right][axis] -= radial * delta[axis];
        }
    constexpr int row[] = {0, 1, 2, 0, 0, 1}, col[] = {0, 1, 2, 1, 2, 2};
    for (int lane = 0; lane < 6; ++lane)
        virial[lane] -= radial * delta[row[lane]] * delta[col[lane]];
}

/// First image of the pair (left, right): self pairs use the positive half.
std::size_t first_image(int left, int right, std::size_t images) {
    return left == right ? images / 2 + 1 : 0;
}

/// State shared by the evaluation steps.
struct Evaluation {
    const D3Species& tables;
    const D3Geometry& geometry;
    int count;
    std::vector<double> cn, lambda;
    std::vector<std::vector<Edge>> neighbors;
    std::vector<PairData> pairs;

    const math::D3Pair& pair(int left, int right) const {
        return tables
            .pairs[tables.species[left] * tables.count + tables.species[right]];
    }
};

/// Coordination numbers (`pbcncoord`) and the forward neighbour lists that
/// the three-body and chain steps reuse.
void coordinate(Evaluation& run) {
    const auto& positions = run.geometry.positions;
    const auto& shifts = run.geometry.shifts;
    for (int left = 0; left < run.count; ++left)
        for (int right = left; right < run.count; ++right) {
            const double covalent = run.pair(left, right).covalent;
            const Vec3 offset = positions[right] - positions[left];
            for (auto image = first_image(left, right, shifts.size());
                 image < shifts.size(); ++image) {
                const auto delta = offset + shifts[image];
                const double squared = delta.norm_squared();
                if (squared > math::kCoordinationCutoff2)
                    continue;
                if (squared == 0)
                    throw std::invalid_argument("PW D3: coincident atoms");
                const auto term = math::coordination(covalent, squared);
                run.cn[left] += term.weight;
                run.cn[right] += term.weight;
                // Appended in increasing `right`: the three-body step relies
                // on this order for key(side.other, next.other).
                run.neighbors[left].push_back(
                    {right, delta, squared, term.slope});
            }
        }
}

/// Two-body energy (`pbcedisp`), its direct gradient and the C6 adjoints.
void two_body(Evaluation& run, ATV::pw::D3Damping damping,
              DispersionTerm& term) {
    const auto& positions = run.geometry.positions;
    const auto& shifts = run.geometry.shifts;
    for (int left = 0; left < run.count; ++left)
        for (int right = left; right < run.count; ++right) {
            const auto& table = run.pair(left, right);
            auto& data = run.pairs[key(left, right)];
            data.coefficient =
                math::interpolate(table, run.cn[left], run.cn[right]);
            const double value = data.coefficient.value;
            data.root = std::sqrt(value);
            data.inverse = 0.5 / value;
            double adjoint = 0;
            const Vec3 offset = positions[right] - positions[left];
            for (auto image = first_image(left, right, shifts.size());
                 image < shifts.size(); ++image) {
                const auto delta = offset + shifts[image];
                const double squared = delta.norm_squared();
                if (squared > math::kPairCutoff2)
                    continue;
                const auto kernel =
                    math::pair(damping, squared, table.radius, table.ratio);
                term.energy_ha += value * kernel.energy;
                adjoint += kernel.energy;
                accumulate(term.forces_ha_bohr, term.virial_ha, left, right,
                           delta, 2 * value * kernel.derivative[0]);
            }
            run.lambda[left] += adjoint * data.coefficient.first;
            run.lambda[right] += adjoint * data.coefficient.second;
        }
}

/// Three-body ATM triangles of the forward lists of `left` into `sum`.
void triangles_of(const Evaluation& run, int left, Sum& sum) {
    auto edge = [&](int from, int to, const Vec3& delta, const PairData& data,
                    double energy, double radial) {
        const double adjoint = energy * data.inverse;
        sum.lambda[from] += adjoint * data.coefficient.first;
        sum.lambda[to] += adjoint * data.coefficient.second;
        accumulate(sum.force, sum.virial, from, to, delta, radial);
    };
    const auto& list = run.neighbors[left];
    for (std::size_t first = 0; first < list.size(); ++first) {
        const auto& side = list[first];
        const auto& base = run.pairs[key(left, side.other)];
        for (std::size_t second = first + 1; second < list.size(); ++second) {
            const auto& next = list[second];
            const auto closing = next.delta - side.delta;
            const double squared = closing.norm_squared();
            if (squared > math::kCoordinationCutoff2)
                continue;
            const auto& alt = run.pairs[key(left, next.other)];
            const auto& last = run.pairs[key(side.other, next.other)];
            const double factor = base.root * alt.root * last.root;
            const auto kernel =
                math::triangle(side.squared, next.squared, squared,
                               run.pair(left, side.other).radius
                                   * run.pair(left, next.other).radius
                                   * run.pair(side.other, next.other).radius);
            const double energy = factor * kernel.energy;
            sum.energy += energy;
            edge(left, side.other, side.delta, base, energy,
                 2 * factor * kernel.derivative[0]);
            edge(left, next.other, next.delta, alt, energy,
                 2 * factor * kernel.derivative[1]);
            edge(side.other, next.other, closing, last, energy,
                 2 * factor * kernel.derivative[2]);
        }
    }
}

/// Three-body ATM (`pbcthreebody`): one partial sum per thread over a
/// round-robin of anchor atoms, merged in thread order.
void three_body(Evaluation& run, DispersionTerm& term) {
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    std::vector<Sum> partial(threads, Sum(run.count));
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1)
#endif
    for (int left = 0; left < run.count; ++left) {
        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif
        triangles_of(run, left, partial[thread]);
    }
    for (const auto& sum : partial) {
        term.energy_ha += sum.energy;
        for (int lane = 0; lane < 6; ++lane)
            term.virial_ha[lane] += sum.virial[lane];
        for (int atom = 0; atom < run.count; ++atom) {
            run.lambda[atom] += sum.lambda[atom];
            for (int axis = 0; axis < 3; ++axis)
                term.forces_ha_bohr[atom][axis] += sum.force[atom][axis];
        }
    }
}

/// C6 chain rule through the coordination numbers (`pbcgdisp`).
void chain(const Evaluation& run, DispersionTerm& term) {
    for (int left = 0; left < run.count; ++left)
        for (const auto& edge : run.neighbors[left])
            accumulate(term.forces_ha_bohr, term.virial_ha, left, edge.other,
                       edge.delta,
                       edge.slope
                           * (run.lambda[left] + run.lambda[edge.other]));
}

} // namespace

D3Geometry::D3Geometry(const Frame& frame) : positions(frame.nlocal()) {
    const int count = frame.nlocal();
    const auto& box = frame.box;
    if (!(box.volume() > 0))
        throw std::invalid_argument("PW D3 requires a periodic cell");
    for (int atom = 0; atom < count; ++atom) {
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
        const double bound = std::ceil(std::sqrt(math::kPairCutoff2) * inverse);
        if (!(bound > 0 && (2 * bound + 1) * images < INT_MAX / 2))
            throw std::length_error("PW D3 image bounds exceeded");
        bounds[axis] = int(bound);
        pair_extent[axis] = 2 * bounds[axis] + 1;
        coordination_extent[axis] =
            2 * int(std::ceil(math::kCoordinationCutoff * inverse)) + 1;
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

D3Species::D3Species(const Frame& frame) : species(frame.nlocal()) {
    static const dispersion::D3Params params;
    const auto numbers = frame.span(kAtom_atomic_number);
    std::vector<int> elements;
    for (int atom = 0; atom < frame.nlocal(); ++atom) {
        const int z = int(numbers[atom]);
        if (!dispersion::D3Params::supports_element(z))
            throw std::invalid_argument(
                "PW D3: no D3 C6 references for atomic number "
                + std::to_string(z)
                + " (core/dispersion/dftd3_tables.h lists the supported "
                  "elements)");
        int index = 0;
        while (index < int(elements.size()) && elements[index] != z)
            ++index;
        if (index == int(elements.size()))
            elements.push_back(z);
        species[atom] = index;
    }
    count = int(elements.size());
    pairs.resize(std::size_t(count) * count);
    for (int left = 0; left < count; ++left)
        for (int right = 0; right < count; ++right) {
            const int a = elements[left], b = elements[right];
            const auto& refs = params.c6ab[a][b];
            if (refs.empty() || int(refs.size()) > math::kMaxReferences)
                throw std::logic_error("PW D3: malformed C6 reference table");
            auto& pair = pairs[left * count + right];
            pair.covalent = params.rcov[a] + params.rcov[b];
            pair.radius = params.r0ab[a][b];
            pair.ratio = 3 * params.r2r4[a] * params.r2r4[b];
            pair.count = int(refs.size());
            for (int ref = 0; ref < pair.count; ++ref) {
                pair.c6[ref] = refs[ref].c6;
                pair.left[ref] = refs[ref].cn_a;
                pair.right[ref] = refs[ref].cn_b;
            }
        }
}

DispersionTerm periodic_d3(const Frame& frame, const ATV::pw::D3& model) {
    const int count = frame.nlocal();
    const D3Species tables(frame);
    const D3Geometry geometry(frame);
    Evaluation run{tables,
                   geometry,
                   count,
                   std::vector<double>(count),
                   std::vector<double>(count),
                   std::vector<std::vector<Edge>>(count),
                   std::vector<PairData>(key(0, count))};
    DispersionTerm term;
    term.forces_ha_bohr.assign(count, {0, 0, 0});
    coordinate(run);
    two_body(run, model.damping, term);
    if (model.three_body)
        three_body(run, term);
    chain(run, term);
    return term;
}

} // namespace ATV::cpu::pw::internal
