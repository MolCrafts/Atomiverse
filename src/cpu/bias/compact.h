#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <typeinfo>
#include <vector>

#include "../../core/bias/geometry.h"
#include "atomiverse/cpu/bias/angle_cv.h"
#include "atomiverse/cpu/bias/dihedral_cv.h"
#include "atomiverse/cpu/bias/distance_cv.h"
#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::bias::internal {

// Nonoverlapping components, least significant first.
template <int Capacity>
struct Expansion {
    double parts[Capacity];
    int size = 0;

    void add(double x) {
        int kept = 0;
        for (int i = 0; i < size; ++i) {
            // Knuth TwoSum, growing from the least significant part.
            const double y = parts[i], sum = x + y;
            const double v = sum - x;
            const double error = (x - (sum - v)) + (y - v);
            if (error != 0)
                parts[kept++] = error;
            x = sum;
        }
        if (x != 0)
            parts[kept++] = x;
        size = kept;
    }
};

// Recover the lattice index from the translation already selected by
// Box::min_image. Rounding the raw fractional bond would change the
// selected image in skew cells.
inline double expanded_triple(const double r[][3], const Box& box,
                              const double bonds[3][3]) {
    Expansion<8> exact[3][3]; // two endpoints and three split products
    for (int i = 0; i < 3; ++i) {
        Vec3 shift{};
        for (int d = 0; d < 3; ++d)
            shift[d] = (r[i + 1][d] - r[i][d]) - bonds[i][d];
        const auto image = box.to_fractional(shift);
        for (int d = 0; d < 3; ++d) {
            auto& component = exact[i][d];
            component.add(r[i + 1][d]);
            component.add(-r[i][d]);
            for (int j = 0; j < 3; ++j) {
                const double n = -std::nearbyint(image[j]);
                if (n == 0)
                    continue;
                const double h = box.cell()(d, j), high = n * h;
                component.add(std::fma(n, h, -high));
                component.add(high);
            }
        }
    }
    // Each nonzero component occupies at least one distinct binary64
    // bit position, from the smallest subnormal through the largest power.
    Expansion<2098> sum;
    auto product = [&](double x, double y, double z) {
        const double xy = x * y;
        for (double factor : {std::fma(x, y, -xy), xy}) {
            const double high = factor * z;
            sum.add(std::fma(factor, z, -high));
            sum.add(high);
        }
    };
    for (int i = 0; i < 3; ++i) {
        for (int sign : {1, -1}) {
            const auto& a = exact[0][i];
            const auto& b = exact[1][(i + 3 + sign) % 3];
            const auto& c = exact[2][(i + 3 - sign) % 3];
            for (int x = 0; x < a.size; ++x)
                for (int y = 0; y < b.size; ++y)
                    for (int z = 0; z < c.size; ++z)
                        product(sign * a.parts[x], b.parts[y], c.parts[z]);
        }
    }
    return sum.size ? sum.parts[sum.size - 1] : 0.0;
}

inline double torsion_sine(const dihedral_geom::Geometry& t,
                           const double r[][3], const Box& box) {
    const double bonds[3][3] = {
        {t.b1x, t.b1y, t.b1z}, {t.b2x, t.b2y, t.b2z}, {t.b3x, t.b3y, t.b3z}};
    double triple = t.b1x * t.n2x + t.b1y * t.n2y + t.b1z * t.n2z;
    // Include the pre-image scale: translation can cancel most of a
    // bond or introduce error along an otherwise zero Cartesian axis.
    double scale = 1;
    for (int i = 0; i < 3; ++i) {
        double length = 0;
        for (int d = 0; d < 3; ++d)
            length += std::abs(r[i + 1][d] - r[i][d]) + std::abs(bonds[i][d]);
        scale *= length;
    }
    if (std::abs(triple) <= 16 * std::numeric_limits<double>::epsilon() * scale)
        triple = expanded_triple(r, box, bonds);
    return triple * t.b2_len * t.n1_inv * t.n2_inv;
}

struct Tuple {
    ATV::bias::internal::Geometry geometry;
    int rows[4];
    int count;

    double scatter(int n, double* grad) const {
        if (grad) {
            std::fill_n(grad, 3 * n, 0.0);
            for (int i = 0; i < count; ++i)
                std::copy_n(geometry.gradient[i], 3, grad + 3 * rows[i]);
        }
        return geometry.value;
    }
};

// A halo rebuild can advance row_revision without changing any owned
// tags. Compare the whole sequence once per revision across all tuple
// sizes. Only tuples resolved at the matching predecessor can skip the
// uniqueness scan. Revisions are process-unique, even across Frames.
struct OwnedTagSnapshot {
    std::vector<TagInt> tags;
    std::uint64_t current = 0;
    std::uint64_t identical_predecessor = 0;

    bool unchanged(const Frame& frame, std::uint64_t previous) {
        if (previous && current == frame.row_revision())
            return previous == identical_predecessor;

        const auto n = static_cast<std::size_t>(frame.nlocal());
        // Allocate only at CV build. A larger Frame or a different
        // execution thread can always use the ordinary resolution path.
        if (previous && n > tags.capacity())
            return false;
        const auto* ids = frame.span(kAtom_tag).data();
        if (previous && n == tags.size()
            && std::equal(tags.begin(), tags.end(), ids)) {
            identical_predecessor = current;
        } else {
            tags.assign(ids, ids + n);
            identical_predecessor = 0;
        }
        current = frame.row_revision();
        return previous && previous == identical_predecessor;
    }
};

inline thread_local OwnedTagSnapshot owned_tags;

template <int N>
void resolve(const Frame& frame, const TagInt (&tags)[N], int (&rows)[N],
             std::uint64_t& revision) {
    if (owned_tags.unchanged(frame, revision)) {
        revision = frame.row_revision();
        return;
    }
    const auto* ids = frame.span(kAtom_tag).data();
    const int n = frame.nlocal();
    // Frame indices may be partial, stale or include ghosts. Even a valid
    // hit needs a uniqueness check: rebuild_tag_index uses emplace.
    int found[N];
    std::fill_n(found, N, -1);
    for (int row = 0; row < n; ++row)
        for (int i = 0; i < N; ++i)
            if (ids[row] == tags[i]) {
                if (found[i] >= 0)
                    throw std::runtime_error("CV: ambiguous local atom tag");
                found[i] = row;
            }
    if (std::find(found, found + N, -1) != found + N)
        throw std::runtime_error(
            "CV: missing tag, provide all selected atoms locally");
    std::copy_n(found, N, rows);
    revision = frame.row_revision();
}

// All tuple sizes read the same three columns. The process-unique row
// revision guards Frame lifetime, while the Block generation also catches
// column replacements that leave the tags and row numbering intact.
struct TuplePositions {
    std::uint64_t revision;
    const Block* owner;
    std::uint64_t generation;
    Span<const double> x, y, z;
};

inline thread_local TuplePositions tuple_positions{};

template <int N>
[[gnu::always_inline]] inline Tuple
compact(const Frame& frame, const TagInt (&tags)[N], int (&rows)[N],
        std::uint64_t& revision, bool derivatives,
        const Block* block = nullptr) {
    if (!revision)
        throw std::runtime_error("CV: build() not called");
    if (revision != frame.row_revision())
        resolve(frame, tags, rows, revision);
    const auto& atoms = block ? *block : frame.block(kAtom_x.block);
    auto& columns = tuple_positions;
    if (columns.revision != revision || columns.owner != &atoms
        || columns.generation != atoms.generation())
        columns = {revision,
                   &atoms,
                   atoms.generation(),
                   atoms.span(kAtom_x),
                   atoms.span(kAtom_y),
                   atoms.span(kAtom_z)};
    const auto* x = columns.x.data();
    const auto* y = columns.y.data();
    const auto* z = columns.z.data();
    Tuple result{};
    result.count = N;
    double r[N][3];
    for (int i = 0; i < N; ++i) {
        const int row = rows[i];
        result.rows[i] = row;
        r[i][0] = x[row];
        r[i][1] = y[row];
        r[i][2] = z[row];
    }
    if (!ATV::bias::internal::evaluate</*CrossProductAngle=*/true>(
            r,
            [&](double& dx, double& dy, double& dz) {
                frame.box.min_image(dx, dy, dz);
            },
            derivatives, result.geometry,
            [&](const auto& t, const auto& positions) {
                return torsion_sine(t, positions, frame.box);
            }))
        throw std::runtime_error(
            N == 2   ? "DistanceCV: zero separation"
            : N == 3 ? "AngleCV: zero bond length"
                     : "DihedralCV: colinear dihedral (undefined φ)");
    return result;
}

// Select once at setup. Subclasses may override evaluate() and must not
// inherit their base type's compact evaluator.
struct BuiltinCV {
    template <class Visitor>
    static bool visit(const CollectiveVariable& cv, Visitor visit_tuple) {
        const auto& type = typeid(cv);
        if (type == typeid(DistanceCV))
            visit_tuple(static_cast<const DistanceCV&>(cv).tags_,
                        std::type_identity<DistanceCV>{});
        else if (type == typeid(AngleCV))
            visit_tuple(static_cast<const AngleCV&>(cv).tags_,
                        std::type_identity<AngleCV>{});
        else if (type == typeid(DihedralCV))
            visit_tuple(static_cast<const DihedralCV&>(cv).tags_,
                        std::type_identity<DihedralCV>{});
        else
            return false;
        return true;
    }

    template <class CV>
    static constexpr int count = std::extent_v<decltype(CV::tags_)>;

    template <class CV>
    [[gnu::always_inline]] static inline Tuple
    evaluate(const CollectiveVariable& base, const Frame& frame,
             bool derivatives, const Block& atoms) {
        const auto& cv = static_cast<const CV&>(base);
        return compact(frame, cv.tags_, cv.rows_, cv.revision_, derivatives,
                       &atoms);
    }
};
} // namespace ATV::cpu::bias::internal
