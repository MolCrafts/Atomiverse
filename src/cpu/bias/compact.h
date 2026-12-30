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

namespace ATV::cpu::bias::internal
{

// Nonoverlapping components, least significant first.
template <int Capacity>
struct Expansion
{
    double parts[Capacity]{};
    int size = 0;

    void add(double x)
    {
        int kept = 0;
        for (int i = 0; i < size; ++i)
        {
            // Knuth TwoSum, growing from the least significant part.
            const double y = parts[i];
            const double sum = x + y;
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

    void add_product(double x, double y)
    {
        const double high = x * y;
        add(std::fma(x, y, -high));
        add(high);
    }

    [[nodiscard]] double leading() const { return size ? parts[size - 1] : 0.0; }
};

// Two endpoints and three split products per component.
using ExactBond = Expansion<8>[3];

struct GeometryFilter
{
    const Box& box;

    // Recover the image selected by min_image. Rounding the raw fractional
    // bond instead would change the selected image in skew cells.
    void expand(const double* from, const double* to, const double* bond, ExactBond& exact) const
    {
        Vec3 shift{};
        for (int d = 0; d < 3; ++d)
            shift[d] = (to[d] - from[d]) - bond[d];
        const auto image = box.to_fractional(shift);
        for (int d = 0; d < 3; ++d)
        {
            exact[d].add(to[d]);
            exact[d].add(-from[d]);
            for (int j = 0; j < 3; ++j)
            {
                const double n = -std::nearbyint(image[j]);
                if (n != 0)
                    exact[d].add_product(n, box.cell()(d, j));
            }
        }
    }

    // Translation can cancel most of a bond, so include the pre-image scale.
    static double scale(const double* from, const double* to, const double* bond)
    {
        double length = 0;
        for (int d = 0; d < 3; ++d)
            length += std::abs(to[d] - from[d]) + std::abs(bond[d]);
        return length;
    }

    static constexpr double roundoff = 16 * std::numeric_limits<double>::epsilon();

    double angle_normal(const double r[][3], const double* a, const double* b, double* n) const
    {
        for (int d = 0; d < 3; ++d)
        {
            const int j = (d + 1) % 3;
            const int k = (d + 2) % 3;
            const double product = a[k] * b[j];
            n[d] = std::fma(a[j], b[k], -product) + std::fma(-a[k], b[j], product);
        }
        const double area = std::sqrt(ATV::bias::internal::dot(n, n));
        if (area > roundoff * scale(r[1], r[0], a) * scale(r[1], r[2], b))
            return area;

        // Reconstruct both legs before normalizing. Even the sign of a
        // determinant can be lost in the endpoint subtractions.
        ExactBond u;
        ExactBond v;
        expand(r[1], r[0], a, u);
        expand(r[1], r[2], b, v);
        for (int d = 0; d < 3; ++d)
        {
            Expansion<256> sum; // two 8 by 8 products, split into two parts
            for (int sign : {1, -1})
            {
                const auto& x = u[(d + 3 + sign) % 3];
                const auto& y = v[(d + 3 - sign) % 3];
                for (int i = 0; i < x.size; ++i)
                {
                    for (int j = 0; j < y.size; ++j)
                        sum.add_product(sign * x.parts[i], y.parts[j]);
                }
            }
            n[d] = sum.leading();
        }
        return std::hypot(n[0], n[1], n[2]);
    }

    double expanded_triple(const double r[][3], const double bonds[3][3]) const
    {
        ExactBond exact[3];
        for (int i = 0; i < 3; ++i)
            expand(r[i], r[i + 1], bonds[i], exact[i]);
        // Each nonzero component occupies at least one distinct binary64
        // bit position, from the smallest subnormal through the largest power.
        Expansion<2098> sum;
        auto product = [&](double x, double y, double z) {
            const double xy = x * y;
            for (double factor : {std::fma(x, y, -xy), xy})
            {
                sum.add_product(factor, z);
            }
        };
        for (int i = 0; i < 3; ++i)
        {
            for (int sign : {1, -1})
            {
                const auto& a = exact[0][i];
                const auto& b = exact[1][(i + 3 + sign) % 3];
                const auto& c = exact[2][(i + 3 - sign) % 3];
                for (int x = 0; x < a.size; ++x)
                {
                    for (int y = 0; y < b.size; ++y)
                    {
                        for (int z = 0; z < c.size; ++z)
                            product(sign * a.parts[x], b.parts[y], c.parts[z]);
                    }
                }
            }
        }
        return sum.leading();
    }

    double torsion_sine(const dihedral_geom::Geometry& t, const double r[][3]) const
    {
        const double bonds[3][3] = {{t.b1x, t.b1y, t.b1z}, {t.b2x, t.b2y, t.b2z}, {t.b3x, t.b3y, t.b3z}};
        double triple = t.b1x * t.n2x + t.b1y * t.n2y + t.b1z * t.n2z;
        double bound = roundoff;
        for (int i = 0; i < 3; ++i)
            bound *= scale(r[i], r[i + 1], bonds[i]);
        if (std::abs(triple) <= bound)
            triple = expanded_triple(r, bonds);
        return triple * t.b2_len * t.n1_inv * t.n2_inv;
    }
};

struct Tuple
{
    ATV::bias::internal::Geometry geometry;
    int rows[4];
    int count;

    double scatter(int n, double* grad) const
    {
        if (grad)
        {
            std::fill_n(grad, 3 * n, 0.0);
            for (int i = 0; i < count; ++i)
                std::copy_n(geometry.gradient[i], 3, grad + 3 * static_cast<std::ptrdiff_t>(rows[i]));
        }
        return geometry.value;
    }
};

// All CVs on this thread share the atom columns. Row revisions guard Frame
// lifetime and reordering, Block generations guard storage replacements.
class CVColumns
{
  public:
    struct Positions
    {
        const StorageReal *x, *y, *z;
    };

    Positions positions(const Frame& frame, const Block* block = nullptr)
    {
        bind(frame, block);
        if (!positions_.x)
            positions_ = {owner_->span(kAtom_x).data(), owner_->span(kAtom_y).data(), owner_->span(kAtom_z).data()};
        return positions_;
    }

    const TagInt* tags(const Frame& frame)
    {
        bind(frame, nullptr);
        if (!tags_)
            tags_ = owner_->span(kAtom_tag).data();
        return tags_;
    }

  private:
    void bind(const Frame& frame, const Block* block)
    {
        const auto* atoms = block ? block : &frame.block(kAtom_x.block);
        if (revision_ != frame.row_revision() || owner_ != atoms || generation_ != atoms->generation())
        {
            revision_ = frame.row_revision();
            owner_ = atoms;
            generation_ = atoms->generation();
            positions_ = {};
            tags_ = nullptr;
        }
    }

    std::uint64_t revision_ = 0;
    const Block* owner_ = nullptr;
    std::uint64_t generation_ = 0;
    Positions positions_{};
    const TagInt* tags_ = nullptr;
};

inline thread_local CVColumns columns;

// A halo rebuild can advance row_revision without changing any owned
// tags. Compare the whole sequence once per revision across all tuple
// sizes. Only tuples resolved at the matching predecessor can skip the
// uniqueness scan. Revisions are process-unique, even across Frames.
struct OwnedTagSnapshot
{
    std::vector<TagInt> tags;
    std::uint64_t current = 0;
    std::uint64_t identical_predecessor = 0;

    bool unchanged(const Frame& frame, std::uint64_t previous)
    {
        if (previous && current == frame.row_revision())
            return previous == identical_predecessor;

        const auto n = static_cast<std::size_t>(frame.nlocal());
        // Allocate only at CV build. A larger Frame or a different
        // execution thread can always use the ordinary resolution path.
        if (previous && n > tags.capacity())
            return false;
        const auto* ids = columns.tags(frame);
        if (previous && n == tags.size() && std::equal(tags.begin(), tags.end(), ids))
        {
            identical_predecessor = current;
        }
        else
        {
            tags.assign(ids, ids + n);
            identical_predecessor = 0;
        }
        current = frame.row_revision();
        return previous != 0 && previous == identical_predecessor;
    }
};

inline thread_local OwnedTagSnapshot owned_tags;

template <int N>
void resolve(const Frame& frame, const TagInt (&tags)[N], int (&rows)[N], std::uint64_t& revision)
{
    if (owned_tags.unchanged(frame, revision))
    {
        revision = frame.row_revision();
        return;
    }
    const auto* ids = columns.tags(frame);
    const int n = frame.nlocal();
    // Frame indices may be partial, stale or include ghosts. Even a valid
    // hit needs a uniqueness check: rebuild_tag_index uses emplace.
    int found[N];
    std::fill_n(found, N, -1);
    for (int row = 0; row < n; ++row)
    {
        for (int i = 0; i < N; ++i)
        {
            if (ids[row] == tags[i])
            {
                if (found[i] >= 0)
                    throw std::runtime_error("CV: ambiguous local atom tag");
                found[i] = row;
            }
        }
    }
    if (std::find(found, found + N, -1) != found + N)
        throw std::runtime_error("CV: missing tag, provide all selected atoms locally");
    std::copy_n(found, N, rows);
    revision = frame.row_revision();
}

// The caller has resolved the N rows and checked the column generation.
template <int N>
[[gnu::always_inline]] inline Tuple compact(const Frame& frame, CVColumns::Positions positions, const int* rows,
                                            bool derivatives)
{
    const auto [x, y, z] = positions;
    Tuple result{};
    result.count = N;
    double r[N][3];
    for (int i = 0; i < N; ++i)
    {
        const int row = rows[i];
        result.rows[i] = row;
        r[i][0] = x[row];
        r[i][1] = y[row];
        r[i][2] = z[row];
    }
    if (!ATV::bias::internal::evaluate(
            r, [&](double& dx, double& dy, double& dz) { frame.box.min_image(dx, dy, dz); }, derivatives,
            result.geometry, GeometryFilter{frame.box}))
    {
        throw std::runtime_error(N == 2   ? "DistanceCV: zero separation"
                                 : N == 3 ? "AngleCV: zero bond length"
                                          : "DihedralCV: collinear dihedral (undefined φ)");
    }
    return result;
}

template <int N>
[[gnu::always_inline]] inline Tuple compact(const Frame& frame, const TagInt (&tags)[N], int (&rows)[N],
                                            std::uint64_t& revision, bool derivatives, const Block* block = nullptr)
{
    if (!revision)
        throw std::runtime_error("CV: build() not called");
    if (revision != frame.row_revision())
        resolve(frame, tags, rows, revision);
    return compact<N>(frame, columns.positions(frame, block), rows, derivatives);
}

// Select once at setup. Subclasses may override evaluate() and must not
// inherit their base type's compact evaluator.
struct BuiltinCV
{
    template <class Visitor>
    static bool visit(const CollectiveVariable& cv, Visitor visit_tuple)
    {
        // The exact type is compared, so the static downcasts below are safe. A
        // dynamic_cast would also accept a class derived from a built-in CV.
        const auto& type = typeid(cv);
        if (type == typeid(DistanceCV))
        {
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-static-cast-downcast): typeid was compared
            visit_tuple(static_cast<const DistanceCV&>(cv).tags_, std::type_identity<DistanceCV>{});
        }
        else if (type == typeid(AngleCV))
        {
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-static-cast-downcast): typeid was compared
            visit_tuple(static_cast<const AngleCV&>(cv).tags_, std::type_identity<AngleCV>{});
        }
        else if (type == typeid(DihedralCV))
        {
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-static-cast-downcast): typeid was compared
            visit_tuple(static_cast<const DihedralCV&>(cv).tags_, std::type_identity<DihedralCV>{});
        }
        else
        {
            return false;
        }
        return true;
    }

    template <class CV>
    static constexpr int count = std::extent_v<decltype(CV::tags_)>;

    template <class CV>
    [[gnu::always_inline]] static Tuple evaluate(const CollectiveVariable& base, const Frame& frame, bool derivatives,
                                                 const Block& atoms)
    {
        const auto& cv = static_cast<const CV&>(base);
        return compact(frame, cv.tags_, cv.rows_, cv.revision_, derivatives, &atoms);
    }
};
} // namespace ATV::cpu::bias::internal
