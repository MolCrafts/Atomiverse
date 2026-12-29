#include "atomiverse/cpu/montecarlo/internal/bridge_closure.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace ATV::cpu::mc::internal
{
namespace
{
// Subtract the sphere at the origin from the other two. The two
// projections fix a line normal to the plane of the three centres.
bool intersections(const Vec3& b, const Vec3& c, double a2, double b2, double c2, std::array<Vec3, 2>& points)
{
    const double length = b.norm();
    const double scale = std::max({a2, b2, c2, b.norm_squared(), c.norm_squared()});
    const double tol = 256 * std::numeric_limits<double>::epsilon() * scale;
    if (!(length * length > tol))
        return false;
    const auto u = b / length;
    const double i = u.dot(c);
    const auto perpendicular = c - u * i;
    const double j = perpendicular.norm();
    if (!(j * j > tol))
        return false;
    const auto v = perpendicular / j;
    const double x = (a2 - b2 + length * length) / (2 * length);
    const double y = (a2 - c2 + c.norm_squared() - 2 * i * x) / (2 * j);
    const double z2 = a2 - x * x - y * y;
    if (!(z2 > tol))
        return false;
    const auto center = u * x + v * y;
    const auto offset = u.cross(v) * std::sqrt(z2);
    points = {center + offset, center - offset};
    return true;
}
} // namespace

double Bridge::determinant() const
{
    // Block triangular derivative of the six half-squared distances in P,Q.
    return std::abs(p.dot(h.cross(r)) * q.dot(p.cross(r)));
}

BridgeRoots bridge_closure(const Bridge& source, const Vec3& r, const Vec3& t)
{
    std::array<Vec3, 2> ps;
    std::array<Vec3, 2> qs;
    if (!intersections(source.h, r, source.p.norm_squared(), (source.p - source.h).norm_squared(),
                       (source.p - source.r).norm_squared(), ps))
        return {};
    BridgeRoots result;
    for (const auto& p : ps)
    {
        if (!intersections(p, r, source.q.norm_squared(), (source.q - source.p).norm_squared(),
                           (source.q - source.r).norm_squared(), qs))
            return {};
        for (const auto& q : qs)
            result.roots[result.count++] = {source.h, p, q, r, t};
    }
    return result;
}
} // namespace ATV::cpu::mc::internal
