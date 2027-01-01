#pragma once

#include "atomiverse/core/observe/internal/voronoi_site.h"

#include <type_traits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_VORONOI_HD __host__ __device__
#else
#define ATV_VORONOI_HD
#endif

namespace ATV::observe::internal
{

template <class T>
struct VoronoiPoint
{
    T x, y;
};

// Project one face along its dominant normal. Independent faces can be
// measured in parallel. A negative result requests a wider retry.
template <class T, class Box>
ATV_VORONOI_HD double face_volume(const VoronoiPlane<T>* planes, int count, int face, const Box& box, double& radius2,
                                  VoronoiPoint<T>* scratch, int capacity)
{
    const auto f = planes[face];
    const int k = VoronoiSite::dominant_axis<3>(f.nrm);
    const int u = (k + 1) % 3;
    const int v = (k + 2) % 3;
    const double x = 0.5 * box.length(u);
    const double y = 0.5 * box.length(v);
    VoronoiPoint<T>* polygon[] = {scratch, scratch + capacity};
    polygon[0][0] = {T(-x), T(-y)};
    polygon[0][1] = {T(x), T(-y)};
    polygon[0][2] = {T(x), T(y)};
    polygon[0][3] = {T(-x), T(y)};
    int size = 4;
    int side = 0;
    for (int j = 0; j < count; ++j)
    {
        if (j == face)
            continue;
        const auto p = planes[j];
        T A{};
        T B{};
        T C{};
        double eps = 0;
        if constexpr (std::is_same_v<T, VoronoiWide>)
        {
            // Multiply the substituted inequality by |f_k| to avoid
            // division before cancellation. Preserve the sense of the cut.
            const T sign(std::copysign(1., static_cast<double>(f.nrm[k])));
            const auto projected = [&](T value, T base) { return sign * (f.nrm[k] * value - p.nrm[k] * base); };
            A = projected(p.nrm[u], f.nrm[u]);
            B = projected(p.nrm[v], f.nrm[v]);
            C = projected(p.offset, f.offset);
            if (static_cast<double>(A) == 0 && static_cast<double>(B) == 0)
            {
                if (static_cast<double>(C) < 0 || (static_cast<double>(C) == 0 && j < face))
                    return 0;
                continue;
            }
        }
        else
        {
            // Subtract before multiplying at the midpoint of f. Equal
            // components cancel exactly in the compensated determinant.
            const auto projected = [&](double value, double base) {
                const double product = p.nrm[k] * base;
                return (std::fma(value, f.nrm[k], -product) + std::fma(-p.nrm[k], base, product)) / f.nrm[k];
            };
            A = projected(p.nrm[u], f.nrm[u]);
            B = projected(p.nrm[v], f.nrm[v]);
            double slack = 0;
            for (int d = 0; d < 3; ++d)
                slack += p.nrm[d] * (p.nrm[d] - f.nrm[d]);
            C = 0.5 * (slack + A * f.nrm[u] + B * f.nrm[v]);
            // A close pair elsewhere in the cell can present two nearly
            // identical planes even when neither site is close to this one.
            // If both the projected span and offset lose 18 bits, restart
            // the row before roundoff can assign a patch to both faces.
            const double scale = std::abs(A) * x + std::abs(B) * y + std::abs(C);
            if (VoronoiSite::needs_refinement(scale, p.offset))
                return -1;
            eps = VoronoiSite::plane_tolerance(C, std::sqrt(A * A + B * B));
        }
        auto prev = polygon[side][size - 1];
        T last = A * prev.x + B * prev.y - C;
        int m = 0;
        for (int i = 0; i < size; ++i)
        {
            auto cur = polygon[side][i];
            const T dist = A * cur.x + B * cur.y - C;
            const auto l = static_cast<double>(last);
            const auto r = static_cast<double>(dist);
            const bool crossing = (l < -eps && r > eps) || (l > eps && r < -eps);
            const bool keep = r <= eps;
            if (static_cast<int>(crossing) + static_cast<int>(keep) > capacity - m)
                return -1;
            if (crossing)
            {
                if constexpr (std::is_same_v<T, VoronoiWide>)
                {
                    const T t = last / (last - dist);
                    polygon[1 - side][m++] = {prev.x + t * (cur.x - prev.x), prev.y + t * (cur.y - prev.y)};
                }
                else
                {
                    const double first[]{prev.x, prev.y};
                    const double second[]{cur.x, cur.y};
                    const double normal[]{A, B};
                    double point[2];
                    VoronoiSite::intersect<2>(first, second, last, dist, normal, C, point);
                    polygon[1 - side][m++] = {point[0], point[1]};
                }
            }
            if (keep)
                polygon[1 - side][m++] = cur;
            last = dist;
            prev = cur;
        }
        if (m < 3)
            return 0;
        side = 1 - side;
        size = m;
    }

    // Anchor the triangle fan at a vertex to keep small areas local.
    const auto origin = polygon[side][0];
    T area2(0);
    T dx(0);
    T dy(0);
    for (int i = 0; i < size; ++i)
    {
        const auto cur = polygon[side][i];
        const T z = (f.offset - f.nrm[u] * cur.x - f.nrm[v] * cur.y) / f.nrm[k];
        radius2 = std::fmax(radius2, static_cast<double>(cur.x * cur.x + cur.y * cur.y + z * z));
        const T next_x = cur.x - origin.x;
        const T next_y = cur.y - origin.y;
        area2 = area2 + (dx * next_y - dy * next_x);
        dx = next_x;
        dy = next_y;
    }
    // The projection Jacobian cancels the normal length in the pyramid height.
    return std::abs(static_cast<double>(area2 * f.offset / f.nrm[k])) / 6;
}
} // namespace ATV::observe::internal

#undef ATV_VORONOI_HD
