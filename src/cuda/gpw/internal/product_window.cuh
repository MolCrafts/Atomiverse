#pragma once

#include "atomiverse/cuda/gpw/internal/product_collocate.cuh"

namespace ATV::cuda::gpw::internal {

inline constexpr int kProductWindowBlock = 256;
inline constexpr int kProductAxisCacheSize = 1024;

__device__ __forceinline__ double ipow_nonneg(double x, int n) {
    double value = 1.0;
    for (int i = 0; i < n; ++i)
        value *= x;
    return value;
}

/// Radius where the angular-weighted Gaussian falls below eps.
__device__ inline double product_radius(double mag, double p, int angular,
                                        double eps) {
    if (!(mag > 0.0) || !(p > 0.0) || !(eps > 0.0))
        return 0.0;
    const double log_mag = log(fmax(mag, 1e-300));
    const double log_eps = log(fmax(eps, 1e-300));
    double r2 = fmax(0.0, (log_mag - log_eps) / p);
    for (int it = 0; it < 4; ++it) {
        const double r = sqrt(fmax(r2, 1e-30));
        r2 = fmax(0.0, (log_mag + angular * log(r) - log_eps) / p);
    }
    return sqrt(fmax(r2, 0.0));
}

struct ProductAxisPoint {
    long offset;
    double distance2;
    double factor;
};

struct ProductWindow {
    long start[3];
    long length[3];
    double radius2;
};

__device__ inline ProductWindow product_window(const CollocateGridDesc& grid,
                                               const DeviceProduct& product,
                                               double magnitude,
                                               bool integrate = false) {
    const int monomial = product.la[0] + product.la[1] + product.la[2]
                         + product.lb[0] + product.lb[1] + product.lb[2];
    double radius;
    if (grid.periodic) {
        const int degree = integrate && product.integration_L >= 0
                               ? product.integration_L
                               : product.L_win;
        const int angular = degree >= 0 ? degree : monomial;
        radius = product_radius(magnitude, product.p, angular, grid.eps_win);
        if (!integrate && product.coefficient_max < magnitude
            && product.coefficient_max > 0) {
            const double refined = product_radius(
                product.coefficient_max, product.p, angular, grid.eps_win);
            if (refined > 0)
                radius = fmin(radius, refined);
        }
    } else {
        // Both directions screen the same bare shape even for zero density
        // weights. Bound displaced Cartesian powers by (r + shift)^monomial.
        // Beyond sqrt(monomial/p) this bound times exp(-p*r²/2) decreases.
        const double scale = fmax(1.0, product.mag);
        double log_bound =
            log(scale) - log(grid.eps_win > 0 ? grid.eps_win : 1e-14);
        double decay = product.p;
        if (monomial > 0) {
            double shift = 0.0;
            for (int a = 0; a < 3; ++a) {
                shift = fmax(shift, fabs(product.pc[a] - product.ra[a]));
                shift = fmax(shift, fabs(product.pc[a] - product.rb[a]));
            }
            log_bound += monomial * log(shift + sqrt(monomial / product.p));
            decay *= 0.5;
        }
        radius = sqrt(fmax(0.0, log_bound / decay));
    }
    ProductWindow window{};
    // CPU single_sphere_bounds rounds up to the finest spacing and
    // includes both endpoints of every cell intersecting the sphere.
    const bool grouped = product.geom_mag >= 0;
    if (grouped) {
        const double x = grid.L[0] / grid.n[0], y = grid.L[1] / grid.n[1],
                     z = grid.L[2] / grid.n[2];
        const double dr = fmin(x, fmin(y, z));
        if (2 * radius < fmax(x, fmax(y, z)))
            return {};
        radius = dr * ceil(radius / dr);
    }
    window.radius2 = radius * radius * (grouped ? 1.0 + 1.e-14 : 1.0);
    for (int axis = 0; axis < 3; ++axis) {
        const double spacing = grid.L[axis] / grid.n[axis];
        const long center = static_cast<long>(
            floor((product.pc[axis] - grid.origin[axis]) / spacing));
        const long half = static_cast<long>(
            grouped ? floor(radius / spacing + 1e-8) : ceil(radius / spacing));
        window.start[axis] = center - half;
        window.length[axis] = 2 * half + 1 + grouped;
        if (!grid.periodic) {
            const long end = min(center + half + 1 + grouped,
                                 static_cast<long>(grid.n[axis]));
            window.start[axis] = max(0L, window.start[axis]);
            if (end <= window.start[axis])
                return {};
            window.length[axis] = end - window.start[axis];
        }
    }
    return window;
}

__device__ __forceinline__ ProductAxisPoint
product_axis_point(const CollocateGridDesc& grid, const DeviceProduct& product,
                   int axis, long index, long stride) {
    const int n = grid.n[axis];
    long wrapped = grid.periodic ? index % n : index;
    if (wrapped < 0)
        wrapped += n;
    const double x =
        grid.origin[axis] + grid.L[axis] * static_cast<double>(index) / n;
    const double dx = x - product.pc[axis];
    double d2 = dx * dx;
    if (product.geom_mag >= 0) {
        const double spacing = grid.L[axis] / n;
        const long delta =
            index
            - static_cast<long>(
                floor((product.pc[axis] - grid.origin[axis]) / spacing));
        const double nearest = (delta > 0 ? delta - 1 : delta) * spacing;
        d2 = nearest * nearest;
    }
    const double factor = exp(-product.p * dx * dx)
                          * ipow_nonneg(x - product.ra[axis], product.la[axis])
                          * ipow_nonneg(x - product.rb[axis], product.lb[axis]);
    return {wrapped * stride, d2, factor};
}

template <class Visit>
__device__ void visit_product(const CollocateGridDesc& grid,
                              const DeviceProduct& product,
                              const ProductWindow& window,
                              ProductAxisPoint* cache, Visit& visit) {
    const long stride[3] = {static_cast<long>(grid.n[1]) * grid.n[2], grid.n[2],
                            1};
    const long offset[3] = {0, window.length[0],
                            window.length[0] + window.length[1]};
    const bool cached = offset[2] + window.length[2] <= kProductAxisCacheSize;
    if (cached) {
        for (int axis = 0; axis < 3; ++axis)
            for (long i = threadIdx.x; i < window.length[axis]; i += blockDim.x)
                cache[offset[axis] + i] = product_axis_point(
                    grid, product, axis, window.start[axis] + i, stride[axis]);
        __syncthreads();
    }

    // Warps cover different rows, with consecutive lanes on the contiguous
    // grid axis. Only the one-dimensional factors are cached.
    for (long i = 0; i < window.length[0]; ++i) {
        const auto x = cached
                           ? cache[i]
                           : product_axis_point(grid, product, 0,
                                                window.start[0] + i, stride[0]);
        for (long j = threadIdx.x / warpSize; j < window.length[1];
             j += blockDim.x / warpSize) {
            const auto y =
                cached ? cache[offset[1] + j]
                       : product_axis_point(grid, product, 1,
                                            window.start[1] + j, stride[1]);
            const double dxy2 = x.distance2 + y.distance2;
            if (dxy2 > window.radius2)
                continue;
            const long row = x.offset + y.offset;
            const double xy = x.factor * y.factor;
            for (long k = threadIdx.x % warpSize; k < window.length[2];
                 k += warpSize) {
                const auto z =
                    cached ? cache[offset[2] + k]
                           : product_axis_point(grid, product, 2,
                                                window.start[2] + k, stride[2]);
                if (dxy2 + z.distance2 <= window.radius2)
                    visit(row + z.offset, xy * z.factor);
            }
        }
    }
}

} // namespace ATV::cuda::gpw::internal
