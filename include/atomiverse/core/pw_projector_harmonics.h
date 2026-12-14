#pragma once
#include <cmath>

namespace ATV::pw::internal {

struct CubicHarmonic {
    double value, dx, dy, dz;
};

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline CubicHarmonic solid_f(int magnetic, double qx, double qy, double qz) {
    const double xx = qx * qx, yy = qy * qy, zz = qz * qz;
    const double xy = qx * qy, xz = qx * qz, yz = qy * qz;
    const double diff = xx - yy, cone = 4 * zz - xx - yy;
    const double sector = std::sqrt(35 / (32 * M_PI));
    const double mixed = std::sqrt(105 / (4 * M_PI));
    const double polar = std::sqrt(21 / (32 * M_PI));
    const double axial = std::sqrt(7 / (16 * M_PI));
    switch (magnetic) {
    case 0:
        return {sector * qy * (3 * xx - yy), 6 * sector * xy, 3 * sector * diff, 0};
    case 1:
        return {mixed * xy * qz, mixed * yz, mixed * xz, mixed * xy};
    case 2:
        return {polar * qy * cone, -2 * polar * xy, polar * (cone - 2 * yy),
                8 * polar * yz};
    case 3:
        return {axial * qz * (2 * zz - 3 * (xx + yy)), -6 * axial * xz,
                -6 * axial * yz, 3 * axial * (2 * zz - xx - yy)};
    case 4:
        return {polar * qx * cone, polar * (cone - 2 * xx), -2 * polar * xy,
                8 * polar * xz};
    case 5:
        return {.5 * mixed * qz * diff, mixed * xz, -mixed * yz, .5 * mixed * diff};
    default:
        return {sector * qx * (xx - 3 * yy), 3 * sector * diff, -6 * sector * xy, 0};
    }
}
} // namespace ATV::pw::internal
