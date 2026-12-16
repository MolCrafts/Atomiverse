/// @file cpu/planewave/internal/projector_harmonics.h
/// @brief Real solid harmonics through l = 3 and the (−i)^l projector phase,
///        the one angular implementation of the plane-wave KB projectors,
///        atomic orbitals and their strain/position derivatives on CPU and
///        CUDA (host setup and device kernels).
///
/// Convention: h_lm(q) = |q|^l Y_lm(q̂), a homogeneous Cartesian polynomial
/// of degree l, with the L²(S²)-normalized real harmonics Y_lm of QE 7.6
/// Modules/ylmr2.f90 (∫ Y_lm Y_l'm' dΩ = δ_ll' δ_mm'). The component index
/// is m + l for m = −l..l (sin-type m < 0, cos-type m > 0, no Condon–Shortley
/// sign); QE orders a shell (0, +1, −1, +2, −2, …) and carries the
/// Condon–Shortley sign. The two sets differ by a signed permutation inside
/// each l shell, and every KB quantity sums Σ_m |β_lm⟩⟨β_lm| over a whole
/// shell, so energies, forces and stress are independent of the choice (the
/// addition theorem). The projector phase is (−i)^l, QE 7.6
/// upflib/init_us_2_acc.f90 `pref = (0.d0, -1.d0)**nhtol`.
#pragma once

#include <stdexcept>

#if defined(__CUDACC__)
#define ATV_PW_HOST_DEVICE __host__ __device__
#else
#define ATV_PW_HOST_DEVICE
#endif

namespace ATV::cpu::pw::internal {

/// Highest admitted scalar projector angular momentum (f channel).
inline constexpr int kMaxProjectorAngular = 3;
/// Components 2l + 1 of the highest admitted projector shell.
inline constexpr int kMaxProjectorComponents = 2 * kMaxProjectorAngular + 1;

/// @brief One real solid harmonic and its Cartesian gradient.
struct SolidHarmonic {
    double value;       ///< h_lm(q) = |q|^l Y_lm(q̂).
    double gradient[3]; ///< ∂h_lm/∂q_x, ∂h_lm/∂q_y, ∂h_lm/∂q_z.
};

/// @brief Complex number re + i·im, usable in host and device code.
struct ProjectorPhase {
    double re; ///< Real part.
    double im; ///< Imaginary part.
};

/// @brief Reject an angular momentum outside 0..kMaxProjectorAngular
///        (throws on the host, traps on the device; never a fallback value).
ATV_PW_HOST_DEVICE inline void reject_projector_angular() {
#if defined(__CUDA_ARCH__)
    __trap();
#else
    throw std::invalid_argument(
        "projector harmonics: angular momentum l must be in [0, 3] and the "
        "component in [0, 2l]");
#endif
}

/// @brief Real solid harmonic h_lm(q) = |q|^l Y_lm(q̂) and its gradient.
/// @param l Angular momentum, 0..3.
/// @param m Component index m + l, 0..2l (m = −l..l).
/// @param x,y,z Cartesian components of q (any length unit).
/// @return Value and Cartesian gradient of the degree-l polynomial.
ATV_PW_HOST_DEVICE inline SolidHarmonic
real_solid_harmonic(int l, int m, double x, double y, double z) {
    // Normalizations √((2l+1)/(4π)·(l−|m|)!/(l+|m|)!·(2−δ_m0)) with the
    // polynomial prefactors folded in, to double precision.
    constexpr double s0 = 0.28209479177387814; // √(1/(4π))
    constexpr double p1 = 0.4886025119029199;  // √(3/(4π))
    constexpr double d2 = 1.0925484305920792;  // √(15/(4π))
    constexpr double d0 = 0.31539156525252005; // √(5/(16π))
    constexpr double f3 = 0.5900435899266435;  // √(35/(32π))
    constexpr double f2 = 2.890611442640554;   // √(105/(4π))
    constexpr double f1 = 0.4570457994644658;  // √(21/(32π))
    constexpr double f0 = 0.3731763325901154;  // √(7/(16π))
    if (l < 0 || l > kMaxProjectorAngular || m < 0 || m > 2 * l) {
        reject_projector_angular();
        return {0, {0, 0, 0}};
    }
    const double xx = x * x, yy = y * y, zz = z * z;
    switch (l * 8 + m) {
    case 0: // s
        return {s0, {0, 0, 0}};
    case 8: // p_y
        return {p1 * y, {0, p1, 0}};
    case 9: // p_z
        return {p1 * z, {0, 0, p1}};
    case 10: // p_x
        return {p1 * x, {p1, 0, 0}};
    case 16: // d_xy
        return {d2 * x * y, {d2 * y, d2 * x, 0}};
    case 17: // d_yz
        return {d2 * y * z, {0, d2 * z, d2 * y}};
    case 18: // d_z²
        return {d0 * (2 * zz - xx - yy),
                {-2 * d0 * x, -2 * d0 * y, 4 * d0 * z}};
    case 19: // d_xz
        return {d2 * x * z, {d2 * z, 0, d2 * x}};
    case 20: // d_x²−y²
        return {d2 * (xx - yy) / 2, {d2 * x, -d2 * y, 0}};
    case 24: // f_y(3x²−y²)
        return {f3 * y * (3 * xx - yy),
                {6 * f3 * x * y, 3 * f3 * (xx - yy), 0}};
    case 25: // f_xyz
        return {f2 * x * y * z, {f2 * y * z, f2 * x * z, f2 * x * y}};
    case 26: // f_y(4z²−x²−y²)
        return {f1 * y * (4 * zz - xx - yy),
                {-2 * f1 * x * y, f1 * (4 * zz - xx - 3 * yy), 8 * f1 * y * z}};
    case 27: // f_z(2z²−3x²−3y²)
        return {
            f0 * z * (2 * zz - 3 * xx - 3 * yy),
            {-6 * f0 * x * z, -6 * f0 * y * z, 3 * f0 * (2 * zz - xx - yy)}};
    case 28: // f_x(4z²−x²−y²)
        return {f1 * x * (4 * zz - xx - yy),
                {f1 * (4 * zz - 3 * xx - yy), -2 * f1 * x * y, 8 * f1 * x * z}};
    case 29: // f_z(x²−y²)
        return {f2 * z * (xx - yy) / 2,
                {f2 * x * z, -f2 * y * z, f2 * (xx - yy) / 2}};
    default: // 30, f_x(x²−3y²): the range check admits nothing else
        return {f3 * x * (xx - 3 * yy),
                {3 * f3 * (xx - yy), -6 * f3 * x * y, 0}};
    }
}

/// @brief Real spherical harmonic Y_lm(q̂) = h_lm(q)/|q|^l.
/// @param l Angular momentum, 0..3.
/// @param m Component index m + l, 0..2l.
/// @param x,y,z Cartesian components of q.
/// @param r |q|; at r ≤ 1e-16 every l > 0 harmonic is returned as 0 (its
///        radial factor q^l vanishes there in every caller).
/// @return Y_lm(q̂).
ATV_PW_HOST_DEVICE inline double
real_spherical_harmonic(int l, int m, double x, double y, double z, double r) {
    const double h = real_solid_harmonic(l, m, x, y, z).value;
    if (l == 0)
        return h;
    if (!(r > 1e-16))
        return 0;
    double scale = 1 / r, inverse = scale;
    for (int k = 1; k < l; ++k)
        scale *= inverse;
    return h * scale;
}

/// @brief Projector phase (−i)^l.
/// @param l Angular momentum, 0..3.
/// @return (−i)^l as re + i·im.
ATV_PW_HOST_DEVICE inline ProjectorPhase minus_i_power(int l) {
    switch (l) {
    case 0:
        return {1, 0};
    case 1:
        return {0, -1};
    case 2:
        return {-1, 0};
    case 3:
        return {0, 1};
    default:
        reject_projector_angular();
        return {0, 0};
    }
}

} // namespace ATV::cpu::pw::internal
