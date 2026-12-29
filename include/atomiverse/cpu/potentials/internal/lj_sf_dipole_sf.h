/// @file cpu/potentials/internal/lj_sf_dipole_sf.h
/// @brief Force-shifted 12-6 and permanent point multipoles through dipole order.
#pragma once

#include "atomiverse/core/pair_kernel.h"
#include "atomiverse/core/vec3.h"
#include <cmath>
#include <stdexcept>

namespace ATV::cpu::internal
{

/// @brief Coefficients and single-pair law for one resolved type pair.
/// The electrostatic tangent is taken at fixed direction (Allen & Tildesley,
/// Computer Simulation of Liquids, Eq. 5.13 and App. C.3). For angular
/// amplitude f and t = r/C, f/r^n acquires 1 - (n+1)t^n + n t^(n+1).
/// The 12-6 tangent instead uses r², giving a constant shift of -U'(r)/r.
class LJSFDipoleSFKernel
{
  public:
    struct Contribution
    {
        double lj = 0;
        double electrostatic = 0;
        Vec3 force_i = Vec3::zeros();
        Vec3 torque_i = Vec3::zeros();
        Vec3 torque_j = Vec3::zeros();
    };

    /// @param epsilon Well depth [energy].
    /// @param sigma Zero of the unshifted 12-6 potential [length].
    /// @param lj_cut 12-6 cutoff [length].
    /// @param coul_cut Multipole cutoff [length].
    LJSFDipoleSFKernel(double epsilon, double sigma, double lj_cut, double coul_cut)
        : lj_{epsilon, sigma * sigma, lj_cut * lj_cut, 0}, coul_sq_(coul_cut * coul_cut)
    {
        if (!std::isfinite(epsilon) || epsilon < 0 || !std::isfinite(lj_.sigma_sq) || sigma <= 0 || lj_.sigma_sq == 0 ||
            !std::isfinite(lj_.cutoff_sq) || lj_cut <= 0 || lj_.cutoff_sq == 0 || !std::isfinite(coul_sq_) ||
            coul_cut <= 0 || coul_sq_ == 0)
        {
            throw std::invalid_argument(
                "LJSFDipoleSF needs finite epsilon >= 0, sigma > 0 and positive finite cutoffs");
        }
        inv_coul_ = 1 / coul_cut;
        const auto edge = lj_.raw(lj_.cutoff_sq, 0.0, 0.0);
        lj_.v_shift = edge.energy;
        edge_force_ = edge.fpair;
    }

    [[nodiscard]] double edge_force() const { return edge_force_; }

    // Scalar and SIMD lanes share the angular derivatives. The coefficients
    // along each moment also multiply its cross product with the displacement.
    template <class T>
    struct Angular
    {
        T qq, qmu, mumu, radial, along_u, along_v, couple;
    };

    template <class T>
    [[nodiscard]] static Angular<T> multipoles(T t, T inv2, T k1, T qi, T qj, T a, T b, T dot)
    {
        const T gap = 1 - t;
        const T gap2 = gap * gap;
        const T h = gap * (1 + t);
        const T p = gap2 * (1 + 2 * t);
        const T b_shift = gap2 * (1 + 2 * t + 3 * t * t);
        const T a_shift = h * (1 + t * t);
        const T projection = a * b * inv2;
        const T tensor = dot - 3 * projection;
        const T mixed = qi * b - qj * a;
        const T k3 = k1 * inv2;
        const T k5 = 3 * k3 * inv2;
        // Only the radial dipole derivative takes A. Differentiating the
        // direction leaves the energy shift B on the transverse force.
        return {k1 * qi * qj * gap2,
                k3 * p * mixed,
                k3 * b_shift * tensor,
                k3 * h * qi * qj + k5 * (h * mixed + a_shift * tensor - 2 * b_shift * projection),
                k3 * p * qj + k5 * b_shift * b,
                -k3 * p * qi + k5 * b_shift * a,
                k3 * b_shift};
    }

    /// @brief Evaluate an image pair, with the force on j equal to -force_i.
    /// @param d Image displacement x_i - x_j [length].
    /// @param qi Charge of i [charge].
    /// @param qj Charge of j [charge].
    /// @param u Moment of i [charge times length].
    /// @param v Moment of j [charge times length].
    /// @param lj_weight Special-bond weight for the 12-6 interaction.
    /// @param coul_factor Coulomb constant times pair scale and special-bond weight.
    /// @return Separate energies, force [energy/length] and both torques [energy].
    [[nodiscard]] Contribution evaluate(const Vec3& d, double qi, double qj, const Vec3& u, const Vec3& v,
                                        double lj_weight, double coul_factor) const
    {
        const double r2 = d.norm_squared();
        const bool lj_active = r2 < lj_.cutoff_sq && lj_weight != 0 && lj_.eps != 0;
        const bool coul_active = r2 < coul_sq_ && coul_factor != 0;
        if (r2 == 0)
        {
            if (lj_active || (coul_active && (qi != 0 || u.norm_squared() != 0) && (qj != 0 || v.norm_squared() != 0)))
                throw std::domain_error("LJSFDipoleSF: coincident interacting sites");
            return {};
        }

        Contribution result;
        double radial = 0;
        if (lj_active)
        {
            const auto term = lj_.raw(r2, 0.0, 0.0);
            result.lj = lj_weight * (term.energy + 0.5 * edge_force_ * (r2 - lj_.cutoff_sq));
            radial = lj_weight * (term.fpair - edge_force_);
        }
        if (!coul_active)
        {
            result.force_i = d * radial;
            return result;
        }

        const double inv2 = 1 / r2;
        const double inv = std::sqrt(inv2);
        const double t = r2 * inv * inv_coul_;
        const auto m = multipoles(t, inv2, coul_factor * inv, qi, qj, u.dot(d), v.dot(d), u.dot(v));
        result.electrostatic = m.qq + m.qmu + m.mumu;
        result.force_i = d * (radial + m.radial) + u * m.along_u + v * m.along_v;
        const Vec3 couple = u.cross(v) * m.couple;
        result.torque_i = u.cross(d) * m.along_u - couple;
        result.torque_j = v.cross(d) * m.along_v + couple;
        return result;
    }

  private:
    potentials::LJKernel lj_;
    double coul_sq_;
    double inv_coul_;
    double edge_force_;
};

} // namespace ATV::cpu::internal
