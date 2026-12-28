/// @file cpu/planewave/internal/ewald.h
/// @brief 3D Ewald summation for periodic point charges (energy + ionic forces).
#pragma once

#include "atomiverse/core/precision.h"
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/frame/box.h"
#include <array>
#include <span>
#include <vector>

namespace ATV::cpu::pw::internal
{

/// Integer combination h v0 + k v1 + l v2 of the columns of a direct or
/// reciprocal cell.
inline Vec3 lattice_vector(const Mat3& vectors, int h, int k, int l)
{
    Vec3 out;
    for (int d = 0; d < 3; ++d)
    {
        out[d] = static_cast<AccReal>(h) * vectors(d, 0) + static_cast<AccReal>(k) * vectors(d, 1) +
                 static_cast<AccReal>(l) * vectors(d, 2);
    }
    return out;
}

/// Visit every (h, k, l) with |h|, |k|, |l| ≤ extent, l fastest.
template <class Visitor>
void for_each_image(int extent, Visitor visit)
{
    for (int h = -extent; h <= extent; ++h)
    {
        for (int k = -extent; k <= extent; ++k)
        {
            for (int l = -extent; l <= extent; ++l)
                visit(h, k, l);
        }
    }
}

/// @brief Ewald ion–ion energy and forces for classical point charges.
///
/// A uniform compensating background neutralizes a nonzero total charge.
/// Energy includes real, reciprocal, self and background terms [Hartree].
/// Ion-ion precision is independent of the electronic plane-wave cutoff.
/// Forces differentiate the same energy; self/background have zero ionic
/// position derivatives.
class EwaldSummation
{
    AccReal e_real_ = 0, e_recip_ = 0, e_self_ = 0;
    AccReal e_background_ = 0;
    AccReal alpha_ = static_cast<AccReal>(1);
    AccReal real_cutoff_ = 0, reciprocal_cutoff_ = 0;
    std::array<AccReal, 6> virial_ha_{};
    std::vector<Vec3> positions_bohr_;
    std::vector<Vec3> forces_bohr_; ///< F = −∂E/∂R [Hartree/Bohr]

    void choose_domains_(AccReal q_abs, const cpu::Box& cell_bohr);
    void sum_real_space_(std::span<const AccReal> charges, const cpu::Box& cell_bohr);
    void sum_reciprocal_space_(std::span<const AccReal> charges, const cpu::Box& cell_bohr);

  public:
    /// @param pos_ang Positions [Å].
    /// @param charges Point charges (nuclear Z or valence, same as energy path).
    /// @param cell Simulation cell [Å].
    EwaldSummation(const std::vector<Vec3>& pos_ang, const std::vector<AccReal>& charges, const cpu::Box& cell);

    [[nodiscard]] AccReal total_energy() const { return e_real_ + e_recip_ + e_self_ + e_background_; }
    [[nodiscard]] AccReal real_energy() const { return e_real_; }
    [[nodiscard]] AccReal recip_energy() const { return e_recip_; }
    [[nodiscard]] AccReal self_energy() const { return e_self_; }
    /// @brief Uniform compensating-background energy [Hartree].
    [[nodiscard]] AccReal background_energy() const { return e_background_; }
    [[nodiscard]] AccReal alpha() const { return alpha_; }
    /// @brief Real-space precision domain [Bohr], shared by ionic Hessians.
    [[nodiscard]] AccReal real_cutoff() const { return real_cutoff_; }
    /// @brief Reciprocal precision domain [1/Bohr], shared by ionic Hessians.
    [[nodiscard]] AccReal reciprocal_cutoff() const { return reciprocal_cutoff_; }
    /// @brief Primary-cell representatives [Bohr], shared by ionic Hessians.
    [[nodiscard]] std::span<const Vec3> positions_bohr() const { return positions_bohr_; }

    /// @brief Ionic Ewald forces [Hartree/Bohr], one per input charge.
    [[nodiscard]] const std::vector<Vec3>& forces_bohr() const { return forces_bohr_; }

    /// Compressive-positive -dE/d epsilon at fixed fractional coordinates,
    /// in Hartree; Voigt xx,yy,zz,xy,xz,yz. Includes the charged background.
    /// Alpha is held fixed in the analytic sum; its cancellation error is
    /// controlled by the same independent 1e-14-Ha precision domains.
    [[nodiscard]] const std::array<AccReal, 6>& virial_ha() const { return virial_ha_; }
};

} // namespace ATV::cpu::pw::internal
