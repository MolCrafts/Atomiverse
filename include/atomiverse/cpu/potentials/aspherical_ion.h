/// @file cpu/potentials/aspherical_ion.h
/// @brief Aspherical ion models (AIM and DAIM).
#pragma once

#include <cstddef>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"

namespace ATV::cpu
{

/// @brief Self energy 2 D cosh(β s) + exp(ζ² |ν|²) − 1 in atomic units.
struct DipolarShape
{
    double D;          ///< Radius stiffness scale [Ha].
    double beta, zeta; ///< Inverse lengths [1/bohr].
};

/// @brief Radial exponential and damped dispersion coefficients in atomic units.
struct IonRadial
{
    double H, h;   ///< Amplitude [Ha] and exponent [1/bohr].
    double C6, C8; ///< Dispersion coefficients [Ha bohr^6, Ha bohr^8].
    double m6, m8; ///< Damping exponents [1/bohr].
};

/// @brief Short-range interaction of a rigid ligand with a deformable ion.
struct IonLigand
{
    double A, a, B, k; ///< Two amplitude [Ha], exponent [1/bohr] pairs acting on the deformed gap.
    IonRadial radial;  ///< Terms acting on the distance between nuclei.
};

/// @brief Relax the radius, dipolar and optional quadrupolar shape of one ion species on the full nearest-image list.
///
/// Jahn and Madden, doi:10.1016/j.pepi.2007.04.002, Eqs. 5–6 (AIM).
/// Serva et al., doi:10.1063/5.0029702, Eqs. 6–10. Includes the absolute self energy.
/// Rigid pairs have no short-range term. Supply electrostatics and induced dipoles separately.
class AsphericalIon : public Potential, public NeighborConsumer
{
  public:
    /// @brief Construct an AIM or DAIM potential with fixed atomic-unit coefficients.
    /// All coefficients must be finite. Self and gap coefficients must be positive.
    /// Radial H, C6 and C8 may be zero. Their exponents h, m6 and m8 must stay positive.
    /// @param cutoff Positive finite nearest-image cutoff in run length units (strict).
    /// @param ion_type Nonnegative deformable Frame type index.
    /// @param shape Self coefficients of that type.
    /// @param radial Radial interaction between two deformable ions.
    /// @param ligands Nonempty table indexed by distinct nonnegative rigid types other than ion_type.
    /// @param tol Positive finite bound on the absolute shape gradient [Ha/bohr].
    /// @param max_iter Positive limit on Newton steps per ion.
    /// @param eta Positive finite inverse length [1/bohr] for AIM. Omit for dipolar DAIM.
    AsphericalIon(double cutoff, int ion_type, DipolarShape shape, IonRadial radial, std::map<int, IonLigand> ligands,
                  double tol = 1e-13, int max_iter = 50, std::optional<double> eta = std::nullopt);

    /// @return Cutoff in run length units.
    [[nodiscard]] double cutoff() const { return cutoff_; }
    /// @return Deformable Frame type index.
    [[nodiscard]] int ion_type() const { return ion_type_; }
    /// @return Self energy coefficients in atomic units.
    [[nodiscard]] DipolarShape shape() const { return shape_; }
    /// @return Radial coefficients for two deformable ions in atomic units.
    [[nodiscard]] IonRadial radial() const { return radial_; }
    /// @return Rigid type to interaction coefficients in atomic units.
    [[nodiscard]] const std::map<int, IonLigand>& ligands() const { return ligands_; }
    /// @return Shape gradient tolerance [Ha/bohr].
    [[nodiscard]] double tol() const { return tol_; }
    /// @return Maximum Newton steps per ion.
    [[nodiscard]] int max_iter() const { return max_iter_; }
    /// @brief Quadrupolar self interaction.
    /// @return Inverse length [1/bohr] for AIM, empty for DAIM.
    [[nodiscard]] std::optional<double> eta() const { return eta_; }
    /// @return Signed radius changes in Frame order [bohr], zero for rigid sites.
    [[nodiscard]] std::span<const double> radius_changes() const { return radii_; }
    /// @return Packed xyz extensions in Frame order [bohr], zero for rigid sites.
    [[nodiscard]] std::span<const double> shape_vectors() const { return vectors_; }

    /// @brief Last successful symmetric traceless shape tensors in Frame order.
    /// @return Packed xx, yy, zz, xy, xz, yz [bohr], zero for rigid sites and DAIM.
    [[nodiscard]] std::span<const double> shape_tensors() const { return tensors_; }

    [[nodiscard]] std::string name() const override { return "aspherical_ion"; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    [[nodiscard]] AccReal neighbor_cutoff() const override { return cutoff_; }
    [[nodiscard]] NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Full; }
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

  private:
    template <std::size_t N>
    void launch_shape_(const LaunchContext& ctx, auto eta);
    void assign_types_(const Frame& frame);

    double cutoff_;
    int ion_type_;
    DipolarShape shape_;
    IonRadial radial_;
    std::map<int, IonLigand> ligands_;
    double tol_;
    int max_iter_;
    std::optional<double> eta_;
    std::vector<const IonLigand*> ligand_;
    std::vector<double> trial_;
    std::vector<double> radii_, vectors_, tensors_;
};
} // namespace ATV::cpu
