/// @file cpu/potentials/aspherical_ion.h
/// @brief Dipole aspherical ion model (DAIM).
#pragma once

#include <array>
#include <map>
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

/// @brief Relax the radius and dipolar shape of one ion species on the full nearest-image list.
///
/// Serva et al., doi:10.1063/5.0029702, Eqs. 6–10. Includes the absolute self energy.
/// Rigid pairs have no short-range term. Supply electrostatics and induced dipoles separately.
class AsphericalIon : public Potential, public NeighborConsumer
{
  public:
    /// @brief Construct a DAIM potential with fixed atomic-unit coefficients.
    /// @param cutoff Strict nearest-image cutoff in run length units.
    /// @param ion_type Deformable Frame type index.
    /// @param shape Self coefficients of that type.
    /// @param radial Radial interaction between two deformable ions.
    /// @param ligands Unlike interactions indexed by rigid Frame type.
    /// @param tol Maximum absolute shape gradient [Ha/bohr].
    /// @param max_iter Maximum Newton steps per ion.
    AsphericalIon(double cutoff, int ion_type, DipolarShape shape, IonRadial radial, std::map<int, IonLigand> ligands,
                  double tol = 1e-13, int max_iter = 50);

    /// @return Cutoff in run length units.
    [[nodiscard]] double cutoff() const { return cutoff_; }
    /// @return Signed radius changes in Frame order [bohr], zero for rigid sites.
    [[nodiscard]] std::span<const double> radius_changes() const { return radii_; }
    /// @return Packed xyz extensions in Frame order [bohr], zero for rigid sites.
    [[nodiscard]] std::span<const double> shape_vectors() const { return vectors_; }

    [[nodiscard]] std::string name() const override { return "aspherical_ion"; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    [[nodiscard]] AccReal neighbor_cutoff() const override { return cutoff_; }
    [[nodiscard]] NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Full; }
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

  private:
    void assign_types_(const Frame& frame);

    double cutoff_;
    int ion_type_;
    DipolarShape shape_;
    IonRadial radial_;
    std::map<int, IonLigand> ligands_;
    double tol_;
    int max_iter_;
    std::vector<const IonLigand*> ligand_;
    std::vector<std::array<double, 4>> trial_;
    std::vector<double> radii_, vectors_;
};
} // namespace ATV::cpu
