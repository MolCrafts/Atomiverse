/// @file cpu/longrange/ewald.h
/// @brief Reciprocal-space Ewald summation — CPU.
///
/// Thin Frame/MPI wrapper over `ATV::longrange::EwaldSum`. Adds, on top of the
/// real-space `CoulLong` contribution:
///
///   E_recip = qqrd2e · (2π/V) Σ_{k≠0} exp(−k²/4α²)/k² · |S(k)|²
///   E_self  = −qqrd2e · (α/√π) Σ_i q_i²
///   E_corr  = −qqrd2e · π/(2 V α²) · (Σ_i q_i)²      (net-charge term)
///
/// **Distributed (MPI) operation.** Each rank forms the partial structure
/// factor over its owned atoms, the complex S(k) is `MPI_Allreduce`-summed
/// across ranks, then every rank evaluates reciprocal forces on its own
/// atoms from the global S(k). The reciprocal energy / stress and the
/// net-charge term are added on rank 0 only (the `Reduce` component sums
/// `scalars.energy` across ranks); the self-energy partitions naturally and
/// is added per rank over owned atoms.
///
/// Citation: P. P. Ewald, *Ann. Phys.* **369**, 253 (1921).
/// DOI: 10.1002/andp.19213690304.
///
/// **Slab (quasi-2D).** Call `set_slab_factor` with \(f>1\) for a slab
/// geometry: reciprocal sum on extended period \(L_z' = f L_z\) plus
/// Yeh–Berkowitz \(k=0\) dipole correction (J. Chem. Phys. **111**, 3155).
/// Without it the sum is pure 3D Ewald.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/core/role.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/curvature_protocol.h"
#include "atomiverse/cpu/longrange/ewald_sum.h"
#include "atomiverse/cpu/longrange/kspace.h"

namespace ATV::cpu
{

/// @brief Reciprocal-space Ewald summation for periodic electrostatics.
///
/// **Curvature** (`CurvatureSource`, configurational temperature): Hessian
/// product, Laplacian and Laplacian gradient of the reciprocal energy
/// (`EwaldSum::add_curvature`), from a structure factor recomputed at the
/// current positions. Together with `CoulLong`'s real-space part the total
/// Laplacian is \(-4\pi k_e\sum q^2/V\) for a neutral cell. Single
/// process, 3D only (slab refused).
class KSpaceEwald : public cpu::KSpace, public cpu::CurvatureSource
{
  public:
    /// @param alpha    Ewald splitting parameter α [1/Å]. Must match the
    ///                 real-space `CoulLong` α.
    /// @param accuracy Relative accuracy target; sets the reciprocal-vector
    ///                 cutoff. Default 1e-5.
    /// @param per_atom Publish reciprocal energies and extensive virials on a local 3D Frame.
    explicit KSpaceEwald(double alpha, double accuracy = 1e-5, bool per_atom = false);

    /// @return Whether to write the seven per-atom Ewald columns in run energy units.
    [[nodiscard]] bool per_atom() const noexcept { return per_atom_; }

    /// @brief Recommended α for a real-space cutoff and accuracy.
    static double recommend_alpha(double cutoff, double accuracy = 1e-5);

    /// @brief Treat the cell as a slab open along z.
    ///
    /// Use an orthorhombic box periodic in x and y only. The real-space
    /// list keeps the physical cell. Pure 3D requires all axes periodic.
    /// Reciprocal space uses the volume \(V' = L_x L_y (f L_z)\) and the
    /// Yeh–Berkowitz correction is applied.
    /// @param factor Volume factor \(f > 1\); `std::nullopt`, the default, is pure 3D Ewald.
    /// @throws std::invalid_argument if a given factor is not finite and above 1.
    void set_slab_factor(std::optional<double> factor);
    /// @return The slab volume factor, empty for pure 3D Ewald.
    [[nodiscard]] std::optional<double> slab_factor() const { return slab_factor_; }

    [[nodiscard]] std::string name() const override { return "ewald"; }
    [[nodiscard]] LongRangeContract long_range_contract() const override
    {
        return {LongRangeRole::ReciprocalSpace, sum_.alpha(), static_cast<AccReal>(0), sum_.accuracy()};
    }
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::force, 100)};
    }

    CurvatureSource* as_curvature_source() override { return this; }
    void add_curvature(const LaunchContext& ctx, const CurvatureRows& rows) override;

    void build(const BuildContext& ctx) override;
    void destroy(const DestroyContext& ctx) override;
    [[nodiscard]] std::size_t memory_bytes() const override;

  protected:
    void compute(const LaunchContext& ctx) override;

  private:
    /// @brief Rebuild the reciprocal-vector tables if the cell / slab changed.
    void ensure_kvectors(const cpu::Frame& frame, bool initial_build);

    [[nodiscard]] bool slab_active() const noexcept { return slab_factor_.has_value(); }

    longrange::EwaldSum sum_;
    bool per_atom_;

    // Canonical Box mutation revision used to detect NPT/deform changes.
    const cpu::Box* box_identity_ = nullptr;
    std::uint64_t cell_revision_ = 0;
    std::optional<double> slab_factor_;
    bool have_kvectors_ = false;

    // Per-atom phase factors of the current positions, built once per
    // evaluation and shared by S(k) and the forces.
    longrange::EwaldPhases phases_;
    // Scratch structure-factor accumulators (sized to #k vectors).
    std::vector<double> sr_, si_;
    // Directional structure factor of the curvature field (#k vectors).
    std::vector<double> tr_, ti_;
};

} // namespace ATV::cpu
