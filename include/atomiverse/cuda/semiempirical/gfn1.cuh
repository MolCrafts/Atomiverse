#pragma once
#include "atomiverse/cuda/component/neighbor_protocol.cuh"
#include "atomiverse/cuda/component/semiempirical.cuh"
#include "atomiverse/cuda/evaluate/internal/input_geometry.cuh"
#include "atomiverse/semiempirical/scc_controls.h"
#include <array>
#include <memory>
#include <span>
#include <vector>

namespace ATV::cuda::semiempirical
{
namespace internal
{
struct Gfn1Workspace;
}
/// @brief Isolated GFN1-xTB free energy and analytic forces.
/// A driver must register a NeighborList whose cutoff covers every pair of the
/// molecule. Standalone calls register it automatically.
/// The resident symmetric solver requires dense matrices with 32-bit indices.
///
/// The SCC loop is compiled into a device graph by `build`, so the SCC controls
/// are set before that; later calls throw std::logic_error.
class GFN1 final : public Semiempirical,
                   public NeighborConsumer,
                   public cuda::driver::internal::InputGeometry,
                   public ATV::semiempirical::SccControls
{
  public:
    [[nodiscard]] std::string name() const override { return "gfn1"; }

    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override { return this; }
    /// @brief There is no fixed range. Each launch checks the molecular diameter.
    /// @return Fixed minimum cutoff [Angstrom].
    [[nodiscard]] double neighbor_cutoff() const override { return 0.; }

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    GFN1(GFN1&&) noexcept;
    GFN1(const GFN1&) = delete;
    GFN1& operator=(const GFN1&) = delete;
    ~GFN1() override;
    [[nodiscard]] bool graph_capturable() const override { return false; }
    void on_retrieve(const BuildContext& /*ctx*/) override;
    void destroy(const DestroyContext& /*ctx*/) override;

    /// @brief Wiberg bond orders from the accepted total and spin densities.
    /// @return Dimensionless symmetric N by N matrix in row-major Frame order,
    ///         with zero diagonal. Empty before success, after failure or after
    ///         an SCC control change.
    [[nodiscard]] std::span<const double> last_bond_orders() const
    {
        return last_charges().empty() ? std::span<const double>{} : bond_orders_;
    }
    /// @brief Accepted density trace.
    /// @return Tr(PS) [electrons].
    [[nodiscard]] double last_electron_count() const { return electron_count_; }
    /// @brief Electronic entropy.
    /// @return S/kB [dimensionless].
    [[nodiscard]] double last_entropy() const { return entropy_; }
    /// @brief Total energy before the electronic entropy correction.
    /// @return Internal energy in the units of last_energy(), which is the
    ///         Helmholtz free energy U − TS.
    [[nodiscard]] double last_internal_energy() const { return in_run_units_(internal_energy_); }
    /// @brief Shell charge residual of the last accepted SCC solve.
    /// @return Maximum absolute shell charge change [electrons].
    [[nodiscard]] double last_scc_residual() const { return scc_residual_; }

    /// @brief Withdraw the orbital results if Frame exchange fails outside the solve.
    void invalidate_results() noexcept override
    {
        orbitals_.clear();
        bond_orders_.clear();
    }
    /// @brief All accepted spatial levels, in ascending order.
    /// @return Energies [eV] until the next evaluation or SCC control change.
    ///         Empty before success and after failure.
    [[nodiscard]] std::span<const double> last_orbital_energies() const;
    /// @brief Frontier gap at the integer alpha count before thermal smearing.
    /// @return Gap [eV], or NaN if either frontier level is absent.
    [[nodiscard]] double last_homo_lumo_gap() const;
    /// @brief Spin-summed occupations in ascending orbital energy order.
    /// @return Electrons per orbital, with the same lifetime as last_orbital_energies().
    [[nodiscard]] std::span<const double> last_occupations() const
    {
        return std::span<const double>(orbitals_).first(last_orbital_energies().size());
    }
    /// @brief Couple the molecular dipole to a uniform field at the input origin.
    /// Changing the field clears results. Zero restores the field-free Hamiltonian.
    /// @param field Finite Cartesian components [Eh/(e Bohr)].
    void set_electric_field(const std::array<double, 3>& field);
    /// @brief Applied electric field.
    /// @return Cartesian components [Eh/(e Bohr)].
    [[nodiscard]] const std::array<double, 3>& electric_field() const { return electric_field_; }

  private:
    InputGeometry* as_input_geometry() override { return this; }
    void upload_geometry(std::span<const Position> positions, double angstrom_per_unit) override;
    void require_changeable_() const override;
    std::unique_ptr<internal::Gfn1Workspace> work_;

    std::array<double, 3> electric_field_{};
#include "gfn1/orbitals.inc"

    std::vector<double> bond_orders_;
    double electron_count_ = 0, entropy_ = 0, internal_energy_ = 0;
    double scc_residual_ = 0;

#include "gfn1/spin.inc"
};

} // namespace ATV::cuda::semiempirical
