#pragma once
#include "atomiverse/cuda/component/semiempirical.cuh"
#include "atomiverse/cuda/evaluate/internal/input_geometry.cuh"
#include "atomiverse/semiempirical/scc_controls.h"
#include <memory>
#include <span>
#include <vector>

namespace ATV::cuda::semiempirical
{
/// @brief Isolated closed-shell H/C/N/O GFN1-xTB free energy and analytic forces.
/// The resident symmetric solver requires dense matrices with 32-bit indices.
///
/// The SCC loop is compiled into a device graph by `build`, so the SCC controls
/// are set before that; later calls throw std::logic_error.
class GFN1 final : public Semiempirical,
                   public cuda::driver::internal::InputGeometry,
                   public ATV::semiempirical::SccControls
{
  public:
    /// @brief GFN1-xTB.
    /// @param charge Net molecular charge [e].
    /// @param multiplicity Spin multiplicity 2S+1. Only 1 (closed shell) is supported.
    /// @param electronic_temperature Finite, nonnegative electronic temperature [K].
    explicit GFN1(int charge = 0, int multiplicity = 1, double electronic_temperature = 0);

    /// @brief Net molecular charge, which is subtracted from the valence
    ///        electron count.
    /// @return Charge [e].
    [[nodiscard]] int charge() const { return charge_; }
    /// @brief Spin multiplicity.
    /// @return 2S+1 (dimensionless).
    [[nodiscard]] int multiplicity() const { return multiplicity_; }
    /// @brief Electronic temperature. At or below 0.1 K the filling is integer.
    /// @return Temperature [K].
    [[nodiscard]] double electronic_temperature() const { return electronic_temperature_; }

    [[nodiscard]] std::string name() const override { return "gfn1"; }

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    GFN1(GFN1&&) noexcept;
    GFN1(const GFN1&) = delete;
    GFN1& operator=(const GFN1&) = delete;
    ~GFN1() override;
    [[nodiscard]] bool graph_capturable() const override { return false; }
    void on_retrieve(const BuildContext& /*ctx*/) override;
    void destroy(const DestroyContext& /*ctx*/) override;
    /// @brief Spin-summed occupations in ascending orbital energy order.
    /// @return Electrons per orbital, valid until the next evaluation.
    [[nodiscard]] std::span<const double> last_occupations() const { return occupations_; }
    /// @brief Accepted density trace.
    /// @return Tr(PS) [electrons].
    [[nodiscard]] double last_electron_count() const { return electron_count_; }
    /// @brief Electronic entropy.
    /// @return S/kB [dimensionless].
    [[nodiscard]] double last_entropy() const { return entropy_; }
    /// @brief Total energy before the electronic entropy correction.
    /// @return Internal energy in the units of last_energy(), which is the
    ///         Helmholtz free energy U − TS.
    [[nodiscard]] double last_internal_energy() const { return internal_energy_ * energy_scale_; }
    /// @brief Shell charge residual of the last accepted SCC solve.
    /// @return Maximum absolute shell charge change [electrons].
    [[nodiscard]] double last_scc_residual() const { return scc_residual_; }
    /// @brief Iteration count of the last accepted SCC solve.
    /// @return Number of SCC iterations through convergence.
    [[nodiscard]] int last_scc_iterations() const { return scc_iterations_; }

  private:
    InputGeometry* as_input_geometry() override { return this; }
    void upload_geometry(std::span<const Position> positions, double angstrom_per_unit) override;
    void require_changeable_() const override;
    struct Workspace;
    std::unique_ptr<Workspace> work_;
    std::vector<double> occupations_;
    double electron_count_ = 0, entropy_ = 0, internal_energy_ = 0;
    double scc_residual_ = 0;
    int scc_iterations_ = 0;
    int charge_;
    int multiplicity_;
    double electronic_temperature_;
};

} // namespace ATV::cuda::semiempirical
