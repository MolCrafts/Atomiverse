#pragma once
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/component/component.cuh"
#include "atomiverse/cuda/evaluate/internal/input_geometry.cuh"
#include <memory>
#include <span>
#include <vector>

namespace ATV::cuda::semiempirical {
namespace internal {
struct Gfn1Workspace;
}
/// @brief Isolated closed-shell H/C/N/O GFN1-xTB free energy and analytic forces.
/// The resident symmetric solver requires dense matrices with 32-bit indices.
class GFN1 final : public Component,
                   public cuda::driver::internal::InputGeometry {
  public:
    /// @brief SCC residual tolerance on max |Δq| over shells [e].
    double scc_tol = 1e-8;
    /// @brief Maximum SCC iterations (dimensionless). Exhausting it throws.
    int max_scc = 250;
    /// @brief Anderson charge-mixing relaxation β ∈ (0,1] (dimensionless).
    double mix_beta = 0.4;
    /// @brief Net molecular charge [e] (subtracted from valence electron count).
    const int charge;
    /// @brief Spin multiplicity 2S+1. Only 1 (closed shell) is supported.
    const int multiplicity;
    /// @brief When true, add analytic forces F=−∇A in run units on launch.
    bool with_forces = false;

    /// @brief Electronic temperature [K]. At or below 0.1 K, fill integer pairs.
    const double electronic_temperature;

    /// @brief GFN1-xTB.
    /// @param charge Net molecular charge [e].
    /// @param multiplicity Spin multiplicity 2S+1 (dimensionless).
    /// @param electronic_temperature Finite, nonnegative electronic temperature [K].
    explicit GFN1(int charge = 0, int multiplicity = 1,
                  double electronic_temperature = 0);

    /// @brief Compute Helmholtz free energy without changing forces.
    /// @param frame Molecular geometry and output energy in Frame units.
    void run(cpu::Frame& frame);

    /// @brief Compute Helmholtz free energy and replace forces with −∇A.
    /// @param frame Molecular geometry and output energy and forces in Frame units.
    void forces(cpu::Frame& frame);

    std::string name() const override { return "gfn1"; }

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    GFN1(GFN1&&) noexcept;
    ~GFN1() override;
    bool provides_energy() const override { return true; }
    bool provides_force() const override { return with_forces; }
    bool graph_capturable() const override { return false; }
    void on_retrieve(const BuildContext&) override;
    void destroy(const DestroyContext&) override;
    /// @brief Spin-summed occupations in ascending orbital energy order.
    /// @return Electrons per orbital, valid until the next evaluation.
    std::span<const double> last_occupations() const { return occupations_; }
    /// @brief Mulliken charges in Frame order.
    /// @return Charges [e], valid until the next evaluation.
    std::span<const double> last_charges() const { return charges_; }
    /// @brief Accepted density trace.
    /// @return Tr(PS) [electrons].
    double last_electron_count() const { return electron_count_; }
    /// @brief Electronic entropy.
    /// @return S/kB [dimensionless].
    double last_entropy() const { return entropy_; }
    /// @brief Total energy before the electronic entropy correction.
    /// @return Internal energy [eV].
    double last_internal_energy() const { return internal_energy_; }
    /// @brief Last Helmholtz free energy.
    /// @return U − TS [eV].
    double last_energy() const { return energy_; }
    /// @brief Shell charge residual of the last accepted SCC solve.
    /// @return Maximum absolute shell charge change [electrons].
    double last_scc_residual() const { return scc_residual_; }
    /// @brief Iteration count of the last accepted SCC solve.
    /// @return Number of SCC iterations through convergence.
    int last_scc_iterations() const { return scc_iterations_; }

  private:
    InputGeometry* as_input_geometry() override { return this; }
    void upload_geometry(std::span<const Position> positions,
                         double angstrom_per_unit) override;
    std::unique_ptr<internal::Gfn1Workspace> work_;
    std::vector<double> occupations_, charges_;
    double electron_count_ = 0, entropy_ = 0, internal_energy_ = 0;
    double energy_ = 0;
    double scc_residual_ = 0;
    int scc_iterations_ = 0;
};

} // namespace ATV::cuda::semiempirical
