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
/// @brief Isolated closed-shell H/C/N/O IPEA-xTB energy and analytic forces.
/// The resident symmetric solver requires dense matrices with 32-bit indices.
class IPEA final : public Component,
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

    /// @brief Ground state without vertical ion solves.
    /// @param charge Net molecular charge [e].
    /// @param multiplicity Spin multiplicity (must be one).
    explicit IPEA(int charge = 0, int multiplicity = 1);

    std::string name() const override { return "ipea"; }

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    IPEA(IPEA&&) noexcept;
    ~IPEA() override;
    bool updates_owned_charges() const override { return true; }
    bool provides_energy() const override { return true; }
    bool provides_force() const override { return with_forces; }
    bool graph_capturable() const override { return false; }
    void on_retrieve(const BuildContext&) override;
    void destroy(const DestroyContext&) override;
    /// @brief Last energy.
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
    double energy_ = 0;
    double scc_residual_ = 0;
    int scc_iterations_ = 0;
};

} // namespace ATV::cuda::semiempirical
