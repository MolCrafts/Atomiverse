/// @file cuda/semiempirical/nddo_method.cuh
/// @brief Shared CUDA NDDO self-consistency, energy, charges and analytic forces.
#pragma once
#include "atomiverse/cuda/driver/driver.cuh"
#include "atomiverse/cuda/driver/driver_node.h"
#include "atomiverse/semiempirical/nddo_result.h"
#include <memory>
#include <span>

namespace ATV::cuda::semiempirical {
namespace internal {
struct NddoWorkspace;
}
/// @brief Self-consistency driver of the CUDA NDDO methods.
///
/// FP64 neutral CHNO molecules without periodic cells. AM1, RM1, MNDO and PM3
/// differ only in their published parameters, so each is this driver with
/// another `SemiEmpiricalMethod`. It owns diagonalize → density → fock → check
/// and the criterion. Device matrices persist across solves.
class NddoMethod : public cuda::Driver<ATV::nddo::Phase>,
                   public cuda::DriverNode,
                   public EvaluationHistory {
  public:
    bool uses_electronic_frame() const override { return true; }
    const int charge, multiplicity;
    int max_iter;
    double density_tol, energy_tol;
    ~NddoMethod();
    NddoMethod& operator=(NddoMethod&&) = delete;
    NddoMethod& operator=(const NddoMethod&) = delete;
    using cuda::Driver<ATV::nddo::Phase>::build;
    /// Prepare persistent device workspace for the supplied molecular identity.
    void build(const cpu::Frame& frame);
    /// Compute energy/charges, overwrite these outputs, preserve existing forces.
    ATV::semiempirical::NDDOResult& calc_energy(cpu::Frame& frame);
    /// Compute method results without modifying any caller Frame field.
    ATV::semiempirical::NDDOResult& calc_energy(const cpu::Frame& frame);
    /// Compute energy, charges and analytic forces; overwrite these Frame outputs.
    ATV::semiempirical::NDDOResult& calc_forces(cpu::Frame& frame);
    /// Explicit result-read boundary; downloads charges and requested forces.
    const ATV::semiempirical::NDDOResult& last_result() const;
    /// @brief Last total energy, equal to the value given to the Frame.
    /// @return Electrons plus core repulsion in the units of the last Frame
    ///         [eV without units]; NaN before the first evaluation and after a
    ///         failed one.
    double last_energy() const;
    /// @brief Last heat of formation, the quantity these methods are fitted to.
    /// @return Heat of formation in the units of last_energy().
    double last_heat_of_formation() const;
    /// @brief Last Mulliken charges, downloaded from the device here.
    /// @return Charges [e] in Frame order, valid until the next evaluation;
    ///         empty before the first evaluation and after a failed one.
    std::span<const double> last_charges() const;
    /// @brief SCF iterations of the last solve.
    int last_scc_iterations() const;
    /// @brief Last SCF density residual max|ΔP| [dimensionless].
    double last_scc_residual() const { return this->metrics_.residual; }
    bool has_density() const noexcept;
    bool built() const noexcept;
    bool provides_energy() const { return true; }
    bool provides_force() const { return true; }
    bool updates_owned_charges() const { return true; }
    bool provides_system_stress() const { return false; }
    int default_budget() const override { return -1; }
    void build_on(cuda::Context& ctx, cuda::Frame& frame) override;
    bool supports_input_changes(InputChange changes) const override;
    void invalidate_inputs(InputChange, cuda::Context&, cuda::Frame&) override;

    int run_nested_erased(cuda::Context& ctx, cuda::Frame& frame,
                          int budget) override;
    void destroy_on(cuda::Context& ctx, cuda::Frame& frame) override;
    void shutdown() override;
    void commit_evaluation() noexcept override;
    void discard_evaluation() noexcept override;

  protected:
    /// @param method Parameter set.
    /// @param multiplicity Values above one need AM1.
    NddoMethod(ATV::semiempirical::SemiEmpiricalMethod method, int charge,
               int multiplicity, int max_iter, double density_tol,
               double energy_tol);
    NddoMethod(NddoMethod&& other);
    NddoMethod(const NddoMethod& other);
    void validate_components() const override {}

  private:
    friend struct internal::NddoWorkspace;
#ifndef ATV_GPU_HIP
    void retrieve_nested(cuda::Context& ctx) override;
#endif
    ATV::semiempirical::SemiEmpiricalMethod identity_() const;
    bool has_result_() const noexcept;
    void start_();
    void standalone_(const cpu::Frame& frame);
    ATV::semiempirical::NDDOResult& run_host_(const cpu::Frame& frame,
                                              bool force_request);
    int solve_(cuda::Context& ctx, cuda::Frame& frame, int budget,
               bool accumulate);
    void release_backend_();
    std::unique_ptr<internal::NddoWorkspace> workspace_;
    cuda::Context* attached_ = nullptr;
    void* last_stream_ = nullptr;
    /// Run energy units per eV of the last evaluation.
    double energy_scale_ = 1;
    bool active_ = false;
    int standalone_atoms_ = 0;
};
} // namespace ATV::cuda::semiempirical
