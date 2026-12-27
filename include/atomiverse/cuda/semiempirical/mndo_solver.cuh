/// @file cuda/semiempirical/mndo_solver.cuh
/// @brief Native CUDA MNDO self-consistency Driver, energy, charges and analytic forces.
#pragma once
#include "atomiverse/cuda/driver/driver.cuh"
#include "atomiverse/cuda/driver/driver_node.h"
#include "atomiverse/semiempirical/nddo_result.h"
#include <memory>

namespace ATV::cuda::semiempirical {
namespace internal {
struct NddoWorkspace;
}
using MNDOResult = ATV::semiempirical::NDDOResult;

/// FP64 neutral, closed-shell CHNO molecules without periodic cells.
/// The concrete method owns diagonalize → density → fock → check and its
/// Criterion. Device matrices and analytic-force scratch persist across solves.
class MNDO : public cuda::Driver<ATV::nddo::Phase>,
             public cuda::DriverNode,
             public EvaluationHistory {
  public:
    bool uses_electronic_frame() const override { return true; }
    const int charge, multiplicity;
    int max_iter;
    double density_tol, energy_tol;
    explicit MNDO(int charge = 0, int multiplicity = 1, int max_iter = 200,
                  double density_tol = 1e-8, double energy_tol = 1e-10);
    ~MNDO();
    MNDO(MNDO&& other);
    MNDO(const MNDO& other);
    MNDO& operator=(MNDO&&) = delete;
    MNDO& operator=(const MNDO&) = delete;
    using cuda::Driver<ATV::nddo::Phase>::build;
    /// Prepare persistent device workspace for the supplied molecular identity.
    void build(const cpu::Frame& frame);
    /// Compute energy/charges, overwrite these outputs, preserve existing forces.
    MNDOResult& run(cpu::Frame& frame);
    /// Compute method results without modifying any caller Frame field.
    MNDOResult& run(const cpu::Frame& frame);
    /// Compute energy, charges and analytic forces; overwrite these Frame outputs.
    MNDOResult& forces(cpu::Frame& frame);
    /// Explicit result-read boundary; downloads charges and requested forces.
    const MNDOResult& last_result() const;
    bool has_density() const noexcept;
    bool built() const noexcept;
    std::string name() const { return "mndo"; }
    bool provides_energy() const { return true; }
    bool provides_force() const { return true; }
    bool provides_system_stress() const { return false; }
    int default_budget() const override { return -1; }
    void build_on(cuda::Context& ctx, cuda::Frame& frame) override;
    bool supports_input_changes(InputChange changes) const override;
    void invalidate_inputs(InputChange, cuda::Context&, cuda::Frame&) override;

    int run_nested_erased(cuda::Context& ctx, cuda::Frame& frame,
                          int budget) override;
#ifndef ATV_GPU_HIP
    /// @brief Publish the nested verdict after the parent has checked device faults.
    /// @param ctx Parent execution context at retrieval.
    void retrieve_nested(cuda::Context& ctx);
#endif
    void destroy_on(cuda::Context& ctx, cuda::Frame& frame) override;
    void shutdown() override;
    void commit_evaluation() noexcept override;
    void discard_evaluation() noexcept override;

  protected:
    void validate_components() const override {}

  private:
    friend struct internal::NddoWorkspace;
    void start_();
    void standalone_(const cpu::Frame& frame);
    MNDOResult& run_host_(const cpu::Frame& frame, bool force_request);
    int solve_(cuda::Context& ctx, cuda::Frame& frame, int budget,
               bool accumulate);
    void release_backend_();
    std::unique_ptr<internal::NddoWorkspace> workspace_;
    cuda::Context* attached_ = nullptr;
    void* last_stream_ = nullptr;
    bool active_ = false;
    int standalone_atoms_ = 0;
};
} // namespace ATV::cuda::semiempirical
