/// @file cuda/scf/mp2.cuh
/// @brief Device-resident canonical MP2 on a borrowed CUDA RHF or UHF.
#pragma once

#include <cstddef>
#include <memory>

#include "atomiverse/cpu/scf/mp2.h"
#include "atomiverse/cuda/driver/driver_node.h"
#include "atomiverse/cuda/scf/internal/post_hf.cuh"

namespace ATV::cpu::scf
{
struct SCFInitialGuess;
}

namespace ATV::cpu
{
class Frame;
}

namespace ATV::cuda::scf
{

class RHF;
class UHF;
struct SCFWorkspace;
namespace internal
{
class MP2Device;
}

/// @brief Canonical MP2 with occupied tiling and device-only HF handoff.
///
/// Construct with a CUDA RHF or UHF that outlives this object, then `calc_energy(frame)`.
/// Setup budgets O(B n_AO^3) scratch for B occupied columns. The HF orbitals,
/// energies and AO integrals remain on device through correlation. Only the
/// final scalar result and requested Frame output are retrieved. Nuclear
/// forces are unavailable; mounting in a force-requesting phase throws.
class MP2 : public cuda::DriverNode, private internal::PostHF
{
  public:
    [[nodiscard]] bool uses_electronic_frame() const override { return true; }
    /// @brief Bind an RHF reference and bound additional correlation scratch.
    /// @param mf Borrowed CUDA RHF; must outlive this object.
    /// @param workspace_budget_bytes Maximum MP2 scratch [bytes], excluding HF.
    explicit MP2(RHF& mf, std::size_t workspace_budget_bytes = std::size_t{512} << 20);
    /// @brief Bind a UHF reference for standalone all-electron UMP2.
    /// @param mf Borrowed CUDA UHF that must outlive this object.
    /// @param workspace_budget_bytes Maximum MP2 scratch [bytes], excluding HF.
    explicit MP2(UHF& mf, std::size_t workspace_budget_bytes = std::size_t{512} << 20);
    /// @brief Release private device correlation storage.
    ~MP2() override;
    /// @brief Move the borrowed reference and private workspace.
    MP2(MP2&& /*other*/) noexcept;
    MP2& operator=(MP2&&) = delete;
    MP2(const MP2&) = delete;
    MP2& operator=(const MP2&) = delete;

    /// @brief Exclude the lowest occupied orbitals from the correlation sum.
    /// @param frozen Spatial orbitals (>= 0, default 0). A UHF reference needs 0.
    void set_frozen(int frozen);
    /// @brief Scale the two spin channels of the correlation energy, SCS is (1.2, 1/3).
    /// @param opposite Opposite-spin scale (finite, dimensionless, default 1).
    /// @param same Same-spin scale (finite, dimensionless, default 1).
    void set_spin_scaling(double opposite, double same);

    /// @brief Frozen occupied spatial orbitals.
    [[nodiscard]] int frozen() const { return frozen_; }
    /// @brief Opposite-spin scale (dimensionless).
    [[nodiscard]] double os_scale() const { return os_scale_; }
    /// @brief Same-spin scale (dimensionless).
    [[nodiscard]] double ss_scale() const { return ss_scale_; }
    /// @brief Maximum additional device correlation workspace [bytes].
    [[nodiscard]] std::size_t workspace_budget_bytes() const { return workspace_budget_bytes_; }

    /// @brief Solve HF then MP2, overwriting Frame energy [eV].
    /// @param frame Geometry [Å], with nuclear atomic numbers in `kAtom_atomic_number`.
    /// @return Unscaled spin channels, correlation and total energy [Hartree].
    cpu::scf::MP2Result calc_energy(cpu::Frame& frame);
    /// @brief Solve UHF then UMP2 with optional initial spin densities.
    /// @param frame Geometry [Å], receives total energy [eV].
    /// @param guess Initial alpha and beta AO density matrices [dimensionless].
    /// @return Spin channels, correlation and total energy [Hartree].
    cpu::scf::MP2Result calc_energy(cpu::Frame& frame, const cpu::scf::SCFInitialGuess* guess);
    /// @brief Solve HF then MP2 without writing the input Frame.
    /// @param frame Geometry [Å], read only.
    /// @return Spin channels, correlation and total energy [Hartree].
    cpu::scf::MP2Result calc_energy(const cpu::Frame& frame);

    /// @brief This method contributes a system total energy.
    /// @return True.
    [[nodiscard]] bool provides_energy() const { return true; }
    /// @brief Analytic MP2 forces are unavailable on CUDA.
    /// @return False.
    [[nodiscard]] bool provides_force() const { return false; }
    /// @brief Reference SCF iteration budget [dimensionless].
    /// @return Bound reference iteration cap.
    [[nodiscard]] BigInt default_budget() const override;
    /// @brief Prepare the borrowed RHF plan on the parent's execution owner.
    /// @param ctx Parent CUDA context.
    /// @param frame Parent device Frame.
    void build_on(cuda::Context& ctx, cuda::Frame& frame) override;
    /// @brief Solve on the parent Frame, accumulating MP2 total energy [eV].
    /// @param ctx Parent CUDA context; force requests are rejected.
    /// @param frame Parent device Frame.
    /// @param budget Reference SCF iteration limit; <=0 uses the RHF cap.
    /// @return Reference SCF iterations executed.
    BigInt run_nested_erased(cuda::Context& ctx, cuda::Frame& frame, BigInt budget) override;
    /// @brief Report an invalid energy of any nested solve of this run.
    /// @param ctx Parent CUDA context.
    void retrieve_nested(cuda::Context& ctx) override;
    /// @brief Release workspace and detach the borrowed RHF.
    /// @param ctx Parent CUDA context.
    /// @param frame Parent device Frame.
    void destroy_on(cuda::Context& ctx, cuda::Frame& frame) override;

  private:
    void prepare(const SCFWorkspace& ws, const internal::UhfBeta* beta, cuda::Context& ctx, cuda::Frame& frame,
                 bool nested) override;
    void evaluate(const SCFWorkspace& ws, cuda::Context& ctx, cuda::Frame& frame) override;
    std::optional<double> retrieve(cuda::Context& ctx) override;
    void release() noexcept override;
    cpu::scf::MP2Result solve_(cpu::Frame& frame, bool write, const cpu::scf::SCFInitialGuess* guess = nullptr);

    int frozen_ = 0;
    double os_scale_ = 1.0;
    double ss_scale_ = 1.0;
    std::size_t workspace_budget_bytes_;
    UHF* uhf_ = nullptr;
    RHF* mf_ = nullptr;
    std::unique_ptr<internal::MP2Device> device_;
    cpu::scf::MP2Result result_{};
};

} // namespace ATV::cuda::scf
