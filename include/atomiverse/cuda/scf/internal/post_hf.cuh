/// @file cuda/scf/internal/post_hf.cuh
/// @brief What a correlation method does around the device SCF loop of its reference.
#pragma once

#include <optional>

namespace ATV::cuda
{
struct Context;
struct Frame;
} // namespace ATV::cuda

namespace ATV::cuda::scf
{
struct SCFWorkspace;

namespace internal
{
struct UhfBeta;

/// @brief Hooks that RHF and UHF call without knowing the method.
///
/// The converged orbitals and the AO integrals stay on the device: the method
/// reads them in `evaluate`, before the reference releases them.
class PostHF
{
  public:
    PostHF() = default;
    PostHF(const PostHF&) = default;
    PostHF& operator=(const PostHF&) = default;
    PostHF(PostHF&&) = default;
    PostHF& operator=(PostHF&&) = default;
    virtual ~PostHF() = default;

    /// @brief Size and allocate the scratch, before the first SCF iteration.
    /// @param ws Reference workspace, of alpha spin for UHF.
    /// @param beta Beta spin of a UHF reference, null for RHF.
    /// @param nested The Frame belongs to a parent: add to its energy.
    virtual void prepare(const SCFWorkspace& ws, const UhfBeta* beta, cuda::Context& ctx, cuda::Frame& frame,
                         bool nested) = 0;
    /// @brief Compute from the converged reference.
    virtual void evaluate(const SCFWorkspace& ws, cuda::Context& ctx, cuda::Frame& frame) = 0;
    /// @brief Read the results of a standalone solve back.
    /// @return Reference energy [Ha] if the results contain it. Otherwise it is read from the Frame.
    virtual std::optional<double> retrieve(cuda::Context& /*ctx*/) { return std::nullopt; }
    /// @brief Free the scratch of a standalone solve while its stream exists, also after a failure.
    virtual void release() noexcept {}
};
} // namespace internal
} // namespace ATV::cuda::scf
