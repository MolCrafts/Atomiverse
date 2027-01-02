/// @file cuda/semiempirical/internal/gfn2_interactions.cuh
/// @brief Molecular GFN2-xTB interactions at supplied SCC populations and multipoles.
#pragma once
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <memory>
#include <span>

namespace ATV::cuda::semiempirical::internal
{
class Gfn2Interactions
{
  public:
    // All fields in Hartree. Dispersion is the charge-dependent two-body
    // term. The neutral three-body term is independent of the SCC state.
    struct Energy
    {
        double isotropic, cubic, anisotropic, dispersion;
    };
    struct Result
    {
        const Energy* energy;
        const double* charge;    // q = -sum of shell excesses [e]
        const double* aes;       // dE_AES/dq [Hartree/e]
        const double* d4;        // dE_D4/dq [Hartree/e]
        const double* potential; // dE/d(excess, dipole, quadrupole), Hartree per state unit
        const int* error;        // nonzero for invalid geometry or incomplete partner rows
    };

    /// Allocate once for the supplied host atomic numbers in shell order.
    explicit Gfn2Interactions(std::span<const int> numbers);
    ~Gfn2Interactions();
    Gfn2Interactions(const Gfn2Interactions&) = delete;
    Gfn2Interactions& operator=(const Gfn2Interactions&) = delete;

    /// Borrow device coordinates (xyz per atom, Bohr) and complete registered
    /// molecular rows (n-1 distinct other owners per atom) through the last use.
    void prepare(std::span<const double> xyz, std::span<const int> partners, cudaStream_t stream);

    /// Enqueue one state. Device layout matches the molecular SCC vector:
    /// shell electron excess [e], then xyz per atom [e Bohr], then packed
    /// xx,xy,yy,xz,yz,zz per atom [e Bohr^2]. Returned device storage is
    /// overwritten by the next call. Check error before accepting the result.
    [[nodiscard]] Result evaluate(std::span<const double> state, cudaStream_t stream) const;

  private:
    struct Workspace;
    std::unique_ptr<Workspace> workspace_;
};
} // namespace ATV::cuda::semiempirical::internal
