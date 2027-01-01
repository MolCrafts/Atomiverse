/// @file src/cpu/semiempirical/dftb2_term_exchange.h
/// @brief Long-range exchange of LC-DFTB and the density matrix that it needs.
#pragma once

#include "dftb2_scf.h"

#include <span>
#include <vector>

#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_gamma_lattice.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{

/// The density matrix minus the neutral atoms, as the charge loop iterates it.
struct DensityChange
{
    std::vector<double> reference;     ///< Population of each orbital of the neutral atoms.
    std::vector<double> input, output; ///< Packed lower triangles.
    linalg::RealMatrix matrix;         ///< The full matrix of `input`.

    void resize(std::size_t orbitals);
    void unpack();
};

/// E = 1/2 Tr(D K[D]) with the erf-like part of gamma (Lutsker, Aradi and Niehaus, J. Chem. Phys. 143, 184107, 2015).
class ExchangeTerm final : public ScfTerm
{
  public:
    /// Storage that persists across geometries.
    struct Storage
    {
        linalg::RealMatrix kernel, half, exchange, scratch, product;
        void resize(std::size_t orbitals);
    };

    /// @param hardness Hubbard energy of each atom [eV].
    /// @param overlap  S of this geometry.
    ExchangeTerm(const ScfBasis& basis, const GammaLattice& gamma, std::span<const double> hardness,
                 const DensityChange& density, const linalg::RealMatrix& overlap, Storage& storage,
                 const StorageReal* x, const StorageReal* y, const StorageReal* z);

    void add_hamiltonian(const linalg::RealMatrix& overlap, linalg::RealMatrix& h) const override;
    void add_overlap_gradient(const linalg::RealMatrix& p, linalg::RealMatrix& m) const override;
    [[nodiscard]] double energy(const ScfPopulations& in) override;
    void add_gradient(const ScfPopulations& in, const ScfGradient& out) const override;

  private:
    void build() const;

    const ScfBasis& basis_;
    const GammaLattice& gamma_;
    std::span<const double> hardness_;
    const DensityChange& density_;
    const linalg::RealMatrix& overlap_;
    Storage& storage_;
    const StorageReal* x_;
    const StorageReal* y_;
    const StorageReal* z_;
};

} // namespace ATV::cpu::semiempirical::internal::dftb2
