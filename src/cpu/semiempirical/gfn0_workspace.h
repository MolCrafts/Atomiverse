/// @file src/cpu/semiempirical/gfn0_workspace.h
/// @brief Private GFN0 basis, reusable response buffers and evaluation stages.
#pragma once

#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/semiempirical/basis_data/gfn0_tables.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"
#include "atomiverse/cpu/semiempirical/internal/gfn0_filling.h"
#include "dftb_molecular_rows.h"
#include "xtb_basis.h"

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace ATV::cpu::semiempirical
{
namespace internal
{
// At exponent 80 the Gaussian is below 2e-35. Both contractions
// and the whole-shell extent test use the same bound.
inline constexpr double kGfn0OverlapExponent = 80.0;

// One immutable primitive contraction per element and shell. An instance
// on a particular atom adds its AO offset and its geometry-dependent level.
struct Gfn0Contraction
{
    basis::Shell shell;
    double extent = 0;
};

struct Gfn0Shell
{
    const Gfn0Contraction* contraction;
    int atom, ao0, ang, valence;
    double zeta;
    double level, dcn, dq;
};

} // namespace internal

struct GFN0::Basis
{
    using Rows = internal::MolecularRows::LowerTriangle;
    using Grad3 = std::array<double, 3>;
    std::array<internal::Gfn0Contraction, 3> contractions[basis_data::kGfn0NElements];
    std::vector<internal::Gfn0Shell> shells;
    std::vector<const basis_data::Gfn0Element*> elements;
    std::vector<int> numbers;
    int nao = 0;
    double width_ha = 0;
    std::vector<double> cn, cap, dxdcn, srb;
    linalg::RealMatrix eeq;
    std::vector<int> seen, partners;
    std::vector<std::size_t> shell_offsets;
    std::vector<Grad3> xyz, grad;
    std::optional<internal::MolecularRows> qm;

    struct Wrap
    {
        TagInt tag;
        std::array<StorageReal, 3> original, wrapped;
        std::array<ImageInt, 3> image, wrapped_image;
    };
    std::vector<Wrap> wraps;

    void prepare_elements(std::size_t n);
    internal::Gfn0Filling resolve_shells(int charge, int multiplicity);
    void shift_levels(std::span<const double> charges);

    void prepare_orbitals(GFN0& method, std::size_t n);
    double band_energy(GFN0& method, internal::Gfn0Filling filling, bool want_grad, linalg::RealMatrix& H,
                       linalg::RealMatrix& S) const;

    double energy(GFN0& method, const LaunchContext& ctx, bool want_grad);
    void refine_eeq(GFN0& method, const double* rhs, double* solution) const;
    double eeq_charges(GFN0& method, const Rows& rows, bool want_grad);
    void eeq_gradient(const Rows& rows, std::span<const double> q, std::span<const double> lambda);
    template <class Visit>
    void shell_pairs(const Rows& rows, const internal::Gfn0Shell& u, Visit visit) const;
    double eht_energy(GFN0& method, const Rows& rows, internal::Gfn0Filling filling, bool want_grad);
};

} // namespace ATV::cpu::semiempirical
