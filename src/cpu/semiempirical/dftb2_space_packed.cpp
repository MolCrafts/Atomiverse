/// @file src/cpu/semiempirical/dftb2_space_packed.cpp
/// @brief Closed-shell Bloch orbitals of the 3ob tables.
#include "dftb2_workspace.h"
#include "dftb2_workspace_scf.h"

#include "atomiverse/core/units.h"

namespace ATV::cpu::semiempirical
{
using internal::dftb2::ScfPotential;
using internal::dftb2::ScfTerms;

DFTB2::Workspace::PackedBlochSpace::PackedBlochSpace(internal::Dftb3KMesh& mesh, int orbitals,
                                                     internal::Dftb2Filling* thermal)
    : mesh_(mesh), thermal_(thermal), half_shift_(orbitals)
{
    mesh_.factor();
}

void DFTB2::Workspace::PackedBlochSpace::solve(const ScfPotential& v, ScfTerms /*terms*/)
{
    for (std::size_t i = 0; i < half_shift_.size(); ++i)
        half_shift_[i] = 0.5 * units::kEvInHartree * v.alpha[i];
    mesh_.solve(half_shift_, thermal_);
}

void DFTB2::Workspace::PackedBlochSpace::populations(std::vector<double>& alpha, std::vector<double>& /*beta*/)
{
    mesh_.populations(alpha);
}

double DFTB2::Workspace::PackedBlochSpace::core_energy() const { return mesh_.band_energy() * units::kHartreeInEv; }

double DFTB2::Workspace::PackedBlochSpace::band_energy() const
{
    return thermal_ ? thermal_->band_energy() : mesh_.eigenvalue_sum() * units::kHartreeInEv;
}

void DFTB2::Workspace::PackedBlochSpace::prepare_gradient(const ScfPotential& v, ScfTerms /*terms*/)
{
    for (std::size_t i = 0; i < half_shift_.size(); ++i)
        half_shift_[i] = 0.5 * v.alpha[i];
    mesh_.weight_density();
}

void DFTB2::Workspace::PackedBlochSpace::project(const std::array<int, 3>& image, int ia, int ib, int na, int nb,
                                                 Block& p, Block& m)
{
    mesh_.project(image, ia, ib, na, nb, p, m);
    for (int i = 0; i < na; ++i)
    {
        for (int j = 0; j < nb; ++j)
        {
            const int k = nb * i + j;
            m[k] = p[k] * (half_shift_[ia + i] + half_shift_[ib + j]) - m[k] * units::kHartreeInEv;
        }
    }
}

} // namespace ATV::cpu::semiempirical
