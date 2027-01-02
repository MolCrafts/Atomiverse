/// @file src/cpu/semiempirical/dftb2_pairs.h
/// @brief Bonds and Slater-Koster derivatives of each parameter set, and the one walk that turns them into forces.
///
/// A parameter set gives:
/// - `bonds(a, visit)`: visit(b, dx, dy, dz, r, image, weight) for each bond of atom a. The
///   weight is 1/2 where both orientations of a bond are visited.
/// - `cutoff(a, b)`: range of the Slater-Koster block.
/// - `derivative(a, b, dx, dy, dz, r, dh, ds)`: d(H0)/dR [eV per length] and dS/dR.
/// - `repulsive_slope(a, b, r)` [eV per length].
/// - `length`: its unit of length [Å].
#pragma once

#include "dftb0_lattice.h"
#include "dftb2_forces_common.h"
#include "dftb2_hamiltonian.h"
#include "dftb2_scf.h"

#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2_3ob_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_3ob_sk.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_gamma_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/mio_sk_block.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{

/// Atoms with their rows of the mio tables, or of the ob2 tables in the same format.
/// Borrows species and positions [Å].
struct MioSystem
{
    std::vector<const DftbElementRow*> elements;
    std::vector<int> first; ///< First orbital of each atom, then the orbital count.
    const int* species = nullptr;
    const StorageReal* x = nullptr;
    const StorageReal* y = nullptr;
    const StorageReal* z = nullptr;
    const cpu::Box* box = nullptr;
    bool ob2 = false;
    const DftbImages* const images;

    MioSystem(int atoms, const int* numbers, const StorageReal* px, const StorageReal* py, const StorageReal* pz,
              const cpu::Box& cell, bool long_range = false, const DftbImages* rows = nullptr);

    /// Directed Gamma bonds in Å, including both translations of a self-image.
    template <class Visit>
    void image_bonds(int a, Visit&& visit) const
    {
        const double reach = Dftb0Lattice::cutoff();
        images->for_each(a, reach * reach, [&](int b, double dx, double dy, double dz, double r2) {
            const auto ab = table(a, b);
            if (!(r2 > 1e-24))
                throw std::invalid_argument("DFTB2: coincident periodic atoms");
            if (r2 <= ab.cutoff() * ab.cutoff())
                visit(b, dx, dy, dz, std::sqrt(r2), ab);
        });
    }
    /// Table of the ordered pair of atoms.
    [[nodiscard]] MioSkTable table(int a, int b) const
    {
        return ob2 ? ob2_table(species[a], species[b]) : MioSkTable(species[a], species[b]);
    }
    [[nodiscard]] int atoms() const { return static_cast<int>(elements.size()); }
    [[nodiscard]] int orbitals() const { return first.back(); }
    [[nodiscard]] double valence() const;
};

class MioPairs
{
  public:
    static constexpr double length = 1.;

    MioPairs(const MioSystem& system, const GammaLattice& gamma)
        : system_(system), gamma_(gamma),
          images_(lattice_images_for(*system.box, system.elements, gamma.periodic() && system.images == nullptr))
    {
    }

    template <class Visit>
    void bonds(int a, Visit&& visit) const
    {
        if (system_.images)
        {
            system_.image_bonds(a, [&](int b, double dx, double dy, double dz, double r, const auto&) {
                if (a <= b)
                    visit(b, dx, dy, dz, r, std::array<int, 3>{}, a == b ? 0.5 : 1.);
            });
            return;
        }
        for (int b : gamma_.upper_neighbors(a))
            walk(a, b, 1., visit);
        // Self-images carry no force, but they do carry strain.
        if (gamma_.periodic())
            walk(a, a, 0.5, visit);
    }
    [[nodiscard]] double cutoff(int a, int b) const { return system_.table(a, b).cutoff(); }
    void derivative(int a, int b, double dx, double dy, double dz, double r, linalg::RealMatrix (&dh)[3],
                    linalg::RealMatrix (&ds)[3]) const
    {
        MioSketchPair{*system_.elements[a], *system_.elements[b]}.set_block_derivative(
            dx, dy, dz, r, dh, ds, 0, 0, system_.table(a, b), system_.table(b, a));
    }
    [[nodiscard]] double repulsive_slope(int a, int b, double r) const { return system_.table(a, b).d_repulsive_dr(r); }

  private:
    template <class Visit>
    void walk(int a, int b, double weight, Visit& visit) const
    {
        const double x = static_cast<double>(system_.x[b]) - system_.x[a];
        const double y = static_cast<double>(system_.y[b]) - system_.y[a];
        const double z = static_cast<double>(system_.z[b]) - system_.z[a];
        const double reach = cutoff(a, b);
        for (const auto& t : images_)
        {
            const double dx = x + t.tx;
            const double dy = y + t.ty;
            const double dz = z + t.tz;
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 <= reach * reach && r2 > 1e-24)
                visit(b, dx, dy, dz, std::sqrt(r2), std::array{t.n0, t.n1, t.n2}, weight);
        }
    }

    const MioSystem& system_;
    const GammaLattice& gamma_;
    std::vector<LatVec> images_;
};

/// The 3ob tables and imported Slater-Koster files use Hartree and Bohr.
class ThreeObPairs
{
  public:
    static constexpr double length = units::kBohrInAngstrom;

    /// @param positions In Bohr.
    /// @param images    Rows of a periodic cell, or null.
    /// @param mesh      Whether the density needs the translation of each bond.
    /// @param molecule  Full rows of a molecule, or null to visit all pairs.
    ThreeObPairs(const std::vector<const Dftb3obElement*>& elements, const std::vector<int>& species,
                 const std::array<std::vector<double>, 3>& positions, const DftbImages* images, bool mesh,
                 const PairList* molecule, const SlaterKosterSet* tables)
        : elements_(elements), species_(species), positions_(positions), images_(images), mesh_(mesh),
          molecule_(molecule), tables_(tables)
    {
    }

    template <class Visit>
    void bonds(int a, Visit&& visit) const
    {
        if (images_ && mesh_)
        {
            images_->translated_bonds(
                a, [&](int b, double dx, double dy, double dz, double r, const std::array<int, 3>& image) {
                    visit(b, dx, dy, dz, r, image, a == b ? 0.5 : 1.);
                });
            return;
        }
        if (images_)
        {
            images_->bonds(a, [&](int b, double dx, double dy, double dz, double r) {
                visit(b, dx, dy, dz, r, std::array<int, 3>{}, 0.5);
            });
            return;
        }
        auto direct = [&](int b) {
            const auto& [x, y, z] = positions_;
            const double dx = x[b] - x[a];
            const double dy = y[b] - y[a];
            const double dz = z[b] - z[a];
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (r >= 1e-12)
                visit(b, dx, dy, dz, r, std::array<int, 3>{}, 1.);
        };
        if (molecule_)
        {
            molecular_bonds_3ob(*molecule_, a, direct);
            return;
        }
        for (int b = a + 1; b < static_cast<int>(elements_.size()); ++b)
            direct(b);
    }
    [[nodiscard]] double cutoff(int a, int b) const { return sk_cutoff_3ob(species_[a], species_[b], tables_); }
    void derivative(int a, int b, double dx, double dy, double dz, double r, linalg::RealMatrix (&dh)[3],
                    linalg::RealMatrix (&ds)[3]) const
    {
        const auto& ea = *elements_[a];
        const auto& eb = *elements_[b];
        fill_sk_block_deriv_3ob(ea, eb, species_[a], species_[b], dx, dy, dz, r, dh, ds, 0, 0, tables_);
        for (auto& axis : dh)
        {
            for (int j = 0; j < eb.n_ao; ++j)
            {
                for (int i = 0; i < ea.n_ao; ++i)
                    axis(i, j) *= units::kHartreeInEv;
            }
        }
    }
    [[nodiscard]] double repulsive_slope(int a, int b, double r) const
    {
        return rep_3ob_dr(pair_3ob(species_[a], species_[b], tables_), r) * units::kHartreeInEv;
    }

  private:
    const std::vector<const Dftb3obElement*>& elements_;
    const std::vector<int>& species_;
    const std::array<std::vector<double>, 3>& positions_;
    const DftbImages* images_;
    bool mesh_;
    const PairList* molecule_;
    const SlaterKosterSet* tables_;
};

/// Add the derivatives of the band and repulsive energies.
///
/// For each bond, dE/dR = 2 sum_ij (P_ij dH0_ij/dR + M_ij dS_ij/dR) + dErep/dR, where
/// M = sum_s [P^s (v_i^s + v_j^s)/2 - W^s] holds every potential of the converged
/// loop (Elstner et al., Phys. Rev. B 58, 7260, 1998). One and two spins, Gamma
/// and a Bloch mesh differ only in how `ScfOrbitals::project` finds P and M.
///
/// A homogeneous strain scales every bond, also those between images of the
/// same atom. Therefore the strain derivative uses the same bonds as the force.
template <class Pairs>
void add_pair_gradient(const Pairs& pairs, const ScfBasis& basis, ScfOrbitals& orbitals, const ScfGradient& out)
{
    // A block has at most 9 x 9 orbitals. `derivative` assigns every element that is read.
    constexpr std::size_t size = 9;
    linalg::RealMatrix dh[3];
    linalg::RealMatrix ds[3];
    for (int k = 0; k < 3; ++k)
    {
        dh[k].resize({size, size});
        ds[k].resize({size, size});
    }
    ScfOrbitals::Block p;
    ScfOrbitals::Block m;
    for (int a = 0; a < basis.atoms(); ++a)
    {
        const int na = basis.first[a + 1] - basis.first[a];
        pairs.bonds(
            a, [&](int b, double dx, double dy, double dz, double r, const std::array<int, 3>& image, double weight) {
                if (a == b && !out.strain)
                    return;
                double slope[3]{};
                if (r <= pairs.cutoff(a, b))
                {
                    const int nb = basis.first[b + 1] - basis.first[b];
                    pairs.derivative(a, b, dx, dy, dz, r, dh, ds);
                    orbitals.project(image, basis.first[a], basis.first[b], na, nb, p, m);
                    for (int k = 0; k < 3; ++k)
                    {
                        for (int j = 0; j < nb; ++j)
                        {
                            for (int i = 0; i < na; ++i)
                                slope[k] += 2. * (p[nb * i + j] * dh[k](i, j) + m[nb * i + j] * ds[k](i, j));
                        }
                    }
                }
                const double radial = pairs.repulsive_slope(a, b, r) / r;
                const double bond[3] = {dx, dy, dz};
                for (int k = 0; k < 3; ++k)
                    slope[k] = weight * (slope[k] + radial * bond[k]);
                if (out.strain)
                    add_bond_strain(slope, bond, out.strain);
                if (out.force && a != b)
                {
                    for (double& component : slope)
                        component /= Pairs::length;
                    add_pair_force(slope, a, b, (*out.force)[0].data(), (*out.force)[1].data(), (*out.force)[2].data());
                }
            });
    }
    orbitals.finish_gradient();
}

} // namespace ATV::cpu::semiempirical::internal::dftb2
