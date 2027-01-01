#pragma once

#include <array>
#include <memory>
#include <optional>
#include <vector>

#include "atomiverse/cpu/semiempirical/internal/dftb3_kmesh.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_3ob_sk.h"
#include "atomiverse/cpu/semiempirical/internal/factored_orbitals.h"
#include "atomiverse/cpu/semiempirical/internal/gfn1_filling.h"

namespace ATV::cpu::semiempirical
{
class DFTB3;

namespace internal
{
// Geometry and orbitals for the 3ob charge map. The SCC driver owns the
// iterates and decides when the output density is stationary.
class Dftb3Density
{
  public:
    Dftb3Density(Frame& frame, const DFTB3& method, bool need_forces);
    [[nodiscard]] double angstrom_per_length() const { return to_angstrom; }
    [[nodiscard]] double frame_energy(double ev) const { return ev * from_ev; }
    double prepare_geometry(Frame& frame, const DFTB3& method, const std::array<double, 96>& derivatives,
                            const DftbImages* images = nullptr);

    // q and next are electron excesses [e], opposite in sign to gross charges.
    void shift(const std::vector<double>& q);
    void diagonalize();
    double populations(const std::vector<double>& q, std::vector<double>& next);
    struct Energy
    {
        double total, second, third, internal, entropy;
    };
    [[nodiscard]] Energy energy_ev(const std::vector<double>& q, double repulsion_ha) const;
    [[nodiscard]] std::span<const double> occupations() const
    {
        return filling ? filling->occupations() : integer_occupations;
    }
    void publish(Frame& frame, const std::vector<double>& q, bool want_forces, bool accumulate,
                 const DftbImages* images);

  private:
    /// @cond
    friend class ATV::cpu::semiempirical::DFTB3;
    /// @endcond
    int bind_atoms(Frame& frame);
    PairList molecular_pairs;
    int n, m;
    std::vector<int> species, offset;
    std::vector<const basis_data::Dftb3obElement*> el;
    std::vector<double> u, du, x, y, bz, dist, diag, v, ao_shift;
    linalg::RealMatrix h0, s, h, p;
    Dftb3Scc kernel;
    std::unique_ptr<Dftb3Lattice> lattice;
    std::optional<Dftb3KMesh> mesh;
    int occ;
    int orbital_count;
    std::optional<Gfn1Filling> filling;
    std::vector<double> integer_occupations;
    linalg::RealVector eps;
    std::unique_ptr<FactoredOrbitals> eigen;
    std::unique_ptr<ForceScratch3ob> force;
    std::array<std::vector<AccReal>, 3> forces;
    double to_angstrom = 1, from_ev = 1, from_force = 1, from_charge = 1;
};
} // namespace internal
} // namespace ATV::cpu::semiempirical
