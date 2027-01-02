#pragma once

#include <array>
#include <memory>
#include <optional>
#include <vector>

#include "atomiverse/cpu/semiempirical/internal/dftb2_filling.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_dispersion.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_kmesh.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_lattice.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_3ob_sk.h"
#include "atomiverse/cpu/semiempirical/internal/dftb_spin.h"
#include "atomiverse/cpu/semiempirical/internal/factored_orbitals.h"
#include "atomiverse/cpu/semiempirical/internal/gfn1_filling.h"

namespace ATV::cpu::semiempirical
{
class DFTB3;
struct TdDftbResult;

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
                            const DftbImages* images = nullptr, const PairList* molecule = nullptr);

    // Evaluate once outside the charge map, before energy_ev and publish.
    void apply_dispersion(const LaunchContext& ctx, bool gradients);

    // Mix electron excesses [e] followed by alpha minus beta populations [e].
    [[nodiscard]] std::size_t population_count() const { return n + (spin ? spin->layout.shift.size() : 0); }
    void initialize(std::vector<double>& q, int charge) const;
    void shift(const std::vector<double>& q);
    void diagonalize();

    // Select the virtual columns before the charge iteration, then evaluate
    // the response on its final orbitals and electron excesses [e].
    void prepare_casida(TdDftbResult& out, int n_states, int n_occ_window, int n_virt_window);
    void solve_casida(TdDftbResult& out, int n_states, const Frame& whole, const std::vector<double>& q,
                      const DFTB3& method) const;

    double populations(const std::vector<double>& q, std::vector<double>& next);
    struct Energy
    {
        double total, second, third, internal, entropy;
    };
    // Contract the converged shell moments and retain their shifts for forces.
    double spin_energy(const std::vector<double>& q, std::vector<double>& moments);
    [[nodiscard]] Energy energy_ev(const std::vector<double>& q, double repulsion_ha) const;
    // Copy restricted molecular levels in Frame units and return their frontier gap.
    [[nodiscard]] std::optional<double> copy_orbital_energies(std::vector<double>& levels) const;
    [[nodiscard]] std::span<const double> occupations() const
    {
        if (thermal)
            return thermal->occupations();
        if (!filling)
            return {};
        return filling->occupations();
    }
    [[nodiscard]] std::span<const double> beta_occupations() const
    {
        if (!spin)
            return {};
        return spin->filling.occupations();
    }
    void publish(Frame& frame, const std::vector<double>& q, bool want_forces, bool accumulate,
                 const DftbImages* images, std::array<double, 6>* stress = nullptr, const PairList* molecule = nullptr);

  private:
    /// @cond
    friend class ATV::cpu::semiempirical::DFTB3;
    /// @endcond
    struct Spin
    {
        Spin(int orbitals, int beta, Gfn1Filling::HartreeWidth width) : filling(orbitals, 0, width, beta) {}
        Gfn1Filling filling;
        ShellSpin layout;
        std::vector<double> charge, magnetic, diag;
        linalg::RealMatrix h, p;
        linalg::RealVector eps;
    };
    std::optional<Spin> spin;
    int unpaired;
    double bind_atoms(Frame& frame, const DFTB3& method);
    void bind_spin(ShellSpin& layout, const DFTB3& method) const;
    static void update_spin(Spin& channel, const std::vector<double>& populations);
    void prepare_force_densities();
    int n, m;
    std::vector<int> species, offset;
    std::vector<const basis_data::Dftb3obElement*> el;
    std::vector<double> u, du, x, y, bz, dist, diag, v, ao_shift;
    linalg::RealMatrix h0, s, h, p;
    Dftb3Scc kernel;
    std::optional<Dftb3Dispersion> dispersion;
    const gpw::D3Result* correction = nullptr;
    std::unique_ptr<Dftb3Lattice> lattice;
    std::optional<Dftb3KMesh> mesh;
    std::optional<Dftb2Filling> thermal;
    double occupied;
    int occ;
    int requested_columns;
    std::optional<Gfn1Filling> filling;
    linalg::RealVector eps;
    std::unique_ptr<FactoredOrbitals> eigen;
    std::unique_ptr<ForceScratch3ob> force;
    std::array<std::vector<AccReal>, 3> forces;
    double to_angstrom = 1, from_ev = 1, from_force = 1, from_charge = 1;
};
} // namespace internal
} // namespace ATV::cpu::semiempirical
