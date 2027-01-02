/// @file src/cpu/semiempirical/dftb2_workspace_scf.h
/// @brief The orbital spaces, iterated variables and the charge loop on the DFTB2 workspace.
#pragma once

#include "dftb2_pairs.h"
#include "dftb2_scf.h"
#include "dftb2_term_external.h"
#include "dftb2_workspace_state.h"

#include <array>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <xtensor/containers/xstorage.hpp>

namespace ATV::cpu::semiempirical
{

/// Real orbitals of a molecule or of a cell at Gamma, in the matrices of the workspace.
class DFTB2::Workspace::GammaSpace final : public internal::dftb2::ScfOrbitals
{
  public:
    /// Expects H0 and S of the present geometry in the workspace.
    /// @param virtuals Also keep the empty orbitals at 0 K.
    GammaSpace(Workspace& workspace, internal::dftb2::Occupancy occupancy, bool virtuals = false);

    void solve(const internal::dftb2::ScfPotential& v, internal::dftb2::ScfTerms terms) override;
    void populations(std::vector<double>& alpha, std::vector<double>& beta) override;
    [[nodiscard]] double core_energy() const override;
    [[nodiscard]] double band_energy() const override;
    void prepare_gradient(const internal::dftb2::ScfPotential& v, internal::dftb2::ScfTerms terms) override;
    void project(const std::array<int, 3>& image, int ia, int ib, int na, int nb, Block& p, Block& m) override;

  private:
    void paired_density();
    int spin_density(linalg::RealMatrix& h, linalg::RealVector& spectrum, linalg::RealMatrix& density, int count,
                     int offset);

    Workspace& w_;
    internal::dftb2::Occupancy occupancy_;
    bool virtuals_;
    std::array<int, 2> active_{}; // Contributing columns of each spin.
};

/// Bloch orbitals of the mio tables on a k mesh, with one or two spins.
class DFTB2::Workspace::BlochSpace final : public internal::dftb2::ScfOrbitals
{
  public:
    BlochSpace(Workspace& workspace, const internal::dftb2::MioSystem& system, const internal::GammaLattice& gamma,
               const ATV::electronic::MonkhorstPack& mesh, internal::dftb2::Occupancy occupancy);

    void solve(const internal::dftb2::ScfPotential& v, internal::dftb2::ScfTerms terms) override;
    void populations(std::vector<double>& alpha, std::vector<double>& beta) override;
    void screen(std::span<const double> in, std::span<double> out) override;
    [[nodiscard]] double core_energy() const override;
    [[nodiscard]] double band_energy() const override;
    void prepare_gradient(const internal::dftb2::ScfPotential& v, internal::dftb2::ScfTerms terms) override;
    void project(const std::array<int, 3>& image, int ia, int ib, int na, int nb, Block& p, Block& m) override;
    /// @throws std::runtime_error if a sum over k left an imaginary part.
    void finish_gradient() const override;

    [[nodiscard]] const std::vector<electronic::KPoint>& points() const { return channels_.front().filling->points(); }
    /// Move the accepted closed-shell eigensystem out.
    [[nodiscard]] internal::dftb2::BlochOrbitals release();

  private:
    struct Channel
    {
        internal::Dftb2Filling* filling;
        int count;
        std::vector<internal::dftb2::CplxMatrix> c, p;
        std::vector<std::vector<double>> levels;
        std::vector<double> population;
    };

    Workspace& w_;
    const internal::GammaLattice& gamma_;
    std::vector<internal::Dftb2Filling> own_; // Fillings at 0 K. The workspace keeps a thermal one.
    std::vector<Channel> channels_;
    std::vector<internal::dftb2::CplxMatrix> h0_, s_, factor_, m_;
    double degeneracy_;
    std::optional<double> mu_;
    std::vector<internal::dftb2::Cplx> phase_;
    std::vector<bool> self_paired_;
    double imaginary_ = 0.;
};

/// Closed-shell Bloch orbitals of the 3ob tables. The mesh itself works in Hartree.
class DFTB2::Workspace::PackedBlochSpace final : public internal::dftb2::ScfOrbitals
{
  public:
    explicit PackedBlochSpace(internal::Dftb3KMesh& mesh, int orbitals, internal::Dftb2Filling* thermal);

    void solve(const internal::dftb2::ScfPotential& v, internal::dftb2::ScfTerms terms) override;
    void populations(std::vector<double>& alpha, std::vector<double>& beta) override;
    [[nodiscard]] double core_energy() const override;
    [[nodiscard]] double band_energy() const override;
    void prepare_gradient(const internal::dftb2::ScfPotential& v, internal::dftb2::ScfTerms terms) override;
    void project(const std::array<int, 3>& image, int ia, int ib, int na, int nb, Block& p, Block& m) override;

  private:
    internal::Dftb3KMesh& mesh_;
    internal::Dftb2Filling* thermal_;
    std::vector<double> half_shift_;
};

/// Iterates the populations of the charge and spin sites, in `mix_in`.
class DFTB2::Workspace::SiteVariables final : public internal::dftb2::ScfVariables
{
  public:
    SiteVariables(Workspace& workspace, double mix);
    [[nodiscard]] internal::dftb2::ScfPopulations populations() const override;
    double measure(internal::dftb2::ScfOrbitals& orbitals) override;
    void accept() override;
    void mix(internal::dftb2::ScfOrbitals& orbitals) override;

  private:
    Workspace& w_;
};

/// Iterates the density blocks of the atoms. The charges in `mix_in` follow from them.
class DFTB2::Workspace::BlockVariables final : public internal::dftb2::ScfVariables
{
  public:
    BlockVariables(Workspace& workspace, internal::dftb2::OnsiteBlocks& blocks, double mix);
    [[nodiscard]] internal::dftb2::ScfPopulations populations() const override;
    double measure(internal::dftb2::ScfOrbitals& orbitals) override;
    void accept() override;
    void mix(internal::dftb2::ScfOrbitals& orbitals) override;

  private:
    Workspace& w_;
    internal::dftb2::OnsiteBlocks& blocks_;
};

/// Iterates the density matrix minus the neutral atoms. The charges in `mix_in` follow from it.
class DFTB2::Workspace::DensityVariables final : public internal::dftb2::ScfVariables
{
  public:
    DensityVariables(Workspace& workspace, internal::dftb2::DensityChange& density, double mix);
    [[nodiscard]] internal::dftb2::ScfPopulations populations() const override;
    double measure(internal::dftb2::ScfOrbitals& orbitals) override;
    void accept() override;
    void mix(internal::dftb2::ScfOrbitals& orbitals) override;

  private:
    void charges(const linalg::RealMatrix& change, std::vector<double>& out);

    Workspace& w_;
    internal::dftb2::DensityChange& density_;
};

/// The charge loop with the terms of one geometry.
class DFTB2::Workspace::Scf
{
  public:
    /// @param x,y,z  Positions [Å], for the electric field.
    /// @param images Full rows that `gamma` was refreshed with, if any.
    /// @param probe  Further potential for each atom [eV], or null.
    Scf(Workspace& workspace, internal::dftb2::ScfOrbitals& orbitals, const internal::GammaLattice& gamma,
        const StorageReal* x, const StorageReal* y, const StorageReal* z, const internal::DftbImages* images = nullptr,
        const std::vector<double>* probe = nullptr);

    /// @param guess Charges, then spins, of the sites. Null spreads the net charge and the spin over the atoms.
    /// @throws std::runtime_error if the loop does not converge.
    SccOutcome run(const internal::dftb2::SccLimits& limits, const double* guess, Runtime* host);

    /// Energy of the accepted populations without the repulsive part, and its named parts.
    double energy(internal::dftb2::EnergyTerms& parts);

    /// Uses up the density and the matrices of the orbitals.
    template <class Pairs>
    void add_gradient(const Pairs& bonds, const internal::dftb2::ScfGradient& out)
    {
        orbitals_.prepare_gradient(potential_, terms_);
        internal::dftb2::add_pair_gradient(bonds, w_.basis, orbitals_, out);
        for (const auto* term : terms_)
            term->add_gradient(variables_->populations(), out);
    }

  private:
    template <class Term, class... Args>
    Term* add(Args&&... args)
    {
        auto term = std::make_unique<Term>(w_.basis, std::forward<Args>(args)...);
        auto* raw = term.get();
        terms_.push_back(raw);
        owned_.push_back(std::move(term));
        return raw;
    }
    void start(const double* guess);
    void update_potential();

    Workspace& w_;
    internal::dftb2::ScfOrbitals& orbitals_;
    std::vector<std::unique_ptr<internal::dftb2::ScfTerm>> owned_;
    std::optional<internal::dftb2::SampledTerm> sampled_;
    // Keep a slot for every term, including the optional field probe.
    xt::svector<internal::dftb2::ScfTerm*, 8> terms_;
    internal::dftb2::ScfTerm* charge_;
    internal::dftb2::ScfTerm* exchange_ = nullptr;
    std::unique_ptr<internal::dftb2::ScfVariables> variables_;
    internal::dftb2::ScfPotential potential_;
};

} // namespace ATV::cpu::semiempirical
