/// @file cpu/semiempirical/dftb0.h
/// @brief Non-SCC DFTB (DFTB0) method — static in-tree SK tables, CPU.
#pragma once

#include <array>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/qm_evaluator.h"
#include "atomiverse/cpu/component/semiempirical.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

namespace ATV::cpu::semiempirical
{

/// @brief Non-SCC DFTB / DFTB0 energy (+ optional forces) for H/C/N/O.
///
/// Electronic tight-binding without self-consistent charge: Slater–Koster
/// H0/S from static in-tree tables, generalized eigen, band energy + pair
/// repulsive. Forces are the closed-form non-SCC gradient (Hellmann–Feynman + Pulay + repulsive),
/// with no Hubbard / γ / Δq term (contrast @ref DFTB2). Tables:
/// all ordered H/C/N/O pairs from mio-1-1 or 3ob-3-1. Supported Z: 1, 6, 7, 8; any other element throws.
///
/// For a neutral homonuclear diatomic the Mulliken fluctuations vanish by symmetry, so
/// DFTB2 reduces to DFTB0 and both give the same energy. Frame values and
/// `last_energy()` use the units of the Frame [eV, Å without units].
///
/// @code
///   cpu::semiempirical::DFTB0 dftb0;
///   dftb0.calc_forces(frame);
///   eval.on(evaluate::Phase::evaluate).add_ref(dftb0);
/// @endcode
class DFTB0 : public cpu::Semiempirical, public cpu::QmEvaluator, public cpu::NeighborConsumer
{
  public:
    /// @brief Construct a spin-unpolarized method.
    /// @param boundary Minimum-image molecule (default) or a three-dimensional lattice.
    /// @param sk_set Slater–Koster parameters for either boundary. For a lattice,
    ///        3ob-3-1 requires 0 K and mio-1-1 also supports thermal filling.
    /// @param charge Molecular charge [e]. Positive removes electrons. A lattice must be neutral.
    /// @param electronic_temperature Electronic temperature [K]. At 0 K a lattice requires an even
    ///        electron count and a global gap above 1e-8 Hartree. At positive temperature
    ///        Fermi-Dirac filling fixes the total electron count with one chemical potential
    ///        across all k points. Only a thermal lattice may have an odd count. The energy,
    ///        forces and lattice stress then refer to the Mermin free energy at fixed temperature.
    explicit DFTB0(DftbBoundary boundary = DftbBoundary::cluster, DftbSkSet sk_set = DftbSkSet::MioSketch,
                   int charge = 0, double electronic_temperature = 0.);
    /// @brief Signed charge used to fill the molecular orbitals.
    /// @return Total charge [e].
    [[nodiscard]] int charge() const { return charge_; }
    /// @brief Electronic temperature for orbital filling.
    /// @return Temperature [K].
    [[nodiscard]] double electronic_temperature() const { return electronic_temperature_; }
    /// @brief Occupations in the order of last_eigenvalues(), without k weights.
    /// @return Electrons per orbital, flattened by k point, empty without a result.
    [[nodiscard]] std::span<const double> last_occupations() const;
    /// @brief Electron count of the last density.
    /// @return Electrons [e], zero without a result.
    [[nodiscard]] double last_electron_count() const;
    /// @brief Electronic entropy including both spins.
    /// @return Entropy [k_B], zero without a result.
    [[nodiscard]] double last_entropy() const;
    /// @brief Band plus repulsive energy before the entropy correction.
    /// @return Energy in Frame units, NaN without a result.
    [[nodiscard]] double last_internal_energy() const;
    /// @brief Parameter tables used for all evaluations.
    /// @return The selected Slater–Koster set.
    [[nodiscard]] DftbSkSet sk_set() const { return sk_set_; }
    /// @brief Boundary treatment of the two-centre integrals.
    /// @return Cluster or lattice.
    [[nodiscard]] DftbBoundary boundary() const { return boundary_; }
    /// @brief Select the Brillouin-zone mesh and discard previous results.
    /// @param points Positive mesh dimensions. Only Gamma is allowed for a cluster.
    void set_k_points(const ATV::electronic::MonkhorstPack& points);
    /// @brief Mesh used by subsequent evaluations.
    /// @return Monkhorst-Pack settings, Gamma by default.
    [[nodiscard]] const ATV::electronic::MonkhorstPack& k_points() const { return mesh_; }
    /// @brief Spectrum of the last evaluation.
    /// @return Sampled k points by ascending band in Frame energy units, empty without a result.
    [[nodiscard]] std::vector<std::vector<double>> last_eigenvalues() const;
    /// @brief Overwrite energy, charges and extensive virial for a lattice.
    /// @param frame Periodic geometry and result destination.
    /// @return Compression-positive tensor xx, yy, zz, xy, xz, yz in Frame pressure units.
    std::array<double, 6> calc_stress(Frame& frame);
    /// @brief Intensive stress, zero when unrequested.
    /// @return Same convention as calc_stress.
    [[nodiscard]] std::array<double, 6> last_stress() const { return stress_; }
    [[nodiscard]] const NeighborConsumer* as_neighbor_consumer() const override;
    [[nodiscard]] NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Full; }
    /// @brief Interaction reach for the full neighbor list. In a lattice, cover
    ///        10.98 Bohr for mio-1-1 or 13.98 Bohr for 3ob-3-1 (6 Å or 7.4 Å suffices).
    ///        The lattice reach is zero until a Frame supplies the length unit.
    /// @return Cluster cutoff in Å for ions, 3ob or thermal filling, bound lattice cutoff in run units, or zero.
    [[nodiscard]] AccReal neighbor_cutoff() const override;
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    /// @brief Release the retained numerical workspace.
    ~DFTB0() override;
    DFTB0(const DFTB0&) = delete;
    DFTB0& operator=(const DFTB0&) = delete;
    /// @brief Transfer the method and its retained workspace.
    /// @param other Source method.
    DFTB0(DFTB0&& other) noexcept;
    /// @brief Transfer the method and its retained workspace.
    /// @param other Source method.
    /// @return This method.
    DFTB0& operator=(DFTB0&& other) noexcept;

    /// @brief Overwrite energy and charges; preserve existing forces.
    /// @param frame Input geometry and result destination.
    /// @return Total energy [Hartree]; no iterations.
    ATV::electronic::EnergyResult calc_energy(Frame& frame) override;
    /// @brief Evaluate energy and charges without modifying the input Frame.
    /// @param frame Input geometry; results remain on the method.
    /// @return As above.
    ATV::electronic::EnergyResult calc_energy(const Frame& frame) override;
    /// @brief Overwrite energy, charges and analytic forces.
    /// @param frame Input geometry and result destination.
    void calc_forces(Frame& frame) override;

    [[nodiscard]] std::string name() const override { return "dftb0"; }
    /// @brief Allocate or rebuild scratch for the Frame's atom identities.
    /// @param ctx Parent build context.
    void build(const BuildContext& ctx) override;
    /// @brief Accumulate energy and requested forces; overwrite atomic charges.
    /// @param ctx Parent launch context.
    /// @throws std::invalid_argument if atom, orbital or electron counts changed since build.
    void launch(const LaunchContext& ctx) override;

    [[nodiscard]] std::string qm_evaluator_name() const override { return name(); }
    /// @brief Prepare the model and its own image list, including link atoms.
    /// @param qm_ctx Private QM frame in electronic units.
    void prepare(const BuildContext& qm_ctx) override;
    /// @brief Refresh model neighbors and write the QM energy, charges and requested forces.
    /// @param qm_ctx Private QM frame in electronic units.
    void evaluate(const LaunchContext& qm_ctx) override;

  private:
    [[nodiscard]] units::Conversion cutoff_conversion(const units::UnitSystem& run) const override;

    DftbSkSet sk_set_;
    DftbBoundary boundary_;
    int charge_;
    double electronic_temperature_;
    ATV::electronic::MonkhorstPack mesh_;
    std::array<double, 6> stress_{};
    class LatticeRows;
    std::unique_ptr<LatticeRows> lattice_rows_;
    struct Workspace;
    std::unique_ptr<Workspace> workspace_;
    void prepare_(const Frame& frame, bool allow_resize);
    void evaluate_(const Frame& frame, bool want_forces, bool stress = false, const LaunchContext* run = nullptr);
    void publish_(Frame& frame, bool want_forces, bool accumulate, bool stress = false) const;
};

} // namespace ATV::cpu::semiempirical
