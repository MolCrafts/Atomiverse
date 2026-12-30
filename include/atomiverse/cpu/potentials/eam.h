/// @file cpu/potentials/eam.h
/// @brief cpu::EAM — analytic and concentration-dependent embedded-atom many-body force style.
///
/// The density is accumulated over a half list and summed back to the owners;
/// the embedding derivative is then sent to the ghosts before the force pass.
#pragma once

#include <variant>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/comm.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/potentials/eam_potential.h"
#include "atomiverse/cpu/potentials/force_scratch.h"
#include "atomiverse/cpu/potentials/internal/setfl.h"

namespace ATV::cpu
{

/// @brief Embedded-atom-method force style (Sutton-Chen or one-site concentration dependence).
///
/// The force on `i` depends on the *density* at `i` **and at every neighbour `j`**, so it is not a
/// `cpu::Pair`, which returns one scalar per separation. It is a `Component + NeighborConsumer`,
/// registered with `.on(md::Phase::force).add_ref(eam)`.
///
/// **Half-list passes in one launch.** Density contributions accumulate onto
/// both pair endpoints, then reverse communication sums ghost contributions onto
/// their owners. Each owner computes its embedding derivative; forward
/// communication supplies it to ghosts before the force pass. The coordinate
/// halo therefore needs only one cutoff, and no ghost-centred neighbour rows.
class EAM : public cpu::Potential, public cpu::NeighborConsumer, private cpu::ForwardPacker, private cpu::ReversePacker
{
  public:
    /// @param potential Analytic EAM parameterization (constructed by lookup).
    /// @param cutoff Interaction cutoff [Angstrom]. The Sutton-Chen form is a
    ///        power law with no intrinsic range, so the cutoff is the user's
    ///        convergence knob; the energy is shifted to zero at `cutoff` so the
    ///        pair term is continuous there.
    EAM(EAMPotential potential, double cutoff);

    /// @brief Read a one-site concentration-dependent alloy in metal units.
    /// @param text Complete setfl text with a polynomial trailer (eV, angstrom).
    /// @param mapping Frame atomic numbers to distinct labels, including the first two (A, B).
    /// @param format Use `"cdeam"` for the one-site model of Stukowski et al. (2009).
    /// Above the last density knot the embedding continues along its tangent.
    /// Beyond the last radial knot the donor densities and r*phi stay constant up to the cutoff.
    EAM(const std::string& text, const std::map<int, std::string>& mapping, std::string_view format);

    [[nodiscard]] std::string name() const override { return "eam"; }
    /* role via Potential/kind base */

    /// @brief Cutoff the neighbor list must cover [Angstrom].
    [[nodiscard]] AccReal neighbor_cutoff() const override { return cutoff_; }

    [[nodiscard]] NeighborListMode neighbor_list_mode() const override { return NeighborListMode::Half; }
    [[nodiscard]] const cpu::NeighborConsumer* as_neighbor_consumer() const override { return this; }

    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override
    {
        if (!std::holds_alternative<Alloy>(pot_))
            return {};
        static constexpr std::array fields = {GhostField::read_stable(kAtom_atomic_number, "EAM")};
        return fields;
    }
    void prepare_neighbor_cell(const Frame& frame) const override;
    void build(const cpu::BuildContext& ctx) override;
    void launch(const cpu::LaunchContext& ctx) override;
    void destroy(const cpu::DestroyContext& ctx) override;

    /// @brief Resident heap bytes (the per-atom density + embedding-derivative
    /// arrays). Classified under "Pair" by the driver memory summary.
    [[nodiscard]] std::size_t memory_bytes() const override
    {
        std::size_t bytes = (rho_.capacity() + dF_.capacity()) * sizeof(double);
        for (const auto& density : rho_threads_)
            bytes += density.capacity() * sizeof(double);
        if (const auto* alloy = std::get_if<Alloy>(&pot_))
            bytes += alloy->coefficients.capacity() * sizeof(double);
        return bytes + sums_.capacity() * sizeof(Sums) + response_.capacity() * sizeof(Response);
    }

  private:
    [[nodiscard]] int comm_forward() const override { return std::holds_alternative<Alloy>(pot_) ? 4 : 1; }
    int pack_forward_comm(int n, const int* list, double* buf, int pbc_flag, const int* pbc) override;
    void unpack_forward_comm(int n, int first, const double* buf) override;
    [[nodiscard]] int comm_reverse() const override { return std::holds_alternative<Alloy>(pot_) ? 3 : 1; }
    int pack_reverse_comm(int n, int first, double* buf) override;
    void unpack_reverse_comm(int n, const int* list, const double* buf) override;

    struct Alloy
    {
        Alloy(std::istringstream stream, const std::map<int, std::string>& mapping, std::string_view format);
        internal::Setfl table;
        std::vector<double> coefficients;
    };
    void launch_cd(const LaunchContext& ctx, bool distributed);
    template <bool Forces, bool Stress>
    void evaluate_cd(const LaunchContext& ctx, bool distributed);

    using Sums = std::array<double, 3>;     // total density, B density, unweighted AB pair sum
    using Response = std::array<double, 4>; // non-B and B derivatives, h, active flag
    struct AlloyRows;
    static bool accumulate_cd(const AlloyRows& rows, Sums* local, const Response* sites) noexcept;
    bool sum_cd(const AlloyRows& rows, Comm* comm, int active, int tid, int workers, const Response* sites);
    template <bool Forces, bool Stress>
    double pair_cd(const AlloyRows& rows, md::ForceRows force, md::Voigt6& virial) const noexcept;

    mutable std::vector<Sums> sums_;
    mutable std::vector<Response> response_;
    std::variant<EAMPotential, Alloy> pot_;
    double cutoff_;
    double phi_shift_ = 0.0; ///< phi(cutoff), subtracted so the pair term is continuous.

    /// Per-atom local density and embedding derivative. Sized to the atom count
    /// at build and regrown in launch if the frame grew.
    std::vector<double> rho_;
    std::vector<double> dF_;
    std::vector<std::vector<double>> rho_threads_;
};

} // namespace ATV::cpu
