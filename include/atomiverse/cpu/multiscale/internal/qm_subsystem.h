/// @file cpu/multiscale/internal/qm_subsystem.h
/// @brief Private QM subsystem: mask resolve, persistent frame, engine slot,
///        site collection, force scatter (esmm-qmmm-03).
#pragma once

#include <array>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/component/qm_evaluator.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/multiscale/qm_mask.h"

namespace ATV::cpu::multiscale::internal
{

/// @brief Resolved link bond (user-frame rows + private-frame H index).
struct ResolvedLink
{
    int qm_row = -1; ///< User-frame row of QM host.
    int mm_row = -1; ///< User-frame row of MM partner.
    TagInt qm_tag{}, mm_tag{};
    int fqm_h_row = -1; ///< Private QM frame row of link H.
};

/// @brief Persistent QM subsystem owned by a multiscale coupling.
///
/// Not a Component. Allocates the private QM `Frame` once in `build()`;
/// each `launch()` copies the geometry without reallocation.
class QmSubsystem
{
  public:
    QmSubsystem() = default;
    explicit QmSubsystem(ColKey<int> mask, bool subtract = false) : mask_(mask), sign_(subtract ? -1.0 : 1.0) {}

    /// @brief Own an embedding-capable engine (heap-stable address).
    template <typename E>
    void set_evaluator(E&& e)
        requires(!std::is_lvalue_reference_v<E>)
    {
        auto owned = std::make_unique<std::decay_t<E>>(std::forward<E>(e));
        engine_ = owned.get();
        owned_engine_ = std::move(owned);
    }

    /// @brief Borrow an embedding-capable engine.
    template <typename E>
    void set_evaluator_ref(E& e)
    {
        owned_engine_.reset();
        engine_ = &e;
    }

    template <typename E>
    void set_evaluator(E&) = delete;

    /// @brief Place each link hydrogen the fraction `g` (0 < g < 1) from its
    ///        QM atom to its MM partner.
    void set_link_scale(double g);
    /// @brief Collect embedding sites within `cutoff` [run length] (> 0) of a QM atom.
    /// The published full list must cover it.
    void set_embed_cutoff(double cutoff);
    /// @brief Reconstruct a compact mechanical QM region across cell faces.
    void set_image_molecule(bool image) { image_molecule_ = image; }
    /// @brief Drop the electronic history before each ordinary launch.
    void set_reset_history_each_launch(bool reset) { reset_history_each_launch_ = reset; }

    [[nodiscard]] double link_scale() const { return link_scale_; }
    [[nodiscard]] double embed_cutoff() const { return embed_cutoff_; }
    [[nodiscard]] bool reset_history_each_launch() const { return reset_history_each_launch_; }

    /// @brief Resolve mask, derive links from bond topology, allocate private
    ///        frame, prepare engine.
    /// @param ctx Parent build context with `kAtomQm` filled. Covalent QM/MM cuts are
    ///        **derived** from `num_bond`/`bond_atom` × mask (no bonds ⇒ zero
    ///        links). There is no `set_links` / `links()` user API.
    /// @param mpi_size Communicator size (v1 requires 1).
    /// @param require_embedding When true (electrostatic/polarizable), the
    ///        engine must implement `as_embedding()` and QM charges must be 0.
    ///        When false (mechanical), any `QmEvaluator` is accepted and QM
    ///        charges may be nonzero.
    /// @throws std::runtime_error / invalid_argument on validation failure.
    void build(const BuildContext& ctx, int mpi_size, bool require_embedding = true);

    /// @brief Per-launch: refresh geometry, collect sites, evaluate, scatter.
    /// @param ctx Parent launch context; only the Frame is replaced for QM.
    /// @param[out] e_qm QM energy written this step [eV] (before scatter).
    /// @param accumulate False for a diagnostic energy that cancels exactly.
    void launch(const LaunchContext& ctx, double& e_qm, bool accumulate = true);

    int last_n_links() const { return static_cast<int>(resolved_links_.size()); }
    /// @brief User-frame rows of real QM atoms (valid after build/launch).
    const std::vector<int>& qm_rows() const { return qm_rows_; }

    /// @brief Net force residual after scatter [eV/Å] (third-law witness).
    const std::array<double, 3>& last_force_residual() const { return force_residual_; }

    const Frame* private_frame() const { return qm_frame_.get(); }
    QmEvaluator* engine() const { return engine_; }

    double native_position_to_run(double value) const { return length_to_qm_.inverse(value); }
    double native_charge_to_run(double value) const { return charge_to_qm_.inverse(value); }

  private:
    ColKey<int> mask_ = kAtomQm;
    double sign_ = 1.0;
    void set_conversions_(units::Style style, const Frame& frame);
    void require_neutral_rows_(const Frame& frame) const;
    void find_links_(const Frame& frame);
    void resolve_mask_(const Frame& frame);
    void allocate_private_frame_();
    void resolve_rows_(const Frame& frame);
    void place_atoms_(const Frame& frame);
    void select_sites_(const LaunchContext& ctx);
    void place_sites_(const Frame& frame);
    void scatter_(Frame& frame, bool forces_requested, double e_qm);

    std::unique_ptr<QmEvaluator> owned_engine_;
    QmEvaluator* engine_ = nullptr;
    EmbeddingEvaluator* embedding_ = nullptr;

    double link_scale_ = 0.709;
    double embed_cutoff_ = 12.0;
    bool image_molecule_ = false;
    bool reset_history_each_launch_ = false;

    std::vector<int> qm_rows_; ///< User-frame rows of real QM atoms.
    std::vector<int> qm_z_;    ///< Species Z of the QM rows.
    std::vector<ResolvedLink> resolved_links_;
    std::unordered_set<TagInt> link_mm_tags_;

    int n_qm_real_ = 0;
    int n_fqm_ = 0;
    std::vector<TagInt> qm_tags_; ///< Prepared model order, stable across row moves.

    std::unique_ptr<Frame> qm_frame_;
    std::vector<int> site_user_rows_; ///< User-frame row per collected site.
    /// Closest QM atom of an MM row within the embedding cutoff.
    struct SiteHost
    {
        int qm = -1; ///< Index into qm_rows_, -1 for none.
        double r2 = 0;
        double d[3]{}; ///< Displacement from the QM atom to the site.
    };
    std::vector<SiteHost> site_hosts_;

    std::array<double, 3> force_residual_{{0, 0, 0}};
    units::Conversion length_to_qm_;
    units::Conversion charge_to_qm_;
    units::Conversion energy_from_qm_;
    units::Conversion force_from_qm_;
    bool built_ = false;
};

} // namespace ATV::cpu::multiscale::internal
