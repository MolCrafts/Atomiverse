#pragma once

#include <array>
#include <optional>
#include <span>
#include <vector>

#include "atomiverse/cpu/evaluate/evaluate.h"

namespace ATV::cpu::path::internal
{

inline constexpr std::array kPosition{kAtom_x, kAtom_y, kAtom_z};
inline constexpr std::array kForce{kAtom_fx, kAtom_fy, kAtom_fz};

/// The evaluator slots of a path algorithm: an Evaluate whose components stay
/// alive while the algorithm asks for forces at many geometries. It works on a
/// Frame of its own. A neighbor rebuild wraps the rows of that copy only, so
/// the algorithm keeps continuous coordinates.
class StaticForces : public Evaluate
{
  public:
    /// Components live from here to close(). Leaving early, by an exception,
    /// releases them too.
    class Session
    {
      public:
        Session(StaticForces& forces, const Frame& like);
        Session(const Session&) = delete;
        Session& operator=(const Session&) = delete;
        ~Session();
        void close();

      private:
        StaticForces* forces_;
    };

    bool requires_full_frame() const override { return true; }

    /// Forces, energy and virial of the positions in @p at, written to @p at.
    void evaluate(Frame& at, BigInt step = 0);

    /// Copy the last evaluated charges in run units, if a component updates them.
    void write_charges(Frame& at) const;

    /// Publish the geometry-optimization metrics of an accepted point: its
    /// energy and forces on the free atoms, and the change since the last
    /// point unless this is the first one. Pass the same sorted free_axes offsets
    /// throughout a search to measure only the free Cartesian components.
    void measure(const Frame& at, bool first, std::optional<std::span<const std::size_t>> free = std::nullopt);
    /// Let the criteria decide on the published metrics.
    Verdict judge(BigInt iteration, const Frame& at);

    using Evaluate::metrics;
    bool provides_force() const override { return this->scan_pending_infra_().has_force; }
    bool provides_energy() const override { return this->scan_pending_infra_().has_energy; }

    /// One pass per replica on the path runtime, with wrapping confined to the work Frame.
    BigInt default_budget() const override { return 1; }
    void build_on(Runtime& runtime) override;
    BigInt run_nested_erased(Context& ctx, Frame& at, BigInt budget) override;
    bool has_neighbor_list() const { return this->scan_pending_infra_().has_neighbor_list; }

  protected:
    [[nodiscard]] bool writes_charges() const { return writes_charges_; }
    void install_defaults() override;
    void validate_components() const override;

  private:
    friend class ImageForces;
    Frame& prepare_frame(const Frame& like);
    Frame& load_positions(const Frame& at, bool reuse_neighbors);
    void publish_results(Frame& at, Frame& work);
    void write_result(Frame& at) const;

    bool writes_charges_ = false;
    std::optional<Frame> frame_;
    std::vector<TagInt> tags_;
    std::vector<StorageReal> last_; ///< Previous positions in free-axis order or by column.
};

} // namespace ATV::cpu::path::internal
