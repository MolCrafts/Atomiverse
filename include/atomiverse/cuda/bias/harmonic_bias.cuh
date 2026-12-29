#pragma once

#include <memory>

#include "atomiverse/cpu/bias/collective_variable.h"
#include "atomiverse/cpu/bias/rmsd_cv.h"
#include "atomiverse/cuda/component/potential.cuh"

namespace ATV::cuda::bias
{
namespace internal
{
struct Record;
struct SelectedTag;
} // namespace internal

/// @brief Harmonic restraint on aligned RMSD, distance, angle or signed dihedral.
/// All selected tags must be unique and locally owned. The displacement
/// from the centre is not wrapped across the torsion branch cut.
class HarmonicBias final : public Potential
{
  public:
    /// @brief Take ownership of the reference snapshot.
    /// @param cv Equal-weight reference CV with unique tags.
    /// @param k Positive spring constant [eV/Å² in metal units].
    /// @param center Target RMSD [Å].
    HarmonicBias(std::unique_ptr<cpu::bias::RmsdCV> cv, double k, double center);
    /// @brief Copy the tagged tuple from a built-in collective variable.
    /// @param cv Owned CPU DistanceCV, AngleCV or DihedralCV.
    /// @param k Positive spring constant [energy / CV unit squared].
    /// @param center Window centre [run length unit or radians].
    HarmonicBias(std::unique_ptr<cpu::bias::CollectiveVariable> cv, double k, double center);

    [[nodiscard]] std::string name() const override { return "harmonic_bias"; }
    [[nodiscard]] ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    void build(const BuildContext& /*ctx*/) override;
    void invalidate_inputs(InputChange /*unused*/, const BuildContext& /*ctx*/) override;
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const LaunchContext& /*ctx*/) override;
    void on_retrieve(const BuildContext& /*ctx*/) override;
    void destroy(const DestroyContext& /*ctx*/) override;

    /// @brief Last retrieved collective variable.
    /// @return Distance or RMSD in run length units or angle in radians.
    [[nodiscard]] double last_cv() const { return last_cv_; }
    /// @brief Last retrieved restraint contribution.
    /// @return Energy in run units.
    [[nodiscard]] double last_bias_energy() const { return last_u_; }

  private:
    std::unique_ptr<cpu::bias::RmsdCV> cv_;
    double* data_ = nullptr;
    internal::SelectedTag* sorted_ = nullptr;
    int* rows_ = nullptr;
    void resolve_rows(const BuildContext& /*ctx*/);
    internal::Record* record_ = nullptr;
    TagInt tags_[4]{};
    int count_ = 0;
    double k_, center_;
    double last_cv_ = 0, last_u_ = 0;
};
} // namespace ATV::cuda::bias
