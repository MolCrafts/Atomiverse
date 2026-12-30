#pragma once
#include "atomiverse/cpu/planewave/internal/davidson.h"
#include "atomiverse/cpu/planewave/internal/paw_one_center.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"
namespace ATV::cpu::pw
{
struct PWResult;
namespace internal
{
class DensityBuilder;
class PawAugmentation
{
  public:
    PawAugmentation(const PWSetup& setup, PWResult& result, bool rounded);
    [[nodiscard]] std::span<const PawBlock> blocks() const { return blocks_; }
    void potential(const PWWorkspace& ws);
    void accumulate(const ProjectorPanel& panel, double weight, int bands, const double* occ);
    double finish(PWWorkspace& ws, DensityBuilder& density, double& energy);

  private:
    const PWSetup& setup_;
    PWResult& result_;
    bool rounded_;
    std::vector<PawOneCenter> centers_;
    std::vector<PawBlock> blocks_;
    std::vector<std::vector<double>> transforms_;
    std::vector<std::complex<double>> phases_;
    std::vector<double> moments_, delta_, field_, contraction_;
    xt::xarray<std::complex<double>> in_, out_;
    double correction_ = 0;
};
} // namespace internal
} // namespace ATV::cpu::pw
