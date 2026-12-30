/// @file cpu/planewave/internal/translation_predictor.h
/// @brief Translation sectors of a local Hamiltonian for trial SCF sweeps.
#pragma once

#include "atomiverse/cpu/planewave/internal/davidson.h"
#include "atomiverse/cpu/planewave/internal/density_builder.h"
#include <optional>

namespace ATV::cpu::pw::internal
{

/// A fixed-filling initial guess at one k point. Only a subsequent unrestricted
/// choice of the lowest bands across all sectors may certify the SCF.
class TranslationPredictor
{
  public:
    /// Find common periods of the local potential and both FFT grids.
    /// The band workspace is bound to the k point, grid to the density sphere.
    TranslationPredictor(PWGridView grid, const PWWorkspace& full, const PWWorkspace& bands, int occupied);

    /// Whether the grids and Hamiltonian admit a local sector solve.
    [[nodiscard]] bool available() const noexcept { return solver_.has_value(); }

    /// Predict the occupied block, adding its weighted density on the full grid.
    /// Return false without touching the outputs if the potential lost a period.
    bool step(PWWorkspace& bands, const PWWorkspace& full, AccReal weight, AccReal tolerance,
              DavidsonSolver::TrialRefinement refinement, AccReal* density);

  private:
    struct Sector
    {
        GVectorList modes;
        std::vector<int> indices;
        std::vector<std::complex<AccReal>> seeds;
        xt::xarray<std::complex<AccReal>> orbitals;
        int multiplicity = 1;
    };

    std::vector<Sector> sectors_;
    std::vector<int> partner_, coupling_;
    int filled_ = 0;
    PWWorkspace small_, tile_;
    DensityBuilder density_;
    std::optional<DavidsonSolver> solver_;
};
} // namespace ATV::cpu::pw::internal
