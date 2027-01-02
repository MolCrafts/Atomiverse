/// @brief Trial steps in thermal GFN1 shell iteration.
#pragma once

#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>

namespace ATV::cuda::semiempirical::internal
{
// A reference consists of the last full orbital solve and its shell shifts.
// The first-order estimate loses accuracy on the scale of the squared
// charge displacement. Refresh there, or sooner if progress stalls.
class ResponseStep
{
  public:
    [[nodiscard]] __host__ __device__ bool predicting() const { return predict_; }

    __host__ __device__ void advance(double residual, double tolerance, int remaining, int final_solves = 1)
    {
        if (!predict_)
        {
            refresh_ = fmax(tolerance, fmin(1e-3, 0.1 * residual * residual));
            trials_ = stalled_ = 0;
            predict_ = true;
        }
        else
        {
            ++trials_;
            // After a refresh the first displacement uses just linear
            // mixing. Its residual can grow in a highly polarizable mode.
            // Give Pulay both directions before testing for stagnation.
            const bool first = trials_ == 1;
            stalled_ = !first && residual >= 0.9 * previous_ ? stalled_ + 1 : 0;
            predict_ = residual > refresh_ && (first || residual < 2 * previous_) && stalled_ < 2 && trials_ < 16;
        }
        previous_ = residual;
        // A charge-only criterion needs one full solve. An energy
        // difference needs two, including after a converged trial.
        if (remaining <= final_solves || residual < tolerance)
            predict_ = false;
    }

  private:
    double previous_ = 0., refresh_ = 0.;
    int trials_ = 0, stalled_ = 0;
    bool predict_ = false;
};

// Apply the fixed-count Fermi derivative to the symmetric part of projected
// [Eh] in the reference orbital basis. moments is scratch for two doubles.
// width = kBT [Eh] must be positive. The result includes the reference density.
void fermi_response(int n, double width, const double* eps, const double* occ, const double* projected, double* moments,
                    double* density, cudaStream_t stream);
} // namespace ATV::cuda::semiempirical::internal
