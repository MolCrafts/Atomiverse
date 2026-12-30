/// @file cpu/gpw/internal/vv10.h
/// @brief Original VV10 on a periodic orthorhombic mesh.
#pragma once

#include "atomiverse/cpu/gpw/internal/fft_cache.h"
#include "atomiverse/cpu/gpw/internal/vdw_df.h"

namespace ATV::cpu::gpw::internal
{
/// @brief Fixed grid, reduction groups and reusable convolution buffers for one solve.
class Vv10
{
  public:
    explicit Vv10(const UniformGrid& grid);
    /// Evaluate the active sites of this density, reusing the full grid storage.
    void evaluate(const std::vector<double>& rho, bool potential, NonlocalVdwOnGrid& result);

  private:
    struct Site
    {
        long index;
        double n, kappa, omega, n_domega_dn, n_domega_ds;
    };
    struct Partial
    {
        double value = 0; // θ times its convolution
        double slope = 0; // dθ/dx times its convolution
    };
    struct Sum
    {
        double energy = 0;
        std::vector<double> dn, ds;
    };
    struct Worker
    {
        device::FftBuffer<double> real;
        device::FftBuffer<fftw_complex> spectral;
        std::vector<double> x, product, derivative, theta, slope;
        std::vector<Partial> partial;
    };

    // Fixed distance groups preserve reduction order independent of the team size.
    static constexpr int kGroups = 16;
    UniformGrid grid_;
    std::vector<double> distance2_;
    std::vector<std::vector<double>> spectrum_;
    std::vector<Site> sites_;
    std::array<Sum, kGroups> sums_;
    std::vector<Worker> workers_;
    std::array<std::vector<double>, 3> grad_, flux_;
    std::vector<double> div_;

    void convolve_group(int group, Worker& worker, R2cFft& fft, bool potential);
};
} // namespace ATV::cpu::gpw::internal
