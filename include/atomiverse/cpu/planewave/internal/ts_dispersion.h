/// @brief Geometry and density updates for self-consistent TS.
#pragma once

#include "atomiverse/core/planewave/internal/ts.h"
#include "atomiverse/cpu/device/fft_buffer.h"
#include "atomiverse/cpu/planewave/internal/dispersion_term.h"
#include "atomiverse/cpu/planewave/internal/pw_setup.h"

namespace ATV::cpu::pw::internal
{

struct TsRadial
{
    explicit TsRadial(const NcPotentialData& nc);
    struct Sample
    {
        double rho, slope;
    };
    [[nodiscard]] Sample sample(double r) const;
    struct CutoffBox
    {
        double pos[3]; // wrapped fractional coordinates
        int lo[3], width[3];
    };
    [[nodiscard]] CutoffBox cutoff_box(const Box& cell, const Vec3& position_bohr, const int (&dims)[3]) const;
    double cutoff, free_volume, spacing;
    std::vector<Sample> table;
};

struct TsGeometry
{
    TsGeometry(const Frame& frame, const PWSetup& setup, double tolerance);
    struct Point
    {
        int grid{};
        bool reduced{};
        double q{}, direct{}, response{};
        Vec3 delta;
    };
    struct Pair
    {
        int a{}, b{};
        Vec3 offset;
        double c6{};
    };
    double min_height_{};
    Mat3 cell_;
    double dv_, reduced_dv_, tolerance_;
    std::vector<Pair> pairs_;
    std::vector<std::vector<Point>> points_;
    std::vector<double> free_, radius0_;
};

class TsDispersion : private TsGeometry
{
    // Unit-C6 moments of fully saturated image shells. Filled only once.
    struct Moment
    {
        double energy = 0;
        std::array<double, 3> force{};
        std::array<double, 6> virial{};
    };
    std::vector<Moment> moments_;
    std::vector<double> radius_, adjoint_;
    DispersionTerm term_;
    device::FftBuffer<fftw_complex> spectrum_;
    device::FftBuffer<AccReal> density_, potential_;
    void sum_images(const PWResult& result);
    /// Unit-C6 moments of every pair over one saturated image shell.
    void fill_moments_(int shell, Moment* moments) const;
    /// Add the energy, forces, virial and volume derivatives of one pair and shell.
    void sum_pair_shell_(int shell, const Pair& pair, const ATV::pw::internal::d2::D2Pair& scaled,
                         const PWResult& result, double& energy);

  public:
    TsDispersion(const Frame& frame, const PWSetup& setup, double tolerance);
    // Update the local Hamiltonian and return E_TS - integral(n U) [Ha].
    double step(const PWSetup& setup, PWWorkspace& ws, PWResult& result);
    void evaluate(std::span<const AccReal> density, PWResult& result);
    // Energy, forces and virial of the last step or evaluation.
    [[nodiscard]] const DispersionTerm& term() const { return term_; }
};
} // namespace ATV::cpu::pw::internal
