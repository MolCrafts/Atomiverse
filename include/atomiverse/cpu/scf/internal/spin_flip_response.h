/// @file cpu/scf/internal/spin_flip_response.h
/// @brief Bare exchange Hessian in the two opposite spin-flip spaces.
#pragma once

#include "atomiverse/cpu/scf/dense_matrix.h"
#include <span>
#include <vector>

namespace ATV::cpu::scf
{
class SlaterDeterminant;
struct ExcitedStatesResult;
} // namespace ATV::cpu::scf

namespace ATV::cpu::scf::internal
{
class ExactJK;

/// Borrow working AO coefficients and gaps for one solve. Virtual index varies fastest.
class SpinFlipResponse
{
  public:
    /// Lowest spin-flip roots for a fixed unrestricted determinant and its AO exchange engine.
    static ExcitedStatesResult solve(const SlaterDeterminant& det, const ExactJK& jk, double max_memory_mb,
                                     int n_states, bool tda);

    struct Sector
    {
        const RealMatrix& occupied;
        const RealMatrix& virtuals;
    };

    SpinFlipResponse(const ExactJK& jk, Sector forward, Sector reverse, const RealVector& gaps)
        : jk_(jk), forward_(forward), reverse_(reverse), gaps_(gaps)
    {
    }

    /// Diagonal of H in Ha, before multiplication by the metric.
    [[nodiscard]] RealVector diagonal() const;
    /// Apply H to columns [first,last). A forward-only gap vector requests TDA.
    void apply(const RealMatrix& trials, RealMatrix& images, int first, int last) const;
    /// Dense crossover for low roots, subject also to available storage.
    static bool small(int forward, bool tda) { return forward <= (tda ? 512 : 256); }

  private:
    const ExactJK& jk_;
    Sector forward_, reverse_;
    const RealVector& gaps_;
};

/// Real LAPACK columns, with a conjugate pair represented by its two adjacent columns.
struct SpinFlipModes
{
    RealVector real, imag;
    RealMatrix vectors;
    std::vector<int> physical;

    /// A conjugate pair occupies two adjacent real columns.
    [[nodiscard]] int width(int j) const { return imag(j) == 0. ? 1 : 2; }

    /// Diagonalize JH in a basis of metric eigenvectors. Keep sorted forward poles with multiplicity.
    SpinFlipModes(RealMatrix h, std::span<const int> metric);
};
} // namespace ATV::cpu::scf::internal
