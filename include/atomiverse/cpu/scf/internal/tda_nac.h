#pragma once

#include "atomiverse/cpu/scf/dense_matrix.h"

#include <memory>
#include <vector>

namespace ATV::cpu::scf
{
class RHF;
namespace internal
{
inline constexpr double nac_step = 0.002; // Å

// The owner keeps both the shell storage and the displaced J/K source alive.
struct CisSnapshot
{
    std::unique_ptr<RHF> owner;
    int occupied;
    RealMatrix orbitals, amplitudes;
    RealVector omega;
};

struct RootMatch
{
    size_t column;
    double sign;
};

RootMatch match_root(const RealMatrix& overlap, size_t row);
std::vector<RootMatch> match_roots(const RealMatrix& overlap, size_t count);

// M = C_left^T S_cross C_right, occupied columns first. Unit singlet
// amplitudes are rows with composite index a * occupied + i.
RealMatrix cis_overlap(const RealMatrix& m, int occupied, const RealMatrix& left, const RealMatrix& right);

// Phase-align displaced columns and return O_ij - O_ji.
double aligned_difference(const RealMatrix& overlap, int i, int j);

} // namespace internal
} // namespace ATV::cpu::scf
