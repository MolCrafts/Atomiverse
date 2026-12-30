#pragma once

#include "atomiverse/cpu/scf/eom_ip_ccsd.h"
#include "atomiverse/cpu/scf/internal/eom_ccsd_common.h"
#include <array>
#include <vector>

namespace ATV::cpu::scf::internal
{
/// Right IP Jacobian for one removed spin. The two sectors share the dressed integrals.
class UeomIp
{
  public:
    using Vector = std::vector<double>;
    enum class Spin
    {
        Alpha,
        Beta
    };
    UeomIp(const EomImds& im, int occupied_alpha, int virtual_alpha, Spin removed);
    [[nodiscard]] const Vector& diagonal() const { return diagonal_; }
    [[nodiscard]] Vector apply(const Vector& trial);
    static void check_count(const CCSDSolution& solution, int roots);
    static EOMIPCCSDResult solve(const CCSDSolution& solution, int roots);

  private:
    void pack_exchange(const EomImds& im, const xt::xtensor<int, 3>& index, int occupied_alpha, int virtual_alpha,
                       int spin);
    using Matrix = xt::xtensor<double, 2>;
    struct Pairs
    {
        int offset, count, particles;
        Matrix ladder, fvv;
    };
    struct Exchange
    {
        int spectators, width;
        Matrix interaction, input, output;
        // Signed one-based addresses of r_mj^e. Zero denotes a Pauli-forbidden pair.
        std::vector<int> address;
    };
    std::array<Pairs, 2> pairs_{};
    std::array<Exchange, 2> exchange_{};
    int holes_, virtuals_;
    Matrix single_, upper_, lower_, integral_, doubles_;
    Vector diagonal_, contracted_;
};
} // namespace ATV::cpu::scf::internal
