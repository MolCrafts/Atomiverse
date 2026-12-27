/// @file cpu/electrodes/charge_aspc.cpp
/// @brief Kolafa ASPC predictor for electrode charges (CG warm start).
///
/// `order` K here counts K+1 history vectors (MetalWalls' convention, i.e.
/// Kolafa order K−1). The weights are `electronic::kolafa_aspc_weights(K+1)`
/// (Kolafa, J. Comput. Chem. 25, 335 (2004)):
///
///   Q_pred(n+1) = sum_{j=1}^{K+1} B_j Q(n+1-j)
///
/// `omega_[k]` stores B_{K+1-k}, i.e. index 0 = oldest of the window.
///
/// These are **not** the Lagrange (polynomial) extrapolation coefficients.
/// Kolafa's construction deliberately gives up exactness beyond degree 1
/// (sum_j B_j = 1, sum_j j B_j = 0, but sum_j j^2 B_j != 0) in exchange for
/// unconditional stability and time-reversibility of the predictor-corrector
/// pair; plain Lagrange extrapolation is exactly the scheme that paper shows
/// to be unstable in a self-consistent loop.
///
/// Oracle: MetalWalls (git c8ad175d, release 20.05) hard-codes the K=5 row of
/// this family in `src/electrode_charge.F90:572-577` —
/// B = {22/7, -55/14, 55/21, -22/21, 5/21, -1/42} — and applies it to the six
/// stored electrode-charge vectors (`QATOMS_NUM_STEPS = 7`,
/// `src/system.F90:107`) as the CG warm start.

#include "atomiverse/cpu/electrodes/charge_aspc.h"

#include <algorithm>
#include <stdexcept>

#include "atomiverse/cpu/electronic/aspc_predictor.h"

namespace ATV {
namespace cpu {
namespace electrodes {

ChargeASPC::ChargeASPC(int order) : K_(-1) {
    if (order < 0)
        throw std::invalid_argument("ChargeASPC: order must be ≥ 0");
    select_order_(order);
}

namespace {
// The shared exact binomial routine limits the supported orders. Cache its
// small rows once so a live BO solver can change order without allocating.
const auto& predictor_weights() {
    static const auto rows = [] {
        std::vector<std::vector<double>> result;
        for (int n = 1;; ++n) {
            try {
                result.push_back(electronic::kolafa_aspc_weights(n));
            } catch (const std::overflow_error&) {
                return result;
            }
        }
    }();
    return rows;
}
} // namespace

void ChargeASPC::prepare_(int dim) {
    reset();
    const auto orders = predictor_weights().size();
    omega_.reserve(orders);
    history_.resize(orders + 1);
    for (auto& slot : history_)
        slot.resize(dim);
    dim_ = dim;
}

void ChargeASPC::select_order_(int order) {
    if (order == K_)
        return;
    const auto& rows = predictor_weights();
    if (static_cast<std::size_t>(order) >= rows.size())
        throw std::overflow_error("kolafa_aspc_weights: order too large");
    K_ = order;
    omega_.assign(rows[order].rbegin(), rows[order].rend());
    count_ = next_ = 0;
}

void ChargeASPC::record(const std::vector<double>& Q_scf) {
    if (Q_scf.empty())
        throw std::invalid_argument("ChargeASPC::record: empty charge vector");
    if (dim_ < 0) {
        dim_ = static_cast<int>(Q_scf.size());
        history_.resize(K_ + 2);
        for (auto& slot : history_)
            slot.resize(dim_);
    } else if (static_cast<int>(Q_scf.size()) != dim_)
        throw std::invalid_argument(
            "ChargeASPC::record: charge vector length changed");

    std::copy(Q_scf.begin(), Q_scf.end(), history_[next_].begin());
    next_ = (next_ + 1) % (K_ + 2);
    count_ = std::min(count_ + 1, K_ + 2);
}

bool ChargeASPC::predict(std::vector<double>& Q_predicted) const {
    if (count_ < K_ + 1)
        return false;

    // Skip the spare slot to start at the oldest of the last K+1 samples.
    const int offset = next_ + 1;
    const std::size_t n = static_cast<std::size_t>(dim_);
    Q_predicted.assign(n, 0.0);
    for (int k = 0; k <= K_; ++k) {
        const double w = omega_[static_cast<std::size_t>(k)];
        const auto& hk = history_[(offset + k) % (K_ + 2)];
        for (std::size_t i = 0; i < n; ++i)
            Q_predicted[i] += w * hk[i];
    }
    return true;
}

void ChargeASPC::reset() {
    count_ = next_ = 0;
    dim_ = -1;
}

double ChargeASPC::coefficient(int k) const {
    if (k < 0 || k > K_)
        throw std::out_of_range("ChargeASPC::coefficient");
    return omega_[static_cast<std::size_t>(k)];
}

} // namespace electrodes
} // namespace cpu
} // namespace ATV
