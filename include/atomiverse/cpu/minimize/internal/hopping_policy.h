#pragma once
#include "atomiverse/core/vec3.h"
#include "atomiverse/cpu/driver/outcome_policy.h"

namespace ATV::cpu::minimizer::internal
{
struct HoppingPolicy final : OutcomePolicy
{
    HoppingPolicy(double first_k, double first_d, double b1, double b2, double b3, double a1, double a2, double et,
                  double xt)
        : initial_k(first_k), initial_d(first_d), beta1(b1), beta2(b2), beta3(b3), alpha1(a1), alpha2(a2), etol(et),
          xtol(xt)
    {
    }
    [[nodiscard]] const char* name() const override { return "minima_hopping"; }
    void on_start(const LoopState& /*s*/) override;
    Outcome after_stages(const LoopState& /*s*/) override;
    double initial_k, initial_d, beta1, beta2, beta3, alpha1, alpha2, etol, xtol;
    double k = 0, d = 0, current = 0, best = 0, trial = NAN;
    BigInt attempts = 0, accepted = 0;
    bool escaped = false, converged = false, improved = false;
    const char* result = "initial";
    struct Minimum
    {
        double energy;
        std::vector<Vec3> positions;
        explicit Minimum(const Frame& /*f*/);
        [[nodiscard]] bool matches(const Minimum& /*other*/, double tolerance) const;
    };
    std::vector<Minimum> history;
};
} // namespace ATV::cpu::minimizer::internal
