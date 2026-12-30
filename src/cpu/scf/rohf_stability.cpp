#include "atomiverse/cpu/scf/response.h"

#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/rohf_stability.h"
#include "atomiverse/cpu/scf/rohf.h"

namespace ATV::cpu::scf
{
ROHFStabilityResult Stability<ROHF>::run() const
{
    if (!mf_.has_result() || !mf_.converged())
        throw std::runtime_error("ROHF stability requires a converged reference. Call calc_energy(frame) first.");
    const auto ints = mf_.integral_view_();
    if (mf_.density_fitting() != RI::None || mf_.coulomb() != Coulomb::Direct || ints.solvent_eps != 0 ||
        mf_.exact_exchange().value_or(1.) != 1.)
        throw std::invalid_argument("ROHF stability requires exact Coulomb and exchange without continuum solvent");
    internal::ExactJK local;
    const auto* jk = mf_.post_hf_coulomb_cache_();
    if (!jk)
    {
        local.prepare(ints, mf_.max_memory_mb());
        jk = &local;
    }
    const internal::ROHFStabilityResponse response(mf_.determinant(), ints.Hcore, *jk);
    return {response.lowest()};
}
} // namespace ATV::cpu::scf
