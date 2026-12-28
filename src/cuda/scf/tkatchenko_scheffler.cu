#include "atomiverse/cpu/scf/internal/ts_host.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/scf/internal/ts_grid.cuh"
#include "atomiverse/cuda/scf/tkatchenko_scheffler.cuh"
namespace ATV::cuda::scf {
TkatchenkoScheffler::TkatchenkoScheffler(RHF& hf, double sr, double damping)
    : hf_(hf), sr_(sr), damping_(damping) {
    cpu::scf::internal::validate_ts_damping(sr, damping);
}
cpu::scf::GradientResult TkatchenkoScheffler::calc_forces(cpu::Frame& frame) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](cpu::Frame& native) {
            return calc_forces(native);
        });
    if (frame.box.volume() != 0 || hf_.basis != cpu::scf::BasisSet::STO3G
        || !hf_.point_charges.empty())
        throw std::invalid_argument("TS requires isolated vacuum STO-3G RHF");
    internal::TsGrid grid(frame, sr_, damping_);
    auto result = hf_.ts_reference_(frame);
    const auto& reference = hf_.reference_();
    grid.prepare(reference, nullptr);
    grid.evaluate(reference);
    grid.retrieve(*this);
    cpu::scf::internal::apply_ts_correction(frame, result, correction);
    return result;
}
} // namespace ATV::cuda::scf
