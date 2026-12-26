#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/scf/internal/ts_grid.cuh"
#include "atomiverse/cuda/scf/tkatchenko_scheffler.cuh"
namespace ATV::cuda::scf {
TkatchenkoScheffler::TkatchenkoScheffler(RHF& hf, double sr, double damping)
    : hf_(hf), sr_(sr), damping_(damping) {
    if (!std::isfinite(sr) || sr <= 0 || !std::isfinite(damping)
        || damping <= 0)
        throw std::invalid_argument(
            "TS requires finite positive damping parameters");
}
cpu::scf::GradientResult TkatchenkoScheffler::run(cpu::Frame& frame) {
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](cpu::Frame& native) {
            return run(native);
        });
    if (frame.box.volume() != 0 || hf_.basis != cpu::scf::BasisSet::STO3G
        || !hf_.point_charges.empty())
        throw std::invalid_argument("TS requires isolated vacuum STO-3G RHF");
    internal::TsGrid grid(frame, sr_, damping_);
    struct Reset {
        internal::TsGrid*& slot;
        ~Reset() { slot = nullptr; }
    } reset{hf_.ts_};
    hf_.ts_ = &grid;
    auto result = hf_.forces(frame);
    grid.retrieve(*this);
    result.energy += correction.energy;
    result.forces += correction.forces;
    frame.meta.get(kEnergy) = frame.meta.get(kEnergyElectronic) = result.energy;
    int d = 0;
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz}) {
        auto column = frame.span(key);
        for (size_t i = 0; i < frame.nlocal(); i++)
            column[i] = result.forces(i, d);
        ++d;
    }
    return result;
}
} // namespace ATV::cuda::scf
