#include "atomiverse/cpu/scf/mbd.h"

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/gpw/internal/mbd_dispersion.h"
#include "atomiverse/cpu/scf/tkatchenko_scheffler.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu::scf
{
MBD::MBD(double beta, double damping) : beta_(beta), damping_(damping)
{
    if (!std::isfinite(beta) || beta <= 0 || !std::isfinite(damping) || damping <= 0)
        throw std::invalid_argument("MBD requires finite positive beta and damping");
}

MBD::MBD(RHF& reference, double beta, double damping) : MBD(beta, damping) { reference_ = &reference; }

double MBD::calc_energy(const Frame& frame)
{
    const int n = frame.nlocal();
    if (n <= 0 || frame.nghost() != 0 || frame.box.volume() != 0)
        throw std::invalid_argument("MBD requires a nonempty unboxed Frame with only local atoms");
    for (const auto* key : {"x", "y", "z", "atomic_number"})
    {
        if (!frame.has("atoms", key) || frame.block("atoms").unset(key))
            throw std::invalid_argument(std::string("MBD requires atoms.") + key + " for every atom");
    }
    if (units::needs_conversion(frame, "electronic"))
        return calc_energy(units::convert(frame, "electronic"));
    std::vector<double> volumes;
    if (reference_)
    {
        // The bare RHF energy belongs to the reference. Keep the input Frame read-only.
        Frame work = frame;
        // TS damping does not enter the stockholder integral.
        volumes = TkatchenkoScheffler(*reference_, 0.94, 20.0).calc_volumes(work);
    }
    else
    {
        if (!frame.has("atoms", kAtomHirshfeldRatio.key) || frame.block("atoms").unset(kAtomHirshfeldRatio.key))
            throw std::invalid_argument("MBD requires atoms.hirshfeld_ratio for every atom or an RHF reference");
        const auto ratio = frame.span(kAtomHirshfeldRatio);
        if (ratio.cols() != 1)
            throw std::invalid_argument("MBD requires one atoms.hirshfeld_ratio per atom");
        volumes.assign(ratio.data(), ratio.data() + n);
    }
    const auto numbers = frame.span(kAtom_atomic_number);
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    std::vector<std::array<double, 3>> positions(n);
    constexpr double scale = units::kAngstromInBohr;
    for (int i = 0; i < n; ++i)
        positions[i] = {scale * x[i], scale * y[i], scale * z[i]};
    return gpw::internal::mbd_rsscs_energy({numbers.data(), numbers.data() + n}, positions, nullptr, false, beta_,
                                           damping_, volumes, nullptr, &screened_alpha_);
}
} // namespace ATV::cpu::scf
