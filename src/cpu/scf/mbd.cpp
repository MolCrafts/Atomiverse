#include "atomiverse/cpu/scf/mbd.h"

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/gpw/internal/mbd_dispersion.h"
#include "atomiverse/cpu/scf/internal/ts_grid.h"
#include "atomiverse/cpu/scf/internal/ts_host.h"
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

namespace
{
void validate_frame(const Frame& frame)
{
    const int n = frame.nlocal();
    if (n <= 0 || frame.nghost() != 0 || frame.box.volume() != 0)
        throw std::invalid_argument("MBD requires a nonempty unboxed Frame with only local atoms");
    for (const auto* key : {"x", "y", "z", "atomic_number"})
    {
        if (!frame.has("atoms", key) || frame.block("atoms").unset(key))
            throw std::invalid_argument(std::string("MBD requires atoms.") + key + " for every atom");
    }
}
} // namespace

const MBD::Correction& MBD::correction() const
{
    if (!correction_)
        throw std::logic_error("MBD requires a successful calc_forces call");
    return *correction_;
}

double MBD::calc_energy(const Frame& frame)
{
    correction_.reset();
    validate_frame(frame);
    const int n = frame.nlocal();
    if (units::needs_conversion(frame, "electronic"))
        return calc_energy(units::convert(frame, "electronic"));
    std::vector<double> volumes;
    if (reference_)
    {
        // The bare RHF energy belongs to the reference. Keep the input Frame read-only.
        Frame work = frame;
        const auto pack = TkatchenkoScheffler::solve_rhf(*reference_, work, nullptr);
        const auto density = reference_->determinant().density_total();
        volumes = internal::TsGrid(pack, density).volumes();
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
    return dispersion(frame, volumes, screened_alpha_, nullptr);
}

GradientResult MBD::calc_forces(Frame& frame)
{
    correction_.reset();
    if (!reference_ || reference_->charge() != 0)
        throw std::invalid_argument("MBD forces require a neutral RHF reference");
    validate_frame(frame);
    std::vector<double> screened;
    Correction correction;
    const auto compute = [&](Frame& work) {
        GradientResult result;
        const auto pack = TkatchenkoScheffler::solve_rhf(*reference_, work, &result);
        const auto& det = reference_->determinant();
        const auto density = det.density_total();
        const internal::TsGrid grid(pack, density);
        const double energy = dispersion(work, grid.volumes(), screened, &correction);
        RealMatrix gradient = -correction.fixed_forces;
        grid.add_rhf_response(det, correction.adjoint, gradient);
        correction.total = GradientResult{FromHartreeBohr{}, gradient, energy};
        internal::apply_ts_correction(work, result, correction.total);
        return result;
    };
    // Avoid publishing the bare RHF forces if screening or response fails.
    GradientResult result;
    if (units::needs_conversion(frame, "electronic"))
    {
        result = units::evaluate_in(frame, "electronic", compute);
    }
    else
    {
        Frame work(frame);
        result = compute(work);
        units::publish_electronic_results(work, frame);
    }
    screened_alpha_ = std::move(screened);
    correction_ = std::move(correction);
    return result;
}

double MBD::dispersion(const Frame& frame, const std::vector<double>& volumes, std::vector<double>& screened,
                       Correction* correction) const
{
    const int n = frame.nlocal();
    const auto numbers = frame.span(kAtom_atomic_number);
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    std::vector<std::array<double, 3>> positions(n);
    constexpr double scale = units::kAngstromInBohr;
    for (int i = 0; i < n; ++i)
        positions[i] = {scale * x[i], scale * y[i], scale * z[i]};
    gpw::internal::MbdDerivatives derivatives;
    const double energy =
        gpw::internal::mbd_rsscs_energy({numbers.data(), numbers.data() + n}, positions, nullptr, false, beta_,
                                        damping_, volumes, nullptr, &screened, correction ? &derivatives : nullptr);
    if (correction)
    {
        correction->adjoint = std::move(derivatives.adjoint);
        correction->fixed_forces = xt::empty<double>({n, 3});
        for (int i = 0; i < n; ++i)
        {
            for (int d = 0; d < 3; ++d)
                correction->fixed_forces(i, d) = -derivatives.gradient[i][d];
        }
    }
    return energy;
}
} // namespace ATV::cpu::scf
