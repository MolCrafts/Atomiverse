/// @file src/cpu/dynamics/configurational_temperature.cpp
/// @brief First-order configurational temperature (see the header).
#include "atomiverse/cpu/dynamics/configurational_temperature.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/owned_range.h"

namespace ATV {
namespace cpu {

void CurvatureAssembly::set_terms(std::vector<CurvatureSource*> sources,
                                  std::vector<const ExternalDrive*> drives) {
    sources_ = std::move(sources);
    drives_ = std::move(drives);
}

ConfigurationalSample CurvatureAssembly::evaluate(const LaunchContext& ctx) {
    if (multi_rank_dd(ctx.runtime))
        throw std::runtime_error(
            "configurational temperature: spatial decomposition is not "
            "supported");
    if (sources_.empty())
        throw std::runtime_error(
            "configurational temperature: the run has no CurvatureSource "
            "(no interaction potential)");
    const Frame& f = ctx.frame;
    const int n = owned_count(ctx);
    const int nt = force_count(ctx);

    // Interaction force on the owned rows: the frame force minus the drives.
    u_.resize(static_cast<std::size_t>(3) * n);
    const AccReal* fcol[3] = {f.span(kAtom_fx).data(), f.span(kAtom_fy).data(),
                              f.span(kAtom_fz).data()};
    for (int d = 0; d < 3; ++d)
        for (int i = 0; i < n; ++i)
            u_[d * n + i] = fcol[d][i];
    for (const ExternalDrive* drive : drives_)
        drive->subtract_drive_force(ctx, n, u_.data(), u_.data() + n,
                                    u_.data() + 2 * n);

    wlap_.assign(static_cast<std::size_t>(nt), 0.0);
    CurvatureRows rows;
    rows.n_total = nt;
    rows.lap = wlap_.data();
    for (CurvatureSource* source : sources_)
        source->add_curvature(ctx, rows);
    if (nt > n) {
        if (ctx.runtime.md.comm == nullptr)
            throw std::runtime_error(
                "configurational temperature: ghost rows without a "
                "communicator");
        ctx.runtime.md.comm->reverse_comm(static_cast<ReversePacker&>(*this));
    }

    lap_.assign(wlap_.begin(), wlap_.begin() + n);
    double force_sq = 0.0, laplacian = 0.0;
    for (const double u : u_)
        force_sq += u * u;
    for (const double l : lap_)
        laplacian += l;
    last_.force_sq = force_sq;
    last_.laplacian = laplacian;
    last_.temperature =
        force_sq / (ctx.runtime.units.boltzmann_constant() * laplacian);
    return last_;
}

int CurvatureAssembly::pack_reverse_comm(int n, int first, double* buf) {
    for (int k = 0; k < n; ++k)
        buf[k] = wlap_[first + k];
    return n;
}

void CurvatureAssembly::unpack_reverse_comm(int n, const int* list,
                                            const double* buf) {
    for (int k = 0; k < n; ++k)
        wlap_[list[k]] += buf[k];
}

ConfigurationalTemperature::ConfigurationalTemperature(int every)
    : every_(every) {
    if (every < 1)
        throw std::invalid_argument(
            "ConfigurationalTemperature: every must be >= 1");
}

void ConfigurationalTemperature::set_curvature_terms(
    std::vector<CurvatureSource*> sources,
    std::vector<const ExternalDrive*> drives) {
    assembly_.set_terms(std::move(sources), std::move(drives));
}

void ConfigurationalTemperature::setup_output(const LaunchContext& /*ctx*/) {
    last_ = ConfigurationalSample{};
    mean_ = ConfigurationalSample{};
    sum_force_sq_ = 0.0;
    sum_laplacian_ = 0.0;
    samples_ = 0;
}

void ConfigurationalTemperature::launch(const LaunchContext& ctx) {
    last_ = assembly_.evaluate(ctx);
    sum_force_sq_ += last_.force_sq;
    sum_laplacian_ += last_.laplacian;
    ++samples_;
    const double n = static_cast<double>(samples_);
    mean_.force_sq = sum_force_sq_ / n;
    mean_.laplacian = sum_laplacian_ / n;
    mean_.temperature =
        mean_.force_sq
        / (ctx.runtime.units.boltzmann_constant() * mean_.laplacian);
}

} // namespace cpu
} // namespace ATV
