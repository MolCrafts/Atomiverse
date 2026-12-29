/// @file cpu/vibration/normal_mode_writer.cpp
/// @brief cpu::vib::NormalModeWriter — per-mode XYZ-animation writer.

#include "atomiverse/cpu/vibration/normal_mode_writer.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <iomanip>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/vibration/atomic_masses.h"
#include "atomiverse/cpu/vibration/nist_constants.h"

namespace ATV::cpu::vib
{

void NormalModeWriter::build(const cpu::BuildContext& ctx)
{
    if (ws_ == nullptr || prefix_.empty())
        return;
    const auto numbers = ctx.frame.span(kAtom_atomic_number);
    symbols_.resize(ws_->n_atoms);
    for (int i = 0; i < ws_->n_atoms; ++i)
        symbols_[i] = element_symbol(numbers[i]);
    displacement_.resize(ws_->r0.size());
    file_buffer_.resize(BUFSIZ);
    // The full calculation projects out rigid modes only after setup.
    const int dim = ws_->dimension();
    for (int k = static_cast<int>(paths_.size()); k < dim; ++k)
        paths_.push_back(mode_path(k));
}

void NormalModeWriter::launch(const cpu::LaunchContext& ctx)
{
    if (ws_ == nullptr || prefix_.empty() || ctx.step < ws_->final_step())
        return;
    const int n = ws_->n_atoms;
    auto& disp = displacement_;

    // Per-atom inverse-sqrt mass: the workspace eigenvectors are
    // mass-weighted, so the Cartesian displacement is dx_i = q_i / sqrt(m_i).
    const auto& inv_sqrt_m = ws_->inv_sqrt_mass;

    const int n_modes = static_cast<int>(ws_->frequencies.size());
    for (int k = 0; k < n_modes; ++k)
    {
        // Imaginary modes (negative wavenumber) are not animated.
        if (ws_->frequencies(k) <= 0.0)
            continue;

        // Cartesian displacement vector for mode k, normalized so the
        // largest single-atom displacement has unit magnitude — the
        // sweep amplitude then sets the absolute peak excursion.
        double max_norm = 0.0;
        for (int i = 0; i < n; ++i)
        {
            auto* comp = disp.data() + std::size_t{3} * i;
            for (int d = 0; d < 3; ++d)
                comp[d] = ws_->normal_modes(3 * i + d, k) * inv_sqrt_m[i];
            const double nrm = std::sqrt(comp[0] * comp[0] + comp[1] * comp[1] + comp[2] * comp[2]);
            max_norm = std::max(nrm, max_norm);
        }
        const double scale = (max_norm > 0.0) ? amplitude_ / max_norm : 0.0;

        std::ofstream os;
        os.rdbuf()->pubsetbuf(file_buffer_.data(), static_cast<std::streamsize>(file_buffer_.size()));
        os.open(paths_[k]);
        if (!os)
            continue;
        os << std::setprecision(10);

        // Sinusoidal sweep: one full period of n_frames_ frames.
        for (int f = 0; f < n_frames_; ++f)
        {
            const double phase = 2.0 * nist::PI * static_cast<double>(f) / static_cast<double>(n_frames_);
            const double s = scale * std::sin(phase);

            os << n << '\n';
            os << "mode " << k << " freq " << ws_->frequencies(k) << " cm-1 frame " << f << '\n';
            for (int i = 0; i < n; ++i)
            {
                os << symbols_[i] << '\t' << ws_->r0[3 * i + 0] + s * disp[3 * i + 0] << '\t'
                   << ws_->r0[3 * i + 1] + s * disp[3 * i + 1] << '\t' << ws_->r0[3 * i + 2] + s * disp[3 * i + 2]
                   << '\n';
            }
        }
    }
}

} // namespace ATV::cpu::vib
