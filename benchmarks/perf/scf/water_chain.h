/// @file benchmarks/perf/scf/water_chain.h
/// @brief Shared system, settings and checks of the scf.mp2-* cases: STO-3G
///        water chains (parallel monomers 4 Å apart), RHF + canonical MP2,
///        and the PySCF pins (pyscf_pins.h). CUDA-free.
#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/post_hf.h"
#include "pyscf_pins.h"

namespace atv_perf::water_chain
{

using Result = ATV::cpu::scf::MP2Result;
constexpr int kMaxIterations = 200;
constexpr double kScfTol = 1e-10;
/// CPU/CUDA and PySCF agreement of E_tot, E_corr and its spin components:
/// both SCFs stop at 1e-10, which bounds the energies far below 1e-6 Ha;
/// the CUDA SCF starts from another guess and stops on its own criterion.
constexpr double kEnergyTolHa = 1e-6;

/// "count" parallel waters 4 Å apart (the one-water geometry is the
/// repository's PySCF MP2 pin).
inline ATV::cpu::Frame make(int count)
{
    using namespace ATV;
    cpu::Frame frame(3 * count);
    constexpr double y[3] = {0, 0.7572, -0.7572};
    constexpr double z[3] = {0.1173, -0.4692, -0.4692};
    for (int water = 0; water < count; ++water)
    {
        for (int atom = 0; atom < 3; ++atom)
        {
            const int i = 3 * water + atom;
            frame.span(kAtom_atomic_number)[i] = atom == 0 ? 8 : 1;
            frame.span(kAtom_mass)[i] = atom == 0 ? 15.999 : 1.008;
            frame.span(kAtom_x)[i] = 4.0 * water;
            frame.span(kAtom_y)[i] = y[atom];
            frame.span(kAtom_z)[i] = z[atom];
        }
    }
    frame.box = cpu::Box::cubic(std::max(40.0, 4.0 * count + 20.0));
    return frame;
}

/// Open-shell chains have distinguishable ends along the dipole axis.
inline ATV::cpu::Frame aligned(int waters)
{
    using namespace ATV;
    auto frame = make(waters);
    // Align the chain with the molecular dipoles to distinguish its ends.
    for (int i = 0; i < 3 * waters; ++i)
    {
        frame.span(kAtom_z)[i] += frame.span(kAtom_x)[i];
        frame.span(kAtom_x)[i] = 0;
    }
    return frame;
}

/// Throws unless the result is finite, canonical and E_os + E_ss = E_corr.
inline void require(const Result& r)
{
    if (!std::isfinite(r.e_tot) || !std::isfinite(r.e_corr) || !std::isfinite(r.e_corr_os) ||
        !std::isfinite(r.e_corr_ss) || r.ri || r.frozen != 0 || std::abs(r.e_corr - r.e_corr_os - r.e_corr_ss) > 1e-10)
        throw std::runtime_error("invalid or inconsistent canonical MP2 result");
}

/// Conservative in-core workspace estimate [bytes] (AO ERIs and
/// transformations, matrices, library slack); a plan, not a measurement.
inline double planned_bytes(int nao)
{
    const double n = nao;
    return 6 * n * n * n * n * 8 + 128 * n * n * 8 + 64.0 * 1024 * 1024;
}

/// E_tot, E_corr, E_os and E_ss against the PySCF pin of "waters", when
/// one exists.
inline void check_pins(Session& s, const Result& r, int waters)
{
    for (const auto& p : pyscf_pins::kMp2)
    {
        if (p.waters != waters)
            continue;
        const std::string src = std::string(pyscf_pins::kVersion) + " RHF/MP2 STO-3G water chain, SCF 1e-12";
        s.check_oracle("pyscf_e_tot", r.e_tot, p.e_tot, kEnergyTolHa, 0.0, "Ha", src);
        s.check_oracle("pyscf_e_corr", r.e_corr, p.e_corr, kEnergyTolHa, 0.0, "Ha", src);
        s.check_oracle("pyscf_e_os", r.e_corr_os, p.e_os, kEnergyTolHa, 0.0, "Ha", src);
        s.check_oracle("pyscf_e_ss", r.e_corr_ss, p.e_ss, kEnergyTolHa, 0.0, "Ha", src);
    }
}

/// The variant: "cold" (a fresh method instance per sample, its first
/// call) or "warm" (one instance, called again).
inline bool cold(std::string_view variant) { return variant == "cold"; }

} // namespace atv_perf::water_chain
