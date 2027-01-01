/// @file src/cpu/semiempirical/dftb2_workspace_dispersion.h
/// @brief Prepare D3 reference data and periodic and three-body buffers.
#pragma once

#include "dftb2_workspace_state.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "atomiverse/core/dispersion/dftd3_parameters.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu::semiempirical
{

inline void DFTB2::Workspace::prepare_dispersion(const Frame& frame)
{
    if (!owner->d3())
        return;
    const DftbD3 d3 = *owner->d3();
    // The compact table lacks C and N. Complete the ordered SK pairs once
    // from the full reference states.
    static const auto params = [] {
        dispersion::D3Params p;
        const auto& ref = gpw::d3_molecular_reference();
        for (int a : {1, 6, 7, 8})
        {
            p.rcov[a] = ref.rcov[a];
            p.r2r4[a] = ref.r2r4[a];
            for (int b : {1, 6, 7, 8})
            {
                auto& references = p.c6ab[a][b];
                references.clear();
                for (int i = 0; i < ref.reference_count[a]; ++i)
                {
                    for (int j = 0; j < ref.reference_count[b]; ++j)
                    {
                        references.push_back({ref.c6[a][b][7 * i + j], ref.reference_cn[a][i], ref.reference_cn[b][j]});
                    }
                }
            }
        }
        return p;
    }();
    double heights[3]{};
    if (d3.periodic)
    {
        const Box box = cell_in_angstrom(frame);
        for (int a = 0; a < 3; ++a)
        {
            heights[a] = box.face_height(a) * units::kAngstromInBohr;
            if (!box.periodic()[a] || !(heights[a] > 0) || !std::isfinite(heights[a]))
                throw std::invalid_argument("DFTB2 D3 requires a finite fully periodic cell");
        }
        periodic_d3.resize(frame.nlocal());
    }
    if (d3.three_body)
    {
        atm.resize(frame.nlocal(), d3.periodic ? heights : nullptr, std::min(40., d3.cutoff * units::kAngstromInBohr));
    }
    dispersion_params = &params;
}

} // namespace ATV::cpu::semiempirical
