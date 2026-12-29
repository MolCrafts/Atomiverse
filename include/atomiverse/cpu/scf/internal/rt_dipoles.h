#pragma once
#include "atomiverse/cpu/scf/internal/one_electron.h"
#include <array>
#include <span>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::scf::internal
{
// First moments about the origin in the working AO basis, before the
// backend-specific MO transformation or packing for device upload.
struct RTDipoles
{
    std::array<double, 3> nuclear{};
    std::array<xt::xtensor<double, 2>, 3> position;

    RTDipoles(std::span<const native::Atom> atoms, std::span<const native::Shell> shells,
              const xt::xtensor<double, 2>& c2s)
    {
        for (const auto& atom : atoms)
        {
            for (int a = 0; a < 3; ++a)
                nuclear[a] += atom.Z * atom.pos[a];
        }
        const double origin[3] = {};
        const MultipoleIntegrals moments(shells.data(), static_cast<int>(shells.size()), origin);
        for (int a = 0; a < 3; ++a)
        {
            const auto& r = moments.dipole(a);
            if (c2s.size())
            {
                const auto temp = xt::linalg::dot(r, c2s);
                position[a] = xt::linalg::dot(xt::transpose(c2s), temp);
            }
            else
            {
                position[a] = r;
            }
        }
    }
};
} // namespace ATV::cpu::scf::internal
