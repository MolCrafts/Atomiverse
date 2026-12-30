/// @file cpu/gpw/internal/geometry_dispersion.cpp
/// @brief One dispatch over the pairwise and many-body dispersion models.

#include "atomiverse/cpu/gpw/internal/geometry_dispersion.h"

#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include "atomiverse/cpu/gpw/internal/hirshfeld_volumes.h"
#include "atomiverse/cpu/gpw/internal/mbd_dispersion.h"
#include "atomiverse/cpu/gpw/internal/ts_dispersion.h"
#include "atomiverse/cpu/gpw/internal/xdm_dispersion.h"
#include "atomiverse/cpu/scf/dftd4.h"

namespace ATV::cpu::gpw::internal
{

namespace
{

/// Pair cutoff of TS and XDM [Bohr].
constexpr double kPairCutoffBohr = 50.0 * units::kAngstromInBohr;

/// Atoms as the dispersion kernels read them.
struct Sites
{
    std::vector<int> z;
    std::vector<std::array<double, 3>> pos; ///< [Bohr].

    explicit Sites(const std::vector<GpwAtom>& atoms)
    {
        z.reserve(atoms.size());
        pos.reserve(atoms.size());
        for (const auto& atom : atoms)
        {
            z.push_back(atom.z);
            pos.push_back({atom.pos[0], atom.pos[1], atom.pos[2]});
        }
    }
};

template <class... Fs>
struct Overloaded : Fs...
{
    using Fs::operator()...;
};

D3Result d3_pbe(const Sites& sites, const std::array<double, 3>& cell, bool periodic, const ATV::gpw::D3& model)
{
    for (const int z : sites.z)
    {
        if (!dispersion::D3Params::supports_element(z))
            throw std::invalid_argument("GPW D3: element Z=" + std::to_string(z) + " has no D3 parameters");
    }
    if (model.damping == ATV::pw::D3Damping::zero)
    {
        return dftd3_pbe(sites.z, sites.pos, cell.data(), periodic, dispersion::D3Params{}, model.cutoff_bohr,
                         model.three_body);
    }
    return dftd3_pbe_bj(sites.z, sites.pos, cell.data(), periodic, dispersion::D3Params{}, model.cutoff_bohr,
                        /*s6=*/1.0, /*s8=*/0.7875, /*a1=*/0.4289, /*a2=*/4.4407, /*tanh_cn=*/true, model.three_body);
}

/// Evaluate `dftd4` or `dftd4_energy` with the PBE parameters.
template <class Kernel>
auto d4_pbe(Kernel kernel, const Sites& sites, const std::array<double, 3>& cell, bool periodic,
            const ATV::gpw::D4& model)
{
    return kernel(sites.z, sites.pos, cell.data(), periodic, /*s6=*/1.0, /*s8=*/0.95948085, /*a1=*/0.38574991,
                  /*a2=*/4.80688534, /*ga=*/3.0, /*gc=*/2.0, /*wf=*/6.0, /*charge=*/0.0, /*cn_cut=*/30.0,
                  /*disp2_cut=*/60.0, /*s9=*/model.three_body ? 1.0 : 0.0,
                  /*disp3_cut=*/40.0);
}

/// Evaluate `mbd_rsscs_pbe` or `mbd_rsscs_energy` with the PBE parameters.
template <class Kernel, class... Outputs>
auto mbd_pbe(Kernel kernel, const Sites& sites, const std::array<double, 3>& cell, const ATV::gpw::MBD& model,
             const std::vector<double>& volume_ratios, Outputs... outputs)
{
    return kernel(sites.z, sites.pos, cell.data(), /*periodic=*/model.k_mesh.has_value(), /*beta=*/0.83,
                  /*a_fermi=*/6.0, volume_ratios, model.k_mesh ? model.k_mesh->data() : nullptr, outputs...);
}

TsResult ts_pair(const Sites& sites, const std::array<double, 3>& cell, bool periodic,
                 const std::vector<double>& volume_ratios)
{
    return ts_pbe(sites.z, sites.pos, cell.data(), periodic, kPairCutoffBohr, /*s_r=*/0.94, /*d_fermi=*/20.0,
                  volume_ratios);
}

} // namespace

std::optional<ATV::gpw::NonlocalCorrelation> nonlocal_correlation(const ATV::gpw::Dispersion& dispersion)
{
    const auto* functional = std::get_if<ATV::gpw::NonlocalCorrelation>(&dispersion);
    return functional != nullptr ? std::optional(*functional) : std::nullopt;
}

bool needs_volumes(const ATV::gpw::Dispersion& dispersion)
{
    const auto* ts = std::get_if<ATV::gpw::TS>(&dispersion);
    const auto* mbd = std::get_if<ATV::gpw::MBD>(&dispersion);
    return ATV::gpw::xdm_references(dispersion) != nullptr || (ts != nullptr && ts->hirshfeld) ||
           (mbd != nullptr && mbd->hirshfeld);
}

void require_fixed_volumes(const ATV::gpw::Dispersion& dispersion)
{
    if (ATV::gpw::xdm_references(dispersion))
        throw std::invalid_argument("Density-derived XDM provides energy only, without forces or stress");
    if (needs_volumes(dispersion))
    {
        throw std::invalid_argument("GPW: Hirshfeld-scaled TS and MBD give an energy only. Turn hirshfeld off for "
                                    "forces and stress");
    }
}

double geometry_dispersion_energy(const std::vector<GpwAtom>& atoms, const std::array<double, 3>& cell, bool periodic,
                                  const ATV::gpw::Dispersion& dispersion, const std::vector<double>& volume_ratios)
{
    if (ATV::gpw::xdm_references(dispersion))
        throw std::invalid_argument("Density-derived XDM requires occupied orbitals");
    const Sites sites(atoms);
    return std::visit(
        Overloaded{
            [&](const ATV::gpw::D3& model) { return d3_pbe(sites, cell, periodic, model).energy; },
            [&](const ATV::gpw::D4& model) { return d4_pbe(cpu::scf::dftd4_energy, sites, cell, periodic, model); },
            [&](const ATV::gpw::TS&) { return ts_pair(sites, cell, periodic, volume_ratios).energy; },
            [&](const ATV::gpw::XDM&) {
                return xdm_pbe(sites.z, sites.pos, cell.data(), periodic, kPairCutoffBohr).energy;
            },
            [&](const ATV::gpw::MBD& model) {
                return mbd_pbe(mbd_rsscs_energy, sites, cell, model, volume_ratios, /*screened_alpha=*/nullptr,
                               /*derivatives=*/nullptr);
            },
            [](const auto&) { return 0.0; }},
        dispersion);
}

void add_geometry_dispersion_forces(const std::vector<GpwAtom>& atoms, const std::array<double, 3>& cell, bool periodic,
                                    const ATV::gpw::Dispersion& dispersion, std::span<std::array<double, 3>> forces)
{
    const Sites sites(atoms);
    const auto add = [&](const auto& result) {
        for (std::size_t i = 0; i < forces.size(); ++i)
        {
            for (std::size_t k = 0; k < 3; ++k)
                forces[i][k] += result.forces[i][k];
        }
    };
    std::visit(
        Overloaded{
            [&](const ATV::gpw::D3& model) { add(d3_pbe(sites, cell, periodic, model)); },
            [&](const ATV::gpw::D4& model) { add(d4_pbe(cpu::scf::dftd4, sites, cell, periodic, model)); },
            [&](const ATV::gpw::TS&) { add(ts_pair(sites, cell, periodic, {})); },
            [&](const ATV::gpw::XDM&) { add(xdm_pbe(sites.z, sites.pos, cell.data(), periodic, kPairCutoffBohr)); },
            [&](const ATV::gpw::MBD& model) { add(mbd_pbe(mbd_rsscs_pbe, sites, cell, model, {})); },
            [](const auto&) {}},
        dispersion);
}

double hirshfeld_dispersion_energy(const UniformGrid& grid, const std::vector<double>& rho,
                                   const std::vector<GpwAtom>& atoms, bool periodic,
                                   const ATV::gpw::Dispersion& dispersion, std::vector<double>& volume_ratios)
{
    const Sites sites(atoms);
    volume_ratios = hirshfeld_volume_ratios(grid, rho, sites.z, sites.pos, periodic);
    return geometry_dispersion_energy(atoms, {grid.L[0], grid.L[1], grid.L[2]}, periodic, dispersion, volume_ratios);
}

} // namespace ATV::cpu::gpw::internal
