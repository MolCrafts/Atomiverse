/// @file src/cpu/semiempirical/dftb2_dispersion.cpp
/// @brief Additive D3(BJ) and D4(BJ) dispersion of DFTB2.
#include "dftb2_dispersion.h"
#include "dftb2_workspace.h"

#include "../scf/internal/d4_neighbors.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/gpw/internal/dftd3.h"
#include "atomiverse/cpu/neighbor/frame_pairs.h"
#include "atomiverse/cpu/scf/internal/fixed_charge_dispersion.h"

namespace ATV::cpu::semiempirical
{

void DFTB2::set_dispersion(std::optional<Dispersion> correction)
{
    if (auto* params = correction ? std::get_if<DftbD4>(&*correction) : nullptr)
    {
        if (range_separation_)
            throw std::invalid_argument("LC-DFTB has no OB2 D4 fit");
        if (boundary_ != DftbBoundary::cluster)
            throw std::invalid_argument("DFTB2: molecular D4 requires boundary=cluster");
        if (imported_set() && (!params->s8 || !params->a1 || !params->a2))
            throw std::invalid_argument("DFTB2: supply s8, a1 and a2 for D4 with imported SKF tables");
        // DFTB-D4(BJ), DOI 10.1063/1.5143190. The ATM and pair-only fits differ.
        struct Fit
        {
            double s8, a1, a2;
        };
        constexpr Fit mio[]{{1.1948145, 0.6074567, 4.9336133}, {1.2916225, 0.5965326, 4.8778602}};
        constexpr Fit three_ob[]{{0.4727337, 0.5467502, 4.4955068}, {0.6635015, 0.5523240, 4.3537076}};
        const auto& fit = (sk_set_ == DftbSkSet::MioSketch ? mio : three_ob)[params->three_body];
        params->s8 = params->s8.value_or(fit.s8);
        params->a1 = params->a1.value_or(fit.a1);
        params->a2 = params->a2.value_or(fit.a2);
        for (double value : {params->s6, *params->s8, *params->a1, *params->a2})
        {
            if (!std::isfinite(value))
                throw std::invalid_argument("DFTB2: the D4 damping parameters must be finite");
        }
    }
    else if (const auto* d3 = correction ? std::get_if<DftbD3>(&*correction) : nullptr)
    {
        if (!(d3->cutoff > 0.0) || !std::isfinite(d3->cutoff))
            throw std::invalid_argument("DFTB2: the D3 cutoff must be finite and > 0");
        for (double value : {d3->s6, d3->s8, d3->a1, d3->a2})
        {
            if (!std::isfinite(value))
                throw std::invalid_argument("DFTB2: the D3 damping parameters must be finite");
        }
        if (d3->periodic && range_separation_)
            throw std::invalid_argument("LC-DFTB requires molecular dispersion");
        if (d3->periodic && onsite_)
            throw std::invalid_argument("DFTB2: on-site correction needs cluster D3");
        if (d3->periodic && electronic_temperature_ > 0)
            throw std::invalid_argument("DFTB2: a positive electronic_temperature needs cluster D3");
    }
    dispersion_ = correction;
    invalidate_results();
    workspace_->dispersion_params = nullptr;
}

// The SCC and D3 derivatives vary both off-diagonal strain entries
// together. Convert to tensor shear before adding the molecular D4 virial.
double DFTB2::Workspace::finish_dispersion(Frame& f, bool want_forces, bool want_stress, const LaunchContext* context)
{
    double energy = 0.;
    if (const auto* params = owner->d3())
        energy = add_d3(f, *params, want_forces, want_stress, context);
    auto& stress = owner->last_stress_;
    if (want_stress)
    {
        for (std::size_t v = 3; v < stress.size(); ++v)
            stress[v] *= 0.5;
    }
    if (owner->d4())
    {
        energy = internal::dftb2::add_d4(*owner, f, context, want_forces ? &force : nullptr,
                                         want_stress ? &stress : nullptr);
    }
    return energy;
}

double internal::dftb2::add_d4(const DFTB2& method, const Frame& f, const LaunchContext* mounted,
                               std::array<std::vector<AccReal>, 3>* forces, std::array<double, 6>* stress)
{
    const auto& correction = method.dispersion();
    if (!correction)
        throw std::logic_error("DFTB2: select D4 before evaluating molecular dispersion");
    const auto& d4 = std::get<DftbD4>(*correction);
    if (!d4.s8 || !d4.a1 || !d4.a2)
        throw std::logic_error("DFTB2: missing D4 damping coefficients");
    const int n = f.nlocal();
    const auto* species = f.span(kAtom_atomic_number).data();
    const std::vector<int> numbers(species, species + n);
    std::vector<std::array<double, 3>> positions(n);
    std::optional<Frame> molecule;
    std::optional<FramePairs> snapshot;
    if (!mounted)
        molecule.emplace(n); // No periodic copies, even in a wrapping box.
    double reach = 0.;
    const std::array keys{kAtom_x, kAtom_y, kAtom_z};
    for (int d = 0; d < 3; ++d)
    {
        const auto* x = f.span(keys[d]).data();
        for (int i = 0; i < n; ++i)
            positions[i][d] = (static_cast<double>(x[i]) - x[0]) * units::kAngstromInBohr;
        if (molecule && n > 0)
        {
            std::copy_n(x, n, molecule->span(keys[d]).data());
            const auto [lo, hi] = std::minmax_element(x, x + n);
            reach = std::hypot(reach, static_cast<double>(*hi) - *lo);
        }
    }
    const PairList* list = mounted ? mounted->runtime.md.full_pair_list : nullptr;
    if (molecule)
    {
        auto& pairs = snapshot.emplace(*molecule, reach + 1., NeighborListMode::Full);
        list = pairs.context().runtime.md.full_pair_list;
    }
    if (!list)
        throw std::runtime_error("DFTB2 D4 requires a full NeighborList spanning the molecule");

    scf::internal::D4Parameters damping;
    damping.set_damping(d4.s6, *d4.s8, *d4.a1, *d4.a2);
    damping.set_charge(method.charge());
    damping.set_three_body(d4.three_body ? 1. : 0.);
    const auto result = scf::internal::molecular_d4(numbers, positions, *list, damping);
    if (forces)
    {
        for (int i = 0; i < n; ++i)
        {
            for (int d = 0; d < 3; ++d)
                (*forces)[d][i] += result.forces[i][d] * units::kHartreeInEv * units::kAngstromInBohr;
        }
    }
    if (stress)
    {
        const double volume = f.box.volume();
        if (!(volume > 0.))
            throw std::runtime_error("DFTB2 D4: non-positive box volume for stress");
        std::array<double, 6> virial{};
        for (int i = 0; i < n; ++i)
            scf::internal::add_dyad(virial, result.forces[i], positions[i]);
        for (std::size_t k = 0; k < virial.size(); ++k)
            (*stress)[k] += virial[k] * units::kHartreeInEv / volume;
    }
    return result.energy * units::kHartreeInEv;
}

/// Grimme D3(BJ), which depends on the geometry alone. Adds its forces and
/// stress to the results.
/// @return Energy [eV].
double DFTB2::Workspace::add_d3(Frame& f, const DftbD3& d3, bool want_forces, bool want_stress,
                                const LaunchContext* image_ctx)
{
    // Also below a lattice Hamiltonian: without its own lattice sum D3 needs the molecule whole.
    std::optional<cpu::internal::OpenPositions> open;
    if (!d3.periodic)
        open.emplace(f);
    const int n_at = f.nlocal();
    const int* type = f.span(kAtom_atomic_number).data();
    for (int i = 0; i < n_at; ++i)
    {
        if (type[i] != 1 && type[i] != 6 && type[i] != 7 && type[i] != 8)
            throw std::runtime_error("DFTB2 D3: unsupported element Z=" + std::to_string(type[i]));
    }
    const StorageReal* x = f.span(kAtom_x);
    const StorageReal* y = f.span(kAtom_y);
    const StorageReal* z = f.span(kAtom_z);

    if (!dispersion_params)
        prepare_dispersion(f);
    const double cutoff = d3.cutoff * units::kAngstromInBohr;
    const bool gradients = want_forces || want_stress;
    gpw::D3Result cluster;
    const gpw::D3Result* output = nullptr;
    if (d3.periodic)
    {
        output = &periodic_d3.evaluate(*image_ctx, {type, static_cast<std::size_t>(n_at)}, *dispersion_params, cutoff,
                                       d3.s6, d3.s8, d3.a1, d3.a2, d3.three_body ? &atm : nullptr, gradients);
    }
    else
    {
        const std::vector<int> elements(type, type + n_at);
        std::vector<std::array<double, 3>> pos(n_at);
        for (int i = 0; i < n_at; ++i)
            pos[i] = {x[i] * units::kAngstromInBohr, y[i] * units::kAngstromInBohr, z[i] * units::kAngstromInBohr};
        const double cell[3]{};
        cluster = gpw::dftd3_pbe_bj(elements, pos, cell, false, *dispersion_params, cutoff, d3.s6, d3.s8, d3.a1, d3.a2,
                                    false, d3.three_body, &atm, !gradients);
        output = &cluster;
    }
    const auto& res = *output;
    if (want_forces)
    {
        const double scale = units::kHartreeInEv * units::kAngstromInBohr;
        for (int i = 0; i < n_at; ++i)
        {
            for (int a = 0; a < 3; ++a)
                force[a][i] += static_cast<AccReal>(res.forces[i][a] * scale);
        }
    }

    if (want_stress)
    {
        auto& stress = owner->last_stress_;
        const double vol = f.box.volume();
        if (!(vol > 0.0))
            throw std::runtime_error("DFTB2 D3: non-positive box volume for stress");
        // Analytic pair virial from D3 (image-aware when periodic). W [Ha]
        // from Bohr·(Ha/Bohr); σ [eV/Å³] = W·(Ha→eV) / V_Å³.
        const double w2e = units::kHartreeInEv / vol;
        for (std::size_t v = 0; v < stress.size(); ++v)
            stress[v] += res.virial[v] * w2e;
    }
    return res.energy * units::kHartreeInEv;
}

} // namespace ATV::cpu::semiempirical
