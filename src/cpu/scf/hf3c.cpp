/// @file cpu/scf/hf3c.cpp
/// @brief Molecular HF-3c energy evaluation.
#include "atomiverse/cpu/scf/hf3c.h"

#include <cmath>
#include <stdexcept>
#include <utility>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/scf/internal/hf3c_corrections.h"
#include "atomiverse/cpu/units/frame.h"

namespace ATV::cpu::scf
{
HF3c::HF3c(int charge, std::optional<std::array<int, 2>> occupations, double tol, int max_iter)
    : reference_(occupations ? Reference(std::in_place_type<UHF>, BasisSet::MINIX, (*occupations)[0], (*occupations)[1],
                                         charge, tol, max_iter)
                             : Reference(std::in_place_type<RHF>, BasisSet::MINIX, charge, tol, max_iter))
{
}

int HF3c::charge() const
{
    return std::visit([](const auto& hf) { return hf.charge(); }, reference_);
}
double HF3c::tol() const
{
    return std::visit([](const auto& hf) { return hf.tol(); }, reference_);
}
int HF3c::max_iter() const
{
    return std::visit([](const auto& hf) { return hf.max_iter(); }, reference_);
}

std::optional<std::array<int, 2>> HF3c::occupations() const
{
    if (const auto* uhf = std::get_if<UHF>(&reference_))
        return std::array{uhf->n_alpha(), uhf->n_beta()};
    return std::nullopt;
}

HF3cResult HF3c::calc_energy(Frame& frame)
{
    if (units::needs_conversion(frame, "electronic"))
        return units::evaluate_in(frame, "electronic", [&](Frame& native) { return calc_energy(native); });
    if (frame.nlocal() == 0 || frame.nghost() != 0)
        throw std::invalid_argument("HF-3c requires one nonempty molecule without ghost rows");

    // The scratch pass can zero accumulators and sort atoms. Keep the caller's
    // row order, forces and energies intact, including on a failed SCF.
    Frame molecule(frame);
    const cpu::internal::OpenPositions open(molecule);
    molecule.box = Box{};
    units::annotate(molecule, "metal");
    for (const auto& key : {kAtom_x, kAtom_y, kAtom_z})
    {
        const auto column = molecule.span(key);
        for (int i = 0; i < molecule.nlocal(); ++i)
        {
            if (!std::isfinite(column[i]))
                throw std::invalid_argument("HF-3c requires finite coordinates");
        }
    }
    internal::HF3cCorrections corrections;
    Evaluate pass;
    pass.set_units("metal");
    pass.set_neighbor(NeighborList<>{corrections.neighbor_cutoff(), 0.01});
    pass.on(evaluate::Phase::evaluate).add_ref(corrections);
    pass.run(molecule);

    const auto hf = std::visit([&](auto& method) { return method.calc_energy(std::as_const(frame)); }, reference_);
    if (!hf.converged)
        throw std::runtime_error("HF-3c: HF/MINIX did not converge");
    const double total = hf.energy_ha + corrections.d3() + corrections.gcp() + corrections.srb();
    if (!std::isfinite(total))
        throw std::runtime_error("HF-3c: nonfinite total energy");
    frame.meta.get(kEnergy) = total * units::kHartreeInEv;
    frame.meta.get(kEnergyElectronic) = frame.meta.get(kEnergy);
    return {{total, hf.converged, hf.iterations}, hf.energy_ha, corrections.d3(), corrections.gcp(), corrections.srb()};
}
} // namespace ATV::cpu::scf
