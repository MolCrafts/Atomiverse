/// @file semiempirical/internal/am1_bcc_assignment.h
/// @brief Run one concrete AM1 method and correct its populations in graph order.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../cpu/io/molpy_meta.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/am1.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/molpy.hpp"
#include "rust/cxx.h"

namespace ATV::semiempirical::internal {

inline void configure_am1_bcc(cpu::semiempirical::AM1& method,
                              const std::string& correction) {
    if (method.multiplicity != 1)
        throw std::invalid_argument(
            "AM1BCCCharges requires singlet multiplicity");
    if (correction != "bcc" && correction != "abcg2")
        throw std::invalid_argument("unknown BCC correction '" + correction
                                    + "'; expected bcc or abcg2");
    // Near-neutral charges amplify small density errors. Keep invalid
    // controls visible to the solver's validation.
    if (std::isfinite(method.density_tol))
        method.density_tol = std::min(method.density_tol, 1.e-13);
}

template <class Method>
std::vector<double> assign_am1_bcc(Method& am1, std::string_view correction,
                                   const molrs::FrameRef& molecule,
                                   NDDOResult& last_result) {
    ::rust::Vec<double> x, y, z;
    ::rust::Vec<std::uint64_t> atomic_numbers, bond_i, bond_j;
    // The bridge writes atoms.charge. A cloned FrameRef aliases its source,
    // so give molrs an independent graph for species lookup and correction.
    auto graph = molrs::frame_new();
    try {
        x = molrs::frame_column_f64(molecule, "atoms", "x");
        y = molrs::frame_column_f64(molecule, "atoms", "y");
        z = molrs::frame_column_f64(molecule, "atoms", "z");
        try {
            atomic_numbers =
                molrs::frame_column_u64(molecule, "atoms", "atomic_number");
        } catch (const ::rust::Error&) {
            const auto symbols =
                molrs::frame_column_str(molecule, "atoms", "element");
            molrs::frame_set_column_str(*graph, "atoms", "element",
                                        {symbols.data(), symbols.size()});
            molrs::frame_fill_atomic_numbers(*graph);
            atomic_numbers =
                molrs::frame_column_u64(*graph, "atoms", "atomic_number");
        }
        // BCC corrections are looked up per bond: refuse a graph without
        // connectivity by name rather than as a missing frame key.
        if (!molrs::frame_has_block(molecule, "bonds"))
            throw std::invalid_argument(
                "AM1BCCCharges: the molecule has no bonds; BCC corrections "
                "are looked up per bond, so connectivity is required");
        bond_i = molrs::frame_column_u64(molecule, "bonds", "atomi");
        bond_j = molrs::frame_column_u64(molecule, "bonds", "atomj");
    } catch (const ::rust::Error& error) {
        throw std::invalid_argument(std::string("AM1BCCCharges: ")
                                    + error.what());
    }
    const std::size_t n = x.size();
    if (n == 0 || y.size() != n || z.size() != n || atomic_numbers.size() != n
        || bond_i.empty() || bond_j.size() != bond_i.size())
        throw std::invalid_argument(
            "AM1BCCCharges: molecule is missing coordinates or connectivity");
    if (n > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument(
            "AM1BCCCharges: molecule has too many atoms");
    cpu::Frame source_metadata(0);
    cpu::internal::decode_molpy_meta(molecule, source_metadata.meta);
    const auto source = units::PhysicalUnits::from_style(
        units::frame_profile(source_metadata),
        units::reduced_reference(source_metadata));
    const auto native = units::PhysicalUnits::from_style("electronic");
    const units::Conversion length(source.length(), native.length());
    const units::Conversion charge(native.charge(), source.charge());
    cpu::Frame work(static_cast<int>(n));
    units::annotate(work, "electronic");
    for (std::size_t i = 0; i < n; ++i) {
        if (atomic_numbers[i] > std::numeric_limits<int>::max())
            throw std::invalid_argument(
                "AM1BCCCharges: atomic number out of range");
        work.span(kAtom_atomic_number)[i] = static_cast<int>(atomic_numbers[i]);
        work.span(kAtom_x)[i] = static_cast<StorageReal>(length(x[i]));
        work.span(kAtom_y)[i] = static_cast<StorageReal>(length(y[i]));
        work.span(kAtom_z)[i] = static_cast<StorageReal>(length(z[i]));
    }
    // BccModel perceives its own bond orders from connectivity. Caller
    // force-field types and partial charges are not inputs to this step.
    molrs::frame_set_column_u64(*graph, "atoms", "atomic_number",
                                {atomic_numbers.data(), n});
    molrs::frame_set_column_u64(*graph, "bonds", "atomi",
                                {bond_i.data(), bond_i.size()});
    molrs::frame_set_column_u64(*graph, "bonds", "atomj",
                                {bond_j.data(), bond_j.size()});
    auto& populations = am1.calc_energy(std::as_const(work));
    const auto& base = populations.mulliken_charges;
    auto result =
        molrs::bcc_model_new({correction.data(), correction.size()})
            ->assign(*graph,
                     ::rust::Slice<const double>(base.data(), base.size()));
    if (result.size() != n)
        throw std::runtime_error(
            "AM1BCCCharges: BCC charge count differs from atom count");
    std::vector<double> output;
    output.reserve(result.size());
    for (const auto value : result)
        output.push_back(charge(value));
    // Publish only after correction succeeds, keeping borrowed results stable.
    last_result = std::move(populations);
    return output;
}

} // namespace ATV::semiempirical::internal
