/// @file src/cpu/semiempirical/nddo_system.cpp
/// @brief NDDO system indexing and population helpers.

#include "atomiverse/cpu/semiempirical/internal/nddo_system.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/semiempirical/am1_parameters.h"
#include "atomiverse/semiempirical/nddo_parameters.h"
#include "atomiverse/semiempirical/rm1_parameters.h"
#include "dftb2_molecular_rows.h"
#include "dftb_molecular_rows.h"

namespace ATV::cpu::semiempirical
{

namespace
{
// Dipole and quadrupole screening roots at 27.21 eV/Hartree (same five secant
// updates as tests/semiempirical/calpar_helpers.h).
const ATV::semiempirical::AM1Parameter& sto6g_parameter(ATV::semiempirical::SemiEmpiricalMethod method, int z)
{
    using Method = ATV::semiempirical::SemiEmpiricalMethod;
    using Table = std::array<ATV::semiempirical::AM1Parameter, 9>;
    const auto table = [](Method family, std::array<double, 3> ad, std::array<double, 3> aq) {
        Table rows{};
        for (int number : {1, 6, 7, 8})
        {
            auto& p = rows[number];
            p = *ATV::semiempirical::nddo_parameter(family, number);
            p.sto6g = true;
            p.am = p.gss / p.hartree_ev();
            p.ad = number == 1 ? p.am : ad[number - 6];
            p.aq = number == 1 ? p.am : aq[number - 6];
        }
        return rows;
    };
    // Each triple follows C, N, O. Hydrogen has only a monopole.
    static const auto am1 = table(Method::AM1, {0.6082945723474816, 0.7820839642237007, 0.9961066340133592},
                                  {0.6423492363023406, 0.7883497899618732, 0.9065222677054328});
    static const auto mndo = table(Method::MNDO, {0.6149473573551394, 0.784364276578532, 0.959256196144364},
                                   {0.6685897363931931, 0.8126444922096601, 0.9495933788825103});
    static const auto pm3 = table(Method::PM3, {0.5885862437951824, 0.5030994880884644, 0.5299630472231104},
                                  {0.7647666564220513, 0.7364933436460739, 0.8179629732706429});
    if (z != 1 && z != 6 && z != 7 && z != 8)
        throw std::invalid_argument("STO-6G overlaps support H, C, N and O only");
    switch (method)
    {
    case Method::AM1:
        return am1[z];
    case Method::MNDO:
        return mndo[z];
    case Method::PM3:
        return pm3[z];
    default:
        throw std::invalid_argument("STO-6G overlaps require AM1, MNDO or PM3");
    }
}
} // namespace

void NddoNeighbors::register_single_point(Evaluate& pass, Frame& frame)
{
    const cpu::internal::OpenPositions open(frame);
    const auto scale = units::for_frame(pass.units(), frame).length_from_angstrom;
    const double reach = internal::MolecularRows::molecular_reach(frame, scale(.01));
    NeighborList<> list(reach, 0.);
    list.forbid_row_reordering();
    pass.set_neighbor(std::move(list));
}

void NddoNeighbors::prepare(const Frame& frame, const LaunchContext* mounted)
{
    const auto n = static_cast<std::size_t>(frame.nlocal());
    if (mounted && mounted->frame.nlocal() != frame.nlocal())
        throw std::runtime_error("NDDO requires the NeighborList of the current molecule");
    // For a mounted method molecular_partners resolves images directly
    // from the parent's rows, including on a converted electronic Frame.
    const internal::MolecularRows rows(mounted == nullptr, frame, mounted);
    partners_.resize(n * (n - 1));
    seen_.resize(n);
    internal::dftb2::molecular_partners(*rows.context(), partners_, seen_, "NDDO");

    // Compact in place. Each complete row contains i lower partners.
    // Canonical order keeps the packed cache and floating-point sums stable.
    std::size_t next = 0;
    for (std::size_t i = 1; i < n; ++i)
    {
        const auto start = next;
        for (const int j : std::span(partners_).subspan(i * (n - 1), n - 1))
        {
            if (static_cast<std::size_t>(j) < i)
                partners_[next++] = j;
        }
        auto row = std::span(partners_).subspan(start, i);
        if (!std::ranges::is_sorted(row))
            std::ranges::sort(row);
    }
    partners_.resize(next);
    if (!mounted)
        return;

    // Entries in the skin (or closer periodic copies) do not extend
    // the provider's promised coverage of the continuous molecule.
    const auto& runtime = mounted->runtime;
    const auto* parent = runtime.exec.inherited_units;
    const auto scale = (parent ? *parent : runtime.units).length_from_angstrom;
    const double cutoff = runtime.md.full_pair_list->cutoff;
    if (!std::isfinite(cutoff) || cutoff <= 0.)
        throw std::runtime_error("NDDO requires a finite positive NeighborList cutoff");
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    for (std::size_t i = 1; i < n; ++i)
    {
        for (const int j : lower(i))
        {
            const double dx = scale(static_cast<double>(x[i]) - x[j]);
            const double dy = scale(static_cast<double>(y[i]) - y[j]);
            const double dz = scale(static_cast<double>(z[i]) - z[j]);
            if (dx * dx + dy * dy + dz * dz > cutoff * cutoff)
                throw std::runtime_error("NDDO: increase the NeighborList cutoff to cover the unwrapped molecule");
        }
    }
}

NDDOSystem::NDDOSystem(const cpu::Frame& frame, int charge_in, int multiplicity,
                       ATV::semiempirical::SemiEmpiricalMethod method_in, bool sto6g, const LaunchContext* mounted)
{
    if (multiplicity < 1)
    {
        throw std::runtime_error("NDDO multiplicity must be positive");
    }

    const char* method_name = ATV::semiempirical::nddo_method_name(method_in);

    charge = charge_in;
    method = method_in;
    atoms.reserve(static_cast<std::size_t>(frame.nlocal()));

    int next_ao = 0;
    double electron_count = -static_cast<double>(charge_in);
    const auto tags = frame.span(kAtom_tag);
    const int* __restrict sp_type = frame.span(kAtom_atomic_number);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const int z = sp_type[i];
        const auto* p = sto6g && !ATV::semiempirical::internal::uses_pddg(method_in)
                            ? &sto6g_parameter(method_in, z)
                            : ATV::semiempirical::nddo_parameter(method_in, z);
        if (p == nullptr)
        {
            throw std::runtime_error(std::string(method_name) + " parameters unavailable for atomic number " +
                                     std::to_string(z));
        }
        if (p->n_orbitals <= 0 || p->core_charge == 0.0)
        {
            throw std::runtime_error(std::string(method_name) + " orbital/core data unavailable for atomic number " +
                                     std::to_string(z));
        }
        NDDOAtom atom;
        atom.tag = tags[i];
        atom.atomic_number = z;
        atom.first_ao = next_ao;
        atom.n_orbitals = p->n_orbitals;
        atom.last_ao = next_ao + p->n_orbitals - 1;
        atom.core_charge = p->core_charge;
        atom.params = p;
        atoms.push_back(atom);
        next_ao += p->n_orbitals;
        electron_count += p->core_charge;
    }

    n_orbitals = next_ao;
    const auto electrons = std::llround(electron_count);
    const bool ion = is_ionic_mndo_or_pm3(method, charge);
    constexpr auto capacity = "NDDO electron count is outside the AO capacity";
    if (electrons <= 0 || electrons > 2LL * n_orbitals || electrons > std::numeric_limits<int>::max())
    {
        if (ion)
            throw std::invalid_argument(capacity);
        throw std::runtime_error(capacity);
    }

    using ATV::semiempirical::internal::nddo_alpha_count;
    constexpr auto spin_capacity = "NDDO spin electron count is outside AO capacity";
    n_alpha =
        ion ? nddo_alpha_count<std::invalid_argument>(electrons, multiplicity - 1, n_orbitals, capacity,
                                                      "MNDO/PM3 singlets require an even electron count", capacity)
            : nddo_alpha_count<std::runtime_error>(electrons, multiplicity - 1, n_orbitals, spin_capacity,
                                                   "NDDO multiplicity is inconsistent with the electron count",
                                                   spin_capacity);
    n_electrons = static_cast<int>(electrons);
    n_beta = n_electrons - n_alpha;
    neighbors.prepare(frame, mounted);
}

void atomic_charges_from_packed_density(const NDDOSystem& system, const std::vector<double>& packed_density,
                                        std::span<double> charges)
{
    const std::size_t expected =
        static_cast<std::size_t>(system.n_orbitals) * static_cast<std::size_t>(system.n_orbitals + 1) / 2u;
    if (packed_density.size() != expected)
    {
        throw std::runtime_error("packed density size does not match NDDOSystem");
    }

    if (charges.size() != system.atoms.size())
        throw std::invalid_argument("charge count does not match NDDOSystem");
    for (std::size_t a = 0; a < system.atoms.size(); ++a)
    {
        const auto& atom = system.atoms[a];
        double q = 0.0;
        for (int ao = atom.first_ao; ao <= atom.last_ao; ++ao)
        {
            q += packed_density[packed_index(ao, ao)];
        }
        charges[a] = atom.core_charge - q;
    }
}

std::vector<double> initial_diagonal_density_guess(const NDDOSystem& system)
{
    std::vector<double> diag(static_cast<std::size_t>(system.n_orbitals), 0.0);
    const double yy = static_cast<double>(system.charge) / (static_cast<double>(system.n_orbitals) + 1.0e-10);
    for (const auto& atom : system.atoms)
    {
        if (atom.n_orbitals == 1)
        {
            diag[static_cast<std::size_t>(atom.first_ao)] = atom.core_charge - yy;
        }
        else if (atom.n_orbitals == 4)
        {
            const double w = atom.core_charge * 0.25 - yy;
            for (int ao = atom.first_ao; ao <= atom.last_ao; ++ao)
            {
                diag[static_cast<std::size_t>(ao)] = w;
            }
        }
        else if (atom.n_orbitals == 9)
        {
            const double w = atom.core_charge * 0.25 - yy;
            for (int ao = atom.first_ao; ao < atom.first_ao + 4; ++ao)
            {
                diag[static_cast<std::size_t>(ao)] = w;
            }
            for (int ao = atom.first_ao + 4; ao <= atom.last_ao; ++ao)
            {
                diag[static_cast<std::size_t>(ao)] = -yy;
            }
        }
    }
    return diag;
}

} // namespace ATV::cpu::semiempirical
