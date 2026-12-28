/// @file src/cpu/semiempirical/nddo_system.cpp
/// @brief NDDO system indexing and population helpers.

#include "atomiverse/cpu/semiempirical/internal/nddo_system.h"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/semiempirical/am1_parameters.h"
#include "atomiverse/semiempirical/nddo_parameters.h"
#include "atomiverse/semiempirical/rm1_parameters.h"

namespace ATV {
namespace cpu {
namespace semiempirical {

int am1_orbital_count(int z) noexcept {
    const auto* p = ATV::semiempirical::am1_parameter(z);
    return p == nullptr ? 0 : p->n_orbitals;
}

double am1_core_charge(int z) noexcept {
    const auto* p = ATV::semiempirical::am1_parameter(z);
    return p == nullptr ? 0.0 : p->core_charge;
}

namespace {
// Dipole and quadrupole screening roots at 27.21 eV/Hartree (same five secant
// updates as tests/semiempirical/calpar_helpers.h).
const ATV::semiempirical::AM1Parameter& sto6g_parameter(int z) {
    static const auto table = [] {
        std::array<ATV::semiempirical::AM1Parameter, 9> rows{};
        auto set = [&](int number, double ad, double aq) {
            auto& p = rows[number];
            p = *ATV::semiempirical::am1_parameter(number);
            p.sto6g = true;
            p.am = p.gss / p.hartree_ev();
            p.ad = ad;
            p.aq = aq;
        };
        set(1, 0.47217934582873944, 0.47217934582873944);
        set(6, 0.6082945723474816, 0.6423492363023406);
        set(7, 0.7820839642237007, 0.7883497899618732);
        set(8, 0.9961066340133592, 0.9065222677054328);
        return rows;
    }();
    if (z < 0 || z >= static_cast<int>(table.size()) || !table[z].sto6g)
        throw std::invalid_argument("AM1 with STO-6G overlaps supports H, C, "
                                    "N and O only");
    return table[z];
}
} // namespace

NDDOSystem::NDDOSystem(const cpu::Frame& frame, int charge_in, int multiplicity,
                       ATV::semiempirical::SemiEmpiricalMethod method_in,
                       bool sto6g) {
    if (multiplicity < 1) {
        throw std::runtime_error("NDDO multiplicity must be positive");
    }

    const char* method_name = ATV::semiempirical::nddo_method_name(method_in);

    charge = charge_in;
    method = method_in;
    atoms.reserve(static_cast<std::size_t>(frame.nlocal()));

    int next_ao = 0;
    double electron_count = -static_cast<double>(charge_in);
    const int* __restrict sp_type = frame.span(kAtom_atomic_number);
    for (int i = 0; i < frame.nlocal(); ++i) {
        const int z = sp_type[i];
        const auto* p = sto6g
                            ? &sto6g_parameter(z)
                            : ATV::semiempirical::nddo_parameter(method_in, z);
        if (p == nullptr) {
            throw std::runtime_error(
                std::string(method_name)
                + " parameters unavailable for atomic number "
                + std::to_string(z));
        }
        if (p->n_orbitals <= 0 || p->core_charge == 0.0) {
            throw std::runtime_error(
                std::string(method_name)
                + " orbital/core data unavailable for atomic number "
                + std::to_string(z));
        }
        NDDOAtom atom;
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
    if (electrons <= 0 || electrons > 2LL * n_orbitals
        || electrons > std::numeric_limits<int>::max()) {
        throw std::runtime_error(
            "NDDO electron count is outside the AO capacity");
    }

    n_electrons = static_cast<int>(electrons);
    constexpr auto capacity = "NDDO spin electron count is outside AO capacity";
    n_alpha =
        ATV::semiempirical::internal::nddo_alpha_count<std::runtime_error>(
            electrons, multiplicity - 1, n_orbitals, capacity,
            "NDDO multiplicity is inconsistent with the electron count",
            capacity);
    n_beta = n_electrons - n_alpha;
}

void atomic_charges_from_packed_density(
    const NDDOSystem& system, const std::vector<double>& packed_density,
    std::span<double> charges) {
    const std::size_t expected =
        static_cast<std::size_t>(system.n_orbitals)
        * static_cast<std::size_t>(system.n_orbitals + 1) / 2u;
    if (packed_density.size() != expected) {
        throw std::runtime_error(
            "packed density size does not match NDDOSystem");
    }

    if (charges.size() != system.atoms.size())
        throw std::invalid_argument("charge count does not match NDDOSystem");
    for (std::size_t a = 0; a < system.atoms.size(); ++a) {
        const auto& atom = system.atoms[a];
        double q = 0.0;
        for (int ao = atom.first_ao; ao <= atom.last_ao; ++ao) {
            q += packed_density[packed_index(ao, ao)];
        }
        charges[a] = atom.core_charge - q;
    }
}

std::vector<double> initial_diagonal_density_guess(const NDDOSystem& system) {
    std::vector<double> diag(static_cast<std::size_t>(system.n_orbitals), 0.0);
    const double yy = static_cast<double>(system.charge)
                      / (static_cast<double>(system.n_orbitals) + 1.0e-10);
    for (const auto& atom : system.atoms) {
        if (atom.n_orbitals == 1) {
            diag[static_cast<std::size_t>(atom.first_ao)] =
                atom.core_charge - yy;
        } else if (atom.n_orbitals == 4) {
            const double w = atom.core_charge * 0.25 - yy;
            for (int ao = atom.first_ao; ao <= atom.last_ao; ++ao) {
                diag[static_cast<std::size_t>(ao)] = w;
            }
        } else if (atom.n_orbitals == 9) {
            const double w = atom.core_charge * 0.25 - yy;
            for (int ao = atom.first_ao; ao < atom.first_ao + 4; ++ao) {
                diag[static_cast<std::size_t>(ao)] = w;
            }
            for (int ao = atom.first_ao + 4; ao <= atom.last_ao; ++ao) {
                diag[static_cast<std::size_t>(ao)] = -yy;
            }
        }
    }
    return diag;
}

} // namespace semiempirical
} // namespace cpu
} // namespace ATV
