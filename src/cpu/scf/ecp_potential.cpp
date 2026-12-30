/// @file src/cpu/scf/ecp_potential.cpp
/// @brief EcpPotential lookup constructor over the in-tree ECP tables.

#include "atomiverse/cpu/scf/ecp_potential.h"

#include <stdexcept>
#include <string>

#include "atomiverse/cpu/scf/basis_data/ecp_def2.h"
#include "atomiverse/cpu/scf/basis_data/ecp_def2_mtzvp.h"

namespace ATV::cpu::scf
{

namespace
{

/// IUPAC symbols indexed by Z, covering the basis_data tables (Z <= 103).
constexpr const char* kSymbols[] = {
    "X",  "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na", "Mg", "Al", "Si", "P",  "S",  "Cl",
    "Ar", "K",  "Ca", "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br",
    "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I",
    "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac",
    "Th", "Pa", "U",  "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr"};
constexpr int kMaxSymbolZ = sizeof(kSymbols) / sizeof(kSymbols[0]) - 1;

} // namespace

std::string EcpPotential::element_symbol(int Z)
{
    if (Z < 1 || Z > kMaxSymbolZ)
    {
        throw std::runtime_error("EcpPotential::element_symbol: unsupported atomic number Z=" + std::to_string(Z) +
                                 " (table covers Z=1.." + std::to_string(kMaxSymbolZ) + ")");
    }
    return kSymbols[Z];
}

const std::vector<basis_data::AtomEcp>& EcpPotential::family_table(std::string_view name)
{
    if (name == "def2-ECP")
        return basis_data::ecp_def2();
    if (name == "def2-ECP+Stuttgart-RSC")
        return basis_data::ecp_def2_mtzvp();
    throw std::runtime_error("EcpPotential: unknown ECP family '" + std::string(name) +
                             "'. Supported: def2-ECP, def2-ECP+Stuttgart-RSC");
}

EcpPotential::EcpPotential(molrs::Element owner, std::string_view family) : element(owner), name(family)
{
    const auto& table = family_table(name);
    const int z = static_cast<int>(element);
    if (z >= 1 && z < static_cast<int>(table.size()) && !table[static_cast<std::size_t>(z)].channels.empty())
    {
        const auto& row = table[static_cast<std::size_t>(z)];
        n_core = row.n_core;
        channels = row.channels;
        return;
    }
    std::string supported;
    for (int Z = 1; Z < static_cast<int>(table.size()); ++Z)
    {
        if (!table[static_cast<std::size_t>(Z)].channels.empty())
            supported += " " + element_symbol(Z);
    }
    throw std::runtime_error("EcpPotential: no in-tree '" + std::string(name) + "' entry for Z=" + std::to_string(z) +
                             ". Supported:" + supported);
}

} // namespace ATV::cpu::scf
