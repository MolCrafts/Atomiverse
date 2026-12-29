/// @file python/src/bindings/smearing_names.h
/// @brief The names Python spells the smearing kinds with, both directions.
#pragma once

#include <stdexcept>
#include <string>
#include <utility>

#include "atomiverse/electronic/smearing.h"

/// @brief Every smearing kind and its name.
inline constexpr std::pair<const char*, ATV::electronic::Smearing> kSmearingKinds[] = {
    {"none", ATV::electronic::Smearing::none},
    {"fermi_dirac", ATV::electronic::Smearing::fermi_dirac},
    {"methfessel_paxton", ATV::electronic::Smearing::methfessel_paxton},
    {"gaussian", ATV::electronic::Smearing::gaussian},
};

/// @brief Smearing name → `Smearing`.
/// @param name One of the names in `kSmearingKinds`.
/// @return The matching kind.
/// @throws std::invalid_argument (Python `ValueError`) on any other name,
///         listing the supported ones.
inline ATV::electronic::Smearing smearing_kind(const std::string& name)
{
    std::string supported;
    for (const auto& [key, kind] : kSmearingKinds)
    {
        if (name == key)
            return kind;
        supported += (supported.empty() ? "" : ", ") + std::string(key);
    }
    throw std::invalid_argument("unknown smearing '" + name + "'; supported: " + supported);
}

/// @brief `Smearing` → the name `smearing_kind` accepts for it.
/// @param kind A smearing kind.
/// @return Its name.
inline std::string smearing_kind_name(ATV::electronic::Smearing kind)
{
    for (const auto& [key, value] : kSmearingKinds)
    {
        if (kind == value)
            return key;
    }
    throw std::invalid_argument("a smearing kind has no Python name");
}
