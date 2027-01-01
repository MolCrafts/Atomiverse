/// @file cpu/semiempirical/gbsa.h
/// @brief Generalized Born and surface energy parameters.
#pragma once

#include <concepts>
#include <map>
#include <optional>
#include <string>
#include <string_view>

namespace ATV::cpu::semiempirical
{

/// @brief Generalized Born solvent and a solvent-accessible surface for a molecule.
struct GBSA
{
    /// @brief Relative permittivity, supplied explicitly or by a solvent fit.
    /// The first field accepts either input so GBSA remains an aggregate
    /// with the DFTB2 fields in their original order.
    class Dielectric
    {
      public:
        /// @param epsilon Relative permittivity for an explicit DFTB2 cavity.
        explicit(false) Dielectric(double epsilon) : value_(epsilon) {}

        /// @param name Fitted GFN2 solvent in the equal-volume standard state.
        /// @throws std::invalid_argument if the fit is unavailable.
        explicit(false) Dielectric(std::string_view name);
        template <std::convertible_to<std::string_view> Name>
        explicit(false) Dielectric(const Name& name) : Dielectric(std::string_view{name})
        {
        }

        /// @return Relative permittivity.
        // NOLINTNEXTLINE(cppcoreguidelines-explicit-constructor,misc-explicit-constructor): DFTB2 reads this field as a double
        operator double() const { return value_; }
        /// @return A mutable permittivity for arithmetic on an explicit cavity.
        // NOLINTNEXTLINE(cppcoreguidelines-explicit-constructor,misc-explicit-constructor): preserve arithmetic on numeric lvalues
        operator double&() & { return value_; }

      private:
        friend struct GBSA;
        double value_;
        std::optional<std::string_view> name_;
        double probe_ = 1.4;
        [[nodiscard]] std::map<int, double> intrinsic_radii() const;

        // The fit only supplies defaults during aggregate initialization.
        // Once the cavity has its own settings, a copied field is just a number.
        [[nodiscard]] std::optional<std::string> take_solvent()
        {
            std::optional<std::string> name{name_};
            *this = Dielectric{value_};
            return name;
        }
    };

    Dielectric dielectric = 0.;                                 ///< Relative permittivity or a fitted solvent name.
    std::map<int, double> radii = dielectric.intrinsic_radii(); ///< Intrinsic radii by atomic number [Å].
    double surface_tension = 0.;             ///< DFTB2 surface energy density [eV/Å²]. GFN2 uses element-specific fits.
    double probe_radius = dielectric.probe_; ///< Solvent probe radius [Å].
    double smoothing = dielectric.name_ ? .3 : 0.; ///< Surface half-width [Å]. Zero uses exact spherical patches.
    std::optional<std::string> solvent =
        dielectric.take_solvent(); ///< Name for a fitted solvent, empty for explicit parameters.

    bool operator==(const GBSA&) const = default;
};

} // namespace ATV::cpu::semiempirical
