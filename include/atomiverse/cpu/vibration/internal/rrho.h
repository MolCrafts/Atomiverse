#pragma once

#include <cmath>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/vibration/nist_constants.h"

namespace ATV::cpu::vib::internal
{
#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_RRHO_HD __host__ __device__
#else
#define ATV_RRHO_HD
#endif

// Rigid-rotor harmonic-oscillator terms. The same nine fields form the
// contiguous CUDA result and the CPU workspace update.
struct Rrho
{
    enum class ThermalField : int
    {
        Zpe,
        U,
        H,
        S,
        Electronic,
        Translation,
        Rotation,
        Vibration,
        G,
        Count
    };
    static constexpr int kThermalFields = static_cast<int>(ThermalField::Count);

    int rank, multiplicity, sigma;
    double temperature, pressure, mass, a, b, c;

    template <class Rotor>
    void prepare(const Rotor& rotor, const units::PhysicalUnits& profile, double t, double p, int spin, int symmetry)
    {
        const auto si = units::PhysicalUnits::from_style(units::Style::si);
        temperature = units::Conversion(profile.temperature(), si.temperature())(t);
        pressure = units::Conversion(profile.pressure(), si.pressure())(p);
        multiplicity = spin;
        sigma = symmetry;
        rank = rotor.rank;
        mass = rotor.mass_sum;
        a = rotor.constants[0] * 1e9; // GHz to Hz
        b = rotor.constants[1] * 1e9;
        c = rotor.constants[2] * 1e9;
    }

    struct Mode
    {
        double theta, energy, entropy;
    };

    // Positive wavenumber (cm^-1) to vibrational temperature (K)
    // and dimensionless thermal energy and entropy.
    ATV_RRHO_HD static Mode mode(double freq, double temperature)
    {
        using namespace nist;
        double theta = freq * (100 * LIGHT_SPEED_SI * PLANCK / BOLTZMANN);
        double x = theta / std::fmax(1e-14, temperature);
        double e = std::exp(-x);
        double xb = x * e / (1 - e);
        return {theta, xb, xb - std::log(1 - e)};
    }

    ATV_RRHO_HD static constexpr int at(ThermalField field) { return static_cast<int>(field); }

    ATV_RRHO_HD void totals(const double* sum, double* out) const
    {
        using namespace nist;
        constexpr double R = BOLTZMANN / HARTREE2J;
        double kt = BOLTZMANN * temperature;
        double q_trans = std::pow(2 * PI * mass * ATOMIC_MASS * kt / (PLANCK * PLANCK), 1.5) * kt / pressure;
        double q_rot = 1;
        if (rank == 5)
        {
            q_rot = kt / (sigma * PLANCK * b);
        }
        else if (rank == 6)
        {
            q_rot = std::pow(kt / PLANCK, 1.5) * std::sqrt(PI) / (sigma * std::sqrt(a * b * c));
        }
        double rot = 0.5 * (rank - 3);
        out[at(ThermalField::Electronic)] = R * std::log(static_cast<double>(multiplicity));
        out[at(ThermalField::Translation)] = R * (2.5 + std::log(q_trans));
        out[at(ThermalField::Rotation)] = R * (rot + std::log(q_rot));
        out[at(ThermalField::Vibration)] = R * sum[2];
        out[at(ThermalField::S)] = out[at(ThermalField::Electronic)] + out[at(ThermalField::Translation)] +
                                   out[at(ThermalField::Rotation)] + out[at(ThermalField::Vibration)];
        out[at(ThermalField::Zpe)] = 0.5 * R * sum[0];
        out[at(ThermalField::U)] = out[at(ThermalField::Zpe)] + R * temperature * (sum[1] + 1.5 + rot);
        out[at(ThermalField::H)] = out[at(ThermalField::U)] + R * temperature;
        out[at(ThermalField::G)] = out[at(ThermalField::H)] - temperature * out[at(ThermalField::S)];
    }

    template <class Output>
    static void publish(const double* thermal, Output& output)
    {
        output.zpe = thermal[at(ThermalField::Zpe)];
        output.u_tot = thermal[at(ThermalField::U)];
        output.h_tot = thermal[at(ThermalField::H)];
        output.s_tot = thermal[at(ThermalField::S)];
        output.s_elec = thermal[at(ThermalField::Electronic)];
        output.s_trans = thermal[at(ThermalField::Translation)];
        output.s_rot = thermal[at(ThermalField::Rotation)];
        output.s_vib = thermal[at(ThermalField::Vibration)];
        output.g_tot = thermal[at(ThermalField::G)];
        output.g_thermal = output.g_tot; // Electronic reference energy is zero.
    }
};
#undef ATV_RRHO_HD
} // namespace ATV::cpu::vib::internal
