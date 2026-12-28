#pragma once

#include <cmath>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/vibration/nist_constants.h"

namespace ATV::cpu::vib::internal {
#ifdef __CUDACC__
#define ATV_RRHO_HD __host__ __device__
#else
#define ATV_RRHO_HD
#endif

// Rigid-rotor harmonic-oscillator terms. The same nine fields form the
// contiguous CUDA result and the CPU workspace update.
struct Rrho {
    enum ThermalField {
        Zpe,
        U,
        H,
        S,
        Electronic,
        Translation,
        Rotation,
        Vibration,
        G,
        FieldCount
    };

    int rank, multiplicity, sigma;
    double temperature, pressure, mass, a, b, c;

    template <class Rotor>
    void prepare(const Rotor& rotor, const units::PhysicalUnits& profile,
                 double t, double p, int spin, int symmetry) {
        const auto si = units::PhysicalUnits::from_style(units::Style::si);
        temperature =
            units::Conversion(profile.temperature(), si.temperature())(t);
        pressure = units::Conversion(profile.pressure(), si.pressure())(p);
        multiplicity = spin;
        sigma = symmetry;
        rank = rotor.rank;
        mass = rotor.mass_sum;
        a = rotor.constants[0] * 1e9; // GHz to Hz
        b = rotor.constants[1] * 1e9;
        c = rotor.constants[2] * 1e9;
    }

    struct Mode {
        double theta, energy, entropy;
    };

    // Positive wavenumber (cm^-1) to vibrational temperature (K)
    // and dimensionless thermal energy and entropy.
    ATV_RRHO_HD static Mode mode(double freq, double temperature) {
        using namespace nist;
        double theta = freq * (100 * LIGHT_SPEED_SI * PLANCK / BOLTZMANN);
        double x = theta / std::fmax(1e-14, temperature);
        double e = std::exp(-x);
        double xb = x * e / (1 - e);
        return {theta, xb, xb - std::log(1 - e)};
    }

    ATV_RRHO_HD void totals(const double* sum, double* out) const {
        using namespace nist;
        constexpr double R = BOLTZMANN / HARTREE2J;
        double kt = BOLTZMANN * temperature;
        double q_trans =
            std::pow(2 * PI * mass * ATOMIC_MASS * kt / (PLANCK * PLANCK), 1.5)
            * kt / pressure;
        double q_rot = 1;
        if (rank == 5)
            q_rot = kt / (sigma * PLANCK * b);
        else if (rank == 6)
            q_rot = std::pow(kt / PLANCK, 1.5) * std::sqrt(PI)
                    / (sigma * std::sqrt(a * b * c));
        double rot = 0.5 * (rank - 3);
        out[Electronic] = R * std::log(double(multiplicity));
        out[Translation] = R * (2.5 + std::log(q_trans));
        out[Rotation] = R * (rot + std::log(q_rot));
        out[Vibration] = R * sum[2];
        out[S] =
            out[Electronic] + out[Translation] + out[Rotation] + out[Vibration];
        out[Zpe] = 0.5 * R * sum[0];
        out[U] = out[Zpe] + R * temperature * (sum[1] + 1.5 + rot);
        out[H] = out[U] + R * temperature;
        out[G] = out[H] - temperature * out[S];
    }

    template <class Output>
    static void publish(const double* thermal, Output& output) {
        output.zpe = thermal[Zpe];
        output.u_tot = thermal[U];
        output.h_tot = thermal[H];
        output.s_tot = thermal[S];
        output.s_elec = thermal[Electronic];
        output.s_trans = thermal[Translation];
        output.s_rot = thermal[Rotation];
        output.s_vib = thermal[Vibration];
        output.g_tot = thermal[G];
        output.g_thermal = output.g_tot; // Electronic reference energy is zero.
    }
};
#undef ATV_RRHO_HD
} // namespace ATV::cpu::vib::internal
