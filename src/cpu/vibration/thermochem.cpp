/// @file cpu/vibration/thermochem.cpp
/// @brief cpu::vib::Thermochem — verbatim port of PySCF
///        `pyscf/hessian/thermo.py::thermo()`.
///
/// Reproduces the electronic / translational / rotational / vibrational
/// component functions, the `rotation_const` and `_get_rotor_type`
/// helpers, and the `_sum` total aggregation. The reference-port
/// fidelity rule applies: the numerics mirror PySCF, they are not
/// paraphrased. All quantities are in Hartree (Eh) / Eh/K, exactly as
/// PySCF `thermo()` reports them.

#include "atomiverse/cpu/vibration/thermochem.h"

#include <cmath>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/vibration/internal/rigid_basis.h"
#include "atomiverse/cpu/vibration/nist_constants.h"

namespace ATV {
namespace cpu {
namespace vib {

void Thermochem::launch(const cpu::LaunchContext& ctx) {
    if (ws_ == nullptr)
        return; // test-only role-check ctor.
    const int n = ws_->n_atoms;
    const int dim = 3 * n;
    if (ctx.step < 2 * dim)
        return; // not the finalize pass yet.

    // ── Constants (PySCF `thermo()` literal forms) ──────────────────────
    const double kB = nist::BOLTZMANN; // J/K
    const double h = nist::PLANCK;     // J*s
    const auto& profile = ctx.runtime.units.physical();
    const auto si = units::PhysicalUnits::from_style(units::Style::si);
    const double T =
        units::Conversion(profile.temperature(), si.temperature())(temperature);
    const double P =
        units::Conversion(profile.pressure(), si.pressure())(pressure);
    const int sigma = symmetry_number;
    // R_Eh = kB * N_A / (HARTREE2J * N_A) = kB / HARTREE2J  [Eh/K].
    const double R_Eh =
        kB * nist::AVOGADRO / (nist::HARTREE2J * nist::AVOGADRO);

    const internal::Rotor rotor(ws_->mass_amu, ws_->r0);

    // ── Electronic part ─────────────────────────────────────────────────
    // E0 (the SCF total energy) cancels in the thermal Gibbs correction
    // G_tot - E0, so it is carried as zero — `g_thermal` is exactly that
    // correction. S_elec = R_Eh * ln(multiplicity); 0 for a singlet.
    const double E0 = 0.0;
    const double S_elec = R_Eh * std::log(static_cast<double>(multiplicity));
    const double E_elec = E0;
    const double H_elec = E0;

    // ── Translational part (Sackur-Tetrode) ─────────────────────────────
    const double mass_tot = rotor.mass_sum * nist::ATOMIC_MASS; // kg
    const double q_trans =
        std::pow(2.0 * nist::PI * mass_tot * kB * T / (h * h), 1.5) * kB * T
        / P;
    const double S_trans = R_Eh * (2.5 + std::log(q_trans));
    const double E_trans = 1.5 * R_Eh * T;
    const double H_trans = 2.5 * R_Eh * T; // includes the +kB*T term.

    // ── Rotational part ─────────────────────────────────────────────────
    const auto& rot_const = rotor.constants; // GHz
    double S_rot = 0.0, E_rot = 0.0, H_rot = 0.0;
    if (rotor.rank == 3) { // ATOM — no rotational DOF.
        S_rot = E_rot = H_rot = 0.0;
    } else if (rotor.rank == 5) {            // LINEAR — 2 rotational DOF.
        const double B = rot_const[1] * 1e9; // Hz
        const double q_rot = kB * T / (sigma * h * B);
        S_rot = R_Eh * (1.0 + std::log(q_rot));
        E_rot = H_rot = R_Eh * T;
    } else { // REGULAR — 3 rotational DOF.
        const double ABC = (rot_const[0] * 1e9) * (rot_const[1] * 1e9)
                           * (rot_const[2] * 1e9); // Hz^3
        const double q_rot = std::pow(kB * T / h, 1.5) * std::sqrt(nist::PI)
                             / (sigma * std::sqrt(ABC));
        S_rot = R_Eh * (1.5 + std::log(q_rot));
        E_rot = H_rot = 1.5 * R_Eh * T;
    }
    ws_->is_linear = (rotor.rank == 5);

    // ── Vibrational part (harmonic oscillator) ──────────────────────────
    // The workspace `frequencies` are wavenumbers [cm^-1] with negative
    // entries for imaginary modes. PySCF works in atomic-unit angular
    // frequencies: freq_au = freq_cm1 / au2wavenumber(). Only real
    // positive modes enter the vibrational sums (`idx = freq.real > 0`).
    const double au2cm = nist::au2wavenumber();
    const double au2hz = nist::au2hz();
    const int n_modes = static_cast<int>(ws_->frequencies.size());

    double zpe = 0.0;         // R_Eh * 0.5 * sum theta_i
    double s_vib_acc = 0.0;   // R_Eh * sum (rt*e/(1-e) - ln(1-e))
    double e_vib_extra = 0.0; // R_Eh * T * sum rt*e/(1-e)
    int n_imag = 0;
    for (int i = 0; i < n_modes; ++i) {
        const double freq_cm1 = ws_->frequencies(i);
        if (freq_cm1 <= 0.0) {
            ++n_imag;
            continue;
        } // drop imaginary.
        const double freq_au = freq_cm1 / au2cm;
        // theta = freq_au * au2hz * h / kB  (vibrational temperature).
        const double theta = freq_au * au2hz * h / kB;
        const double rt = theta / std::max(1e-14, T);
        const double e = std::exp(-rt);
        zpe += theta;
        s_vib_acc += rt * e / (1.0 - e) - std::log(1.0 - e);
        e_vib_extra += rt * e / (1.0 - e);
    }
    const double ZPE = R_Eh * 0.5 * zpe;
    const double S_vib = R_Eh * s_vib_acc;
    const double E_vib = ZPE + R_Eh * T * e_vib_extra; // == H_vib.
    const double H_vib = E_vib;

    // ── Totals (PySCF `_sum` over elec/trans/rot/vib) ───────────────────
    const double S_tot = S_elec + S_trans + S_rot + S_vib;
    const double E_tot = E_elec + E_vib + E_trans + E_rot;
    const double H_tot = H_elec + H_vib + H_trans + H_rot;
    const double G_tot = H_tot - T * S_tot;

    // ── Publish into the shared workspace ───────────────────────────────
    ws_->zpe = ZPE;
    ws_->u_tot = E_tot;
    ws_->h_tot = H_tot;
    ws_->s_tot = S_tot;
    ws_->s_elec = S_elec;
    ws_->s_trans = S_trans;
    ws_->s_rot = S_rot;
    ws_->s_vib = S_vib;
    ws_->g_tot = G_tot;
    ws_->g_thermal = G_tot - E0; // E0 carried as zero.
    ws_->n_imaginary = n_imag;
    ws_->thermo_ready = true;
}

} // namespace vib
} // namespace cpu
} // namespace ATV
