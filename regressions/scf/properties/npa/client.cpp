#include "atomiverse/cpu/scf/npa.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cpu/scf/uhf.h"
#include "atomiverse/cpu/units/frame.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

using namespace ATV;
using namespace ATV::cpu::scf;
#ifdef ATV_NPA_CUDA
#include "atomiverse/cuda/scf/npa.cuh"
#include "atomiverse/cuda/scf/rhf.cuh"
#include "atomiverse/cuda/scf/uhf.cuh"
namespace backend = ATV::cuda::scf;
#else
namespace backend = ATV::cpu::scf;
#endif

template <class Method>
void report(const char* id, Method& hf, cpu::Frame frame) {
#ifndef ATV_NPA_CUDA
    hf.init_guess =
        hf.basis == BasisSet::Def2SVP ? InitGuess::Hcore : InitGuess::MINAO;
    hf.conv_tol_grad = 1e-11;
#endif
    backend::NPA{hf}.run(frame);
    for (int i = 0; i < frame.nlocal(); ++i) {
        const double p = frame.span(kNpaPopulation)[i],
                     m = frame.span(kNpaSpin)[i];
        std::cout << std::setprecision(17) << id << " " << i << " "
                  << hf.energy() << " " << (p + m) / 2 << " " << (p - m) / 2
                  << " " << p << " " << frame.span(kNpaCharge)[i] << " " << m
                  << "\n";
    }
}

int main() {
    cpu::Frame water(3), oh(2);
    for (auto* f : {&water, &oh}) {
        f->box = cpu::Box::cubic(40);
        for (int i = 0; i < f->nlocal(); ++i) {
            f->span(kAtom_atomic_number)[i] = i ? 1 : 8;
            f->span(kAtom_mass)[i] = i ? 1.008 : 15.999;
        }
    }
    oh.span(kAtom_z)[1] = 0.96966;
    water.span(kAtom_z)[0] = 0.1173;
    water.span(kAtom_z)[1] = water.span(kAtom_z)[2] = -0.4692;
    water.span(kAtom_y)[1] = 0.7572;
    water.span(kAtom_y)[2] = -0.7572;
    backend::RHF small{BasisSet::STO3G, 0, 1e-12},
        polar{BasisSet::Pople631Gs, 0, 1e-12},
        spherical{BasisSet::Def2SVP, 0, 1e-12};
    backend::UHF radical{BasisSet::STO3G, 5, 4, 0, 1e-12, 200},
        cation{BasisSet::STO3G, 5, 4, 1, 1e-12, 200};
    report("water", small, water);
    // Repeat on the same non-native Frame. The second solve must replace
    // every output, and a rejected input must leave those results intact.
    auto repeated = water;
    units::annotate(repeated, "real");
    backend::NPA property{small};
    property.run(repeated);
    const auto first = repeated;
    for (auto key : {kNpaPopulation, kNpaCharge, kNpaSpin})
        repeated.span(key)[0] = -100;
    property.run(repeated);
    for (auto key : {kNpaPopulation, kNpaCharge, kNpaSpin})
        if (!(std::abs(repeated.span(key)[0] - first.span(key)[0]) <= 1e-10))
            throw std::runtime_error("NPA repeat changed the oxygen result");
    const auto previous = repeated;
    repeated.block("atoms").insert("unknown", {ColDType::Acc});
    try {
        property.run(repeated);
        throw std::runtime_error("NPA accepted an unknown floating column");
    } catch (const std::invalid_argument&) {
        for (auto key : {kNpaPopulation, kNpaCharge, kNpaSpin})
            for (int i = 0; i < repeated.nlocal(); ++i)
                if (repeated.span(key)[i] != previous.span(key)[i])
                    throw std::runtime_error("NPA lost previous results");
    }
    report("polarized", polar, water);
    report("spherical", spherical, water);
    report("oh", radical, oh);
    report("cation", cation, water);
    water.span(kAtom_z)[0] = 0;
    water.span(kAtom_y)[1] = 0.76;
    water.span(kAtom_z)[1] = -0.58;
    water.span(kAtom_y)[2] = -0.83;
    water.span(kAtom_z)[2] = -0.55;
#ifndef ATV_NPA_CUDA
    polar.reset_history();
#endif
    report("asymmetric", polar, water);
    auto permuted = water;
    for (int i = 0; i < 3; ++i)
        permuted.copy_row_from(water, i, (i + 2) % 3);
#ifndef ATV_NPA_CUDA
    polar.reset_history();
#endif
    report("permuted", polar, permuted);
}
