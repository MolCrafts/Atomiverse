/// @file benchmarks/perf/components/catalog.h
/// @brief Component rows shared by the CPU and CUDA adapters.
///
/// catalog_cpu.cpp and catalog_cuda.cu include the concrete component headers
/// and instantiate these rows once each. The backend namespace in a constructor
/// resolves to ATV::cpu or ATV::cuda. Keep CPU-only rows in catalog_cpu/*.cpp
/// with case_cpu.h so they do not instantiate this list again.
#pragma once

#include "component_case.h"

// Pair terms
ATV_COMPONENT("pair.lj-cut", kLattice, backend::PairLJCut{1, 1, 2.5});
ATV_COMPONENT("pair.lj-soft", kLattice, backend::PairLJSoft{1, 1, 3});
ATV_COMPONENT("pair.wca", kLattice, backend::PairWCA{1, 1});
ATV_COMPONENT("pair.yukawa", kLattice, backend::PairYukawa{2, 0.8, 3});
ATV_COMPONENT("pair.buck", kLattice, backend::PairBuck{100, 0.25, 1, 3});
ATV_COMPONENT("pair.morse", kLattice, backend::PairMorse{1.5, 2, 1.1, 3});
ATV_COMPONENT("pair.coul-soft", kLattice, backend::PairCoulSoft{3, 1});
ATV_COMPONENT("pair.coul-dsf", kLattice, backend::PairCoulDSF{0.32, 3});
ATV_COMPONENT("pair.coul-wolf", kNoGradientLattice, backend::PairCoulWolf{0.32, 3});
ATV_COMPONENT("pair.dpd", kNoGradientLattice, backend::PairDpd{25, 4.5, 1, 2.5, 1e-5, 37291});

// Bonded terms
ATV_COMPONENT("bond.harmonic", kLattice, backend::BondHarmonic{{30.}, {1.}});
ATV_COMPONENT("bond.fene", kLattice, backend::BondFene{{30.}, {1.5}});

// Integrators
ATV_COMPONENT("integrator.velocity-verlet", kLiquid, backend::md::VelocityVerlet{0.002});
ATV_COMPONENT("integrator.nve-limit", kLiquid, backend::md::NVELimit{0.002, 0.1});
ATV_COMPONENT("integrator.brownian", kLiquid, backend::md::Brownian{1e-5, 1.0, 1.0, 5});

// Thermostats
ATV_COMPONENT("thermostat.nose-hoover", kLiquid, backend::md::NoseHoover{1.0, 0.2, 0.002});
ATV_COMPONENT("thermostat.langevin", kLiquid, backend::md::FixLangevin{1.0, 1.0, 0.2, 0.002, 5});
ATV_COMPONENT("thermostat.csvr", kLiquid, backend::md::FixCSVR{1.0, 0.2, 0.002, 5});

// Optimizers
ATV_COMPONENT("optimizer.fire", kCrystal, backend::minimizer::FIRE{});
ATV_COMPONENT("optimizer.cg", kCrystal, backend::minimizer::CG{});
ATV_COMPONENT("optimizer.lbfgs", kCrystal, backend::minimizer::LBFGS{});
