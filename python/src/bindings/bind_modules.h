/// @file python/src/bindings/bind_modules.h
/// @brief One function per product module that adds its classes to the extension.
///
/// `bind.cpp` calls them; each is defined in the source file of its own name.
#pragma once

#include <nanobind/nanobind.h>

#ifdef ATV_HAS_PATH
void bind_bias(nanobind::module_& m);
#endif

#ifdef ATV_HAS_POTENTIALS
void bind_potentials(nanobind::module_& m);
#endif
#ifdef ATV_HAS_MD
void bind_md(nanobind::module_& m);
#ifdef ATV_HAS_PATH
void bind_hremd(nanobind::module_& m);
void bind_rest2(nanobind::module_& m);
void bind_remd(nanobind::module_& m);
void bind_pimd(nanobind::module_& m);
void bind_rpmd(nanobind::module_& m);
#endif
#endif
#ifdef ATV_HAS_MC
void bind_mc(nanobind::module_& m);
#endif
#ifdef ATV_HAS_MINIMIZER
void bind_minimizer(nanobind::module_& m);
#endif
#ifdef ATV_HAS_PATH
void bind_path(nanobind::module_& m);
#ifdef ATV_HAS_CUDA
void bind_cuda_string(nanobind::module_& m);
#endif
#endif
#ifdef ATV_HAS_VIB
void bind_vib(nanobind::module_& m);
void bind_phonon(nanobind::module_& m);
#ifdef ATV_HAS_CUDA
void bind_cuda_vib(nanobind::module_& m);
#endif
#endif
#ifdef ATV_HAS_FEM
void bind_fem(nanobind::module_& m);
#endif
#if defined(ATV_HAS_HF) || defined(ATV_HAS_PW)
void bind_xc(nanobind::module_& m);
#endif
#ifdef ATV_HAS_GPW
void bind_gpw(nanobind::module_& m);
#endif
#if defined(ATV_HAS_FEM) && defined(ATV_HAS_MD)
void bind_continuum(nanobind::module_& m);
#endif
#ifdef ATV_HAS_PW
void bind_pw(nanobind::module_& m);
#if defined(ATV_HAS_CUDA) && !defined(ATV_GPU_HIP)
void bind_cuda_xc(nanobind::module_& m);
#endif
#endif
#ifdef ATV_HAS_SEMIEMPIRICAL
void bind_semiempirical(nanobind::module_& m);
#endif
#if defined(ATV_HAS_CUDA) && (defined(ATV_HAS_SEMIEMPIRICAL) || defined(ATV_HAS_MD) || defined(ATV_HAS_MINIMIZER) ||   \
                              (defined(ATV_HAS_POTENTIALS) && defined(ATV_HAS_EVALUATE)))
void bind_cuda(nanobind::module_& m);
#endif
#ifdef ATV_HAS_HF
namespace ATV::cpu
{
class DriverNode;
class Evaluate;
} // namespace ATV::cpu
void bind_scf(nanobind::module_& m);
/// @brief Publish the moments of a converged RHF `node` after each evaluation of `driver`.
void mount_rhf_multipoles(ATV::cpu::Evaluate& driver, ATV::cpu::DriverNode& node);
#ifdef ATV_HAS_CUDA
void bind_cuda_scf(nanobind::module_& m);
#endif
#endif
