/// @file cuda/semiempirical/internal/gfn1_geometry.cuh
/// @brief Non-owning device storage for a molecular geometry.
#pragma once
#include "atomiverse/cuda/semiempirical/internal/gfn1_shells.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>

namespace ATV::cuda::semiempirical::internal
{
struct Gfn1Geometry
{
    struct Atom
    {
        double radius, rcov; // polynomial and CN radii [Bohr]
        double alpha, zeff;
    };
    struct Shell
    {
        int ao, size, first, count; // AO and primitive ranges
        double level, kcn, poly, hardness;
    };
    struct Primitive
    {
        double exponent, coefficient; // normalized, including H 2s projection
    };
    struct Vector
    {
        double x[3];
    };

    // Symmetric dense matrices.
    Gfn1Shells layout;
    const Atom* atoms;
    const Shell* shells;
    const Primitive* primitives;
    const double* hscale;  // geometry-independent shell-pair factors
    const Vector* xyz;     // Bohr
    double* onsite;        // one per shell, Hartree
    double *gamma, *scale; // shell matrices
    double *overlap, *h0;  // AO matrices
    // Optional derivatives. In a field, store dS below the diagonal and
    // d(F dot centered dipole) above, both for motion of the higher AO.
    Vector* ds;
    double* repulsion; // half pair sums per atom, Hartree

    const int* rows = nullptr; // registered partners, one row of nat per atom
    bool ipea = false;         // Coulomb and range conventions of the IPEA fit
    Vector field{};            // Cartesian electric field [Eh/(e Bohr)]

    __device__ int partner(int a, int j, int n) const { return rows ? rows[a * n + j] : j; }
    [[nodiscard]] __host__ __device__ bool has_field() const
    {
        return field.x[0] != 0 || field.x[1] != 0 || field.x[2] != 0;
    }

    void update(int nat, int nao, cudaStream_t stream) const;

    // Requires ds. Use the accepted input potential and output excess.
    // Writes Hartree/Bohr excluding dispersion. Scratch has nat doubles.
    void gradient(int nat, int nao, const double* p, const double* w, const double* v, const double* q, double* scratch,
                  Vector* result, cudaStream_t stream) const;
};
} // namespace ATV::cuda::semiempirical::internal
