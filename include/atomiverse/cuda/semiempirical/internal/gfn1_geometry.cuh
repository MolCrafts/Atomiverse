/// @file cuda/semiempirical/internal/gfn1_geometry.cuh
/// @brief Non-owning device storage for a molecular H/C/N/O geometry.
#pragma once
#include <atomiverse/cuda/device/compat/cuda_runtime.h>

namespace ATV::cuda::semiempirical::internal
{
// IPEA has an additional s shell on C/N/O. Empty maps select GFN1.
struct IpeaShells
{
    int count = 0;
    const int* offsets = nullptr; // nat + 1 entries
    const int* centers = nullptr; // count entries
    __device__ int first(int a) const { return count ? offsets[a] : 2 * a; }
    __device__ int atom(int i) const { return count ? centers[i] : i / 2; }
};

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
    const Atom* atoms;
    const Shell* shells;
    const Primitive* primitives;
    const double* hscale;  // geometry-independent shell-pair factors
    const Vector* xyz;     // Bohr
    double* onsite;        // one per shell, Hartree
    double *gamma, *scale; // shell matrices
    double *overlap, *h0;  // AO matrices
    Vector* ds;            // optional AO matrix, derivative w.r.t. row center
    double* repulsion;     // half pair sums per atom, Hartree

    IpeaShells ipea{};
    const int* rows = nullptr;
    __device__ int partner(int a, int j, int n) const { return rows ? rows[a * n + j] : j; }

    void update(int nat, int nao, cudaStream_t stream) const;

    // Requires ds. Use the accepted input potential and output excess.
    // Writes Hartree/Bohr excluding dispersion. Scratch has nat doubles.
    void gradient(int nat, int nao, const double* p, const double* w, const double* v, const double* q, double* scratch,
                  Vector* result, cudaStream_t stream) const;
};
} // namespace ATV::cuda::semiempirical::internal
