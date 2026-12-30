/// @file cpu/linalg/internal/lapack.h
/// @brief **PRIVATE** Fortran LAPACK bindings on raw column-major buffers.
///
/// The one place that declares LAPACK symbols. Prefer the typed solvers of
/// `cpu/linalg/eigensolve.h`; call these where the caller owns the workspace.
///
/// **Workspace.** The LWORK=-1 query is unreliable in some LAPACK builds
/// (xSYGVD writes WORK(1)=0, and the call after it aborts with "parameter
/// number 11 had an illegal value"). Callers pass the documented minimum.
///
/// **Spelling.** COMPLEX*16 arrays are `double*`, as in the LAPACK header of the
/// array library: C linkage makes both declarations one entity, so another
/// spelling is a conflicting declaration. Callers pass
/// `reinterpret_cast<double*>(z)`; `std::complex<double>` has that layout.
#pragma once

extern "C"
{
    // Symmetric eigenproblem: QR iteration, divide and conquer, and RRR.
    void dsyev_(const char* jobz, const char* uplo, const int* n, double* a, const int* lda, double* w, double* work,
                const int* lwork, int* info);
    void dsyevd_(const char* jobz, const char* uplo, const int* n, double* a, const int* lda, double* w, double* work,
                 const int* lwork, int* iwork, const int* liwork, int* info);
    void dsyevr_(const char* jobz, const char* range, const char* uplo, const int* n, double* a, const int* lda,
                 const double* vl, const double* vu, const int* il, const int* iu, const double* abstol, int* m,
                 double* w, double* z, const int* ldz, int* isuppz, double* work, const int* lwork, int* iwork,
                 const int* liwork, int* info);
    // Generalized symmetric eigenproblem.
    void dsygvd_(const int* itype, const char* jobz, const char* uplo, const int* n, double* a, const int* lda,
                 double* b, const int* ldb, double* w, double* work, const int* lwork, int* iwork, const int* liwork,
                 int* info);
    // Real nonsymmetric eigenproblem.
    void dgeev_(const char* jobvl, const char* jobvr, const int* n, double* a, const int* lda, double* wr, double* wi,
                double* vl, const int* ldvl, double* vr, const int* ldvr, double* work, const int* lwork, int* info);
    // Pivoted symmetric solves.
    void dsysv_(const char* uplo, const int* n, const int* nrhs, double* a, const int* lda, int* ipiv, double* b,
                const int* ldb, double* work, const int* lwork, int* info);
    void dsytrs_(const char* uplo, const int* n, const int* nrhs, const double* a, const int* lda, const int* ipiv,
                 double* b, const int* ldb, int* info);
    void zsysv_(const char* uplo, const int* n, const int* nrhs, double* a, const int* lda, int* ipiv, double* b,
                const int* ldb, double* work, const int* lwork, int* info);
    // Complex Schur decomposition, with optional eigenvalue ordering.
    void zgees_(const char* jobvs, const char* sort, int (*select)(const double*), const int* n, double* a,
                const int* lda, int* sdim, double* w, double* vs, const int* ldvs, double* work, const int* lwork,
                double* rwork, int* bwork, int* info);
    // Complex Hermitian eigenproblem.
    void zheevd_(const char* jobz, const char* uplo, const int* n, double* a, const int* lda, double* w, double* work,
                 const int* lwork, double* rwork, const int* lrwork, int* iwork, const int* liwork, int* info);
    void zhetrd_(const char* uplo, const int* n, double* a, const int* lda, double* d, double* e, double* tau,
                 double* work, const int* lwork, int* info);
    void zstedc_(const char* compz, const int* n, double* d, double* e, double* z, const int* ldz, double* work,
                 const int* lwork, double* rwork, const int* lrwork, int* iwork, const int* liwork, int* info);
    void zunmtr_(const char* side, const char* uplo, const char* trans, const int* m, const int* n, const double* a,
                 const int* lda, const double* tau, double* c, const int* ldc, double* work, const int* lwork,
                 int* info);
    // The separate steps of a generalized symmetric solve.
    void dpotrf_(const char* uplo, const int* n, double* a, const int* lda, int* info);
    void dsygst_(const int* itype, const char* uplo, const int* n, double* a, const int* lda, const double* b,
                 const int* ldb, int* info);
    void dsytrd_(const char* uplo, const int* n, double* a, const int* lda, double* d, double* e, double* tau,
                 double* work, const int* lwork, int* info);
    void dstedc_(const char* compz, const int* n, double* d, double* e, double* z, const int* ldz, double* work,
                 const int* lwork, int* iwork, const int* liwork, int* info);
    void dormtr_(const char* side, const char* uplo, const char* trans, const int* m, const int* n, const double* a,
                 const int* lda, const double* tau, double* c, const int* ldc, double* work, const int* lwork,
                 int* info);
    // Solves with a factor: symmetric positive definite (dense, band) and triangular inverse.
    void dpotrs_(const char* uplo, const int* n, const int* nrhs, const double* a, const int* lda, double* b,
                 const int* ldb, int* info);
    void dpbsv_(const char* uplo, const int* n, const int* kd, const int* nrhs, double* ab, const int* ldab, double* b,
                const int* ldb, int* info);
    void dtrtri_(const char* uplo, const char* diag, const int* n, double* a, const int* lda, int* info);
    void zpotrf_(const char* uplo, const int* n, double* a, const int* lda, int* info);
    void zhegst_(const int* itype, const char* uplo, const int* n, double* a, const int* lda, const double* b,
                 const int* ldb, int* info);
}
