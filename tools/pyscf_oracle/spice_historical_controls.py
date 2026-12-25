"""Offline controls transplanted from reference sources, never native ATV math.

Psi4 v1.4.1/v1.8.1 psi4/src/psi4/libfock/cubature.cc (LGPL-3.0):
GetBSRadius, RadialGrid::build_treutler, NuclearWeightMgr (Becke/Treutler).
PySCF 2.15.1 dft/radi.py, dft/libxc.py:define_xc_, lib/dft/libxc_itrf.c,
df/incore.py:cholesky_eri, df/grad/rhf.py:get_jk, grad/rks.py and scf/hf.py
(Apache-2.0): density layouts, libxc interface, fitting, response and moments.
Dispersion: pyscf-dispersion dftd3.py (GPL-3.0+), simple-dftd3, checked with
original Grimme dftd3@8e5463e (GPL-1+).
libxc 5.1.5/6.2.2/7.1.2 src/xc.h, hyb_mgga_xc_wb97mv.c (MPL-2.0):
functional 531, semilocal energy/derivatives and CAM coefficients.
The historical libraries are loaded locally; nothing downloads at runtime.
"""
import contextlib
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import types

import numpy as np

# Literal source tables through I; unsupported elements fail rather than guess.
BS_RADII = np.array([
    1., .661, .661, 2.740, 1.984, 1.606, 1.323, 1.228, 1.134, .945, .900,
    3.402, 2.835, 2.362, 2.079, 1.890, 1.890, 1.890, 1.890,
    4.157, 3.402, 3.024, 2.656, 2.551, 2.656, 2.656, 2.656, 2.551,
    2.551, 2.551, 2.551, 2.457, 2.362, 2.173, 2.173, 2.173, 2.173,
    4.441, 3.780, 3.402, 2.929, 2.740, 2.740, 2.551, 2.457, 2.551,
    2.646, 3.024, 2.929, 2.929, 2.740, 2.740, 2.646, 2.646])
TREUTLER_ETA = np.array([
    1., .8, .9, 1.8, 1.4, 1.3, 1.1, .9, .9, .9, .9,
    1.4, 1.3, 1.3, 1.2, 1.1, 1., 1., 1., 1.5, 1.4,
    1.3, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.1, 1.1, 1.1,
    1.1, 1., .9, .9, .9, .9, 2., 1.7, 1.5, 1.5, 1.35,
    1.35, 1.25, 1.2, 1.25, 1.3, 1.5, 1.5, 1.3, 1.2, 1.2, 1.15, 1.15])


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def content_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                    separators=(',', ':')).encode()).hexdigest()


def historical_radial(n, charge, *args, **kwargs):
    """Literal Psi4 build_treutler(alpha=1), adapted to PySCF's dr convention.

    Psi4 stores r^2 dr, whereas gen_atomic_grids supplies the r^2 factor itself.
    Reverse both arrays to preserve PySCF's increasing-r grid convention.
    """
    if n < 1 or not 0 < charge < len(TREUTLER_ETA):
        raise ValueError('Unsupported historical radial grid')
    angle = np.arange(1, n+1) / (n+1.) * np.pi
    x = np.cos(angle)
    invln2 = TREUTLER_ETA[charge] / np.log(2.)
    r = invln2 * (1+x)**.6 * np.log(2/(1-x))
    dr = np.pi/(n+1) * np.sin(angle)**2
    dr *= invln2 * (.6*(1+x)**(-.4)*np.log(2/(1-x)) + (1+x)**.6/(1-x))
    dr /= np.sqrt(1-x*x)
    return r[::-1], dr[::-1]


def historical_partition(charges, nuclei, points):
    """Literal NuclearWeightMgr product/normalization; audit independent of PySCF.

    Production study gradients use PySCF's analytic Becke response with these
    same literal radii and its recognized treutler_atomic_radii_adjust method.
    """
    z = np.asarray(charges, dtype=int)
    if np.any(z <= 0) or np.any(z >= len(BS_RADII)):
        raise ValueError('Unsupported historical partition element')
    coords, points = np.asarray(nuclei), np.asarray(points)
    radii = BS_RADII[z]
    dist = np.linalg.norm(coords[:, None] - points[None], axis=2)
    p = np.ones(dist.shape)
    for i in range(len(z)):
        for j in range(len(z)):
            if i == j:
                continue
            chi = np.sqrt(radii[i] / radii[j])
            a = np.clip((1-chi*chi)/(4*chi), -.5, .5)
            mu = (dist[i]-dist[j])/np.linalg.norm(coords[i]-coords[j])
            nu = mu+a*(1-mu*mu)
            for _ in range(3):
                nu = nu*(3-nu*nu)/2
            p[i] *= (1-nu)/2
    return p / p.sum(axis=0)


def historical_ecp(text, symbol):
    """Psi4 v1.4.1 driver/qcdb/libmintsbasissetparser.py ECP block reader.

    Copyright (c) 2007-2021 The Psi4 Developers, LGPL-3.0.
    Preserve powers, exponents and contractions; adapt ShellInfo to PySCF's
    parse_nwchem_ecp.py (Apache-2.0) lists, with the first/local channel l=-1.
    """
    import re
    lines = [line.split('!', 1)[0].strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    pattern = re.compile(re.escape(symbol)+r'-ECP\s+(\d+)\s+(\d+)$', re.I)
    headers = [(i, pattern.fullmatch(line)) for i,line in enumerate(lines) if pattern.fullmatch(line)]
    if len(headers) != 1:
        raise ValueError('Missing or ambiguous historical ECP')
    i, header = headers[0]
    maxam, ncore = map(int, header.groups())
    i += 1
    shells = []
    for channel in range(maxam+1):
        angular = 'spdfghi'.index(lines[i][0].lower())
        if channel == 0:
            angular = -1
        nprimitives = int(lines[i+1])
        i += 2
        terms = [[] for _ in range(7)]
        for _ in range(nprimitives):
            power, exponent, coefficient = lines[i].replace('D','e').replace('d','e').split()
            power = int(power)
            if not 0 <= power < len(terms):
                raise ValueError('Unsupported ECP radial power')
            coefficient = float(coefficient)
            if coefficient != 0:
                terms[power].append([float(exponent), coefficient])
            i += 1
        shells.append([angular, terms])
    return [ncore, sorted(shells, key=lambda shell: shell[0])]


def shell_keys(shells):
    return {json.dumps(s, separators=(',', ':'), allow_nan=False) for s in shells}


def nested_union(previous, generated):
    """Retain every existing shell verbatim; append genuinely new ETB shells."""
    if set(previous) != set(generated):
        raise ValueError('Auxiliary elements changed')
    result = {}
    for element, shells in previous.items():
        old = shell_keys(shells)
        result[element] = list(shells)
        for shell in generated[element]:
            key = json.dumps(shell, separators=(',', ':'), allow_nan=False)
            if key not in old:
                result[element].append(shell)
                old.add(key)
        if len(old) <= len(shell_keys(shells)):
            raise ValueError(f'No genuine auxiliary augmentation for {element}')
    return result


def weight_mask(weights, cutoff):
    """Historical strict abs(w)>cutoff rule, including signed Lebedev weights."""
    weights = np.asarray(weights)
    if not np.isfinite(weights).all() or not np.isfinite(cutoff) or cutoff < 0:
        raise ValueError('Invalid partition-weight mask')
    return np.abs(weights) > cutoff


def metric_summary(eigenvalues, cutoff, actual_rows, method):
    """Absolute eigenvalue cutoff audit; never equate it to Psi4 conditioning."""
    w = np.asarray(eigenvalues)
    if (w.ndim != 1 or not len(w) or not np.isfinite(w).all()
            or cutoff <= 0 or not 0 < actual_rows <= len(w)):
        raise ValueError('Invalid metric audit')
    if method.startswith('eig') and actual_rows != np.count_nonzero(w > cutoff):
        raise ValueError('Truncated metric rank mismatch')
    return dict(method=method, absolute_eigenvalue_cutoff=cutoff,
                numerical_rank=int(np.count_nonzero(w > cutoff)),
                actual_cderi_rows=actual_rows, dimension=len(w),
                minimum_eigenvalue=float(w.min()), maximum_eigenvalue=float(w.max()),
                eigenvalue_sha256=content_hash(w.tolist()),
                historical_fitting_condition_equivalence='pending')


def audit_df(mol, auxbasis, method, cutoff):
    """PySCF DF build with explicit decomposition shared by full and erf kernels."""
    from pyscf import df
    from pyscf.df import incore, addons
    import scipy.linalg

    class ControlledDF(df.DF):
        def build(self):
            self.auxmol = addons.make_auxmol(self.mol, self.auxbasis)
            metric = self.auxmol.intor('int2c2e', hermi=1)
            eigenvalues = scipy.linalg.eigvalsh(metric)
            actual_method = method
            if method == 'CD':
                try:
                    scipy.linalg.cholesky(metric, lower=True)
                except scipy.linalg.LinAlgError:
                    actual_method = 'eig-fallback'
            self._cderi = incore.cholesky_eri(self.mol, auxmol=self.auxmol,
                decompose_j2c=method, lindep=cutoff, max_memory=self.max_memory, verbose=0)
            self.metric_audit = metric_summary(eigenvalues, cutoff, self._cderi.shape[0], actual_method)
            return self
    result = ControlledDF(mol, auxbasis=auxbasis)
    result.max_memory = 4000
    return result


@contextlib.contextmanager
def weight_response_cutoff(cutoff):
    """Apply the same |partitioned weight| mask to energy and moving derivatives.

    Masks are locally constant between crossing events; cutoff-crossing and
    historical angular orientation remainders explicitly remain unqualified.
    """
    from pyscf.grad import rks
    original = rks.grids_response_becke
    def response(grids):
        for coords, weights, derivative in original(grids):
            keep = weight_mask(weights, cutoff)
            yield coords[keep], weights[keep], derivative[:, :, keep]
    rks.grids_response_becke = response
    try:
        yield
    finally:
        rks.grids_response_becke = original


def filter_grid(grids, cutoff):
    """Filter the built energy grid and retain its response-mask audit."""
    count = len(grids.weights)
    keep = weight_mask(grids.weights, cutoff)
    grids.coords, grids.weights = grids.coords[keep], grids.weights[keep]
    grids.non0tab = None
    return dict(before_weight_filter=count, retained=len(grids.weights),
                cutoff=cutoff, derivative_mask='same partitioned-weight mask')


def response_gradient(mf, weight_cutoff, metric, lindep):
    """Analytic grid/auxiliary response with the energy's metric and weight mask."""
    grad = mf.nuc_grad_method()
    grad.grid_response = True
    if metric is not None:
        from pyscf.df.grad import rhf as df_grad
        grad.auxbasis_response = True
        def get_jk(owner, mol=None, dm=None, hermi=0, with_j=True, with_k=True, omega=None):
            with owner.base.with_df.range_coulomb(omega):
                return df_grad.get_jk(owner, mol, dm, hermi, with_j, with_k,
                                      decompose_j2c=metric, lindep=lindep)
        grad.get_jk = types.MethodType(get_jk, grad)
    with weight_response_cutoff(weight_cutoff):
        return grad.kernel()


def scf_observables(mf, energy, gradient, dispersion):
    """Accepted-density moments and energy/gradient with one explicit D3 addition."""
    from pin_spice_reference_subset import raw_quadrupole
    mol = mf.mol
    dm = mf.make_rdm1()
    with mol.with_common_orig((0., 0., 0.)):
        rr = mol.intor_symmetric('int1e_rr', comp=9)
    de = float(np.asarray(dispersion['energy']).item())
    return dict(scf_energy=float(energy), dispersion_energy=de, total_energy=float(energy+de),
        gradient=(gradient+dispersion['gradient']).tolist(),
        scf_dipole=mf.dip_moment(dm=dm, unit='AU', origin=(0., 0., 0.), verbose=0).tolist(),
        scf_quadrupole_raw=raw_quadrupole(mol.atom_charges(), mol.atom_coords(), rr, dm).tolist())


def dual_dispersion(mol, executable):
    from pyscf.dispersion.dftd3 import DFTD3Dispersion
    from pyscf.lib import param
    from qualify_spice_reference_subset import difference
    BOHR = param.BOHR
    oracle = DFTD3Dispersion(mol, xc='wb97m', version='d3bj', atm=False).get_dispersion(grad=True)
    with tempfile.TemporaryDirectory(prefix='atv-spice-d3-') as tmp:
        path = Path(tmp) / 'mol.xyz'
        path.write_text(str(mol.natm)+'\nomegaB97M D3BJ, ATM=false\n' + ''.join(
            f'{s} {x:.17g} {y:.17g} {z:.17g}\n' for s, (x,y,z) in zip(mol.elements, mol.atom_coords()*BOHR)))
        text = subprocess.check_output([str(executable), str(path), '--grad'], text=True)
        other = json.loads(text)
    energy = float(np.asarray(oracle['energy']).item())
    de = abs(energy-other['energy_hartree'])
    dg = difference(oracle['gradient'], other['gradient_hartree_per_bohr'])
    if de > 1e-8 or dg > 1e-7:
        raise ValueError('Independent D3(BJ) oracle disagreement')
    return dict(pyscf=dict(energy_hartree=energy, gradient_hartree_per_bohr=oracle['gradient'].tolist()),
                original_program=other, xyz_bohr_to_angstrom=BOHR,
                agreement=dict(energy=de, gradient=dg), limits=dict(energy=1e-8, gradient=1e-7))


class LibxcControl:
    """Call the selected library's functional 531, using its stable public C API.

    The record panel is RKS only. Reject spin and higher derivatives explicitly;
    preserve the separate existing UKS translation pins unchanged.
    """
    def __init__(self, path, expected_version, density_threshold=1e-13):
        # DEEPBIND prevents an already-loaded PySCF libxc from interposing symbols
        # in the older library. No structs/layouts cross the library boundary.
        import os
        self.path = Path(path).resolve()
        self.lib = ctypes.CDLL(str(self.path), mode=os.RTLD_LOCAL | os.RTLD_DEEPBIND)
        self.lib.xc_version_string.restype = ctypes.c_char_p
        self.version = self.lib.xc_version_string().decode()
        if self.version != expected_version:
            raise ValueError(f'libxc version mismatch: {self.version}')
        self.lib.xc_func_alloc.restype = ctypes.c_void_p
        self.lib.xc_func_init.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.lib.xc_func_set_dens_threshold.argtypes = [ctypes.c_void_p, ctypes.c_double]
        self.lib.xc_hyb_cam_coef.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(ctypes.c_double)]*3
        self.lib.xc_mgga_exc_vxc.argtypes = [ctypes.c_void_p, ctypes.c_size_t] + [ctypes.c_void_p]*9
        self.lib.xc_func_end.argtypes = [ctypes.c_void_p]
        self.lib.xc_func_free.argtypes = [ctypes.c_void_p]
        self.func = self.lib.xc_func_alloc()
        if not self.func or self.lib.xc_func_init(self.func, 531, 1) != 0:
            raise RuntimeError('Cannot initialize libxc functional 531')
        self.lib.xc_func_set_dens_threshold(self.func, density_threshold)
        omega, alpha, beta = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        self.lib.xc_hyb_cam_coef(self.func, ctypes.byref(omega), ctypes.byref(alpha), ctypes.byref(beta))
        self.rsh = (omega.value, alpha.value, beta.value)
        self.threshold = density_threshold

    def __call__(self, xc_code, rho, spin=0, relativity=0, deriv=1, omega=None, **kwargs):
        if spin != 0 or deriv not in (0, 1):
            raise NotImplementedError('Historical control supports RKS energy/first derivatives')
        rho = np.asarray(rho, dtype=float)
        if rho.ndim != 2 or rho.shape[0] not in (5, 6):
            raise ValueError('Expected restricted MGGA rho/gradient/tau')
        inputs = [np.ascontiguousarray(rho[0]),
                  np.ascontiguousarray(np.einsum('xp,xp->p', rho[1:4], rho[1:4])),
                  np.zeros(rho.shape[1]), np.ascontiguousarray(rho[-1])]
        outputs = [np.zeros(rho.shape[1]) for _ in range(5)]
        self.lib.xc_mgga_exc_vxc(self.func, rho.shape[1],
                                *(x.ctypes.data for x in inputs+outputs))
        if not all(np.isfinite(x).all() for x in outputs):
            raise ValueError('Nonfinite libxc result')
        exc, vrho, vsigma, vlapl, vtau = outputs
        return exc, (vrho, vsigma, None, vtau), None, None

    def close(self):
        if self.func:
            self.lib.xc_func_end(self.func)
            self.lib.xc_func_free(self.func)
            self.func = None

    def metadata(self):
        return dict(version=self.version, library_sha256=sha256(self.path),
                    functional=531, density_threshold=self.threshold, rsh=list(self.rsh),
                    interface='public xc_mgga_exc_vxc; semilocal only, NLC disabled')
