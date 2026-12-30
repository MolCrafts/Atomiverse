"""Translate a molpy ``ForceField`` into Atomiverse evaluators, style by style.

molpy composes a force field from named styles —
``ff.def_style(category, name, params)`` plus that style's types — and owns
typing, parameter tables and charges. Atomiverse owns the kernels. This module
is the seam: :func:`compile` reads every style of a force field against the
typed ``molpy.Frame`` it was assigned to. The class2 long-range pair produces
two evaluators that share a single Ewald splitting parameter.

==========================  ===========================================
molpy style                 Atomiverse evaluator
==========================  ===========================================
``atom full``               (none — masses / charges are frame data)
``pair lj/cut``             ``potentials.pair.LJCut`` (``LJTypeCoeff`` rows) — per-type LJ, cross pairs
                            by the style's ``mixing``, LJ special weights
                            from ``ff.special_bonds``, the style's
                            ``cutoff`` and ``shift``
``pair coul/cut``           ``potentials.pair.CoulCut`` — Coulomb special weights, the
                            style's ``cutoff``, ``coulomb`` / ``dielectric``
``pair lj/class2``           ``potentials.pair.LJClass2CoulLong`` with the real-space Ewald term
``pair coul/long/pme``       ``KSpacePPPM`` when paired with ``lj/class2``
``bond class2``              ``potentials.bond.Class2`` (numeric source type IDs)
``angle class2``             ``potentials.angle.Class2`` (quartic, BondBond and BondAngle)
``dihedral class2``          ``potentials.dihedral.Class2`` (signed torsion and five cross groups)
``improper class2``          ``potentials.improper.Class2`` (Wilson inversion and angle-angle coupling)
``bond harmonic``           ``potentials.bond.Harmonic``
``angle harmonic``          ``potentials.angle.Harmonic``
``dihedral opls``           ``potentials.dihedral.MultiHarmonic`` (exact molpy polynomial conversion)
``dihedral multi/harmonic`` ``potentials.dihedral.MultiHarmonic``
``dihedral periodic``       Single style: ``potentials.dihedral.Charmm`` (one row per nonzero term)
                            Mixed block: live Fourier sum per geometry
``dihedral charmm``         Single style: ``potentials.dihedral.Charmm``
                            Mixed block: live Fourier sum per geometry
``improper cvff``           ``potentials.improper.Cvff``
``improper periodic``       ``potentials.improper.Cvff`` (molpy converts it exactly)
``improper harmonic``       ``potentials.improper.Harmonic``
==========================  ===========================================

Mixed bonded blocks return live evaluator components. Run these locally
without the MPI launcher, which cannot transport live components.

The class2 pair uses sixthpower mixing and preserves explicit IJ rows.
Its molpy force field supplies both special-weight triples and the LJ tail
setting. The caller supplies the PPPM accuracy and interpolation order.

The force field declares the units of its parameter tables; the Frame declares
its own source units. Parameters are converted by their registry dimensions
into the selected run style. Angles stored in degrees become radians; per-angle
constants already use radians. Physical conversions involving LJ require an
explicit reduced reference.

For a gas-phase molecule with cutoff pair styles, set their ``cutoff`` beyond the
molecule and give the frame a box in which no periodic image comes within it::

    from atomiverse import forcefield as avff

    rc = diameter + 5.0
    for name in ("lj/cut", "coul/cut"):
        ff.get_style("pair", name).set(cutoff=rc)
    frame.box = molpy.Box.cube(diameter + rc + 2 * skin)
    system = avff.compile(ff, frame, units=ff.units)
    opt = Minimize(units=system.units)
    opt.set_neighbor(NeighborList(system.cutoff, skin))
    for term in system.evaluators:
        opt.set_evaluator(term)
    opt.run(system.frame, 2000)

Placement: this module depends on molpy's force-field API and on Atomiverse's
parameter types. molpy must not depend on Atomiverse, so the translation lives
here, on the consumer's side of the dependency.
"""

from __future__ import annotations

import math
import re
from typing import Any, NamedTuple

import numpy as np

from atomiverse._binding import _cpp, require_domain
from atomiverse._units import resolve as _resolve_units

require_domain(__name__, "potentials")

_PREFIX = "atv_"
_DIM_TOKEN = re.compile(r"([*/]?)\s*([A-Za-z]+|1)(?:\^(-?\d+))?")


class ForceFieldError(ValueError):
    """A molpy force field this module cannot translate exactly."""


class Compiled(NamedTuple):
    """What :func:`compile` returns.

    ``units`` is the unit style every number is in (the selected run style;
    run the drivers with it). ``frame`` is the ``molpy.Frame`` a driver runs
    on (positions, masses,
    charges, the force-field atom type as integer ``atoms.type_id``, the
    topology with integer ``type_id`` kinds, the box). ``evaluators`` are the
    evaluator objects. The fused class2 real-space pair precedes PPPM. ``cutoff`` is the largest pair cutoff [run length] — build the
    ``NeighborList`` at least this long — or ``None`` without pair styles.
    """

    frame: Any
    evaluators: list[Any]
    cutoff: float | None
    units: str


def compile(  # noqa: A001 - mirrors molpy's PotentialCompiler.compile
    forcefield: Any = None,
    frame: Any = None,
    units: str | None = None,
    *,
    reference: Any = None,
    kspace_accuracy: float | None = None,
    kspace_order: int | None = None,
    kspace_alpha: float | None = None,
    kspace_mesh: tuple[int, int, int] | None = None,
    pairs: dict | None = None,
    **martini3: Any,
) -> Compiled:
    """Compile a molpy force field or explicit Martini 3 bead tables.

    Use ``compile(forcefield, frame, ...)`` for molpy styles. For Martini 3
    use ``compile(frame, pairs=..., bonds=..., angles=...)`` with no force
    field or kspace settings. See :func:`compile_martini3` for the table
    formats, Frame requirements and dielectric and cutoff options.

    Multiple styles may share a bond, angle, dihedral or improper block.
    Each used type must have exactly one owner. Numeric-only rows match
    explicit source IDs. Labels and IDs must agree when supplied together.
    A mixed block retains its row order and source IDs, with one geometry
    per periodic dihedral even when several terms contribute. Each used
    periodic dihedral type requires an explicit ``k1``, which may be zero.
    Each additional term needs its own amplitude. Nonzero amplitudes
    require a positive integer periodicity. Omitted phases default to zero.
    Mount all returned evaluators on the same driver and run the returned frame
    locally without the MPI launcher when a block mixes styles.
    Recompile when the assignment changes.

    Parameters
    ----------
    forcefield : molpy.ff.forcefield.ForceField
        The force field the frame was typed against.
    frame : molpy.Frame
        The typed system: ``atoms`` with ``x``/``y``/``z``, optional
        ``atomic_number``, force-field labels (``type``) or numeric ``type_id``,
        ``charge`` [e] when a Coulomb style is present, and a box; topology blocks with their ``type`` labels, as
        ``Atomistic.to_frame()`` writes a typed molecule. It is not modified.
    units : str, optional
        Unit style of the run the evaluators are for; default
        :func:`atomiverse.units.units_style` for molpy styles or ``"real"`` for Martini 3.
    pairs : dict, optional
        Explicit Martini 3 pair table keyed by unordered bead pairs.
    **martini3
        Optional ``bonds``, ``angles``, ``cutoff_nm``, ``dielectric_in`` and
        ``dielectric_out`` for the explicit pair table.

    kspace_accuracy, kspace_order
        Required relative force accuracy and interpolation order for the class2
        real/reciprocal pair. Alpha and mesh are selected once from the frame.
    kspace_alpha, kspace_mesh
        Optional fixed Ewald alpha in inverse run length and three mesh counts.

    Raises
    ------
    ForceFieldError
        On a style without an Atomiverse arm, missing or conflicting bonded
        type assignments, a parameter the force field leaves unset, a style parameter
        the kernel cannot honour (unsupported LJ exponents, an unknown
        mixing rule, a Coulomb ``delta``, a CHARMM dihedral weight), a
        dihedral multiplicity that is not a positive integer, an invalid CVFF
        sign (±1) or periodicity (integer from 0 through 6), a force field
        that declares no ``units``, or a conversion lacking required LJ reference scales.
    KeyError
        If the frame has no box, or no ``atoms.charge`` while a Coulomb style
        is present.
    """
    import molpy

    has_kspace = any(x is not None for x in (kspace_accuracy, kspace_order, kspace_alpha, kspace_mesh))
    if pairs is not None:
        if forcefield is not None and frame is not None:
            raise ForceFieldError("supply a Martini 3 Frame and pairs without a force field")
        beads = frame if frame is not None else forcefield
        if not isinstance(beads, molpy.Frame):
            raise TypeError("compile(frame, pairs=...) requires a molpy.Frame")
        if has_kspace:
            raise ForceFieldError("kspace settings require a reciprocal pair style")
        return compile_martini3(
            beads, pairs=pairs, units="real" if units is None else units, reference=reference, **martini3
        )
    if martini3 or forcefield is None or frame is None:
        raise TypeError("use compile(forcefield, frame) or compile(frame, pairs=...)")

    from molpy.ff import style_registry

    run_units = _resolve_units(units)
    if forcefield.units is None:
        raise ForceFieldError("the force field declares no units; its numbers mean nothing without a units style")
    specs = {(s.category, s.name): s for s in style_registry.GlobalRegistry().styles()}
    styles = list(forcefield.get_styles(molpy.ff.forcefield.Style))
    pair_styles = {s.name: s for s in styles if s.category == "pair"}
    class2_pair = "lj/class2" in pair_styles
    class2_bonded = {s.category for s in styles if s.name == "class2" and s.category in _BLOCKS}
    if class2_bonded:
        require_domain("class2 bonded coefficients", "class2")
    if class2_pair or class2_bonded:
        # molpy declares empty default bonded styles when a data import has
        # no coefficients for that category. Keep its topology for specials.
        styles = [s for s in styles if s.category not in _BLOCKS or s.name == "class2" or s.get_types()]
    _check_styles(styles)
    groups = {category: [s for s in styles if s.category == category] for category in _BLOCKS}
    mixed = {category: group for category, group in groups.items() if len(group) > 1}
    if "dihedral" not in mixed and any(s.name == "opls" for s in groups["dihedral"]):
        forcefield = forcefield.to_form("dihedral", "multi/harmonic")
        styles = [forcefield.get_style("dihedral", "multi/harmonic") if s.category == "dihedral" else s for s in styles]
    if class2_pair or "coul/long/pme" in pair_styles:
        if set(pair_styles) != {"lj/class2", "coul/long/pme"}:
            raise ForceFieldError("provide lj/class2 and coul/long/pme together as the pair styles")
        require_domain("lj/class2/coul/long", "class2")
        require_domain("coul/long/pme", "kspace")
        if kspace_accuracy is None or kspace_order is None:
            raise ForceFieldError("class2 requires explicit kspace_accuracy and kspace_order")
    elif has_kspace:
        raise ForceFieldError("kspace settings require a reciprocal pair style")
    if frame.box is None:
        raise KeyError("the frame has no box; the neighbor list needs one")
    if (class2_pair or "coul/cut" in pair_styles) and "charge" not in frame["atoms"]:
        raise KeyError(
            "atoms.charge is missing: assign partial charges (e.g. "
            "molpy.ff.charge.GasteigerModel or atomiverse.semiempirical.AM1BCCCharges) first"
        )

    work = frame.copy()
    atoms = work["atoms"]
    if "type" not in atoms:
        if "type_id" not in atoms:
            raise ForceFieldError("provide atoms.type labels or numeric atoms.type_id")
        # Numeric type names are also the lookup names for molpy's
        # materialize_params. Add labels only to this private copy.
        atoms.insert("type", np.asarray(atoms["type_id"]).astype(str))
    labels = [str(t) for t in np.asarray(atoms["type"])]
    if "type_id" in atoms:
        indices = np.asarray(atoms["type_id"])
        if np.any(indices > np.iinfo(np.int32).max):
            raise ForceFieldError("atoms.type_id exceeds the engine integer range")
        identities = set(zip(labels, map(int, indices), strict=True))
        atom_types = dict(identities)
        if len(identities) != len(atom_types) or len(identities) != len(set(atom_types.values())):
            raise ForceFieldError("each atoms.type label must correspond to exactly one type_id and vice versa")
    else:
        atom_types = {name: i for i, name in enumerate(sorted(set(labels)))}
    ff = forcefield
    if "improper" not in mixed and any(s.name == "periodic" for s in groups["improper"]):
        ff = forcefield.to_form("improper", "cvff")
    try:
        if class2_pair or class2_bonded or mixed:
            # Numeric class2 rows go straight into coefficient tables. Materialize
            # only the masses and label-based bonded styles that need columns.
            label_blocks = [
                _BLOCKS[s.category][0]
                for s in styles
                if s.category in _BLOCKS and s.category not in class2_bonded and s.category not in mixed
            ]
            if "mass" not in atoms or label_blocks:
                target = molpy.Frame()
                target["atoms"] = atoms
                for block in label_blocks:
                    if block in work:
                        target[block] = work[block]
                ff.materialize_params(target, prefix=_PREFIX)
                for block in target.keys():  # noqa: SIM118 - a Frame has no iterator
                    work[block] = target[block]
        else:
            ff.materialize_params(work, prefix=_PREFIX)
    except ValueError as error:  # molpy's refusal: a row with no type
        raise ForceFieldError(str(error)) from error

    special = forcefield.special_bonds
    special_lj, special_coul = (
        ((1.0, 1.0, 1.0), (1.0, 1.0, 1.0))
        if special is None
        else (tuple(float(w) for w in special[0]), tuple(float(w) for w in special[1]))
    )
    from atomiverse.units import _reference

    reference = reference or _reference(frame)
    reference_args = reference._args() if reference else (None, "")
    conv = _Converter(specs, forcefield.units, run_units, reference_args)
    if "units_style" not in frame.meta:
        raise ForceFieldError("the Frame declares no units_style; annotate its source units first")
    source_units = str(frame.meta["units_style"])
    if "mass" not in work["atoms"]:
        # materialize_params supplied masses in force-field units.
        mass_scale = _cpp._unit_scales(forcefield.units, source_units, *reference_args)[3]
        work["atoms"].insert("mass", _dense(work["atoms"], _PREFIX + "mass", "atoms") * mass_scale)
    out = _driver_frame(work, atom_types)
    if pair_styles:
        # Pair exclusions need the bond graph even without a bonded term.
        for category, (block, ends) in _BLOCKS.items():
            if block in work and not groups[category]:
                source = work[block]
                if "type_id" in source:
                    kinds = _column(source, "type_id")
                elif "type" in source:
                    kinds = np.unique(_column(source, "type"), return_inverse=True)[1].astype(np.uint64)
                else:
                    raise ForceFieldError(f"{block}: supply type or type_id")
                out[block] = _topology(source, ends, kinds)
    out.meta["units_style"] = source_units
    if source_units != run_units:
        _cpp._convert_frame_units(out, run_units, *reference_args)
    evaluators: list[Any] = []
    cutoffs: list[float] = []
    if class2_pair:
        lj = pair_styles["lj/class2"]
        coul = pair_styles["coul/long/pme"]
        cutoff = conv.style_param(coul, "cutoff")
        if cutoff != conv.style_param(lj, "cutoff"):
            raise ForceFieldError("class2 requires a common LJ and Coulomb style cutoff")
        if lj.params.get("mixing") != "sixthpower":
            raise ForceFieldError("lj/class2 requires sixthpower mixing")
        if special is None:
            raise ForceFieldError("class2 requires explicit special_bonds weights")
        reciprocal = _class2_pppm(
            coul,
            out,
            conv,
            forcefield.units,
            run_units,
            cutoff,
            kspace_accuracy,
            kspace_order,
            kspace_alpha,
            kspace_mesh,
        )
        rows, neighbor_cut = _class2_rows(lj, conv, atom_types, cutoff)
        tail = lj.params.get("tail")
        if tail not in (0, 1):
            raise ForceFieldError("lj/class2 tail must be 0 or 1")
        pair = _cpp.PairLJClass2CoulLong(rows, reciprocal.alpha, cutoff, special_lj, special_coul, bool(tail))
        evaluators.extend((pair, reciprocal))
        cutoffs.append(neighbor_cut)
    partitions = {cat: _mixed_bonded(group, conv, work, out, forcefield.units) for cat, group in mixed.items()}
    for style in styles:
        key = (style.category, style.name)
        if key == ("atom", "full") or (class2_pair and style.category == "pair"):
            continue
        if key == ("pair", "lj/cut"):
            term, rc = _lj_cut(style, conv, atom_types, special_lj)
            cutoffs.append(rc)
        elif key == ("pair", "coul/cut"):
            term, rc = _coul_cut(style, conv, special_coul)
            cutoffs.append(rc)
        elif style.category in partitions:
            term = partitions[style.category].get(style.name)
        else:
            term = _bonded(style, conv, work, out)
        if term is not None:
            evaluators.append(term)
    return Compiled(out, evaluators, max(cutoffs) if cutoffs else None, run_units)


def compile_martini3(
    frame: Any,
    *,
    pairs: dict,
    bonds: dict | None = None,
    angles: dict | None = None,
    cutoff_nm: float = 1.1,
    dielectric_in: float = 15.0,
    dielectric_out: float = math.inf,
    units: str = "real",
    reference: Any = None,
) -> Compiled:
    """Compile a periodic Martini 3 bead Frame with direct-bond exclusions.

    Only atoms, bonds and angles may contain rows. In each block, supply
    type labels or nonnegative integer type_id values. If both columns
    are present, they must correspond one to one within that block.
    Use the labels as parameter keys whenever present.

    Map each unordered pair of bead labels (or integer type IDs) to
    (sigma in nm, epsilon in kJ/mol). Map bond types to (r0 in nm, k in
    kJ/mol/nm²) and angle types to (theta0 in degrees, k in kJ/mol).
    The stretches and squared-cosine bends both include a factor of 1/2.
    Charges and masses belong to the input Frame in its declared units.
    Both dielectric arguments are relative permittivities. The default
    exterior is conducting. No mixing, switching or tail terms are added.

    Returns a separate Frame with compact type IDs and the combined pair,
    then any bond and angle evaluators. Recompile after changing types,
    topology or parameters. Register a neighbor list covering the returned
    cutoff in run units.
    """
    from atomiverse.units import _reference

    if "units_style" not in frame.meta:
        raise ForceFieldError("declare the source units_style on the Martini 3 Frame")
    if "atoms" not in frame or not frame["atoms"].n_rows:
        raise ForceFieldError("supply a nonempty atoms block")
    if frame.box is None or not all(frame.box.pbc):
        raise ForceFieldError("supply a fully periodic box")
    if not (0 < cutoff_nm < math.inf and 0 < dielectric_in < math.inf and dielectric_out > 0):
        raise ForceFieldError("supply positive cutoff and dielectrics, finite except for the exterior")
    for key in frame.keys():  # noqa: SIM118 - a Frame has no iterator
        if key not in ("atoms", "bonds", "angles") and frame[key].n_rows:
            raise ForceFieldError(f"unsupported Martini 3 block: {key}")
    if ("nrexcl" in frame.meta and frame.meta["nrexcl"] != 1) or any(
        key in frame.meta for key in ("exclusions", "special_bonds")
    ):
        raise ForceFieldError("only direct-bond exclusions (nrexcl=1) are supported")

    def column(block, key):
        if key not in block:
            raise ForceFieldError(f"missing required Martini 3 column {key}")
        valid = block.validity(key)
        if valid is not None and not all(valid):
            raise ForceFieldError(f"missing values in {key}")
        return _column(block, key)

    def identities(block):
        ids = column(block, "type_id") if "type_id" in block else None
        if ids is not None and (ids.dtype.kind not in "iu" or np.any(ids < 0)):
            raise ForceFieldError("supply nonnegative integer type_id values")
        if "type" not in block:
            if ids is None:
                raise ForceFieldError("supply type labels or type_id")
            return ids
        labels = column(block, "type")
        if any(not isinstance(label, str) or not label for label in labels):
            raise ForceFieldError("supply nonempty type labels")
        if ids is not None:
            mapping = set(zip(labels, ids, strict=True))
            if len(mapping) != len(set(labels)) or len(mapping) != len(set(ids)):
                raise ForceFieldError("type and type_id must correspond one to one")
        return labels

    work = frame.copy()
    atoms = work["atoms"]
    for key in ("x", "y", "z", "mass", "charge"):
        values = column(atoms, key)
        if not np.isfinite(values).all() or (key == "mass" and np.any(values <= 0)):
            raise ForceFieldError(f"invalid Martini 3 atoms.{key}")
    for key in ("id", "tag"):
        if key in atoms:
            tags = column(atoms, key)
            if (
                tags.dtype.kind not in "iu"
                or np.any(tags < 0)
                or np.any(tags > np.iinfo(np.int32).max)
                or len(np.unique(tags)) != atoms.n_rows
            ):
                raise ForceFieldError(f"supply unique nonnegative i32 atoms.{key} values")
            atoms[key] = tags.astype(np.int32)
    names, indices = np.unique(identities(atoms), return_inverse=True)
    atoms["type_id"] = indices.reshape(-1).astype(np.uint64)
    out = _driver_frame(work, {})
    run_units = _resolve_units(units)
    reference = reference or _reference(frame)
    args = reference._args() if reference else (None, "")
    if out.meta["units_style"] != run_units:
        _cpp._convert_frame_units(out, run_units, *args)
    conv = _Converter({}, "real", run_units, args)
    length = 10 * conv.factor("L")
    energy = conv.factor("E") / 4.184
    cutoff = cutoff_nm * length
    matrix = np.asarray(out.box.matrix)
    if (
        not np.isfinite(matrix).all()
        or np.linalg.det(matrix) <= 0
        or np.any(2 * cutoff * np.linalg.norm(np.linalg.inv(matrix), axis=1) >= 1)
    ):
        raise ForceFieldError("supply a valid periodic box wider than twice the cutoff")

    rows = []
    for i, first in enumerate(names):
        for j in range(i, len(names)):
            second = names[j]
            key = (first, second)
            reverse = (second, first)
            if key not in pairs and reverse not in pairs:
                raise ForceFieldError(f"missing Martini 3 pair {key}")
            if key in pairs and reverse in pairs and not np.array_equal(pairs[key], pairs[reverse]):
                raise ForceFieldError(f"conflicting reversed pair {key}")
            sigma, epsilon = pairs[key] if key in pairs else pairs[reverse]
            if not (0 < sigma < math.inf and 0 <= epsilon < math.inf):
                raise ForceFieldError(f"invalid Martini 3 pair {key}")
            rows.append(_cpp.LJTypeCoeff(i, j, epsilon * energy, sigma * length))
    # CODATA 2018 e² N_A/(4 pi epsilon_0) in kJ nm/mol for charges in e.
    coulomb = 138.93545764438198 * conv.factor("E*L/Q^2") * 10 / (4.184 * dielectric_in)
    terms = [_cpp._PairMartini3(rows, cutoff, coulomb, dielectric_out / dielectric_in)]
    for category, params in (("bond", bonds), ("angle", angles)):
        name, ends = _BLOCKS[category]
        if name not in work or not work[name].n_rows:
            continue
        block = work[name]
        endpoints = [column(block, end) for end in ends]
        if any(col.dtype.kind not in "iu" or np.any(col < 0) or np.any(col >= atoms.n_rows) for col in endpoints):
            raise ForceFieldError(f"{name} require zero-based atom rows")
        if np.any(np.diff(np.sort(np.stack(endpoints), axis=0), axis=0) == 0):
            raise ForceFieldError(f"{name} require distinct endpoints")
        labels, kinds = np.unique(identities(block), return_inverse=True)
        if params is None or not set(labels).issubset(params):
            raise ForceFieldError(f"missing {category} type parameters")
        table = np.asarray([params[label] for label in labels], dtype=float)
        if table.shape != (len(labels), 2) or not np.isfinite(table).all() or np.any(table[:, 1] < 0):
            raise ForceFieldError(f"invalid {category} parameters")
        equilibrium, stiffness = table.T
        k = stiffness * (energy / 2)
        if category == "bond":
            if np.any(equilibrium <= 0):
                raise ForceFieldError("bond lengths must be positive")
            terms.append(_cpp.BondHarmonic((k / length**2).tolist(), (equilibrium * length).tolist()))
        else:
            if np.any((equilibrium < 0) | (equilibrium > 180)):
                raise ForceFieldError("angle must be in [0, 180] degrees")
            terms.append(_cpp.AngleCosineSquared(k.tolist(), np.deg2rad(equilibrium).tolist()))
        out[name] = _topology(block, ends, kinds.reshape(-1).astype(np.uint64))
    return Compiled(out, terms, cutoff, run_units)


# ── Styles and units ─────────────────────────────────────────────────────

_ARMS = {
    ("atom", "full"),
    ("pair", "lj/class2"),
    ("pair", "coul/long/pme"),
    ("pair", "lj/cut"),
    ("pair", "coul/cut"),
    ("bond", "class2"),
    ("angle", "class2"),
    ("dihedral", "class2"),
    ("improper", "class2"),
    ("bond", "harmonic"),
    ("angle", "harmonic"),
    ("dihedral", "opls"),
    ("dihedral", "multi/harmonic"),
    ("dihedral", "periodic"),
    ("dihedral", "charmm"),
    ("improper", "cvff"),
    ("improper", "periodic"),
    ("improper", "harmonic"),
}


def _check_styles(styles: list[Any]) -> None:
    for style in styles:
        key = (style.category, style.name)
        if key not in _ARMS:
            raise ForceFieldError(f"style '{style.category} {style.name}' has no Atomiverse counterpart in this module")


class _Converter:
    """Dimension-driven reading of registry parameters: degrees to radians,
    all physical bases resolved by the C++ unit definitions.
    """

    _BASES = frozenset({"E", "L", "Q", "M", "T"})

    def __init__(
        self,
        specs: dict[tuple[str, str], Any],
        source: str = "lj",
        target: str = "lj",
        reference_args: tuple = (None, ""),
    ) -> None:
        self._specs = specs
        self._scales = dict(
            zip(("E", "L", "Q", "M", "T"), _cpp._unit_scales(source, target, *reference_args), strict=True)
        )

    def factor(self, dim: str) -> float:
        """Factor for a registry dimension such as ``E/L^2`` or ``E*L/Q^2``."""
        total = 1.0
        for op, base, power in _DIM_TOKEN.findall(dim.replace(" ", "")):
            if base == "1":
                continue
            p = int(power) if power else 1
            p = -p if op == "/" else p
            if base == "A":
                # An angle value is stored in degrees; a per-angle constant
                # is per radian already (the registry expressions convert
                # only the value).
                total *= (math.pi / 180.0) ** p if p > 0 else 1.0
            elif base in self._BASES:
                total *= self._scales[base] ** p
            else:
                raise ForceFieldError(f"dimension '{dim}': unknown base '{base}'")
        return total

    def params(self, category: str, name: str, *, style_level: bool = False) -> dict[str, Any]:
        """The registry's ``ParamSpec`` (dimension, default) per parameter."""
        spec = self._specs.get((category, name))
        if spec is None:
            raise ForceFieldError(f"style '{category} {name}' is not in molpy's style registry")
        return {p.name: p for p in (spec.style_params if style_level else spec.params)}

    def dims(self, category: str, name: str, *, style_level: bool = False) -> dict[str, str]:
        return {k: p.dim for k, p in self.params(category, name, style_level=style_level).items()}

    def style_param(self, style: Any, key: str) -> float:
        dims = self.dims(style.category, style.name, style_level=True)
        value = style.params.get(key)
        if value is None:
            raise ForceFieldError(f"style '{style.category} {style.name}' states no '{key}'")
        return float(value) * self.factor(dims[key])


def _column(block: Any, key: str) -> np.ndarray:
    return np.asarray(block[key])


def _dense(block: Any, key: str, block_name: str) -> np.ndarray:
    """A materialized parameter column with every row stated, or the refusal
    naming the types that lack it."""
    if key not in block:
        raise ForceFieldError(f"{block_name}: no '{key[len(_PREFIX) :]}' parameter")
    values = _column(block, key)
    valid = block.validity(key)
    if valid is not None and not all(valid):
        types = _column(block, "type")
        missing = sorted({str(t) for t, ok in zip(types, valid, strict=True) if not ok})
        raise ForceFieldError(
            f"{block_name}: no '{key[len(_PREFIX) :]}' parameter for type(s) "
            f"{missing}; the force field does not cover this system"
        )
    return values.astype(np.float64)


def _kinds(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique parameter rows and, per input row, the index of its kind."""
    if len(rows) == 0:
        return rows, np.zeros(0, dtype=np.uint64)
    table, index = np.unique(rows, axis=0, return_inverse=True)
    return table, index.astype(np.uint64).reshape(-1)


def _driver_frame(work: Any, atom_types: dict[str, int]) -> Any:
    """Atoms (positions, mass, charge, Z, integer type) and the box."""
    import molpy

    atoms = work["atoms"]
    block = molpy.Block()
    for key in ("x", "y", "z", "vx", "vy", "vz", "fx", "fy", "fz"):
        if key not in atoms:
            continue
        block.insert(key, _column(atoms, key).astype(np.float64))
    if "charge" in atoms:
        block.insert("charge", _column(atoms, "charge").astype(np.float64))
    mass = _column(atoms, "mass") if "mass" in atoms else _dense(atoms, _PREFIX + "mass", "atoms")
    block.insert("mass", np.asarray(mass, dtype=np.float64))
    if "atomic_number" in atoms:
        block.insert("atomic_number", _column(atoms, "atomic_number").astype(np.uint64))
    for key in ("tag", "ix", "iy", "iz"):
        if key in atoms:
            block.insert(key, _column(atoms, key))
    if "id" in atoms:
        ids = _column(atoms, "id")
        if np.any(ids > np.iinfo(np.int32).max):
            raise ForceFieldError("atoms.id exceeds the i32 tag range")
        if "tag" in atoms and not np.array_equal(ids, _column(atoms, "tag")):
            raise ForceFieldError("atoms.id and atoms.tag disagree")
        block.insert("tag", ids.astype(np.int32))
    if "type_id" in atoms:
        block.insert("type_id", _column(atoms, "type_id"))
    else:
        block.insert("type_id", np.array([atom_types[str(t)] for t in _column(atoms, "type")], dtype=np.uint64))
    out = molpy.Frame()
    out["atoms"] = block
    out.box = work.box
    for key in work.meta:
        # LAMMPS data file metadata includes coefficient text and mass/label
        # documents. The source Frame retains them for the force-field reader.
        if not key.startswith("lammps_"):
            out.meta[key] = work.meta[key]
    return out


# ── Pair arms ────────────────────────────────────────────────────────────


def _class2_pppm(
    coul,
    out,
    conv,
    ff_units,
    run_units,
    cutoff,
    kspace_accuracy,
    kspace_order,
    kspace_alpha,
    kspace_mesh,
):
    """Select the reciprocal settings once, preserving any explicit IR or script pins."""
    from molpy.core.constants import COULOMB_METAL, COULOMB_REAL

    # molpy stores the unit-style constant (rounded in real and metal).
    # Pair and PPPM share the driver's physical UnitSystem on every launch.
    source_constant = {"real": COULOMB_REAL, "metal": COULOMB_METAL, "lj": 1.0}.get(
        ff_units, _cpp._units_from_style(ff_units).coulomb_constant
    )
    if coul.params.get("dielectric", 1.0) != 1.0 or coul.params.get("coulomb") != source_constant:
        raise ForceFieldError("class2 PPPM requires the units-style Coulomb constant and dielectric 1")
    settings = coul.params
    if "order" in settings and settings["order"] != kspace_order:
        raise ForceFieldError("kspace_order disagrees with coul/long/pme order")
    if "alpha" in settings:
        stated = conv.style_param(coul, "alpha")
        if kspace_alpha is not None and kspace_alpha != stated:
            raise ForceFieldError("kspace_alpha disagrees with coul/long/pme alpha")
        kspace_alpha = stated
    grid = [settings.get(f"grid_{axis}") for axis in "xyz"]
    if any(n is not None for n in grid):
        if any(n is None or int(n) != n or n <= 0 for n in grid):
            raise ForceFieldError("provide all three positive integer coul/long/pme grid counts")
        stated_mesh = tuple(int(n) for n in grid)
        if kspace_mesh is not None and tuple(kspace_mesh) != stated_mesh:
            raise ForceFieldError("kspace_mesh disagrees with coul/long/pme grid")
        kspace_mesh = stated_mesh
    if kspace_alpha is not None and (not math.isfinite(kspace_alpha) or kspace_alpha <= 0):
        raise ForceFieldError("provide a finite positive kspace_alpha")
    if kspace_mesh is not None and (len(kspace_mesh) != 3 or any(n <= 0 or int(n) != n for n in kspace_mesh)):
        raise ForceFieldError("provide three positive integer kspace_mesh counts")
    reciprocal = _cpp.KSpacePPPM.from_accuracy(
        out, kspace_accuracy, cutoff, order=kspace_order, alpha=kspace_alpha, mesh=kspace_mesh, units=run_units
    )
    if kspace_mesh is not None and tuple(reciprocal.mesh) != tuple(kspace_mesh):
        raise ForceFieldError("fixed kspace_mesh must satisfy the PPPM order and FFT dimensions")
    return reciprocal


def _class2_rows(style, conv, atom_types, cutoff):
    types = style.get_types()
    ids = dict(atom_types)
    # molpy records both file IDs for explicit PairIJ rows and one for Pair rows.
    for row in types:
        params = row.params
        if "lammps_type_id" in params:
            first = params["lammps_type_id"]
            second = params.get("lammps_jtype_id", first)
            for name, value in ((row.itom.name, first), (row.jtom.name, second)):
                index = int(value)
                if value != index or not 0 <= index < np.iinfo(np.int32).max or ids.setdefault(name, index) != index:
                    raise ForceFieldError(f"lj/class2: inconsistent source ID for {name}")
    if len(set(ids.values())) != len(ids):
        raise ForceFieldError("lj/class2: distinct atom types share a numeric source ID")
    rows = []
    neighbor_cut = cutoff
    diagonal = set()
    for row in types:
        i, j = row.itom.name, row.jtom.name
        if i not in ids or j not in ids:
            raise ForceFieldError(f"lj/class2: missing numeric identity for pair ({i}, {j})")
        if i == j:
            diagonal.add(ids[i])
        params = row.params
        rc = params.get("lj_cutoff")
        if rc is not None:
            rc *= conv.factor("L")
            neighbor_cut = max(neighbor_cut, rc)
        rows.append(
            _cpp.LJTypeCoeff(
                ids[i],
                ids[j],
                params["epsilon"] * conv.factor("E"),
                params["sigma"] * conv.factor("L"),
                rc,
            )
        )
    missing = set(atom_types.values()) - diagonal
    if missing:
        raise ForceFieldError(f"lj/class2: missing diagonal rows for atom types {sorted(missing)}")
    return rows, neighbor_cut


def _mix(rule: str, ei: float, si: float, ej: float, sj: float) -> tuple[float, float]:
    if rule == "arithmetic":
        return math.sqrt(ei * ej), 0.5 * (si + sj)
    if rule == "geometric":
        return math.sqrt(ei * ej), math.sqrt(si * sj)
    if rule == "sixthpower":
        s6 = 0.5 * (si**6 + sj**6)
        return 2.0 * math.sqrt(ei * ej) * si**3 * sj**3 / (si**6 + sj**6), s6 ** (1.0 / 6.0)
    raise ForceFieldError(f"pair lj/cut: unknown mixing rule {rule!r}")


def _lj_cut(style: Any, conv: _Converter, atom_types: dict[str, int], special: tuple) -> tuple[Any, float]:
    """``pair lj/cut`` → per-type ``potentials.pair.LJCut`` over the frame's atom types."""
    params = style.params
    if float(params.get("n", 12.0)) != 12.0 or float(params.get("m", 6.0)) != 6.0:
        raise ForceFieldError("pair lj/cut: only the 12-6 exponents have a kernel")
    rule = str(params.get("mixing", "arithmetic"))
    shift = bool(float(params.get("shift", 0.0)))
    cutoff = conv.style_param(style, "cutoff")
    dims = conv.dims("pair", "lj/cut")
    f_eps, f_sig = conv.factor(dims["epsilon"]), conv.factor(dims["sigma"])

    diag: dict[str, tuple[float, float]] = {}
    cross: dict[frozenset, tuple[float, float]] = {}
    for t in style.get_types():
        row = (float(t.params["epsilon"]) * f_eps, float(t.params["sigma"]) * f_sig)
        if t.itom.name == t.jtom.name:
            diag[t.itom.name] = row
        else:
            cross[frozenset((t.itom.name, t.jtom.name))] = row
    missing = [name for name in atom_types if name not in diag]
    if missing:
        raise ForceFieldError(f"pair lj/cut: no like-pair row for atom type(s) {missing}")

    rows = []
    names = sorted(atom_types, key=atom_types.__getitem__)
    for i, name_a in enumerate(names):
        for name_b in names[i:]:
            row = cross.get(frozenset((name_a, name_b)))
            if row is None:
                row = diag[name_a] if name_a == name_b else _mix(rule, *diag[name_a], *diag[name_b])
            rows.append(_cpp.LJTypeCoeff(atom_types[name_a], atom_types[name_b], row[0], row[1]))
    term = _cpp.PairLJCut(rows, cutoff, *special, energy_shift=shift)
    return term, cutoff


def _coul_cut(style: Any, conv: _Converter, special: tuple) -> tuple[Any, float]:
    """``pair coul/cut`` → ``potentials.pair.CoulCut`` with the style's own constant."""
    if float(style.params.get("delta", 0.0)) != 0.0:
        raise ForceFieldError("pair coul/cut: a nonzero 'delta' softening has no kernel")
    dielectric = float(style.params.get("dielectric", 1.0))
    coulomb = conv.style_param(style, "coulomb") / dielectric
    cutoff = conv.style_param(style, "cutoff")
    return _cpp.PairCoulCut(cutoff, *special, coulomb=coulomb), cutoff


# ── Bonded arms ──────────────────────────────────────────────────────────

_BLOCKS = {
    "bond": ("bonds", ("atomi", "atomj")),
    "angle": ("angles", ("atomi", "atomj", "atomk")),
    "dihedral": ("dihedrals", ("atomi", "atomj", "atomk", "atoml")),
    "improper": ("impropers", ("atomi", "atomj", "atomk", "atoml")),
}


def _topology(block: Any, ends: tuple[str, ...], kinds: np.ndarray, rows: np.ndarray | None = None) -> Any:
    import molpy

    out = molpy.Block()
    for end in ends:
        col = _column(block, end).astype(np.uint64)
        out.insert(end, col if rows is None else col[rows])
    out.insert("type_id", kinds)
    return out


def _partition(styles, block, block_name):
    """Resolve unique source keys once, then scatter Frame IDs in input order."""
    by_name, by_id = {}, {}
    limit = np.iinfo(np.int32).max
    for style in styles:
        for row in style.get_types():
            source = row.params.get("lammps_type_id")
            if source is not None:
                if not isinstance(source, (int, float)) or not 0 <= source <= limit or int(source) != source:
                    raise ForceFieldError(f"{block_name}: {style.name} {row.name} has invalid source ID {source!r}")
                source = int(source)
                by_id.setdefault(source, []).append((style.name, row, source))
            by_name.setdefault(row.name, []).append((style.name, row, source))

    for key in ("type", "type_id"):
        if key in block:
            valid = block.validity(key)
            if valid is not None and not all(valid):
                raise ForceFieldError(f"{block_name} row {list(valid).index(False)}: null {key}")
    labels = _column(block, "type") if "type" in block else None
    ids = _column(block, "type_id") if "type_id" in block else None
    if labels is None and ids is None:
        raise ForceFieldError(f"{block_name} row 0: supply type or type_id")
    if ids is not None:
        if ids.dtype.kind not in "iu":
            raise ForceFieldError(f"{block_name} row 0: supply integer type_id")
        bad = np.flatnonzero((ids < 0) | (ids > limit))
        if bad.size:
            raise ForceFieldError(f"{block_name} row {bad[0]}: type_id {ids[bad[0]]} outside engine range")

    keys, first, inverse = np.unique(labels if labels is not None else ids, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    if ids is not None and labels is not None:
        bad = np.flatnonzero(ids != ids[first][inverse])
        if bad.size:
            i = bad[0]
            raise ForceFieldError(f"{block_name} row {i}: type {labels[i]!s} has conflicting type_id {ids[i]}")

    used = {}
    owners = {}
    free = (i for i in range(limit + 1) if i not in by_id)
    kinds = []
    for key, i in zip(keys.tolist(), first, strict=True):
        matches = (by_name if labels is not None else by_id).get(key, [])
        where = f"{block_name} row {i}: type {key!r}"
        if len(matches) != 1:
            names = ", ".join(name for name, _, _ in matches)
            raise ForceFieldError(f"{where} has competing styles {names}" if names else f"{where} has no definition")
        name, row, source = matches[0]
        kind = int(ids[i]) if ids is not None else source
        if kind is None:
            kind = next(free)
        declared = by_id.get(kind, [])
        if (
            (source is not None and source != kind)
            or len(declared) > 1
            or (declared and source is None)
            or kind in owners
        ):
            others = [owner for owner, _, _ in declared]
            if kind in owners:
                others.append(owners[kind])
            raise ForceFieldError(f"{where} ({name}) conflicts with type_id {kind} {others}")
        owners[kind] = name
        kinds.append(kind)
        used.setdefault(name, []).append((kind, row))
    return used, np.asarray(kinds, dtype=np.uint64)[inverse]


def _mixed_bonded(styles, conv, work, out, units):
    """Compile a partition and attach it to each live evaluator of the block."""
    import molpy

    category = styles[0].category
    block_name, ends = _BLOCKS[category]
    if block_name not in work or not work[block_name].n_rows:
        return {}
    block = work[block_name]
    used, kinds = _partition(styles, block, block_name)
    entries = []
    terms = {}
    for style in styles:
        if style.name not in used:
            continue
        selected = used[style.name]
        ordinal = len(terms)
        try:
            if style.name == "class2":
                term = _class2_table(style, conv, block_name, selected)
                local = [kind for kind, _ in selected]
            else:
                # Form conversion applies to an entire family. Isolate the
                # selected definitions so unrelated signed phases stay intact.
                ff = molpy.ff.forcefield.ForceField(units=units)
                arm = ff.def_style(category, style.name, style.params)
                for _, row in selected:
                    arm.def_type(row.name, *row.endpoints, **row.params)
                target = {("dihedral", "opls"): "multi/harmonic", ("improper", "periodic"): "cvff"}.get(
                    (category, style.name)
                )
                if target:
                    ff = ff.to_form(category, target)
                    arm = ff.get_style(category, target)
                typed = molpy.Frame()
                labels = molpy.Block()
                labels.insert("type", np.asarray([row.name for _, row in selected]))
                typed[block_name] = labels
                ff.materialize_params(typed, prefix=_PREFIX)
                term, local = _bonded_table(arm, conv, typed[block_name], block_name, mixed=True)
        except ValueError as error:
            raise ForceFieldError(f"{block_name} {style.name}: {error}") from error
        entries.extend((kind, ordinal, int(index)) for (kind, _), index in zip(selected, local, strict=True))
        terms[style.name] = term
    mapping = _cpp._BondedTypes(entries)
    for ordinal, term in enumerate(terms.values()):
        mapping.assign(term, ordinal)
    out[block_name] = _topology(block, ends, kinds)
    return terms


def _class2_bonded(style, conv, block, block_name, ends, out):
    if "type_id" not in block:
        raise ForceFieldError(f"{block_name}: supply numeric topology type_id for class2")
    valid = block.validity("type_id")
    if valid is not None and not all(valid):
        raise ForceFieldError(f"{block_name}: every class2 tuple needs a numeric type_id")
    kinds = _column(block, "type_id")
    if kinds.dtype.kind not in "iu" or np.any(kinds < 0) or np.any(kinds > np.iinfo(np.int32).max):
        raise ForceFieldError(f"{block_name}: supply nonnegative integer type IDs in the engine range")
    selected = []
    ids = set()
    for row in style.get_types():
        params = row.params
        key = params.get("lammps_type_id")
        if key is None or not 0 <= key <= np.iinfo(np.int32).max or int(key) != key:
            raise ForceFieldError(f"{block_name}: {row.name} needs a valid lammps_type_id")
        if key in ids:
            raise ForceFieldError(f"{block_name}: duplicate coefficient ID {key:g}")
        ids.add(int(key))
        selected.append((int(key), row))
    missing = set(map(int, np.unique(kinds))) - ids
    if missing:
        raise ForceFieldError(f"{block_name}: missing class2 coefficients for type IDs {sorted(missing)}")
    out[block_name] = _topology(block, ends, kinds.astype(np.uint64))
    return _class2_table(style, conv, block_name, selected)


def _class2_table(style, conv, block_name, selected):
    if style.category == "bond":
        row_class, component = _cpp.BondClass2Coeff, _cpp.BondClass2
        fields = ("r0", "k2", "k3", "k4")
    elif style.category == "angle":
        row_class, component = _cpp.AngleClass2Coeff, _cpp.AngleClass2
        fields = ("theta0", "k2", "k3", "k4", "bb_m", "bb_r1", "bb_r2", "ba_n1", "ba_n2", "ba_r1", "ba_r2")
    elif style.category == "improper":
        row_class, component = _cpp.ImproperClass2Coeff, _cpp.ImproperClass2
        fields = ("k", "chi0", "aa_k1", "aa_k2", "aa_k3", "aa_theta1", "aa_theta2", "aa_theta3")
    else:
        row_class, component = _cpp.DihedralClass2Coeff, _cpp.DihedralClass2
        # fmt: off
        fields = (
            ("k1", "k2", "k3"), ("phi1", "phi2", "phi3"),
            ("mbt_a1", "mbt_a2", "mbt_a3"), "mbt_r2",
            ("ebt_b1", "ebt_b2", "ebt_b3"), ("ebt_c1", "ebt_c2", "ebt_c3"),
            "ebt_r1", "ebt_r3",
            ("at_d1", "at_d2", "at_d3"), ("at_e1", "at_e2", "at_e3"),
            "at_theta1", "at_theta2", "aat_m", "aat_theta1", "aat_theta2",
            "bb13_n", "bb13_r1", "bb13_r3",
        )
        # fmt: on
    dims = conv.dims(style.category, "class2")
    # molpy exposes the cross fields on the numeric row. Equilibrium angles
    # and phases are in degrees. Coefficients already use inverse radians.
    # fmt: off
    dims.update(bb_m="E/L^2", bb_r1="L", bb_r2="L", ba_n1="E/L/A",
                ba_n2="E/L/A", ba_r1="L", ba_r2="L",
                mbt_r2="L", ebt_r1="L", ebt_r3="L", at_theta1="A", at_theta2="A",
                aat_m="E/A^2", aat_theta1="A", aat_theta2="A",
                bb13_n="E/L^2", bb13_r1="L", bb13_r3="L", aa_k1="E/A^2", aa_k2="E/A^2",
                aa_k3="E/A^2", aa_theta1="A", aa_theta2="A", aa_theta3="A")
    # fmt: on
    for prefix, dimension in (("mbt_a", "E/L"), ("ebt_b", "E/L"), ("ebt_c", "E/L"), ("at_d", "E/A"), ("at_e", "E/A")):
        dims.update({f"{prefix}{n}": dimension for n in (1, 2, 3)})
    scales = {
        key: conv.factor(dims[key]) for field in fields for key in ((field,) if isinstance(field, str) else field)
    }
    rows = []
    for key, row in selected:
        params = row.params
        try:
            values = [
                params[field] * scales[field]
                if isinstance(field, str)
                else tuple(params[key] * scales[key] for key in field)
                for field in fields
            ]
        except KeyError as error:
            raise ForceFieldError(f"{block_name}: class2 type {key:g} lacks {error.args[0]}") from error
        rows.append(row_class(int(key), *values))
    return component(rows)


def _bonded(style: Any, conv: _Converter, work: Any, out: Any) -> Any | None:
    """One bonded style → one evaluator over its topology block (or ``None``
    when the frame has no terms of that category)."""
    block_name, ends = _BLOCKS[style.category]
    if block_name not in work or not work[block_name].n_rows:
        return None
    block = work[block_name]
    if style.name == "class2":
        return _class2_bonded(style, conv, block, block_name, ends, out)
    if (style.category, style.name) == ("dihedral", "periodic"):
        dims = conv.dims(style.category, style.name)
        rows, source = _periodic_dihedrals(block, conv.factor(dims["k"]), conv.factor(dims["phase"]))
        if not rows:
            return None
        table, kinds = _kinds(np.asarray(rows, dtype=np.float64))
        out[block_name] = _topology(block, ends, kinds, np.asarray(source))
        return _make_bonded("dihedral", "periodic", table)
    term, kinds = _bonded_table(style, conv, block, block_name, mixed=False)
    out[block_name] = _topology(block, ends, kinds)
    return term


def _bonded_table(style, conv, block, block_name, *, mixed):
    name = "cvff" if (style.category, style.name) == ("improper", "periodic") else style.name
    specs = conv.params(style.category, name)
    dims = {k: s.dim for k, s in specs.items()}

    def col(key: str) -> np.ndarray:
        # A parameter no type states takes the registry's declared default.
        if _PREFIX + key not in block and specs[key].default is not None:
            return np.full(block.n_rows, float(specs[key].default) * conv.factor(dims[key]))
        return _dense(block, _PREFIX + key, block_name) * conv.factor(dims[key])

    if style.category == "dihedral" and style.name == "periodic":
        rows, source = _periodic_dihedrals(block, conv.factor(dims["k"]), conv.factor(dims["phase"]))
        terms = [[] for _ in range(block.n_rows)]
        for row, (k, n, phase) in zip(source, rows, strict=True):
            terms[row].append(_cpp.TorsionTerm(k, _multiplicity(n), phase))
        return _cpp._DihedralFourier(terms), range(block.n_rows)
    if style.category == "dihedral" and style.name == "multi/harmonic":
        columns = [col(f"a{i}") for i in range(1, 6)]
    elif style.category == "dihedral":  # charmm
        if np.any(col("w") != 0.0):
            raise ForceFieldError("dihedral charmm: a nonzero 1-4 weight 'w' is not translated")
        columns = [col("k"), col("periodicity"), col("phase")]
    elif style.category == "improper" and name == "cvff":
        columns = [col("k"), col("sign"), col("periodicity")]
    elif style.category == "improper":  # harmonic
        columns = [col("k"), col("chi0")]
    elif style.category == "angle":
        columns = [col("k"), col("theta0")]
    else:  # bond harmonic
        columns = [col("k"), col("r0")]
    table, kinds = _kinds(np.stack(columns, axis=1))
    return _make_bonded(style.category, name, table, mixed=mixed), kinds


def _make_bonded(category: str, name: str, t: np.ndarray, *, mixed=False) -> Any:
    if category == "bond":
        return (_cpp._BondHarmonic if mixed else _cpp.BondHarmonic)(list(t[:, 0]), list(t[:, 1]))
    if category == "angle":
        return (_cpp._AngleHarmonic if mixed else _cpp.AngleHarmonic)(list(t[:, 0]), list(t[:, 1]))
    if category == "dihedral" and name == "multi/harmonic":
        return (_cpp._DihedralMultiHarmonic if mixed else _cpp.DihedralMultiHarmonic)(t.tolist())
    if category == "dihedral":
        if mixed:
            return _cpp._DihedralFourier([[_cpp.TorsionTerm(k, _multiplicity(n), phase)] for k, n, phase in t])
        return _cpp.DihedralCharmm(list(t[:, 0]), [_multiplicity(n) for n in t[:, 1]], list(t[:, 2]))
    if name == "cvff":
        if not np.isin(t[:, 1], (-1, 1)).all():
            raise ForceFieldError("CVFF improper sign must be -1 or +1")
        if not np.isin(t[:, 2], range(7)).all():
            raise ForceFieldError("CVFF improper periodicity must be an integer from 0 through 6")
        return (_cpp._ImproperCvff if mixed else _cpp.ImproperCvff)(
            list(t[:, 0]), [int(d) for d in t[:, 1]], [int(n) for n in t[:, 2]]
        )
    return (_cpp._ImproperHarmonic if mixed else _cpp.ImproperHarmonic)(list(t[:, 0]), list(t[:, 1]))


def _multiplicity(n: float) -> int:
    if n < 1 or n != math.floor(n):
        raise ForceFieldError(f"dihedral multiplicity {n} is not a positive integer")
    return int(n)


def _periodic_dihedrals(block: Any, f_k: float, f_phase: float):
    """``dihedral periodic``: one CHARMM-form row per nonzero term."""
    first_k = _dense(block, _PREFIX + "k1", "dihedrals")
    # Discover terms from all three fields so an absent amplitude cannot
    # hide a stated periodicity or phase. A null cell is also absent.
    terms = {
        int(match[1]) for key in block if (match := re.fullmatch(rf"{_PREFIX}(?:k|periodicity|phase)([0-9]+)", key))
    }

    def optional(key):
        if key not in block:
            return [None] * block.n_rows
        values = _column(block, key)
        valid = block.validity(key)
        return values if valid is None else np.where(valid, values, None)

    rows: list[tuple[float, float, float]] = []
    source: list[int] = []
    for i in sorted(terms):
        amplitudes = first_k if i == 1 else optional(f"{_PREFIX}k{i}")
        periods = optional(f"{_PREFIX}periodicity{i}")
        phases = optional(f"{_PREFIX}phase{i}")
        for row, (k, n, phase) in enumerate(zip(amplitudes, periods, phases, strict=True)):
            if k is None:
                if n is not None or phase is not None:
                    raise ForceFieldError(f"dihedrals: no 'k{i}' parameter for type '{block['type'][row]}'")
                continue
            if k == 0.0:
                continue
            if n is None:
                raise ForceFieldError(f"dihedrals: no 'periodicity{i}' parameter for type '{block['type'][row]}'")
            _multiplicity(n)
            rows.append((float(k) * f_k, float(n), 0.0 if phase is None else float(phase) * f_phase))
            source.append(row)
    return rows, source


__all__ = ["Compiled", "ForceFieldError", "compile", "compile_martini3"]
