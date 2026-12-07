"""gpu4pyscf density functional theory for QM-only and QM/MM dynamics.

``GPU4PySCFCalculator`` is an ASE energy/force calculator.  An isolated molecule or
cluster uses gpu4pyscf molecular DFT; ``atoms.pbc`` selects a periodic cell at the
Gamma point (gpu4pyscf.pbc).  It drives QM-only dynamics and mechanical QM/MM, where
it takes the place of an MLIP in the same OpenMM PythonForce.

Electrostatic-embedding QM/MM uses :meth:`GPU4PySCFCalculator.electrostatic`: the QM
density and nuclei interact with every MM charge of the periodic box through the
Ewald QM/MM of gpu4pyscf (Li and Chan, J. Chem. Theory Comput. 2025,
doi:10.1021/acs.jctc.4c01698).  It returns the QM-QM and QM-MM electrostatic energy
with forces on the QM atoms, the link caps and the MM charges; OpenMM keeps the MM-MM
terms and the QM-MM Lennard-Jones terms.

pyscf, gpu4pyscf and CuPy are imported at the first evaluation, so the option tables
and their validation load without them.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Dict, Optional

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

# Same default level of theory as pdb2reaction's DFT backend.
DEFAULT_FUNC_BASIS = "wb97m-v/def2-svp"

# engine.dft options.  The SCF and Ewald settings follow Li and Chan 2025 (density fitting,
# 1e-10 Hartree energy and 1e-6 orbital-gradient convergence, an always stable predictor-corrector
# density guess from the previous four steps, Gaussian MM charges with covalent-radius widths).
DFT_KW: Dict[str, Any] = {
    "density_fit": "auto",      # density fitting with the basis set's default auxiliary basis;
                                # auto = on for a molecule; for a periodic cell, on (GDF) with
                                # exact exchange (HF, hybrids) and off (FFTDF) without it
    "multigrid": True,          # periodic Kohn-Sham cell without density fitting: multigrid integration
    "auxbasis": None,           # explicit auxiliary basis; None => pyscf default for the basis
    "grid_level": 3,            # DFT integration grid (pdb2reaction default)
    "nlc_grid_level": 1,        # VV10 grid (pyscf default)
    "conv_tol": 1e-10,          # SCF energy convergence (Hartree)
    "conv_tol_grad": 1e-6,      # SCF orbital-gradient convergence
    "max_cycle": 100,
    "dm_extrapolation": "aspc", # aspc | previous | none: initial density of each MD step
    "reset_displacement_ang": 0.5,  # restart from a fresh guess when an atom moved further than this
    "pseudo": None,             # periodic only: pseudopotential, e.g. gth-pbe with a GTH basis
    "solvent": None,            # non-periodic QM-only: implicit solvent name (e.g. water); None = vacuum
    "solvent_model": "smd",     # smd | pcm (gpu4pyscf C-PCM with the solvent's dielectric constant)
    "mm_charges": "gaussian",   # electrostatic QM/MM: gaussian (covalent-radius width) | point
    "rcut_hcore_ang": "auto",   # exact MM potential within this radius of the QM centre;
                                # auto = largest QM-atom distance from the centre + 10 A, at least 12 A,
                                # fixed at the first evaluation
    "rcut_ewald_ang": None,     # real-space Ewald cutoff; None => gpu4pyscf default (half the box)
    "verbose": 0,               # pyscf verbosity
}

_DM_EXTRAPOLATION = ("aspc", "previous", "none")
_MM_CHARGES = ("gaussian", "point")
_SOLVENT_MODELS = ("smd", "pcm")
_ASPC_ORDER = 2  # Kolafa's ASPC with k = 2 uses the four previous densities.


def split_func_basis(func_basis: Optional[str]) -> tuple:
    """Split ``'functional/basis'`` (e.g. ``'wb97m-v/def2-svp'``) into its two parts."""
    text = str(func_basis or DEFAULT_FUNC_BASIS).strip()
    xc, sep, basis = text.partition("/")
    if not sep or not xc.strip() or not basis.strip():
        raise ValueError(f"engine.ml_model for mlip 'dft' must be 'functional/basis', got {func_basis!r}")
    return xc.strip(), basis.strip()


def resolve_dft_options(options: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge ``engine.dft`` over :data:`DFT_KW` and validate every value."""
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError("engine.dft must be a mapping of DFT options")
    unknown = set(options) - set(DFT_KW)
    if unknown:
        raise ValueError(f"unknown engine.dft key(s) {sorted(unknown)}; allowed: {sorted(DFT_KW)}")
    out = {**DFT_KW, **options}
    if not isinstance(out["density_fit"], bool) and out["density_fit"] != "auto":
        raise ValueError("engine.dft.density_fit must be true, false or 'auto'")
    if not isinstance(out["multigrid"], bool):
        raise ValueError("engine.dft.multigrid must be true or false")
    for key in ("grid_level", "nlc_grid_level", "max_cycle", "verbose"):
        value = out[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"engine.dft.{key} must be a nonnegative integer")
    for key in ("conv_tol", "conv_tol_grad", "reset_displacement_ang"):
        value = out[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"engine.dft.{key} must be positive and finite")
    if out["dm_extrapolation"] not in _DM_EXTRAPOLATION:
        raise ValueError(f"engine.dft.dm_extrapolation must be one of {_DM_EXTRAPOLATION}")
    if out["mm_charges"] not in _MM_CHARGES:
        raise ValueError(f"engine.dft.mm_charges must be one of {_MM_CHARGES}")
    for key in ("rcut_hcore_ang", "rcut_ewald_ang"):
        value = out[key]
        if value is None or (key == "rcut_hcore_ang" and value == "auto"):
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"engine.dft.{key} must be a positive length in Angstrom"
                             + (" or 'auto'" if key == "rcut_hcore_ang" else " or null"))
    for key in ("auxbasis", "pseudo", "solvent"):
        if out[key] is not None and not isinstance(out[key], str):
            raise ValueError(f"engine.dft.{key} must be a string or null")
    if out["solvent_model"] not in _SOLVENT_MODELS:
        raise ValueError(f"engine.dft.solvent_model must be one of {_SOLVENT_MODELS}")
    return out


def check_periodic_dft(ml_model: Optional[str], options: Optional[Dict[str, Any]]) -> None:
    """Periodic DFT needs an explicit functional without VV10 and no implicit solvent.

    gpu4pyscf 1.9.3 has no periodic VV10 nuclear gradient, so the molecular default
    (wb97m-v) cannot drive periodic dynamics.
    """
    if ml_model is None or str(ml_model).strip() in ("", "auto"):
        raise ValueError("periodic DFT needs an explicit engine.ml_model 'functional/basis' without VV10 "
                         "nonlocal correlation (gpu4pyscf has no periodic VV10 gradient), e.g. pbe/gth-dzvp "
                         "with engine.dft.pseudo: gth-pbe")
    xc, _ = split_func_basis(ml_model)
    problem = _periodic_xc_problem(xc)
    if problem:
        raise ValueError(problem)
    if resolve_dft_options(options)["solvent"]:
        raise ValueError("engine.dft.solvent applies to non-periodic QM-only dynamics, not to a periodic cell")


def _periodic_xc_problem(xc: str) -> Optional[str]:
    """Why ``xc`` cannot give periodic forces in gpu4pyscf, or None when it can.

    pyscf reads a ``-d3bj`` or ``-d4`` suffix as a dispersion correction (``wb97x-d3bj``
    is wB97X-V without VV10 plus D3(BJ)); gpu4pyscf has no periodic gradient for either
    VV10 or the dispersion correction.
    """
    if xc.upper() == "HF":
        return None
    from pyscf.dft import libxc
    from pyscf.scf import dispersion
    base, nlc, disp = dispersion.parse_dft(xc)
    if disp:
        return (f"periodic DFT: {xc!r} adds a {disp} dispersion correction, which has no periodic gradient "
                "in gpu4pyscf; choose a functional without it")
    if nlc is not False and libxc.is_nlc(base):
        return (f"periodic DFT: {xc!r} contains VV10 nonlocal correlation, which has no periodic gradient "
                "in gpu4pyscf; choose a functional without it")
    return None


def _exact_exchange(xc: str) -> bool:
    """Whether ``xc`` has exact exchange (HF, global or range-separated hybrid)."""
    if xc.upper() == "HF":
        return True
    from pyscf.dft import libxc
    return bool(libxc.is_hybrid_xc(xc))


def _aspc_coefficients(k: int = _ASPC_ORDER) -> list:
    """Kolafa's always stable predictor-corrector weights for the k+2 previous densities."""
    return [(-1) ** (j + 1) * j * math.comb(2 * k + 4, k + 2 - j) / math.comb(2 * k + 2, k + 1)
            for j in range(1, k + 3)]


class _DensityHistory:
    """Initial density for the next SCF from the converged densities of previous steps.

    Densities in an atom-centred basis do not change under a rigid translation, so the
    restart test uses displacements with the mean displacement removed: a lattice shift
    of the whole QM region keeps the history.
    """

    def __init__(self, method: str, reset_displacement_ang: float):
        self.method = method
        self.reset_displacement = float(reset_displacement_ang)
        self.coefficients = _aspc_coefficients()
        self.items: deque = deque(maxlen=len(self.coefficients))
        self.key = None

    def predict(self, key, positions):
        if self.method == "none" or key != self.key or not self.items:
            return None
        delta = positions - self.items[-1][0]
        delta -= delta.mean(axis=0)
        if float(np.max(np.linalg.norm(delta, axis=1))) > self.reset_displacement:
            self.items.clear()
            return None
        if self.method == "aspc" and len(self.items) == self.items.maxlen:
            guess = None
            for weight, (_, dm) in zip(self.coefficients, reversed(self.items)):
                guess = weight * dm if guess is None else guess + weight * dm
            return guess
        return self.items[-1][1]

    def push(self, key, positions, dm):
        if key != self.key:
            self.items.clear()
            self.key = key
        self.items.append((np.array(positions, dtype=float), dm))


def _to_numpy(value) -> np.ndarray:
    return np.asarray(value.get() if hasattr(value, "get") else value, dtype=float)


def _environment_cusolver() -> Optional[str]:
    """Path of libcusolver inside the active environment, or None."""
    import os
    import re
    import sys
    from pathlib import Path
    try:
        from cuda.pathfinder import load_nvidia_dynamic_lib
        found = load_nvidia_dynamic_lib("cusolver").abs_path
        if found:
            return str(found)
    except Exception:
        pass
    best = None
    for prefix in (sys.prefix, os.environ.get("CONDA_PREFIX")):
        if not prefix:
            continue
        for path in Path(prefix, "lib").glob("libcusolver.so.*"):
            match = re.fullmatch(r"libcusolver\.so\.(\d+)", path.name)
            if match and (best is None or int(match.group(1)) > best[0]):
                best = (int(match.group(1)), str(path))
    return None if best is None else best[1]


def _nvrtc_mismatch(cuda_runtime: int, nvrtc_version: tuple) -> Optional[str]:
    """Why cupy cannot compile kernels with the NVRTC already in the process, or None.

    cupy compiles against the headers of its own CUDA major version but reuses an NVRTC that is
    already loaded, and OpenMM's CUDA plugin loads its NVRTC at ``import openmm``.  A CUDA 12
    OpenMM build with a CUDA 13 cupy therefore fails at the first kernel compile.
    """
    major = int(nvrtc_version[0])
    if major == int(cuda_runtime) // 1000:
        return None
    return (f"gpu4pyscf's cupy is built for CUDA {int(cuda_runtime) // 1000}, but NVRTC "
            f"{major}.{int(nvrtc_version[1])} was loaded first (OpenMM's CUDA plugin loads its NVRTC on "
            f"import); install the qm extra for the CUDA version of OpenMM: `pip install \"fescape[md,qm-cuda{major}]\"`")


def _import_gpu4pyscf():
    """Import gpu4pyscf, letting it find the environment's libcusolver.

    gpu4pyscf opens libcusolver through ``ctypes.util.find_library``, which reads the
    system library cache; a node without a registered CUDA toolkit then fails although
    the environment ships the library.  Answer that one lookup during the import only.
    """
    import ctypes.util
    import importlib
    import sys
    if "gpu4pyscf" in sys.modules:
        return sys.modules["gpu4pyscf"]
    system_lookup = ctypes.util.find_library
    library = None if system_lookup("cusolver") else _environment_cusolver()
    if library is not None:
        ctypes.util.find_library = lambda name: library if name == "cusolver" else system_lookup(name)
    try:
        module = importlib.import_module("gpu4pyscf")
    except ImportError as exc:
        raise ImportError(
            "engine.mlip 'dft' needs gpu4pyscf and the CUDA libraries: install the extra matching the "
            "NVIDIA driver (`pip install \"fescape[md,qm-cuda13]\"` or `qm-cuda12`). Missing: " + str(exc)) from exc
    finally:
        ctypes.util.find_library = system_lookup
    from cupy.cuda import nvrtc, runtime
    problem = _nvrtc_mismatch(runtime.runtimeGetVersion(), nvrtc.getVersion())
    if problem:
        raise ImportError(problem)
    return module


class GPU4PySCFCalculator(Calculator):
    """ASE calculator for gpu4pyscf DFT (molecular, or periodic when ``atoms.pbc`` is set).

    Charge and spin multiplicity are read from ``atoms.info['charge']`` and
    ``atoms.info['spin']`` at every evaluation, as for the MLIP calculators.  A
    multiplicity above 1 uses unrestricted Kohn-Sham.
    """

    implemented_properties = ["energy", "forces"]

    def __init__(self, func_basis: Optional[str] = None, options: Optional[Dict[str, Any]] = None):
        super().__init__()
        self.xc, self.basis = split_func_basis(func_basis)
        self.options = resolve_dft_options(options)
        self.history = _DensityHistory(self.options["dm_extrapolation"],
                                       self.options["reset_displacement_ang"])
        self.last = {}
        self._check_xc()
        if self.options["solvent"]:
            _import_gpu4pyscf()
            from gpu4pyscf.solvent._solvent_data import resolve_solvent_name
            resolve_solvent_name(self.options["solvent"])  # raises on an unknown solvent before any SCF

    # --- ASE interface ---------------------------------------------------------------------------
    def calculate(self, atoms=None, properties=("energy",), system_changes=None):
        import ase.units

        super().calculate(atoms, properties, system_changes or all_changes)
        atoms = self.atoms
        periodic = bool(np.any(atoms.pbc))
        cell = np.asarray(atoms.cell.array, float) if periodic else None
        if periodic and (not np.all(atoms.pbc) or abs(np.linalg.det(cell)) < 1e-6):
            raise ValueError("periodic DFT needs a full three-dimensional cell")
        energy, grad, _ = self._run(atoms.numbers, atoms.positions,
                                    int(atoms.info.get("charge", 0)), int(atoms.info.get("spin", 1)),
                                    cell=cell)
        self.results = {"energy": energy * ase.units.Hartree,
                        "forces": -grad * ase.units.Hartree / ase.units.Bohr}

    # --- electrostatic QM/MM ---------------------------------------------------------------------
    def electrostatic(self, numbers, qm_positions_ang, charge, multiplicity, mm_positions_ang,
                      mm_charges, mm_radii_ang, box_ang, rcut_hcore_ang, rcut_ewald_ang=None):
        """QM/MM electrostatic energy (Hartree) and gradients (Hartree/Bohr) on QM atoms and MM charges.

        ``mm_positions_ang`` must already be the images closest to the QM centre.
        """
        if self.options["solvent"]:
            raise ValueError("engine.dft.solvent (implicit solvent) cannot be combined with QM/MM")
        mm = dict(coords=np.asarray(mm_positions_ang, float), charges=np.asarray(mm_charges, float),
                  radii=None if mm_radii_ang is None else np.asarray(mm_radii_ang, float),
                  box=np.asarray(box_ang, float), rcut_hcore=float(rcut_hcore_ang),
                  rcut_ewald=None if rcut_ewald_ang is None else float(rcut_ewald_ang))
        return self._run(numbers, qm_positions_ang, int(charge), int(multiplicity), mm=mm)

    # --- SCF -------------------------------------------------------------------------------------
    def _check_xc(self):
        if self.xc.upper() == "HF":
            return
        from pyscf.dft import libxc
        libxc.parse_xc(self.xc)  # raises on an unknown functional before any GPU work

    def _build_method(self, numbers, positions, charge, multiplicity, cell=None):
        from ase.data import chemical_symbols

        _import_gpu4pyscf()
        opt = self.options
        atom = [(chemical_symbols[int(z)], tuple(map(float, p))) for z, p in zip(numbers, positions)]
        unrestricted = multiplicity != 1
        hf = self.xc.upper() == "HF"
        if cell is None:
            from pyscf import gto
            from gpu4pyscf import dft, scf
            system = gto.M(atom=atom, basis=self.basis, charge=charge, spin=multiplicity - 1,
                           unit="Angstrom", verbose=opt["verbose"])
            if hf:
                mf = scf.UHF(system) if unrestricted else scf.RHF(system)
            else:
                mf = (dft.UKS if unrestricted else dft.RKS)(system, xc=self.xc)
        else:
            from pyscf.pbc import gto as pbcgto
            from gpu4pyscf.pbc import dft as pbcdft, scf as pbcscf
            problem = _periodic_xc_problem(self.xc)
            if problem:
                raise ValueError(f"{problem} (gpu4pyscf {self._version()})")
            system = pbcgto.Cell()
            system.atom = atom
            system.a = np.asarray(cell, float)
            system.unit = "Angstrom"
            system.basis = self.basis
            if opt["pseudo"]:
                system.pseudo = opt["pseudo"]
            system.charge = charge
            system.spin = multiplicity - 1
            system.verbose = opt["verbose"]
            system.build()
            if hf:
                mf = pbcscf.UHF(system) if unrestricted else pbcscf.RHF(system)
            else:
                mf = (pbcdft.UKS if unrestricted else pbcdft.RKS)(system, xc=self.xc)
        if not hf:
            mf.grids.level = opt["grid_level"]
            if hasattr(mf, "nlcgrids") and cell is None:
                mf.nlcgrids.level = opt["nlc_grid_level"]
        if opt["density_fit"] == "auto":
            # FFTDF exchange for a periodic cell is far slower than GDF and runs out of GPU memory
            density_fit = cell is None or _exact_exchange(self.xc)
        else:
            density_fit = opt["density_fit"]
        if density_fit:
            mf = mf.density_fit(auxbasis=opt["auxbasis"]) if opt["auxbasis"] else mf.density_fit()
        elif cell is not None and opt["multigrid"] and not hf:
            mf = mf.multigrid_numint()
        if opt["solvent"]:
            if cell is not None:
                raise ValueError("engine.dft.solvent applies to non-periodic QM-only dynamics, not to a periodic cell")
            from gpu4pyscf import solvent
            if opt["solvent_model"] == "smd":
                mf = solvent.SMD(mf, solvent=opt["solvent"])
            else:
                mf = solvent.PCM(mf)
                mf.with_solvent.solvent = opt["solvent"]
        mf.conv_tol = opt["conv_tol"]
        mf.conv_tol_grad = opt["conv_tol_grad"]
        mf.max_cycle = opt["max_cycle"]
        mf.chkfile = None
        mf.verbose = opt["verbose"]
        return mf

    @staticmethod
    def _version() -> str:
        try:
            import gpu4pyscf
            return gpu4pyscf.__version__
        except Exception:  # pragma: no cover
            return "unknown"

    def _run(self, numbers, positions, charge, multiplicity, cell=None, mm=None):
        numbers = np.asarray(numbers, int)
        positions = np.asarray(positions, float)
        if multiplicity < 1:
            raise ValueError("spin multiplicity must be a positive integer")
        key = (tuple(numbers.tolist()), charge, multiplicity, cell is not None, mm is not None)
        guess = self.history.predict(key, positions)
        for attempt, dm0 in enumerate((guess, None) if guess is not None else (None,)):
            mf = self._build_method(numbers, positions, charge, multiplicity, cell)
            if mm is not None:
                mf = self._add_mm(mf, mm)
            try:
                energy = float(mf.kernel(dm0=dm0))
            except AssertionError as exc:  # gpu4pyscf's QM/MM geometry checks
                raise RuntimeError(f"gpu4pyscf QM/MM setup failed: {exc}") from exc
            if mf.converged:
                break
        else:
            raise RuntimeError(f"SCF did not converge in {self.options['max_cycle']} cycles "
                               "(from the extrapolated and from a fresh initial density)")
        dm = mf.make_rdm1()
        grad_method = mf.nuc_grad_method()
        grad_qm = _to_numpy(grad_method.kernel())[:len(numbers)]
        grad_mm = None
        if mm is not None:
            grad_mm = (_to_numpy(grad_method.grad_nuc_mm()) + _to_numpy(grad_method.grad_hcore_mm(dm))
                       + _to_numpy(grad_method.de_ewald_mm))
        self.history.push(key, positions, dm)
        self.last = {"energy_hartree": energy, "scf_cycles": getattr(mf, "cycles", None),
                     "initial_density": "fresh" if dm0 is None else self.options["dm_extrapolation"]}
        return energy, grad_qm, grad_mm

    def _add_mm(self, mf, mm):
        from gpu4pyscf.qmmm.pbc.itrf import add_mm_charges
        return add_mm_charges(mf, mm["coords"], mm["box"], mm["charges"], radii=mm["radii"],
                              rcut_ewald=mm["rcut_ewald"], rcut_hcore=mm["rcut_hcore"], unit="Angstrom")


def build_dft_calculator(func_basis: Optional[str] = None, options: Optional[Dict[str, Any]] = None,
                         device: str = "auto") -> GPU4PySCFCalculator:
    """Return the gpu4pyscf ASE calculator; gpu4pyscf runs on the current CUDA device only."""
    if str(device).lower() == "cpu":
        raise ValueError("engine.mlip 'dft' runs gpu4pyscf and needs engine.device 'auto' or 'cuda'")
    return GPU4PySCFCalculator(func_basis, options)


# --- electrostatic embedding in OpenMM ------------------------------------------------------------

def minimum_image(vectors: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Reduce displacement vectors to the nearest image for an OpenMM reduced-form box."""
    out = np.array(vectors, dtype=float)
    for k in (2, 1, 0):
        out -= np.outer(np.round(out[:, k] / box[k, k]), box[k])
    return out


def nearest_lattice_image_distance(qm_positions: np.ndarray, box: np.ndarray) -> float:
    """Smallest distance between the QM centre and any QM atom of a neighbouring periodic image."""
    centre = qm_positions.mean(axis=0)
    shifts = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
                       if (i, j, k) != (0, 0, 0)], float) @ box
    rel = qm_positions - centre
    return float(np.min(np.linalg.norm(rel[None, :, :] + shifts[:, None, :], axis=-1)))


class ElectrostaticCallback:
    """OpenMM PythonForce callback for electrostatic-embedding QM/MM over the full state."""

    def __init__(self, calculator, numbers, qm_particles, num_particles, charge, multiplicity,
                 coordinate_transform=None):
        self.calculator = calculator
        self.numbers = np.asarray(numbers, int)
        self.qm_particles = np.asarray(qm_particles, int)
        self.num_particles = int(num_particles)
        self.charge = int(charge)
        self.multiplicity = int(multiplicity)
        self.coordinate_transform = coordinate_transform
        self.mm_particles = None
        self.mm_charges = None
        self.mm_radii = None
        self.settings: Dict[str, Any] = {}
        self.evaluation = 0

    def set_mm(self, particles, charges, radii):
        self.mm_particles = np.asarray(particles, int)
        self.mm_charges = np.asarray(charges, float)
        self.mm_radii = None if radii is None else np.asarray(radii, float)

    def _rcut_hcore(self, qm_positions, box):
        opt = self.calculator.options
        if "rcut_hcore_ang" not in self.settings:
            value = opt["rcut_hcore_ang"]
            if value == "auto":
                radius = float(np.max(np.linalg.norm(qm_positions - qm_positions.mean(axis=0), axis=1)))
                value = max(12.0, radius + 10.0)
            self.settings["rcut_hcore_ang"] = float(value)
            self.settings["rcut_ewald_ang"] = opt["rcut_ewald_ang"]
        rcut = self.settings["rcut_hcore_ang"]
        image = nearest_lattice_image_distance(qm_positions, box)
        if image <= rcut:
            raise ValueError(
                f"electrostatic QM/MM: a periodic image of the QM region lies {image:.2f} A from the QM "
                f"centre, inside rcut_hcore = {rcut:.2f} A; use a larger box or a smaller "
                "engine.dft.rcut_hcore_ang")
        return rcut

    def __call__(self, state):
        import ase.units
        from openmm import unit
        from .mlmm import _require_finite_component, _require_openmm_force_range

        if self.mm_particles is None:
            raise RuntimeError("electrostatic QM/MM callback has no MM charges")
        self.evaluation += 1
        positions = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        box = np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom), float)
        transform = self.coordinate_transform
        if transform is None:
            qm = positions[self.qm_particles]
        elif getattr(transform, "requires_full_state", False):
            qm = np.asarray(transform(positions, box), float)
        else:
            qm = np.asarray(transform(positions[self.qm_particles], box), float)
        _require_finite_component("E_QM positions", qm, self.evaluation)
        centre = qm.mean(axis=0)
        mm = centre + minimum_image(positions[self.mm_particles] - centre, box)
        rcut = self._rcut_hcore(qm, box)
        energy, grad_qm, grad_mm = self.calculator.electrostatic(
            self.numbers, qm, self.charge, self.multiplicity, mm, self.mm_charges, self.mm_radii,
            box, rcut, self.settings["rcut_ewald_ang"])
        kj = ase.units.Hartree / (ase.units.kJ / ase.units.mol)
        energy = energy * kj
        force_scale = -kj / (ase.units.Bohr * 0.1)  # Hartree/Bohr -> kJ/mol/nm, sign to force
        forces = np.zeros((self.num_particles, 3))
        forces[self.qm_particles] += grad_qm * force_scale
        np.add.at(forces, self.mm_particles, grad_mm * force_scale)
        _require_finite_component("E_QM energy", energy, self.evaluation)
        _require_finite_component("E_QM forces", forces, self.evaluation)
        _require_openmm_force_range("E_QM forces", forces, self.evaluation)
        return energy, forces
