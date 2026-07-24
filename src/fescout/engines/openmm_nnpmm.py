"""OpenMM NNP/MM engine.

ML/MM molecular dynamics in a **periodic solvent box** (PME), nothing frozen. The MM subsystem (AMBER
prmtop) runs on OpenMM with PME; fescout's own additive mechanical-embedding engine (fescout.mlmm) supplies
E_ML + E_MM + E_ML-MM — ``carve_mm_system`` removes the ML region's internal MM terms and excludes ML-ML
nonbonded (keeping the ML-MM coupling at MM level), and a per-step ``openmm.PythonForce`` adds E_ML from the
backend MLIP (no openmm-ml, no TorchScript / NNPOps). CV restraints are OpenMM custom forces with global
parameters updated per iteration (no system rebuild).

All heavy imports (openmm, torch, fairchem) are local so the rest of fescout imports without them. Unit
bridge: OpenMM uses nm / kJ/mol; the SMwST/FES algorithm uses Angstrom (distance CVs), radian (torsion CVs)
and kcal/mol force constants.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from ..backends import build_ase_calculator, resolve_md_precision, resolve_mlip
from ..cv import CVSet
from ..engine_defaults import ENGINE_KW, merged
from .base import MDEngine

NM_PER_ANG = 0.1
ANG_PER_NM = 10.0
KJ_PER_KCAL = 4.184
KSPRING_KCALA2_TO_KJNM2 = KJ_PER_KCAL / (NM_PER_ANG ** 2)  # kcal/mol/Ang^2 -> kJ/mol/nm^2

# CV kinds the engine can apply an OpenMM restraint force for. SMwST/umbrella restrain EVERY CV, so a CV
# whose kind is outside this set cannot be driven — reject it up front (before any prmtop/GPU work) with a
# clear message instead of failing deep inside build(). "coordination" has a value() (usable as a readout)
# but no restraint force, so it is not a valid SMwST/FES collective variable.
RESTRAINABLE_KINDS = ("distance", "distance_difference", "torsion")


def _import_openmm():
    try:
        import openmm as mm
        import openmm.app as app
        from openmm import unit
        return mm, app, unit
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "fescout needs the conda MD stack (OpenMM). Create it from environment.yml: "
            "`conda env create -f environment.yml`. Missing: " + str(exc)
        ) from exc


class OpenMMEngine(MDEngine):
    """ML/MM MD engine: periodic box, PME, no freezing. mlip = 'mace' | 'uma' | 'orb' (ASE backends) or
    'mm' (pure MM, no ML potential). See fescout.backends."""

    def __init__(self, cvset: CVSet, prmtop: str, ml_atoms: Sequence[int],
                 coords: Optional[str] = None, engine_kw: Optional[dict] = None):
        super().__init__(cvset)
        bad = [cv.name for cv in cvset.cvs if cv.kind not in RESTRAINABLE_KINDS]
        if bad:
            raise NotImplementedError(
                f"OpenMMEngine cannot restrain CV(s) {bad} of kind outside {RESTRAINABLE_KINDS}; "
                "SMwST/umbrella require a restraint on every CV. 'coordination' has no restraint force."
            )
        self.prmtop_path = prmtop
        self.coords_path = coords
        self.ml_atoms = [int(a) for a in ml_atoms]
        self.cfg = merged(ENGINE_KW, engine_kw)
        self._built = False
        self.context = None
        self.integrator = None
        self.system = None
        self.topology = None  # set in build(); the recorder's DCD writer needs it
        self.platform_name: Optional[str] = None
        self._restraint_names: List[tuple] = []

    # --- build -----------------------------------------------------------------------------------
    def build(self, positions_ang: Optional[np.ndarray] = None) -> None:
        mm, app, unit = _import_openmm()

        prm = app.AmberPrmtopFile(self.prmtop_path)
        self.topology = prm.topology
        inpcrd = None
        if self.coords_path:
            if self.coords_path.endswith((".rst7", ".inpcrd", ".ncrst")):
                inpcrd = app.AmberInpcrdFile(self.coords_path)
            else:
                inpcrd = app.PDBFile(self.coords_path)

        try:
            constraints = {"HBonds": app.HBonds, "AllBonds": app.AllBonds,
                           None: None, "None": None}[self.cfg["constraints"]]
        except KeyError:
            raise ValueError(f"unknown engine.constraints {self.cfg['constraints']!r}; "
                             "use 'None' (required for ML/MM), 'HBonds', or 'AllBonds'") from None
        # ML/MM MD is always a periodic solvent box with PME — no cluster/droplet modes, no freezing.
        rigid_water = bool(self.cfg["rigid_water"])
        # SETTLE is right for BULK water (OPC/TIP3P/TIP4P are parameterized AS rigid models; letting their
        # geometry fluctuate under the prmtop's incidental bond/angle terms makes an unvalidated water model
        # and moves the 4-point virtual site, changing the multipoles). But a water INSIDE the ML region is
        # part of the reaction and must be free. flexibleConstraints=True keeps the bond/angle terms that
        # createSystem would otherwise delete for a constrained bond, so removing those constraints leaves a
        # properly parameterized flexible water rather than an unbound one.
        ml_water = self._ml_region_water_atoms(prm.topology)
        free_ml_water = bool(ml_water) and rigid_water
        mm_system = prm.createSystem(
            nonbondedMethod=app.PME,
            nonbondedCutoff=self.cfg["nonbonded_cutoff_nm"] * unit.nanometer,
            constraints=constraints, rigidWater=rigid_water,
            flexibleConstraints=free_ml_water,
        )
        if free_ml_water:
            drop = [i for i in range(mm_system.getNumConstraints())
                    if {mm_system.getConstraintParameters(i)[0],
                        mm_system.getConstraintParameters(i)[1]} & ml_water]
            for i in reversed(drop):            # reverse order: removal renumbers every later constraint
                mm_system.removeConstraint(i)
            warnings.warn(
                f"{len(ml_water)} atom(s) of {len(ml_water) // 3 or 1} water molecule(s) are inside the ML "
                f"region; freed {len(drop)} SETTLE constraint(s) so the MLIP governs them. Bulk water stays "
                "rigid.", stacklevel=2)
        self._assert_ml_region_unconstrained(mm_system)
        # Reference geometry for the ML-ML exclusion criterion (which pairs the MLIP actually supplies).
        ref_ang = (np.asarray(positions_ang, float) if positions_ang is not None
                   else np.asarray(inpcrd.positions.value_in_unit(unit.angstrom)) if inpcrd is not None
                   else None)
        system = self._make_mixed_system(prm.topology, mm_system, positions_ang=ref_ang)
        self._add_cv_restraints(system)
        self.system = system

        # Resolve the run's starting geometry BEFORE choosing a platform, so the platform probe (one force
        # eval, in select_platform) runs on the real coordinates — an all-zero-coordinate probe collapses
        # the ML region onto the origin and fails the MLIP forward for a reason unrelated to the platform.
        from .._omm import input_box
        if positions_ang is not None:
            pos = np.asarray(positions_ang, float) * NM_PER_ANG * unit.nanometer
            box = input_box(inpcrd) if inpcrd is not None else None
        elif inpcrd is not None:
            pos = inpcrd.positions
            box = input_box(inpcrd)                 # topology box for a PDB, .boxVectors for an inpcrd
        else:
            raise ValueError("need positions (build(positions) or coords= file)")

        # Create the Context on the first usable platform. The CUDA PTX error
        # (CUDA_ERROR_UNSUPPORTED_PTX_VERSION on an old driver) can fire at Context creation OR at the first
        # force eval (lazy kernel load); select_platform probes a force eval so both fall back CUDA->OpenCL->CPU.
        prec = resolve_md_precision(self.cfg)  # OpenMM platform precision (double for ML/MM, mixed for mm)
        if self.cfg["device"] == "cpu":
            candidates = ["CPU"]
        elif self.cfg.get("platform", "auto") != "auto":
            candidates = [self.cfg["platform"]]
        else:
            candidates = ["CUDA", "OpenCL", "CPU"]

        def make_integrator():
            return mm.LangevinMiddleIntegrator(
                self.cfg["temperature_K"] * unit.kelvin,
                self.cfg["friction_per_ps"] / unit.picosecond,
                self.cfg["timestep_fs"] * unit.femtoseconds,
            )

        from .._omm import select_platform
        self.context, self.integrator, self.platform_name = select_platform(
            system, make_integrator, candidates=candidates, precision=prec, positions=pos, box=box)
        self._built = True

    def _ml_region_water_atoms(self, topology) -> set:
        """Atom indices of every water residue that has at least one atom in the ML region.

        Whole residues: freeing only part of a water would leave a half-rigid molecule."""
        if resolve_mlip(self.cfg.get("mlip", "uma")) == "mm":
            return set()
        from ..resdata import WATER
        ml = set(self.ml_atoms)
        out = set()
        for res in topology.residues():
            if res.name.strip().upper() not in WATER:
                continue
            idx = [a.index for a in res.atoms()]
            if ml.intersection(idx):
                out.update(idx)
        return out

    def _assert_ml_region_unconstrained(self, mm_system) -> None:
        """Fail the build if any holonomic constraint has BOTH particles inside the ML region.

        A constraint is enforced by projecting the geometry back onto it after every step, so it is immune
        to the MLIP and to a restraint of any force constant: the bond simply cannot change length. A
        reacting X-H constrained this way silently turns the whole run into a measurement of the constraint
        rather than of the potential — with no error, no NaN, and a plausible-looking barrier. The default
        `method: oniom` uses the full MM system unchanged, so nothing downstream removes these.
        """
        if resolve_mlip(self.cfg.get("mlip", "uma")) == "mm":
            return                      # pure MM: no ML region semantics, constraints are legitimate
        ml = set(self.ml_atoms)
        # EITHER endpoint, not both: a constraint straddling the boundary is equally unbreakable, and a
        # selection that splits a group (exclude_backbone, an explicit atom list) can produce one.
        bad = []
        total = 0
        for i in range(mm_system.getNumConstraints()):
            p1, p2, d = mm_system.getConstraintParameters(i)
            if p1 in ml or p2 in ml:
                total += 1
                if len(bad) < 5:
                    bad.append((p1, p2, d))
        if not bad:
            return
        shown = ", ".join(f"{p1}-{p2}" for p1, p2, _ in bad)
        raise ValueError(
            f"{total} holonomic constraint(s) lie inside the {len(ml)}-atom ML region (e.g. {shown}). "
            f"engine.constraints={self.cfg['constraints']!r}, engine.rigid_water={self.cfg['rigid_water']!r}. "
            "A constraint is a per-step geometric projection, not an energy term, so the MLIP cannot break "
            "or stretch these bonds and the run would measure the constraint instead of the potential. "
            "Set engine.constraints: None (and lower engine.timestep_fs to ~0.5 fs)."
        )

    def _make_mixed_system(self, topology, mm_system, positions_ang=None):
        mlip = resolve_mlip(self.cfg.get("mlip", "uma"))
        if mlip == "mm":
            # Pure MM: no ML potential. The whole box runs at the AMBER (MM) level — for a system too
            # large for an ML region, or a purely conformational free energy along the CVs. The MM
            # topology is fixed, so an 'mm' run cannot make or break a bond.
            return mm_system
        calc = build_ase_calculator(
            mlip, model=self.cfg.get("ml_model"), precision=self.cfg.get("precision", "auto"),
            device=self.cfg.get("device", "auto"), task=self.cfg.get("task", "omol"),
        )
        charge, spin = int(self.cfg.get("charge", 0)), int(self.cfg.get("spin", 1))
        method = self.cfg.get("method", "oniom")
        if method == "oniom":
            # Subtractive ONIOM (default): E = E_MM^full,PBC + [E_ML^model - E_MM^model]. The full MM is
            # UNCHANGED (fast PME, no O(N^2) exceptions); the per-step PythonForce removes the ML-internal MM
            # at the vacuum (NoCutoff) level and adds the ML potential. ML-MM, cross-region ML-ML and ML
            # periodic-IMAGE interactions all stay at MM level in E_MM^full — the MLIP never computes an
            # image. Best for a large active-site pocket under PBC.
            from ..mlmm import build_oniom_force
            mm_system.addForce(build_oniom_force(topology, self.ml_atoms, calc, self.prmtop_path, charge, spin))
            return mm_system
        if method != "qmmm":
            raise ValueError(f"unknown engine.method {method!r}; use 'oniom' (default) or 'qmmm'")
        # Additive mechanical-embedding ML/MM (E_ML + E_MM + E_ML-MM): carve_mm_system removes the ML-internal
        # MM bonded terms and excludes the ML-ML nonbonded pairs the MLIP supplies (within its receptive
        # field), and a per-step PythonForce adds E_ML. Simpler energy expression, but excluding ML-ML
        # nonbonded from the PERIODIC PME MM is the O(N^2)-exception + ML-image awkwardness ONIOM avoids.
        from ..backends import receptive_field_ang
        from ..mlmm import build_ml_force, carve_mm_system
        rf = receptive_field_ang(calc, mlip)
        if rf is None and positions_ang is not None and len(self.ml_atoms) > 200:
            warnings.warn(
                f"{mlip}: receptive field unknown, so every ML-ML pair is excluded from MM. For an ML region "
                f"of {len(self.ml_atoms)} atoms this deletes the interaction of any pair the model does not "
                f"actually compute; prefer method: oniom, or a region smaller than the receptive field.",
                stacklevel=2)
        system = carve_mm_system(mm_system, self.ml_atoms,
                                 ml_cutoff=(rf if positions_ang is not None else None),
                                 positions_ang=positions_ang)
        system.addForce(build_ml_force(topology, self.ml_atoms, calc, charge, spin))
        return system

    # --- CV restraint forces ---------------------------------------------------------------------
    def _add_cv_restraints(self, system) -> None:
        import openmm as mm
        self._restraint_names = []
        for i, cv in enumerate(self.cvset.cvs):
            kname = f"swfes_k_{i}"
            cname = f"swfes_c_{i}"
            if cv.kind == "distance":
                f = mm.CustomBondForce(f"0.5*{kname}*(r-{cname})^2")
                (a, b), = cv.atoms
                _add_globals(f, kname, cname); f.addBond(int(a), int(b), [])
            elif cv.kind == "distance_difference":
                f = mm.CustomCompoundBondForce(
                    4, f"0.5*{kname}*((distance(p1,p2)-distance(p3,p4))-{cname})^2")
                (a, b), (c, d) = cv.atoms
                _add_globals(f, kname, cname); f.addBond([int(a), int(b), int(c), int(d)], [])
            elif cv.kind == "torsion":
                # periodic-safe dihedral restraint: k*(1-cos(theta-theta0)) (curvature k at the minimum)
                f = mm.CustomTorsionForce(f"{kname}*(1-cos(theta-{cname}))")
                (a, b, c, d), = cv.atoms
                _add_globals(f, kname, cname); f.addTorsion(int(a), int(b), int(c), int(d), [])
            else:
                raise NotImplementedError(f"restraint for CV kind {cv.kind!r} not implemented")
            self._restraint_names.append((kname, cname))
            system.addForce(f)

    def _set_restraint_params(self, centers: np.ndarray, k) -> None:
        k_arr = np.full(self.n_cv, float(k)) if np.isscalar(k) else np.asarray(k, float)
        for i, cv in enumerate(self.cvset.cvs):
            kname, cname = self._restraint_names[i]
            if cv.kind == "torsion":  # radians; k in kcal/mol -> kJ/mol
                self.context.setParameter(kname, float(k_arr[i]) * KJ_PER_KCAL)
                self.context.setParameter(cname, float(centers[i]))
            else:  # distance(_difference): Angstrom -> nm ; kcal/mol/Ang^2 -> kJ/mol/nm^2
                self.context.setParameter(kname, float(k_arr[i]) * KSPRING_KCALA2_TO_KJNM2)
                self.context.setParameter(cname, float(centers[i]) * NM_PER_ANG)

    # --- MDEngine interface ----------------------------------------------------------------------
    def set_positions(self, positions_ang: np.ndarray) -> None:
        from openmm import unit
        self.context.setPositions(np.asarray(positions_ang, float) * NM_PER_ANG * unit.nanometer)

    def get_positions(self) -> np.ndarray:
        from openmm import unit
        st = self.context.getState(getPositions=True)
        return st.getPositions(asNumpy=True).value_in_unit(unit.nanometer) * ANG_PER_NM

    def minimize(self, steps: int = 0) -> None:
        import openmm as mm
        mm.LocalEnergyMinimizer.minimize(self.context, maxIterations=steps or self.cfg["minimize_steps"])

    def thermalize(self, seed: int) -> None:
        self.context.setVelocitiesToTemperature(self.cfg["temperature_K"], int(seed) & 0x7FFFFFFF)

    def set_restraints(self, centers: np.ndarray, k) -> None:
        self._set_restraint_params(np.asarray(centers, float), k)

    def clear_restraints(self) -> None:
        for kname, _ in self._restraint_names:
            self.context.setParameter(kname, 0.0)

    def run(self, steps: int) -> None:
        self.integrator.step(int(steps))

    def cv(self) -> np.ndarray:
        return self.cvset.value(self.get_positions())

    def potential_energy(self) -> float:
        from openmm import unit
        e = self.context.getState(getEnergy=True).getPotentialEnergy()
        return e.value_in_unit(unit.kilocalorie_per_mole)

    def get_box(self):
        from openmm import unit
        bv = self.context.getState().getPeriodicBoxVectors(asNumpy=True)
        return np.array(bv.value_in_unit(unit.angstrom))

    def save_state(self):
        from openmm import unit
        st = self.context.getState(getPositions=True)
        pos = np.array(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
        bv = self.context.getState().getPeriodicBoxVectors(asNumpy=True)
        return (pos, np.array(bv.value_in_unit(unit.nanometer)))

    def load_state(self, state) -> None:
        from openmm import unit
        pos, box = state
        self.context.setPeriodicBoxVectors(*(box * unit.nanometer))
        self.context.setPositions(pos * unit.nanometer)

    # --- persistence, so independent processes can share one chained initialization ----------------
    # The chained restrained equilibration that seeds umbrella windows is inherently serial (window i
    # starts from window i-1), but the PRODUCTION sampling of each window is independent. Writing the seed
    # states once lets a scheduler array task load only its own window and run it on its own GPU.
    @staticmethod
    def save_state_to(state, path) -> None:
        from ..fes import atomic_save_npz
        pos, box = state
        atomic_save_npz(Path(path), positions_nm=np.asarray(pos, float), box_nm=np.asarray(box, float))

    @staticmethod
    def load_state_from(path):
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(
                f"no seed state at {p}. Run the preparation step (MM prep + chained window "
                "initialization) before launching per-window array tasks.")
        d = np.load(p)
        return (np.asarray(d["positions_nm"], float), np.asarray(d["box_nm"], float))


def _add_globals(force, kname, cname):
    force.addGlobalParameter(kname, 0.0)
    force.addGlobalParameter(cname, 0.0)
