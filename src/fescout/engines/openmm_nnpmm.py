"""OpenMM NNP/MM engine.

ML/MM molecular dynamics in a **periodic solvent box** (PME), nothing frozen — the finite-temperature
counterpart to a 0 K frozen ONIOM cluster. The MM subsystem (AMBER prmtop) runs on OpenMM with PME; the
ML potential replaces the MM description of the reactive region via openmm-ml's ``createMixedSystem``
(removes the ML region's internal MM terms, keeps ML-MM interactions at MM level = mechanical embedding,
the NNP/MM scheme of Galvelis et al. 2023). Both MACE and UMA run through openmm-ml's per-step
``PythonForce`` callback (no TorchScript / NNPOps). CV restraints are OpenMM custom forces with global
parameters updated per iteration (no system rebuild).

All heavy imports (openmm, openmm-ml, torch, fairchem) are local so the rest of fescout imports without
them. Unit bridge: OpenMM uses nm / kJ/mol; the swarmfes algorithm uses Angstrom (distance CVs), radian
(torsion CVs) and kcal/mol force constants.
"""
from __future__ import annotations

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
            "swarmfes needs the conda MD stack (OpenMM). Create it from environment.yml: "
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

        constraints = {"HBonds": app.HBonds, "AllBonds": app.AllBonds,
                       None: None, "None": None}[self.cfg["constraints"]]
        # ML/MM MD is always a periodic solvent box with PME — no cluster/droplet modes, no freezing.
        mm_system = prm.createSystem(
            nonbondedMethod=app.PME,
            nonbondedCutoff=self.cfg["nonbonded_cutoff_nm"] * unit.nanometer,
            constraints=constraints, rigidWater=True,
        )
        system = self._make_mixed_system(prm.topology, mm_system)
        self._add_cv_restraints(system)
        self.system = system

        # Create the Context, trying platforms in order. The CUDA-platform PTX error
        # (CUDA_ERROR_UNSUPPORTED_PTX_VERSION on an old driver) fires HERE, at Context creation, so the
        # fallback must wrap this call (a fresh integrator per attempt — an integrator binds to one Context).
        prec = resolve_md_precision(self.cfg)  # OpenMM platform precision (double for ML/MM, mixed for mm)
        if self.cfg["device"] == "cpu":
            candidates = ["CPU"]
        elif self.cfg.get("platform", "auto") != "auto":
            candidates = [self.cfg["platform"]]
        else:
            candidates = ["CUDA", "OpenCL", "CPU"]
        props_for = {"CUDA": {"CudaPrecision": prec}, "OpenCL": {"OpenCLPrecision": prec}}
        last_err = None
        for name in candidates:
            try:
                platform = mm.Platform.getPlatformByName(name)
                integrator = mm.LangevinMiddleIntegrator(
                    self.cfg["temperature_K"] * unit.kelvin,
                    self.cfg["friction_per_ps"] / unit.picosecond,
                    self.cfg["timestep_fs"] * unit.femtoseconds,
                )
                context = mm.Context(system, integrator, platform, props_for.get(name, {}))
                self.context, self.integrator, self.platform_name = context, integrator, name
                break
            except Exception as exc:  # platform missing OR Context build fails (e.g. PTX too new)
                last_err = exc
                continue
        if self.context is None:
            raise RuntimeError(f"no usable OpenMM platform from {candidates}; last error: {last_err}")

        if positions_ang is not None:
            self.set_positions(positions_ang)
        elif inpcrd is not None:
            self.context.setPositions(inpcrd.positions)
            if inpcrd.boxVectors is not None:
                self.context.setPeriodicBoxVectors(*inpcrd.boxVectors)
        else:
            raise ValueError("need positions (build(positions) or coords= file)")
        self._built = True

    def _make_mixed_system(self, topology, mm_system):
        mlip = resolve_mlip(self.cfg.get("mlip", "mace"))
        if mlip == "mm":
            # Pure MM: no ML potential. The whole box runs at the AMBER (MM) level — for a system too
            # large for an ML region, or a purely conformational free energy along the CVs. The MM
            # topology is fixed, so an 'mm' run cannot make or break a bond.
            return mm_system
        from openmmml import MLPotential
        # All ML backends (MACE-OMOL / UMA / ORB) are built as an energy+forces ASE calculator and run
        # through openmm-ml's 'ase' MLPotential (a per-step PythonForce). openmm-ml writes the info= entries
        # onto atoms.info once (they persist across steps); MACE-OMOL / ORB / fairchem-UMA each read
        # atoms.info['charge'/'spin'] at evaluation time. interpolate=False => mechanical embedding.
        calc = build_ase_calculator(
            mlip, model=self.cfg.get("ml_model"), precision=self.cfg.get("precision", "auto"),
            device=self.cfg.get("device", "auto"), task=self.cfg.get("task", "omol"),
        )
        potential = MLPotential("ase")
        info = {"charge": int(self.cfg.get("charge", 0)), "spin": int(self.cfg.get("spin", 1))}
        # openmm-ml's 'ase' path requires EVERY topology atom to have an element, but 4-point waters
        # (OPC / TIP4P / TIP5P) carry element-less virtual sites (e.g. OPC's EPW). They are never in the ML
        # region, so give them a placeholder element for the build only (restored in finally) — the ASE
        # calculator is built from the ml_atoms alone, which keep their real elements.
        vsites = [a for a in topology.atoms() if a.element is None]
        if vsites:
            from openmm.app.element import Element
            placeholder = Element.getBySymbol("H")
            for a in vsites:
                a.element = placeholder
        try:
            return potential.createMixedSystem(topology, mm_system, self.ml_atoms, interpolate=False,
                                               calculator=calc, info=info)
        finally:
            for a in vsites:
                a.element = None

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


def _add_globals(force, kname, cname):
    force.addGlobalParameter(kname, 0.0)
    force.addGlobalParameter(cname, 0.0)
