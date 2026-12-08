"""OpenMM dynamics for MM, periodic ML, and ML/MM (mechanical, or electrostatic for gpu4pyscf QM/MM).

All calculator imports are lazy. Input/recorded coordinates retain their original
atom order; link virtual sites exist only in the OpenMM Context. CV units are
Angstrom/radian, bias energies kcal/mol, OpenMM internal units nm/kJ/mol.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from ..backends import (build_ase_calculator, resolve_embedding, resolve_md_precision, resolve_mlip, resolve_mode,
                        resolve_rigid_water, validate_engine)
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
            "fescape needs the conda MD stack (OpenMM). Create it from environment.yml: "
            "`conda env create -f environment.yml`. Missing: " + str(exc)
        ) from exc


class OpenMMEngine(MDEngine):
    """MM, ML, ML/MM, QM or QM/MM dynamics with cell-aware CVs and original-atom state I/O."""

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
        validate_engine(self.cfg)
        self.cfg["embedding"] = resolve_embedding(self.cfg)
        self.mode = resolve_mode(self.cfg)
        if self.mode == "mm":
            self.ml_atoms = []
        self._built = False
        self.context = None
        self.integrator = None
        self.system = None
        self.topology = None  # set in build(); the recorder's DCD writer needs it
        self.platform_name: Optional[str] = None
        self._restraint_names: List[tuple] = []
        self._force_debug = None
        self._oniom_diagnostics = None
        self._last_force_snapshot = None
        self._debug_atoms = None
        self._constraint_debug_cache = None
        self._integrator_seed = None

    def set_integrator_seed(self, seed: int) -> None:
        """Set the Langevin random-force seed before Context creation (diagnostic/reproducibility use)."""
        if self._built:
            raise RuntimeError("set_integrator_seed() must be called before build()")
        seed = int(seed)
        if seed <= 0:
            raise ValueError("integrator seed must be a positive integer (OpenMM seed 0 is nondeterministic)")
        self._integrator_seed = seed

    def enable_force_debug(self, output_dir, interval: int = 1, top_n: int = 8) -> None:
        """Enable expensive step-resolved force diagnostics for a short reproduction run.

        This must be called before :meth:`build`, because the ML callback then retains its capped-model
        positions, raw ML forces, and real-atom redistributed forces. The OpenMM force-group capture records
        the already-cancelled MM residual separately. Normal production does not pay for these array copies.
        """
        if self._built:
            raise RuntimeError("enable_force_debug() must be called before build()")
        interval, top_n = int(interval), int(top_n)
        if interval < 1 or top_n < 1:
            raise ValueError("force-debug interval and top_n must be positive")
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self._force_debug = {
            "dir": out, "interval": interval, "top_n": top_n,
            "label": "build", "step": 0, "capture": 0,
        }
        self._oniom_diagnostics = {}

    def set_force_debug_label(self, label: str) -> None:
        if self._force_debug is not None:
            self._force_debug["label"] = str(label)
            self._force_debug["step"] = 0

    # --- build -----------------------------------------------------------------------------------
    def build(self, positions_ang: Optional[np.ndarray] = None, *, box_ang=None) -> None:
        mm, app, unit = _import_openmm()

        if self.prmtop_path.lower().endswith((".pdb", ".cif", ".mmcif")):
            if self.mode != "ml":
                raise ValueError("MM and ML/MM require an AMBER parameter topology")
            loader = app.PDBxFile if self.prmtop_path.lower().endswith((".cif", ".mmcif")) else app.PDBFile
            prm = loader(self.prmtop_path)
        else:
            prm = app.AmberPrmtopFile(self.prmtop_path)
        self.topology = prm.topology
        inpcrd = None
        if self.coords_path:
            if self.coords_path.endswith((".rst7", ".inpcrd", ".ncrst")):
                inpcrd = app.AmberInpcrdFile(self.coords_path)
            elif self.coords_path.endswith((".cif", ".mmcif")):
                inpcrd = app.PDBxFile(self.coords_path)
            else:
                inpcrd = app.PDBFile(self.coords_path)
        from .._omm import input_box
        box = input_box(inpcrd) if inpcrd is not None else self.topology.getPeriodicBoxVectors()
        if box_ang is not None:
            box = np.asarray(box_ang, float) * unit.angstrom
        if positions_ang is not None:
            xyz = np.asarray(positions_ang, float)
        elif inpcrd is not None:
            xyz = np.asarray(inpcrd.positions.value_in_unit(unit.angstrom), float)
        else:
            raise ValueError("need positions (build(positions) or coords= file)")
        if xyz.shape != (self.topology.getNumAtoms(), 3) or not np.isfinite(xyz).all():
            raise ValueError("input positions must be finite and match topology atom count")
        self._periodic = box is not None
        self.topology.setPeriodicBoxVectors(box)
        self._input_n_atoms = self.topology.getNumAtoms()
        self._bonds = [(a.index, b.index) for a, b in self.topology.bonds()]
        from ..geometry import MoleculeGraph, whole_molecules
        self._molecule_graph = MoleculeGraph(self._input_n_atoms, self._bonds)
        box_ang = None if box is None else np.asarray(box.value_in_unit(unit.angstrom), float)
        # Normal MM bonded terms and LocalCoordinatesSite links assume whole molecules.
        if self.mode != "ml":
            xyz = whole_molecules(xyz, self._bonds, box_ang, graph=self._molecule_graph)
        if self.mode == "ml":
            if self.cfg["constraints"] not in (None, "None"):
                raise ValueError("pure ML dynamics requires engine.constraints: None")
            if any(atom.element is None for atom in self.topology.atoms()):
                raise ValueError("pure ML input must contain physical atoms only; remove MM virtual sites and remap CV indices")
            if box is not None and resolve_mlip(self.cfg.get("mlip", "uma")) == "dft":
                from ..qm import check_periodic_dft
                check_periodic_dft(self.cfg.get("ml_model"), self.cfg.get("dft"))
            self.ml_atoms = list(range(self._input_n_atoms))
            system = self._make_mixed_system(self.topology, None)
        else:
            if box is None:
                raise ValueError("MM/MLMM PME requires a periodic box on the coordinate input")
            try:
                constraints = {"HBonds": app.HBonds, "AllBonds": app.AllBonds,
                               None: None, "None": None}[self.cfg["constraints"]]
            except KeyError:
                raise ValueError("engine.constraints must be None, HBonds, or AllBonds") from None
            ml_water = self._ml_region_water_atoms(self.topology)
            rigid_water = resolve_rigid_water(self.cfg)
            free_ml_water = bool(ml_water) and rigid_water
            mm_system = prm.createSystem(
                nonbondedMethod=app.PME,
                nonbondedCutoff=self.cfg["nonbonded_cutoff_nm"] * unit.nanometer,
                constraints=constraints, rigidWater=rigid_water,
                flexibleConstraints=free_ml_water)
            mm_system.setDefaultPeriodicBoxVectors(*box)
            if free_ml_water:
                for i in reversed(range(mm_system.getNumConstraints())):
                    p1, p2, _ = mm_system.getConstraintParameters(i)
                    if {p1, p2} & ml_water:
                        mm_system.removeConstraint(i)
            self._assert_ml_region_unconstrained(mm_system)
            if self.mode == "mlmm" and (not self.ml_atoms or len(set(self.ml_atoms)) >= self._input_n_atoms):
                raise ValueError("ML/MM needs a nonempty proper subset ml_region; use engine.mode: ml for the full system")
            system = self._make_mixed_system(self.topology, mm_system)
        if box is not None:
            system.setDefaultPeriodicBoxVectors(*box)
        self._old_to_new = np.asarray(getattr(self, "_system_info", {}).get(
            "oldToNew", list(range(self._input_n_atoms))), int)
        self._add_cv_restraints(system)
        if self.cfg["ensemble"] == "npt":
            if not self._periodic:
                raise ValueError("NPT requires a periodic cell")
            barostat = mm.MonteCarloBarostat(self.cfg["pressure_bar"] * unit.bar,
                                           self.cfg["temperature_K"] * unit.kelvin,
                                           self.cfg["barostat_interval"])
            if self._integrator_seed is not None:
                barostat.setRandomNumberSeed(self._integrator_seed)
            system.addForce(barostat)
        self.system = system
        self._old_to_new = np.asarray(getattr(self, "_system_info", {}).get(
            "oldToNew", list(range(self._input_n_atoms))), int)
        full = np.zeros((system.getNumParticles(), 3))
        full[self._old_to_new] = xyz
        pos = full * unit.angstrom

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
            integrator = mm.LangevinMiddleIntegrator(
                self.cfg["temperature_K"] * unit.kelvin,
                self.cfg["friction_per_ps"] / unit.picosecond,
                self.cfg["timestep_fs"] * unit.femtoseconds,
            )
            if self._integrator_seed is not None:
                integrator.setRandomNumberSeed(self._integrator_seed)
            return integrator

        from .._omm import select_platform
        self.context, self.integrator, self.platform_name = select_platform(
            system, make_integrator, candidates=candidates, precision=prec, positions=pos, box=box)
        self._built = True

    def close(self) -> None:
        """Release the parent GPU runtime before independent window subprocesses start.

        The chained initializer retains this engine through its runner object. Merely deleting one local
        reference therefore leaves the OpenMM Context and MLIP model resident on GPU 0, where the first
        production worker also needs to build. Clear every owning reference and return torch's cached
        allocation so all GPUs can be used for window sampling.
        """
        self.context = None
        self.integrator = None
        self.system = None
        self.topology = None
        self._system_info = {}  # returned System also owns PythonForce and the resident ML calculator
        self._built = False
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def provenance(self) -> dict:
        """Resolved model, boundary implementation and installed library identities."""
        from dataclasses import asdict
        from importlib.metadata import PackageNotFoundError, version
        from ..backends import resolve_model, resolve_precision
        versions = {}
        for package in ("fescape", "openmm", "openmmml", "ase", "fairchem-core", "mace-torch", "orb-models",
                        "pyscf", "gpu4pyscf-cuda12x", "gpu4pyscf-cuda13x", "gpu4pyscf"):
            try:
                versions[package] = version(package)
            except PackageNotFoundError:
                pass
        info = getattr(self, "_system_info", {})
        result = {"mode": self.mode,
                  "engine": {**self.cfg, "rigid_water": resolve_rigid_water(self.cfg)}, "packages": versions,
                  "cvs": [asdict(cv) for cv in self.cvset.cvs],
                  "platform": self.platform_name,
                  "implementation": info.get("implementation", "openmm-mm" if self.mode == "mm" else "fescape-oniom"),
                  "adapter": info.get("provenance", {}),
                  "ml_atoms": self.ml_atoms, "input_atom_count": self._input_n_atoms}
        identity_files = {"topology": self.prmtop_path}
        if self.mode != "mm":
            model = resolve_model(self.cfg["mlip"], self.cfg["ml_model"])
            result.update(model=model, precision=resolve_precision(self.cfg["mlip"], self.cfg["precision"]))
            if resolve_mlip(self.cfg["mlip"]) == "dft":
                from ..qm import resolve_dft_options
                result["dft"] = resolve_dft_options(self.cfg.get("dft"))
            if model and Path(model).is_file():
                identity_files["model"] = model
        import hashlib
        for kind, filename in identity_files.items():
            digest = hashlib.sha256()
            with open(filename, "rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            result[kind + "_sha256"] = digest.hexdigest()
        return result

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
        """Fail the build if either endpoint of a holonomic constraint is inside the ML region.

        A constraint is enforced by projecting the geometry back onto it after every step, so it is immune
        to the MLIP and to a restraint of any force constant: the bond simply cannot change length. A
        reacting X-H constrained this way silently turns the whole run into a measurement of the constraint
        rather than of the potential — with no error, no NaN, and a plausible-looking barrier.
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
            if self.cfg.get("method", "oniom") == "qmmm" and p1 in ml and p2 in ml:
                continue  # The upstream adapter removes constraints fully inside the ML subset.
            if p1 in ml or p2 in ml:
                total += 1
                if len(bad) < 5:
                    bad.append((p1, p2, d))
        if not bad:
            return
        shown = ", ".join(f"{p1}-{p2}" for p1, p2, _ in bad)
        raise ValueError(
            f"{total} holonomic constraint(s) lie inside the {len(ml)}-atom ML region (e.g. {shown}). "
            f"engine.constraints={self.cfg['constraints']!r}, engine.rigid_water={resolve_rigid_water(self.cfg)!r}. "
            "A constraint is a per-step geometric projection, not an energy term, so the MLIP cannot break "
            "or stretch these bonds and the run would measure the constraint instead of the potential. "
            "Set engine.constraints: None (and lower engine.timestep_fs to ~0.5 fs)."
        )

    def _make_mixed_system(self, topology, mm_system):
        mlip = resolve_mlip(self.cfg.get("mlip", "uma"))
        if self.mode == "mm":
            # Pure MM: no ML potential. The whole box runs at the AMBER (MM) level — for a system too
            # large for an ML region, or a purely conformational free energy along the CVs. The MM
            # topology is fixed, so an 'mm' run cannot make or break a bond.
            return mm_system
        calc = build_ase_calculator(
            mlip, model=self.cfg.get("ml_model"), precision=self.cfg.get("precision", "auto"),
            device=self.cfg.get("device", "auto"), task=self.cfg.get("task", "omol"),
            mlip_compile=self.cfg.get("mlip_compile", False), dft=self.cfg.get("dft"),
            mace_cueq=self.cfg.get("mace_cueq", "auto"), uma_nitro=self.cfg.get("uma_nitro", False),
        )
        charge, spin = int(self.cfg.get("charge", 0)), int(self.cfg.get("spin", 1))
        method = self.cfg.get("method", "oniom")
        if method not in ("oniom", "qmmm"):
            raise ValueError(f"unknown engine.method {method!r}; use 'oniom' (default) or 'qmmm'")

        if self.mode == "ml":
            from ..openmmml_adapter import create_ml_system
            self._system_info = create_ml_system(topology, calc, charge, spin, force_group=31)
            return self._system_info["system"]
        from ..openmmml_adapter import create_mixed_system
        self._system_info = create_mixed_system(
            topology, mm_system, self.ml_atoms, calc, charge, spin,
            ml_long_range=self.cfg["ml_long_range"], force_group=31,
            link_mode=self.cfg["link_mode"], method=method,
            diagnostics=self._oniom_diagnostics if self._force_debug is not None else None,
            embedding=self.cfg["embedding"])
        return self._system_info["system"]

    # --- CV restraint forces ---------------------------------------------------------------------
    def _add_cv_restraints(self, system) -> None:
        import openmm as mm
        self._restraint_names = []
        mapping = getattr(self, "_old_to_new", np.arange(system.getNumParticles()))
        for i, cv in enumerate(self.cvset.cvs):
            kname = f"swfes_k_{i}"
            cname = f"swfes_c_{i}"
            if cv.kind == "distance":
                f = mm.CustomBondForce(f"0.5*{kname}*(r-{cname})^2")
                (a, b), = cv.atoms
                _add_globals(f, kname, cname); f.addBond(int(mapping[a]), int(mapping[b]), [])
            elif cv.kind == "distance_difference":
                f = mm.CustomCompoundBondForce(
                    4, f"0.5*{kname}*((distance(p1,p2)-distance(p3,p4))-{cname})^2")
                (a, b), (c, d) = cv.atoms
                _add_globals(f, kname, cname); f.addBond([int(mapping[x]) for x in (a, b, c, d)], [])
            elif cv.kind == "torsion":
                # periodic-safe dihedral restraint: k*(1-cos(theta-theta0)) (curvature k at the minimum)
                f = mm.CustomTorsionForce(f"{kname}*(1-cos(theta-{cname}))")
                (a, b, c, d), = cv.atoms
                _add_globals(f, kname, cname); f.addTorsion(*(int(mapping[x]) for x in (a, b, c, d)), [])
            else:
                raise NotImplementedError(f"restraint for CV kind {cv.kind!r} not implemented")
            f.setUsesPeriodicBoundaryConditions(getattr(self, "_periodic", system.usesPeriodicBoundaryConditions()))
            f.setName(f"FEScape CV restraint {i}: {cv.name}")
            f.setForceGroup(30)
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
        xyz = np.asarray(positions_ang, float)
        if xyz.shape != (self._input_n_atoms, 3) or not np.isfinite(xyz).all():
            raise ValueError("positions must match the original input atom count and be finite")
        if self.mode != "ml":
            from ..geometry import whole_molecules
            xyz = whole_molecules(xyz, self._bonds, self.get_box(), graph=self._molecule_graph)
        full = np.zeros((self.system.getNumParticles(), 3))
        full[self._old_to_new] = xyz
        self.context.setPositions(full * unit.angstrom)
        self.context.computeVirtualSites()

    def get_positions(self) -> np.ndarray:
        from openmm import unit
        st = self.context.getState(getPositions=True)
        pos = st.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        return np.asarray(pos)[self._old_to_new].copy()

    def minimize(self, steps: int = 0) -> None:
        import openmm as mm
        if self._force_debug is None:
            mm.LocalEnergyMinimizer.minimize(self.context, maxIterations=steps or self.cfg["minimize_steps"])
            return
        try:
            self._capture_force_diagnostics("pre_minimize")
            mm.LocalEnergyMinimizer.minimize(self.context, maxIterations=steps or self.cfg["minimize_steps"])
            self._capture_force_diagnostics("post_minimize")
        except Exception as exc:
            self._dump_force_debug_failure("minimize", exc)
            raise

    def thermalize(self, seed: int) -> None:
        self.context.setVelocitiesToTemperature(self.cfg["temperature_K"], int(seed) & 0x7FFFFFFF)

    def set_restraints(self, centers: np.ndarray, k) -> None:
        self._set_restraint_params(np.asarray(centers, float), k)

    def clear_restraints(self) -> None:
        for kname, _ in self._restraint_names:
            self.context.setParameter(kname, 0.0)

    def run(self, steps: int) -> None:
        steps = int(steps)
        if self._force_debug is None:
            self.integrator.step(steps)
            return
        interval = self._force_debug["interval"]
        remaining = steps
        try:
            self._capture_force_diagnostics("pre_run")
            while remaining:
                chunk = min(interval, remaining)
                self.integrator.step(chunk)
                self._force_debug["step"] += chunk
                remaining -= chunk
                self._capture_force_diagnostics("post_step")
        except Exception as exc:
            self._dump_force_debug_failure("integrator", exc)
            raise

    def _capture_force_diagnostics(self, event: str) -> dict:
        """Record component forces, top-force atoms, and constraint errors for one finite state."""
        from openmm import unit

        cfg = self._force_debug
        if cfg is None:
            return {}
        components = {}
        positions = box = None
        # Amber remains in group 0; CV restraints and the ML term use groups 30 and 31.
        for name, group in (
                ("mm_residual", 0), ("restraint", 30), ("mlmm_correction", 31)):
            state = self.context.getState(
                getPositions=(group == 0), getEnergy=True, getForces=True, groups={group})
            components[name] = {
                "energy_kjmol": float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)),
                "forces": np.asarray(
                    state.getForces(asNumpy=True).value_in_unit(
                        unit.kilojoule_per_mole / unit.nanometer), float)[self._old_to_new],
            }
            if group == 0:
                positions = np.asarray(
                    state.getPositions(asNumpy=True).value_in_unit(unit.angstrom), float)[self._old_to_new]
                box = np.asarray(
                    state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom), float)
        total_force = sum(c["forces"] for c in components.values())
        total_energy = sum(c["energy_kjmol"] for c in components.values())
        components["total"] = {"energy_kjmol": total_energy, "forces": total_force}

        top_n = cfg["top_n"]
        summary = {
            "event": event,
            "label": cfg["label"],
            "step": cfg["step"],
            "capture": cfg["capture"],
            "cv": np.asarray(self.cvset.value(positions, box), float).tolist(),
            "components": {
                name: {
                    "energy_kjmol": values["energy_kjmol"],
                    "finite": bool(np.isfinite(values["energy_kjmol"])
                                   and np.all(np.isfinite(values["forces"]))),
                    "top_forces": self._top_force_rows(values["forces"], top_n, positions),
                }
                for name, values in components.items()
            },
            "constraints": self._constraint_error_summary(positions, box),
        }
        if self._oniom_diagnostics:
            diag = self._oniom_diagnostics
            summary["oniom"] = {
                "mode": diag.get("mode", "literal"),
                "evaluation": int(diag["evaluation"]),
                "e_ml_kjmol": float(diag["e_ml_kjmol"]),
                "top_ml_forces": self._top_model_force_rows(
                    diag["f_ml_kjmol_nm"], diag, top_n, include_links=True),
            }
            if "e_mm_model_kjmol" in diag:
                summary["oniom"]["e_mm_model_kjmol"] = float(diag["e_mm_model_kjmol"])
            if "f_mm_model_kjmol_nm" in diag:
                summary["oniom"]["top_model_mm_forces"] = self._top_model_force_rows(
                    diag["f_mm_model_kjmol_nm"], diag, top_n, include_links=False)

        cfg["capture"] += 1
        with open(cfg["dir"] / "force_diagnostics.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(summary, sort_keys=True) + "\n")
        snapshot = {
            "positions_ang": positions, "box_ang": box,
            **{f"force_{name}_kjmol_nm": values["forces"] for name, values in components.items()},
        }
        if self._oniom_diagnostics:
            diag = self._oniom_diagnostics
            snapshot.update({
                "oniom_evaluation": np.asarray(int(diag["evaluation"])),
                "oniom_model_positions_ang": diag["model_positions_ang"].copy(),
                "oniom_f_ml_kjmol_nm": diag["f_ml_kjmol_nm"].copy(),
                "oniom_real_ml_indices": diag["real_ml_indices"].copy(),
                "oniom_link_ml_indices": diag["link_ml_indices"].copy(),
                "oniom_link_mm_indices": diag["link_mm_indices"].copy(),
            })
            if "f_mm_model_kjmol_nm" in diag:
                snapshot["oniom_f_mm_model_kjmol_nm"] = diag["f_mm_model_kjmol_nm"].copy()
        self._last_force_snapshot = snapshot
        return summary

    def _top_force_rows(self, forces: np.ndarray, top_n: int,
                        positions_ang: Optional[np.ndarray] = None) -> list:
        norms = np.linalg.norm(forces, axis=1)
        order = np.argsort(np.nan_to_num(norms, nan=np.inf))[::-1][:top_n]
        rows = []
        for i in order:
            i = int(i)
            row = {
                **self._particle_identity(i),
                "norm_kjmol_nm": float(norms[i]),
                "force_kjmol_nm": np.asarray(forces[i], float).tolist(),
            }
            if positions_ang is not None:
                row["position_ang"] = np.asarray(positions_ang[i], float).tolist()
            rows.append(row)
        return rows

    def _top_model_force_rows(self, forces: np.ndarray, diag: dict, top_n: int,
                              include_links: bool) -> list:
        norms = np.linalg.norm(forces, axis=1)
        order = np.argsort(np.nan_to_num(norms, nan=np.inf))[::-1][:top_n]
        real = np.asarray(diag["real_ml_indices"], int)
        rows = []
        for local in order:
            local = int(local)
            if local < len(real):
                ident = self._particle_identity(int(real[local]))
            elif include_links:
                k = local - len(real)
                ident = {
                    "particle": None, "atom": f"link-H-{k}", "residue": "LINK",
                    "residue_index": None, "is_ml": True, "is_water": False,
                    "link_parent": int(diag["link_ml_indices"][k]),
                    "link_boundary": int(diag["link_mm_indices"][k]),
                }
            else:
                continue
            rows.append({
                **ident, "model_index": local, "norm_kjmol_nm": float(norms[local]),
                "force_kjmol_nm": np.asarray(forces[local], float).tolist(),
                "position_ang": np.asarray(diag["model_positions_ang"][local], float).tolist(),
            })
        return rows

    def _particle_identity(self, index: int) -> dict:
        from ..resdata import WATER

        if self._debug_atoms is None:
            self._debug_atoms = list(self.topology.atoms())
        atoms = self._debug_atoms
        if index >= len(atoms):
            return {
                "particle": index, "atom": "<virtual>", "residue": "<none>",
                "residue_index": None, "is_ml": index in self.ml_atoms, "is_water": False,
            }
        atom = atoms[index]
        residue = atom.residue
        return {
            "particle": index,
            "atom": atom.name,
            "residue": residue.name,
            "residue_index": residue.index,
            "residue_id": residue.id,
            "element": atom.element.symbol if atom.element is not None else None,
            "is_ml": index in self.ml_atoms,
            "is_water": residue.name.strip().upper() in WATER,
        }

    def _constraint_error_summary(self, positions_ang: np.ndarray, box_ang: np.ndarray) -> dict:
        from openmm import unit

        n = self.system.getNumConstraints()
        if not n:
            return {"count": 0, "max_error_ang": 0.0}
        if self._constraint_debug_cache is None:
            p1 = np.empty(n, dtype=int)
            p2 = np.empty(n, dtype=int)
            target = np.empty(n, dtype=float)
            for i in range(n):
                a, b, d = self.system.getConstraintParameters(i)
                p1[i], p2[i] = int(a), int(b)
                target[i] = float(d.value_in_unit(unit.angstrom))
            self._constraint_debug_cache = (p1, p2, target)
        p1, p2, target = self._constraint_debug_cache
        delta = positions_ang[p2] - positions_ang[p1]
        if np.all(np.isfinite(box_ang)) and abs(np.linalg.det(box_ang)) > 1e-12:
            frac = delta @ np.linalg.inv(box_ang)
            delta -= np.rint(frac) @ box_ang
        distance = np.linalg.norm(delta, axis=1)
        error = np.abs(distance - target)
        finite = np.isfinite(distance) & np.isfinite(error)
        bad = np.flatnonzero(~finite)
        out = {
            "count": n,
            "nonfinite_count": int(len(bad)),
            "nonfinite_pairs": [
                {
                    "particle1": self._particle_identity(int(p1[i])),
                    "particle2": self._particle_identity(int(p2[i])),
                }
                for i in bad[:5]
            ],
            "tolerance": float(self.integrator.getConstraintTolerance()),
        }
        if not np.any(finite):
            out.update(max_error_ang=None, max_relative_error=None)
            return out
        candidates = np.flatnonzero(finite)
        k = int(candidates[np.argmax(error[finite])])
        out.update({
            "max_error_ang": float(error[k]),
            "max_relative_error": float(error[k] / target[k]),
            "distance_ang": float(distance[k]),
            "target_ang": float(target[k]),
            "particle1": self._particle_identity(int(p1[k])),
            "particle2": self._particle_identity(int(p2[k])),
        })
        return out

    def _dump_force_debug_failure(self, event: str, exc: Exception) -> None:
        cfg = self._force_debug
        if cfg is None:
            return
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in cfg["label"])
        stem = cfg["dir"] / f"failure_{safe}_{event}_step{cfg['step']:06d}"
        payload = dict(self._last_force_snapshot or {})
        # Keep the last coherent full-Context capture intact, but also preserve the newer raw ONIOM
        # callback that raised.  The latter pinpoints the first singular model geometry rather than a
        # downstream NaN frame.
        failure_diag = self._oniom_diagnostics or {}
        failure_keys = {
            "model_positions_ang": "failure_oniom_model_positions_ang",
            "f_ml_kjmol_nm": "failure_oniom_f_ml_kjmol_nm",
            "f_mm_model_kjmol_nm": "failure_oniom_f_mm_model_kjmol_nm",
            "correction_forces_kjmol_nm": "failure_oniom_correction_forces_kjmol_nm",
            "real_ml_indices": "failure_oniom_real_ml_indices",
            "link_ml_indices": "failure_oniom_link_ml_indices",
            "link_mm_indices": "failure_oniom_link_mm_indices",
        }
        if "evaluation" in failure_diag:
            payload["failure_oniom_evaluation"] = np.asarray(int(failure_diag["evaluation"]))
        for source, target in failure_keys.items():
            if source in failure_diag:
                payload[target] = np.asarray(failure_diag[source]).copy()
        if payload:
            np.savez_compressed(str(stem) + ".npz", **payload)
        with open(str(stem) + ".json", "w", encoding="utf-8") as fh:
            json.dump({
                "event": event, "label": cfg["label"], "step": cfg["step"],
                "exception": f"{type(exc).__name__}: {exc}",
                "last_snapshot": str(stem) + ".npz" if payload else None,
                "failure_oniom_evaluation": (
                    int(failure_diag["evaluation"]) if "evaluation" in failure_diag else None),
            }, fh, indent=2, sort_keys=True)

    def cv(self) -> np.ndarray:
        return self.cvset.value(self.get_positions(), self.get_box())

    def potential_energy(self) -> float:
        from openmm import unit
        e = self.context.getState(getEnergy=True).getPotentialEnergy()
        return e.value_in_unit(unit.kilocalorie_per_mole)

    def set_box(self, box_ang) -> None:
        from openmm import unit
        if box_ang is None:
            if self._periodic:
                raise ValueError("cannot remove the cell from a periodic engine")
            return
        if not self._periodic:
            raise ValueError("cannot add a cell after building a nonperiodic engine")
        box = np.asarray(box_ang, float)
        if box.shape != (3, 3) or not np.isfinite(box).all() or np.linalg.det(box) <= 0:
            raise ValueError("box must be finite right-handed (3,3) vectors in Angstrom")
        self.context.setPeriodicBoxVectors(*(box * unit.angstrom))

    def get_box(self):
        if not getattr(self, "_periodic", True):
            return None
        from openmm import unit
        bv = self.context.getState().getPeriodicBoxVectors(asNumpy=True)
        return np.array(bv.value_in_unit(unit.angstrom))

    def record_observables(self, include_energy: bool = False) -> dict:
        """Read positions, box, CV, and optional energy from one OpenMM State."""
        from openmm import unit
        st = self.context.getState(getPositions=True, getEnergy=bool(include_energy))
        pos = np.asarray(st.getPositions(asNumpy=True).value_in_unit(unit.angstrom), float)
        box = np.asarray(st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom), float)
        energy = (float(st.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole))
                  if include_energy else None)
        pos = pos[getattr(self, "_old_to_new", np.arange(len(pos)))]
        box = box if getattr(self, "_periodic", True) else None
        return {"positions": pos, "box": box, "cv": np.asarray(self.cvset.value(pos, box), float),
                "energy": energy}

    def save_state(self):
        from openmm import unit
        st = self.context.getState(getPositions=True)
        pos = np.array(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer))[self._old_to_new]
        box = self.get_box()
        return (pos, None if box is None else box * NM_PER_ANG)

    def load_state(self, state) -> None:
        from openmm import unit
        pos, box = state
        self.set_box(None if box is None else np.asarray(box) * ANG_PER_NM)
        self.set_positions(np.asarray(pos) * ANG_PER_NM)

    # --- persistence, so independent processes can share one chained initialization ----------------
    # The chained restrained equilibration that seeds umbrella windows is inherently serial (window i
    # starts from window i-1), but the PRODUCTION sampling of each window is independent. Writing the seed
    # states once lets a scheduler array task load only its own window and run it on its own GPU.
    @staticmethod
    def save_state_to(state, path) -> None:
        from ..fes import atomic_save_npz
        pos, box = state
        atomic_save_npz(Path(path), positions_nm=np.asarray(pos, float),
                        box_nm=np.empty((0, 3)) if box is None else np.asarray(box, float))

    @staticmethod
    def load_state_from(path):
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(
                f"no seed state at {p}. Run the preparation step (MM prep + chained window "
                "initialization) before launching per-window array tasks.")
        d = np.load(p)
        box = np.asarray(d["box_nm"], float)
        return (np.asarray(d["positions_nm"], float), None if box.size == 0 else box)


def _add_globals(force, kname, cname):
    force.addGlobalParameter(kname, 0.0)
    force.addGlobalParameter(cname, 0.0)
