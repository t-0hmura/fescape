"""Physical-mode and OpenMM integration regressions with analytic ASE forces."""
import json
import numpy as np
import pytest

mm = pytest.importorskip('openmm')
app = pytest.importorskip('openmm.app')
pytest.importorskip('ase')
from openmm import unit
from ase.calculators.calculator import Calculator, all_changes
from fescape.cv import CVSet, CollectiveVariable
from fescape.engines.openmm_nnpmm import OpenMMEngine


class PairCalculator(Calculator):
    implemented_properties = ['energy', 'forces']

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        forces = np.zeros((len(atoms), 3))
        energy = 0.0
        for i in range(len(atoms)):
            for j in range(i):
                d = atoms.get_distance(j, i, mic=bool(atoms.pbc.any()), vector=True)
                energy += 0.05 * np.dot(d, d)
                forces[j] += 0.1*d
                forces[i] -= 0.1*d
        self.results = dict(energy=energy, forces=forces)


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    top = app.Topology()
    res = top.addResidue('LIG', top.addChain())
    a = top.addAtom('C1', app.element.carbon, res)
    b = top.addAtom('C2', app.element.carbon, res)
    top.addBond(a, b)
    top.setPeriodicBoxVectors(np.diag([3., 3., 3.])*unit.nanometer)
    xyz = np.array([[0.1, 0., 0.], [2.946, 0., 0.]])*unit.nanometer
    pdb = tmp_path/'input.pdb'
    with pdb.open('w') as stream:
        app.PDBFile.writeFile(top, xyz, stream)

    class Prm:
        topology = top

        def createSystem(self, **kwargs):
            Prm.last_kwargs = kwargs
            system = mm.System()
            nb = mm.NonbondedForce()
            nb.setNonbondedMethod(mm.NonbondedForce.PME)
            nb.setCutoffDistance(1.0)
            for _ in range(2):
                system.addParticle(12.)
                nb.addParticle(0., .3, .01)
            nb.addException(0, 1, 0., 1., 0.)
            system.addForce(nb)
            bond = mm.HarmonicBondForce()
            bond.addBond(0, 1, .154, 1000.)
            system.addForce(bond)
            system.setDefaultPeriodicBoxVectors(*top.getPeriodicBoxVectors())
            return system

    monkeypatch.setattr(app, 'AmberPrmtopFile', lambda _: Prm())
    monkeypatch.setattr('fescape.engines.openmm_nnpmm.build_ase_calculator', lambda *a, **k: PairCalculator())
    prm = tmp_path / 'fake.parm7'
    prm.write_text('Mock topology: two carbon particles, PME and one harmonic bond.\n')
    return str(pdb), str(prm)


@pytest.mark.parametrize('mode,method,charge', [('mm','oniom',0), ('ml','oniom',0), ('mlmm','oniom',1), ('mlmm','qmmm',1)])
@pytest.mark.parametrize('link_mode', ['fixed', 'scaled'])
def test_modes_pbc_and_short_dynamics(inputs, mode, method, charge, link_mode):
    if mode!='mm':
        pytest.importorskip('openmmml')
    pdb, prm = inputs
    cvs = CVSet([CollectiveVariable('distance', [(0,1)], name='d')])
    engine = OpenMMEngine(cvs, pdb if mode=='ml' else prm, [0], coords=pdb,
        engine_kw=dict(mode=mode, method=method, link_mode=link_mode, mlip='uma', charge=charge,
                       platform='Reference', device='auto', timestep_fs=.1))
    engine.set_integrator_seed(31)
    try:
        engine.build()
        assert engine.cv()[0] == pytest.approx(1.54, abs=1e-5)
        engine.set_restraints([1.54], 10.)
        assert engine.context.getState(getEnergy=True, groups={30}).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) < 1e-8
        if mode=='ml':
            assert not any(isinstance(f, mm.NonbondedForce) for f in engine.system.getForces())
            assert engine.system.getNumConstraints()==0
        if mode=='mlmm':
            assert engine.system.getNumParticles()==3
            site_class = mm.LocalCoordinatesSite if link_mode=='fixed' else mm.TwoParticleAverageSite
            assert isinstance(engine.system.getVirtualSite(2), site_class)
            assert engine.provenance()['adapter']['link_mode'] == link_mode
        assert engine.get_positions().shape==(2,3)
        engine.clear_restraints()
        engine.thermalize(32)
        engine.run(5)
        assert np.isfinite(engine.get_positions()).all()
        saved = engine.save_state()
        assert saved[0].shape == (2, 3)  # internal cap particles never enter shared window seeds
        engine.set_box(np.diag([32.,32.,32.]))
        engine.load_state(saved)
        np.testing.assert_allclose(engine.get_box(), np.diag([30.,30.,30.]))
        assert engine.record_observables()['positions'].shape==(2,3)
        assert engine.provenance()['mode']==mode
    finally:
        engine.close()


def test_pure_ml_cli_run_without_product_or_mm_topology(inputs, tmp_path):
    pytest.importorskip('openmmml')
    from fescape.config import load_config
    from fescape.md import run_md
    pdb, _ = inputs
    config = tmp_path/'md.yaml'
    config.write_text(f'reactant: {pdb}\nengine: {{mode: ml, mlip: uma, charge: 0, platform: Reference, timestep_fs: 0.1}}\n')
    cfg = load_config(str(config), require_product=False)
    result = run_md(cfg, tmp_path/'run', steps=4, record_stride=2)
    assert result.exists()
    metadata = json.loads((result.parent/'md.json').read_text())
    assert metadata['bias']=='none' and metadata['mode']=='ml'
    assert (result.parent/'trajectory.nc').exists()


def test_pure_ml_requires_total_charge(tmp_path):
    from fescape.config import load_config
    p = tmp_path/'md.yaml'
    p.write_text('reactant: input.pdb\nengine: {mode: ml}\n')
    with pytest.raises(ValueError, match='explicit integer engine.charge'):
        load_config(str(p), require_product=False)


@pytest.mark.parametrize("mode,rigid,expected", [("mlmm", "auto", False), ("mm", "auto", True),
                                               ("mlmm", True, True)])
def test_water_resolution_reaches_openmm_system(inputs, mode, rigid, expected):
    import warnings
    pdb, prm = inputs
    if mode != "mm":
        pytest.importorskip("openmmml")
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="d")])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        engine = OpenMMEngine(cvset, prm, [0], coords=pdb,
            engine_kw={"mode": mode, "rigid_water": rigid, "charge": 1 if mode == "mlmm" else 0,
                       "platform": "Reference"})
        try:
            engine.build()
            resolved = app.AmberPrmtopFile(prm).last_kwargs
            assert resolved["rigidWater"] is expected
            assert resolved["constraints"] is None
            assert engine.provenance()["engine"]["rigid_water"] is expected
        finally:
            engine.close()
    assert any("flexible water" in str(w.message) for w in caught) == (mode == "mlmm" and rigid is True)


@pytest.mark.parametrize('mode,method,charge', [('ml','oniom',0), ('mlmm','qmmm',1), ('mlmm','oniom',1)])
@pytest.mark.parametrize('link_mode', ['fixed', 'scaled'])
def test_npt_uses_live_cell_and_restores_original_particle_state(inputs, mode, method, charge, link_mode):
    pytest.importorskip('openmmml')
    pdb, prm = inputs
    cv = CVSet([CollectiveVariable('distance', [(0,1)])])
    kw = dict(mode=mode, method=method, link_mode=link_mode, mlip='uma', charge=charge, platform='Reference',
              timestep_fs=.1, ensemble='npt', barostat_interval=1)
    engine = OpenMMEngine(cv, pdb if mode=='ml' else prm, [0], coords=pdb, engine_kw=kw)
    try:
        engine.set_integrator_seed(69)
        engine.build()
        engine.thermalize(70)
        engine.run(10)
        box = engine.get_box()
        assert not np.allclose(box, np.diag([30.,30.,30.]))
        state = engine.save_state()
        assert state[0].shape == (2,3)
    finally:
        engine.close()
    rebuilt = OpenMMEngine(cv, pdb if mode=='ml' else prm, [0], coords=pdb, engine_kw=kw)
    try:
        rebuilt.build(positions_ang=state[0]*10, box_ang=state[1]*10)
        rebuilt.load_state(state)
        np.testing.assert_allclose(rebuilt.get_box(), box)
        np.testing.assert_allclose(rebuilt.get_positions(), state[0]*10)
        assert np.isfinite(rebuilt.potential_energy())
    finally:
        rebuilt.close()


def test_prepared_input_copies_no_mm_system(inputs, tmp_path, monkeypatch):
    from fescape.stages.prepared import copy_prepared_endpoints
    from fescape.cvsetup import read_state_ang
    pdb, _ = inputs
    cfg=dict(topology=pdb, reactant=pdb, product=pdb)
    monkeypatch.setattr(app, 'AmberPrmtopFile', lambda _: pytest.fail('MM topology must not be built'))
    copy_prepared_endpoints(cfg, tmp_path/'run', 'release')
    xyz, box = read_state_ang(str(tmp_path/'run/c_release/R/rel.rst7'), pdb)
    assert xyz.shape==(2,3)
    np.testing.assert_allclose(box,np.diag([30.,30.,30.]),atol=1e-6)


@pytest.mark.parametrize('link_mode', ['fixed', 'scaled'])
def test_oniom_force_diagnostics_keep_real_atoms_and_raw_cap(inputs, tmp_path, link_mode):
    pytest.importorskip('openmmml')
    pdb, prm = inputs
    engine = OpenMMEngine(CVSet([], allow_empty=True), prm, [0], coords=pdb,
        engine_kw=dict(method='oniom', link_mode=link_mode, charge=1,
                       platform='Reference', timestep_fs=.1))
    engine.enable_force_debug(tmp_path/'debug')
    try:
        engine.build()
        summary = engine._capture_force_diagnostics('test')
        assert summary['oniom']['mode'] == 'symbolic'
        assert engine._last_force_snapshot['force_total_kjmol_nm'].shape == (2, 3)
        assert engine._last_force_snapshot['oniom_model_positions_ang'].shape == (2, 3)
        assert engine._oniom_diagnostics['link_mm_indices'].tolist() == [1]
        assert all(row['particle'] < 2 for row in summary['components']['total']['top_forces'])
        engine.thermalize(19)
        engine.run(2)
        assert np.isfinite(engine.potential_energy())
    finally:
        engine.close()


def test_qmmm_defers_internal_constraints_to_upstream_but_rejects_boundary():
    cv = CVSet([CollectiveVariable('distance', [(0,1)])])
    engine = OpenMMEngine(cv, 'unused.parm7', [0,1], engine_kw={'method':'qmmm'})
    system = mm.System()
    for _ in range(3):
        system.addParticle(12.)
    system.addConstraint(0,1,.1)
    engine._assert_ml_region_unconstrained(system)
    system.addConstraint(1,2,.1)
    with pytest.raises(ValueError, match='holonomic constraint'):
        engine._assert_ml_region_unconstrained(system)


@pytest.mark.parametrize('kind,atoms,center', [
    ('distance', [(0,1)], 1.2),
    ('distance_difference', [(0,1),(2,3)], -.4),
    ('torsion', [(0,1,2,3)], .7),
])
def test_periodic_openmm_bias_matches_cv_and_coordinate_energy_derivative(kind, atoms, center):
    cv = CVSet([CollectiveVariable(kind, atoms)])
    engine = OpenMMEngine(cv, 'unused.parm7', [], engine_kw={'mode':'mm'})
    system = mm.System()
    for _ in range(4):system.addParticle(12.)
    box = np.array([[20.,0.,0.],[4.,18.,0.],[2.,3.,19.]])
    system.setDefaultPeriodicBoxVectors(*(box*unit.angstrom))
    engine._periodic = True
    engine._add_cv_restraints(system)
    engine.context = mm.Context(system, mm.VerletIntegrator(.1*unit.femtoseconds), mm.Platform.getPlatformByName('Reference'))
    xyz = np.array([[.2,.2,.2],[19.3,.4,.3],[18.9,1.3,.7],[18.6,1.6,1.8]])
    k = 3.2
    engine.set_restraints([center], k)
    def energy(pos):
        engine.context.setPositions(pos*unit.angstrom)
        return engine.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
    try:
        value = cv.value(xyz,box)[0]
        expected = k*(1-np.cos(value-center)) if kind=='torsion' else .5*k*(value-center)**2
        assert energy(xyz)==pytest.approx(expected,abs=1e-8)
        force=engine.context.getState(getForces=True).getForces(asNumpy=True).value_in_unit(unit.kilocalorie_per_mole/unit.angstrom)
        eps=1e-5
        plus=xyz.copy();minus=xyz.copy()
        plus[1,1]+=eps;minus[1,1]-=eps
        fd=-(energy(plus)-energy(minus))/(2*eps)
        assert force[1,1]==pytest.approx(fd,rel=1e-6,abs=1e-6)
    finally:
        engine.close()


def test_nonperiodic_ml_seed_roundtrip_preserves_absent_cell(inputs, tmp_path):
    pytest.importorskip('openmmml')
    pdb, _ = inputs
    vacuum = tmp_path/'vacuum.pdb'
    vacuum.write_text('\n'.join(line for line in open(pdb).read().splitlines() if not line.startswith('CRYST1'))+'\n')
    cv=CVSet([], allow_empty=True)
    kw=dict(mode='ml',mlip='uma',charge=0,platform='Reference')
    engine=OpenMMEngine(cv,str(vacuum),[],coords=str(vacuum),engine_kw=kw)
    try:
        engine.build()
        state=engine.save_state()
        assert state[1] is None
        OpenMMEngine.save_state_to(state,tmp_path/'seed.npz')
    finally:
        engine.close()
    state=OpenMMEngine.load_state_from(tmp_path/'seed.npz')
    assert state[1] is None
    worker=OpenMMEngine(cv,str(vacuum),[],coords=str(vacuum),engine_kw=kw)
    try:
        worker.build(positions_ang=state[0]*10,box_ang=state[1])
        worker.load_state(state)
        assert worker.get_box() is None
        assert not worker.system.usesPeriodicBoundaryConditions()
    finally:
        worker.close()


def test_periodic_qm_only_requires_explicit_functional(inputs):
    pdb, _ = inputs
    engine = OpenMMEngine(CVSet([], allow_empty=True), str(pdb), [], coords=str(pdb),
                          engine_kw=dict(mode='ml', mlip='dft', charge=0, spin=1, platform='Reference'))
    with pytest.raises(ValueError, match='explicit engine.ml_model'):
        engine.build()
