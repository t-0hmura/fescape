"""A swarm must average restrained configurations as well as dynamical noise."""
import numpy as np

from fescape.cv import CVSet, CollectiveVariable
from fescape.engines.mock import MockEngine, curved_channel
from fescape.swarm import run_swarm


def test_swarm_uses_a_thermal_configuration_ensemble():
    cvset = CVSet([CollectiveVariable('distance', [(0, 1)], name='x'),
                   CollectiveVariable('distance', [(2, 3)], name='y')])
    center = np.array([0., -0.8])
    engine = MockEngine(cvset, potential=curved_channel(), z0=center)
    result = run_swarm(engine, cvset, center, 40., equil_steps=150,
                       n_swarm=20, swarm_steps=1, base_seed=506)
    assert result.n_used == 20
    assert np.unique(result.z_start, axis=0).shape[0] == 20, (
        'All trajectories must sample their own restrained configuration; '
        'reusing one snapshot leaves configuration noise unaveraged.')
