"""Import MD-ready endpoints without running force-field preparation."""
from pathlib import Path


def write_restart(path, positions_ang, box_ang=None):
    """Write an Amber coordinate restart without requiring MM parameters."""
    import os
    import numpy as np
    from parmed.amber import Rst7
    from ..recorder import box6_from_vectors
    xyz = np.asarray(positions_ang, float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("restart coordinates must be finite (N,3)")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rst = Rst7(natom=len(xyz))
    rst.coordinates = xyz
    if box_ang is not None:
        rst.box = box6_from_vectors(box_ang)
    tmp = str(out) + ".tmp"
    rst.write(tmp)
    os.replace(tmp, out)


def copy_prepared_endpoints(cfg, workdir, stage, logger=print):
    from ..cvsetup import read_state_ang
    from .minimize import min_output
    from .equilibrate import eq_output
    from .release import release_output
    output = {"minimize": min_output, "equilibrate": eq_output, "release": release_output}[stage]
    for endpoint, key in (("R", "reactant"), ("P", "product")):
        pos, box = read_state_ang(cfg[key], cfg["topology"])
        write_restart(output(workdir, endpoint), pos, box)
    logger(f"[{stage}] imported prepared endpoints (md.preparation: input); no MD executed")
