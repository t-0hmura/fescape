# Examples

Illustrative `system.yaml` configs for the three ways an ML region is usually defined. They are
**templates** — point `topology`/`reactant`/`product` at your own MD-ready system (a shared `parm7` + two
`rst7` endpoints; see the repo README's *System preparation from a PDB* section) and adjust the CV atom indices, charge, and
sampling counts. Each runs the same way:

```bash
fescape umbrella -c <example>.yaml   # PMF along the fixed reaction coordinate -> TS
fescape string   -c <example>.yaml   # SMwST-optimized path -> PMF -> TS
fescape ts       -c <example>.yaml   # committor (pB) validation of the extracted TS
# fescape run is the same as fescape string; umbrella and ts are separate commands.
```

| file | ML region | shows |
|---|---|---|
| `ligand_active_site.yaml` | `{ligand: true}` | the common case — the whole substrate is ML, no bond is cut (no link-H) |
| `pocket_with_link_h.yaml` | `{within: 4.0, of: {ligand: true}, exclude_backbone: true}` | an active-site pocket that cuts protein side chains at Cα-Cβ → **link-H**; a catalytic metal kept in the ML region |
| `mm_only.yaml` | — (`mlip: mm`) | a pure-MM free energy (no ML region / ML env) for a large system or a conformational PMF |

Notes:

- **Charge/spin describe the ML region as the model sees it** — including each link-H (one added electron
  apiece), and including any catalytic metal you put in the region. Set `engine.charge`/`engine.spin`
  accordingly; the electron-count parity is checked at load.
- **Backends**: `mace` (MACE-OMOL, env `environment.yml`), `uma` (default; uma-s-1p2, env `environment-uma.yml`),
  `orb` (orb_v3_conservative_omol, env `environment-orb.yml`). All are OMol25-domain, so charged active sites are in
  domain — set the real `charge`. `dft` (gpu4pyscf, env `environment-qm.yml`) runs the same region as QM/MM; see
  the repo README's *QM with gpu4pyscf* section.
- **Input must be MD-ready**: a box straight from `tleap` (never run through MD) can produce NaN during equilibration;
  pre-equilibrate it once (minimize → temperature ramp → NPT) first.
- **Verify the resolved ML region** before a production run — especially that a `{within}` pocket cut lands
  on clean C-C bonds (a non-C-C cut warns) and that a catalytic metal is actually included.
