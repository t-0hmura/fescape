# Umbrella, string, and committor

Use **umbrella** when you can specify the reaction path in collective variables (CVs). Use **string**
when you want swarms of short trajectories to adjust a path between prepared reactant/product endpoints.
Both methods then sample stationary umbrella windows, combine them with PyMBAR, and save a potential
of mean force (PMF). A PMF maximum identifies a **candidate transition region**.

A string whose free-energy gradient is tangent to the path can satisfy a path-convergence condition.
This condition applies along the path and does not by itself identify its transition state. A barrier
maximum on that path still needs adequate equilibrium sampling and a dynamical assessment.

Use **committor** to release multiple configurations from that region and estimate the probability of
reaching the product basin before the reactant basin. This checks the dynamics of the chosen model and
basins. A low PMF barrier or successful program exit alone does not establish a transition-state ensemble.

## Run the workflow

```bash
fescape init -o system.yaml
# Edit the prepared inputs, physical model, CVs, and sampling settings.
fescape umbrella -c system.yaml -w run
# Alternatively: fescape string -c system.yaml -w run

fescape ts -c system.yaml -w run --dry-run
fescape ts -c system.yaml -w run
```

`committor` is accepted as an alias of `ts`. If both FES methods are present, choose
`--method umbrella` or `--method string`, or set `committor.source` in the configuration.

String optimization needs at least two CVs to change the path perpendicular to its tangent. After
optimization, keep the stationary production stage enabled; `--no-fes` produces no production PMF or
recorded shooting ensemble. For umbrella, use `reaction_path.segments` to specify the window centers.
Multiple segments can describe successive chemical steps.

All three stages use the selected `engine.mode` (`mm`, `ml`, or `mlmm`) and the same CV definitions,
temperature and periodic geometry. Pure MM is useful for conformational sampling; a fixed classical
bond topology does not model bond-breaking chemistry. Choose the physical potential accordingly.

## Configure the committor

```yaml
committor:
  source: umbrella
  basin_R: {cv: breaking_bond, op: '<', val: 1.8}
  basin_P: {cv: breaking_bond, op: '>', val: 2.5}
  n_shot_points: 50
  n_shots: 100
  max_time_ps: 5
```

The basin thresholds above are examples; define disjoint regions inside your actual stable reactant and
product states. A basin can be a list of conditions, all of which must match. For successive reactions,
use `committor.basins: [{basin_R: ..., basin_P: ...}, ...]`, one adjacent basin pair per extracted barrier
in numerical order. For example, test R/I for the first barrier and I/P for the second.

| Setting | Meaning |
|---|---|
| `n_shot_points` | Number of starting configurations requested. The default is 50. |
| `n_shots` | Fresh velocity draws per configuration. The default is 100. |
| `max_time_ps` | Maximum duration of each shot. A trajectory stops on its first detected basin entry. |
| `max_steps` | Alternative duration in integration steps. Set either this or `max_time_ps`. |
| `check_every` | Basin checking interval in MD steps. The default is every step. |
| `selection_width` | Half-width of the candidate region in normalized path progress; default 0.05. |
| `seed` | Reproducible configuration selection and velocity-seed schedule; default 90001. |

The defaults are a starting calculation plan, not universal adequacy thresholds. At an observed 50:50
split, 100 independent completed shots give a pointwise Wilson 95% interval of approximately 0.404–0.596;
400 give approximately 0.451–0.549. More shots improve a configuration's estimate. More independent
configurations improve coverage of protein/solvent heterogeneity. Check both.

`--dry-run` selects configurations and writes `d_committor/plan.json`, showing the available structures,
effective count from weights, total shots and maximum aggregate MD time. It performs no shooting.

The `assessment` block counts pointwise 95% intervals that exclude 0.5. With 50 configurations of
100 shots, about three exclusions are expected by chance even if every configuration has committor
0.5. The count is a screen; `ensemble.status`, `intrinsic_variance` and its bootstrap interval provide
the heterogeneity estimate shown in `committor.md`.

## Check the sampled PMF first

`d_umbrella/sampling.md` or `d_swarm/sampling.md` reports retained samples, window overlap and
chronological block barriers. `fes.convergence_blocks` defaults to 4 in the CLI; set 0 to disable it or
an integer of at least 2 to change it. Each block uses the same estimator, bias strengths, temperature,
bins and acceptance checks as the full data. The report keeps an unsupported block's failure reason;
it does not turn its raw maximum into an accepted barrier.

Compare barriers and the profile across blocks and independent repeats. Four blocks are a diagnostic,
not a universal convergence test or four independent experimental replicates. The plot's shaded band
is one pointwise standard error from MBAR; it is not a 95% interval on the barrier or a measure of
unobserved slow motions. State the chemical direction and reference basin when comparing barriers.

## Reuse the stationary windows

Keep `fes.record_stride > 0` to save coordinates, cells, CVs, window IDs and steps. Committor selection
uses these recorded CV rows for a separate, matching PyMBAR weight calculation. The PMF's CV sampling
stride can differ from the coordinate recording stride.

FEScape removes the detected equilibration segment and thins correlation in each window's restraint
energy using PyMBAR timeseries tools. It then selects a uniform subset of the retained frames inside
the requested region and retains their unbiased importance weights. All sampling windows must be
represented in the recording. A single CV-based correlation test cannot prove that slow protein or
solvent motions are equilibrated; inspect independent blocks or replicas and relevant observables.

If there are too few eligible frames, the plan shows the actual count. If there are no frames or required
provenance is missing, ensemble shooting stops with an explanation. Extend the relevant windows or
record the missing coordinates. It does not silently substitute a single structure. To deliberately
test one candidate, use `n_shot_points: 1`; an explicit `committor.ts` structure also selects a single
configuration. That result describes the specified structure, not an umbrella-window ensemble.

## Read the result

- `d_committor/committor.md`: readable summary and one row per starting configuration.
- `d_committor/committor.json`: outcomes, first-detected hitting steps, configuration weights, pointwise
  confidence intervals, unresolved fractions, and ensemble statistics.
- `d_committor/checkpoints/`: completed configurations, keyed by the input ensemble and protocol.

Rerunning the same command reuses matching completed configurations. If a job stopped during a
configuration's shots, that configuration is rerun. A changed physical model, basin, seed, selected
coordinates or protocol gets a different checkpoint identity. The random force stream after a restart
need not reproduce an uninterrupted trajectory bit for bit; it still samples the declared dynamics.

First inspect unresolved shots. Their destination is unknown, so the fraction P/(P+R) is conditional on
commitment before the time limit. The report also gives the range obtained by assigning every unresolved
shot to R or P. Extend the horizon and verify temporal resolution where this uncertainty matters.

For fully committed ensembles, inspect the weighted center and distribution, accounting for finite-shot
binomial broadening. `intrinsic_std` estimates variation between configurations after that correction;
its uncertainty matters, especially when the variance estimate is near zero. The configuration bootstrap
treats estimated MBAR weights as fixed and does not account for unsampled slow motions. Neither a pooled
mean of 0.5 nor a wide confidence interval containing 0.5 certifies a TSE. Check independent sampling,
the selected region's width, and basin definitions before drawing that scientific conclusion.

## References

- [Pan, Sezer and Roux (2008)](https://doi.org/10.1021/jp0777059): string with swarms and configuration-wise committor distributions.
- [Matsunaga et al. (2012)](https://doi.org/10.1371/journal.pcbi.1002555): stationary umbrella sampling after string optimization and reuse of its configurations for dynamical tests.
- [Peters (2006)](https://doi.org/10.1063/1.2409924): separating intrinsic committor variation from finite-shot histogram broadening.
- [Shirts and Chodera (2008)](https://doi.org/10.1063/1.2978177): multistate reweighting with MBAR.
