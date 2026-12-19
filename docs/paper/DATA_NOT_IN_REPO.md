# Data used in the paper that is not (yet) in this repository

| item | where it is | needed for | action |
|---|---|---|---|
| full optimisation sweep spectra (22,320 tasks; the colour table of all tasks is in `data/paper/ideal_optima/optimisation_sweep_colours.csv.gz`) | laptop P1 `Simulation/MIE_Computation/Scattnlay_BraggOnion/outputs/run_secondary_sweep_02/` | spectra behind the Fig. 2a trails | upload to Zenodo as a separate data record (too large for git) |
| fixed-outer-shell size sweep spectra (5-40 um) | laptop WSL or workstation `D:\Rocca\MieScattering\outputs` | Fig. S5, Table S3 | export with `scripts/export/export_workstation_spectra.py`, then restyle S5 |
| sensitivity threshold table | laptop `outputs/sensitivity_analysis` | Fig. S2 | export CSV into `data/paper/sensitivity/` |
| raw hollowing / fill / PS-PMMA pickles | workstation `D:\Rocca\MieScattering\outputs` | recalculation of the flagged 470 nm points | keep; archive separately on Zenodo if possible |
| Tidy3D `sample.hdf5` files (several GB) | laptop P1 `Simulation/Tidy3D/runs/` | Fig. 3a,b, S3 (compact npz exports are in `data/paper/tidy3d/`) | archive separately on Zenodo |
| 53-layer convergence evidence | laptop P1 `Simulation/Tidy3D/runs/resonance_purcell` | SI S7 scepticism paragraph | optional |
