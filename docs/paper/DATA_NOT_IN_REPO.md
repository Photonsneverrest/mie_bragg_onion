# Data used in the paper that is not (yet) in this repository

| item | where it is | needed for | action |
|---|---|---|---|
| 850 nm best-case checkpoint (721 angles, 300-850 nm) | not on the laptop P1 folder; maybe laptop WSL `~/wslwork/Scattnlay_BraggOnion_clean/outputs/run_secondary_sweep_02/` or workstation | Fig. 2c (850 nm curve), Table S1 | copy `best_case_850*.pkl` and rerun `export_laptop_inputs.py`; or keep the 850 nm optimum flagged/dropped |
| full optimisation sweep (`df_all.parquet`, 22,320 tasks) | laptop P1 `Simulation/MIE_Computation/Scattnlay_BraggOnion/outputs/run_secondary_sweep_02/` | provenance of Fig. 2 / Table S1 | upload to Zenodo as a separate data record (too large for git) |
| fixed-outer-shell size sweep spectra (5-40 um) | laptop WSL or workstation `D:\Rocca\MieScattering\outputs` | Fig. S5, Table S3 | export with `scripts/export/export_workstation_spectra.py`, then restyle S5 |
| sensitivity threshold table | laptop `outputs/sensitivity_analysis` | Fig. S2 | export CSV into `data/paper/sensitivity/` |
| raw hollowing / fill / PS-PMMA pickles | workstation `D:\Rocca\MieScattering\outputs` | recalculation of the flagged 470 nm points | keep; archive separately on Zenodo if possible |
| Tidy3D `sample.hdf5` files (several GB) | laptop P1 `Simulation/Tidy3D/runs/` | Fig. 3a,b, S3 (compact npz exports are in `data/paper/tidy3d/`) | archive separately on Zenodo |
| 53-layer convergence evidence | laptop P1 `Simulation/Tidy3D/runs/resonance_purcell` | SI S7 scepticism paragraph | optional |
