# Numerical audit scripts (2026-12-19)

Scratch scripts from the numerical audit of the python-scattnlay results, kept for provenance.
They were run from a working folder (`/home/user/audit`) and import each other by that path; adjust
`sys.path` before re-running.

Finding: python-scattnlay 2.4 returns wrong Mie coefficients when m*x at a layer interface is an
integer multiple of pi (quarter-wave layers on an integer-nm grid hit this often). Recovery: evaluate
at lambda +- 1e-4 nm and average; checked against an arbitrary-precision mpmath solver (`mpmie.py`,
`mpcheck*.py`) to 5 digits.

Outputs used in the paper repository:
- `data/paper/ideal_optima/best_case_0850nm_corrected_721theta.csv` (`run850b.py`): the 850 nm
  optimum of Table S1, stored (`q_stored`) and corrected (`q_corr`) backward efficiency, 380-780 nm.
- `data/paper/ideal_optima/optimisation_sweep_singularity_check.csv.gz` (`rerank_all.py`): for every
  task of the optimisation sweep, the number of singular wavelengths and the corrected eta_C, eta_L, d_opt.

Main modules: `core.py`/`core2.py` (layer stack, singularity detection and recovery), `colourm.py`
(colour metrics), `fast.py`, `predict.py`.
