# GitHub/Zenodo release inventory

## GitHub-tracked
- `src/bragg_onion/`: authoritative analysis library.
- `scripts/real_material/`: production and analysis scripts.
- `configs/real_material/`: frozen parameter configuration.
- `styles/publication.mplstyle`: publication rendering style.
- `manuscript/snippets/`: Methods, Results and captions.
- `outputs/figures/main/Figure7/`: final PDF/PNG, concise tables, evidence map, audit and manifest.
- `environment.yml`, `pyproject.toml`, `CITATION.cff`, `README.md`.

## Zenodo archive
- restartable checkpoint Pickles for intact, hollowing and melanin-fill sweeps;
- raw and processed spectra tables;
- full task manifests and run metadata;
- complete SI tables;
- numerical audit tables;
- Tidy3D monitor data and simulation configurations.

## Required provenance
Every archive item should record: Git commit, script SHA-256, input-file SHA-256, command line, Python/package versions, creation time, parameter manifest and the raw-to-processed relationship.

## Suggested release title
`Data and code for structural colour, hollowing and field enhancement in Bragg onions`
