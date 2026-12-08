"""Export compact, git-sized copies of workstation sweep outputs (read-only on sources)."""
import gzip, csv, pickle, shutil, sys, traceback
from pathlib import Path
import numpy as np

D = Path('/mnt/d/Rocca/MieScattering/outputs')
SOURCES = [D/'h110_fill_nk_sweep', D/'hollow_absorption_470nm_fine', D/'hollow_absorption_470nm_h110_fine',
           D/'hollowing_580nm_nA1p129', D/'homogeneous_reference_470nm_v3',
           Path.home()/'wslwork/mie_bragg_onion/outputs/real_material']
OUT = Path('data/workstation_exports')
MAXCOPY = 20e6  # copy tables/manifests up to 20 MB each

def spectra(sweep):
    for ci, case in enumerate(getattr(sweep, 'case_results', [])):
        sc = case.scattering_result
        integ = getattr(case, 'integrated_result', None) or getattr(case, 'collection_result', None)
        wl = np.asarray(sc.wavelengths_m, float) * 1e9
        q = np.asarray(integ.q_collected_geom, float)
        yield ci, wl, q, np.asarray(sc.qsca, float), np.asarray(sc.qabs, float)

for src in SOURCES:
    if not src.exists():
        print('MISSING', src); continue
    dst = OUT/src.name; dst.mkdir(parents=True, exist_ok=True)
    for f in src.rglob('*'):
        if f.is_file() and f.suffix in {'.csv', '.json', '.log', '.txt', '.tex'} and f.stat().st_size < MAXCOPY:
            t = dst/f.relative_to(src); t.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, t)
    pkls = sorted(src.rglob('*.pkl')); n_ok = 0
    with gzip.open(dst/'spectra_long.csv.gz', 'wt', newline='') as g, open(dst/'export_errors.txt', 'w') as err:
        w = csv.writer(g)
        w.writerow(['file', 'direction', 'case', 'wavelength_nm', 'q_collected_geom', 'qsca', 'qabs'])
        for p in pkls:
            try:
                with p.open('rb') as fh: pay = pickle.load(fh)
                items = pay.items() if isinstance(pay, dict) else [('single', pay)]
                for direction, sweep in items:
                    for ci, wl, q, qs, qa in spectra(sweep):
                        for row in zip(wl, q, qs, qa):
                            w.writerow([p.relative_to(src).as_posix(), direction, ci] + ['%.7g' % v for v in row])
                n_ok += 1
            except Exception:
                err.write(f'{p}\n{traceback.format_exc()}\n')
    print(f'{src.name}: {n_ok}/{len(pkls)} checkpoints exported')
