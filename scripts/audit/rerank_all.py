import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
import sys; sys.path.insert(0,'/home/user/audit')
import numpy as np, pandas as pd
from multiprocessing import Pool
from rerank import job
if __name__=='__main__':
    D='/mnt/user-data/uploads/P1_BraggSpericalPigments/Simulation/MIE_Computation/Scattnlay_BraggOnion/outputs/run_secondary_sweep_02/'
    a=pd.read_parquet(D+'df_all.parquet')
    a['d_opt']=np.hypot(1-a.eta_C.clip(upper=1),1-a.eta_L.clip(upper=1))
    p=pd.read_csv('optim_singularity_prediction.csv'); a['n_sing']=p.n_sing.values
    a['task_id']=np.arange(len(a))
    clean_top=a[a.n_sing==0].sort_values('d_opt').groupby('design_peak_wavelength_nm').head(5)
    sel=pd.concat([a[a.n_sing>0],clean_top])
    cols=['task_id','design_peak_wavelength_nm','n_layers','n_A','n_B','k','absorber_location','eta_C','eta_L','d_opt','q_collected_geom_max','q_collected_geom_peak_wavelength_nm','Qsca_max']
    tasks=[{c:r[c] for c in cols} for _,r in sel.iterrows()]
    print(len(tasks),flush=True)
    with Pool(4) as pool: res=pool.map(job,tasks,chunksize=4)
    df=pd.DataFrame([r[0] for r in res]); df.to_csv('rerank_all_singular.csv',index=False)
    np.save('rerank_all_singular_spectra.npy',np.array([r[1] for r in res]).astype(np.float32))
    print('done',flush=True)
