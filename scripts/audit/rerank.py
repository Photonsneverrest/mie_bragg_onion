import sys; sys.path.insert(0,'/home/user/audit')
import numpy as np, pandas as pd
from multiprocessing import Pool
from fast import qfast
from predict import layers, singular_wavelengths
from colourm import metrics
TH181=np.deg2rad(np.linspace(0,180,181))
WL=np.arange(380,781,1.0)
def job(t):
    r,n=layers(t['design_peak_wavelength_nm'],int(t['n_layers']),t['n_A'],t['n_B'],t['k'],t['absorber_location'])
    sing=set(singular_wavelengths(r,n,WL))
    qe=np.empty(len(WL)); qc=np.empty(len(WL))
    for i,l in enumerate(WL):
        qe[i]=qfast(r,n,l,TH181)[0]
        qc[i]=(qfast(r,n,l-1e-4,TH181)[0]+qfast(r,n,l+1e-4,TH181)[0])/2 if l in sing else qe[i]
    me=metrics(WL,qe); mc=metrics(WL,qc)
    out=dict(t); out.update({f'{k}_repro':v for k,v in me.items()}); out.update({f'{k}_corr':v for k,v in mc.items()}); out['n_sing']=len(sing)
    return out, qc
if __name__=='__main__':
    D='/mnt/user-data/uploads/P1_BraggSpericalPigments/Simulation/MIE_Computation/Scattnlay_BraggOnion/outputs/run_secondary_sweep_02/'
    a=pd.read_parquet(D+'df_all.parquet')
    a['d_opt']=np.hypot(1-a.eta_C.clip(upper=1),1-a.eta_L.clip(upper=1))
    K=int(sys.argv[1]) if len(sys.argv)>1 else 40
    cand=a.sort_values('d_opt').groupby('design_peak_wavelength_nm').head(K)
    cols=['design_peak_wavelength_nm','n_layers','n_A','n_B','k','absorber_location','eta_C','eta_L','d_opt','q_collected_geom_max','q_collected_geom_peak_wavelength_nm','Qsca_max']
    tasks=[{c:r[c] for c in cols} for _,r in cand.iterrows()]
    with Pool(4) as p: res=p.map(job,tasks,chunksize=1)
    df=pd.DataFrame([r[0] for r in res]); df.to_csv(f'rerank_top{K}.csv',index=False)
    np.save(f'rerank_top{K}_spectra.npy',np.array([r[1] for r in res]))
    print('done')
