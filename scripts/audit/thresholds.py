import pandas as pd, numpy as np
d=pd.read_csv('recalc_hollowing.csv.gz'); d=d[d.hollow_layers%2==0]
d['remA']=(120-d.hollow_layers)//2
scr=pd.read_csv('/home/user/mie_bragg_onion/data/paper/hollowing/hollowing_spectra_screened.csv.gz')
raw={}
for des,f in [(470,'hollow_absorption_470nm_fine'),(580,'hollowing_580nm_nA1p129')]:
    ex=pd.read_csv(f'/home/user/mie_bragg_onion/data/workstation_exports/{f}/spectra_long.csv.gz')
    summ=pd.read_csv(f'/home/user/mie_bragg_onion/data/workstation_exports/{f}/hollow_absorption_summary.csv').drop_duplicates('task_hash').set_index('task_hash')
    ex['h']=ex.file.str.extract(r'_([0-9a-f]{20})\.pkl')[0].map(summ.hollow_layers)
    raw[des]=ex
def thr(ret, target):
    # contiguous from intact downwards (same rule as screen_hollowing_spectra.threshold)
    s=ret.sort_index(ascending=False); ans=int(s.index[0])
    for k,v in s.items():
        if v>=target: ans=int(k)
        else: break
    return ans
rows=[]; curves={}
for des in (470,580):
    g=d[d.design_nm==des]; ex=raw[des]
    ints={}
    for h,gg in g.groupby('hollow_layers'):
        gg=gg.sort_values('wavelength_nm'); wl=gg.wavelength_nm.values; remA=(120-h)//2
        b=ex[(ex.h==h)&(ex.direction=='backward')].sort_values('wavelength_nm'); f=ex[(ex.h==h)&(ex.direction=='forward')].sort_values('wavelength_nm')
        rb=b.q_collected_geom.values; rf=f.q_collected_geom.values
        corr=np.where(gg.predicted_singular, gg.qb_rec, gg.qb_exact)
        corrf=np.where(gg.predicted_singular, gg.qf_rec, gg.qf_exact)
        s=scr[(scr.design_nm==des)&(scr.remaining_A==remA)].sort_values('wavelength_nm')
        ok=np.isfinite(s.qback.values)
        ints[remA]=dict(A_raw=np.trapezoid(rb,wl), B_screened=np.trapezoid(s.qback.values[ok],wl[ok]),
                        C_recalc=np.trapezoid(corr,wl), D_recalc_all=np.trapezoid(gg.qb_rec.values,wl),
                        F_raw=np.trapezoid(rf,wl), F_recalc=np.trapezoid(corrf,wl))
    I=pd.DataFrame(ints).T.sort_index()
    # E: common mask -> drop every wavelength flagged in ANY particle of the design (export |qabs|>1e-6), raw values
    bad=ex[(ex.direction=='backward')&(ex.qabs.abs()>1e-6)].wavelength_nm.unique()
    E={}
    for h,gg in g.groupby('hollow_layers'):
        gg=gg.sort_values('wavelength_nm'); wl=gg.wavelength_nm.values; keep=~np.isin(wl,bad)
        corr=np.where(gg.predicted_singular, gg.qb_rec, gg.qb_exact)
        E[(120-h)//2]=np.trapezoid(corr[keep],wl[keep])
    I['E_common_mask']=pd.Series(E)
    R=I/I.loc[60]
    curves[des]=R
    for c in ['A_raw','B_screened','C_recalc','D_recalc_all','E_common_mask']:
        rows.append(dict(design=des,treatment=c,**{f'thr{int(t*100)}':thr(R[c],t) for t in (0.5,0.8,0.9,0.95)},
                         R_at_13=R[c].get(13),R_at_4=R[c].get(4),R_at_5=R[c].get(5),R_at_2=R[c].get(2),max_R=R[c].max()))
T=pd.DataFrame(rows); print(T.round(4).to_string())
pd.concat({k:v for k,v in curves.items()}).to_csv('retention_curves_all_treatments.csv')
for des in (470,580):
    print(des); print(curves[des][['A_raw','B_screened','C_recalc','E_common_mask','F_recalc']].round(4).loc[[1,2,3,4,5,6,8,10,13,15,19,20,25,31,40,60]].to_string())
T.to_csv('threshold_sensitivity.csv',index=False)
