#!/usr/bin/env python3
"""Final Figure 7 and evidence tables for dispersive PS/PMMA Bragg onions.

The script uses the three frozen selection tables and the corresponding restartable
checkpoints referenced by each row. Melanin-fill performance is compared with the
selected AIR-HOLLOW geometry, not only with the nonabsorbing n=1.75 fill.

Numerical screening is conservative: only nonfinite spectral values are masked, and
only isolated bounded single-wavelength gaps are linearly interpolated in the
plotting copy. No magnitude or derivative filter is applied to Mie resonances.
"""
from __future__ import annotations
import argparse, hashlib, json, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def sha(path):
 h=hashlib.sha256();h.update(path.read_bytes());return h.hexdigest()
def load_payload(row):
 root=Path(row.output_dir)/'checkpoints'; hits=list(root.glob(f"*_{row.task_hash}.pkl"))
 if len(hits)!=1: raise FileNotFoundError(f'Expected one checkpoint for {row.task_hash} in {root}, found {len(hits)}')
 with hits[0].open('rb') as f:return pickle.load(f)
def spectrum(payload,direction):
 case=payload[direction].case_results[0]; wl=np.asarray(case.scattering_result.wavelengths_m)*1e9
 integ=getattr(case,'integrated_result',None) or getattr(case,'collection_result',None)
 return wl,np.asarray(integ.q_collected_geom,float)
def isolated_clean(wl,y,audit,case):
 z=np.asarray(y,float).copy(); bad=~np.isfinite(z)
 for w in wl[bad]:audit.append({**case,'wavelength_nm':float(w),'reason':'nonfinite'})
 z[bad]=np.nan
 for i in np.where(~np.isfinite(z))[0]:
  if i>0 and i<len(z)-1 and np.isfinite(z[i-1]) and np.isfinite(z[i+1]):
   z[i]=np.interp(wl[i],[wl[i-1],wl[i+1]],[z[i-1],z[i+1]])
 return z
def melanin_vs_air(mel,hollow):
 rows=[]
 for _,r in mel.iterrows():
  ref=hollow[np.isclose(hollow.design_nm,r.design_nm)].iloc[0]
  de=float(np.sqrt(sum((float(r[c])-float(ref[c]))**2 for c in ('L','a','b'))))
  rows.append({**r.to_dict(),
   'forward_attenuation_vs_air_hollow_db':float(-10*np.log10(r.forward_integral/ref.forward_integral)),
   'backward_integral_retention_vs_air_hollow':float(r.backward_integral/ref.backward_integral),
   'delta_E76_vs_air_hollow':de,
   'eligible_vs_air_hollow':bool((r.backward_integral/ref.backward_integral)>=.90 and de<=5)})
 return pd.DataFrame(rows)
def main():
 p=argparse.ArgumentParser();
 p.add_argument('--intact',type=Path,required=True);p.add_argument('--hollow',type=Path,required=True);p.add_argument('--melanin',type=Path,required=True)
 p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--style',type=Path)
 a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
 if a.style:plt.style.use(a.style)
 intact=pd.read_csv(a.intact); hollow=pd.read_csv(a.hollow); mel=pd.read_csv(a.melanin)
 trade=melanin_vs_air(mel,hollow); trade.to_csv(a.output_dir/'Table_melanin_tradeoff_vs_air_hollow.csv',index=False)
 audit=[]; fig,ax=plt.subplots(2,2,figsize=(7.2,6.0),constrained_layout=True);A,B,C,D=ax.ravel()
 # A: 470 and 580 nm backward spectra, intact versus selected air hollow.
 colors={470:'#0072B2',580:'#D55E00'}
 for design in (470,580):
  ri=intact[np.isclose(intact.design_nm,design)].iloc[0];rh=hollow[np.isclose(hollow.design_nm,design)].iloc[0]
  pi,ph=load_payload(ri),load_payload(rh);wi,qi=spectrum(pi,'backward');wh,qh=spectrum(ph,'backward')
  qi=isolated_clean(wi,qi,audit,{'stage':'intact','design_nm':design});qh=isolated_clean(wh,qh,audit,{'stage':'hollow','design_nm':design})
  A.plot(wi,qi,color=colors[design],label=f'{design} nm intact');A.plot(wh,qh,color=colors[design],ls='--',label=f'{design} nm hollow')
 A.set(xlim=(400,900),xlabel='Wavelength [nm]',ylabel='Backward-collected efficiency',title='a  Selected spectra');A.legend(fontsize=7,ncol=2)
 # B: domain-count reduction and integral retention.
 x=np.arange(len(intact)); width=.34
 B.bar(x-width/2,intact.n_layers,width,label='Intact domains',color='#9ecae1');B.bar(x+width/2,hollow.remaining_layers,width,label='Remaining domains',color='#3182bd')
 B.set_xticks(x,[f'{v:.0f}' for v in intact.design_nm]);B.set(xlabel='Design wavelength [nm]',ylabel='Radial domains',title='b  Hollowing selected by colour retention');B.legend(fontsize=7)
 for i,r in hollow.reset_index(drop=True).iterrows(): B.text(i+width/2,r.remaining_layers+2,f'{100*r.backward_integral_retention:.0f}%',ha='center',fontsize=6)
 # C: CIELAB arrows.
 for _,ri in intact.iterrows():
  rh=hollow[np.isclose(hollow.design_nm,ri.design_nm)].iloc[0]; col=ri.hex if isinstance(ri.hex,str) else '#777777'
  C.annotate('',xy=(rh.a,rh.b),xytext=(ri.a,ri.b),arrowprops=dict(arrowstyle='->',color=col,lw=1.2))
  C.scatter([ri.a],[ri.b],facecolor=col,edgecolor='k',s=28);C.scatter([rh.a],[rh.b],facecolor='white',edgecolor=col,s=28)
  C.text(rh.a+1,rh.b+1,f'{ri.design_nm:.0f}',fontsize=6)
 C.set(xlabel=r'$a^*$',ylabel=r'$b^*$',title='c  Intact to hollow colour shift')
 # D: melanin-like fill tradeoff relative to AIR hollow.
 for design,g in trade.groupby('design_nm'):
  g=g.sort_values('fill_k');D.plot(g.backward_integral_retention_vs_air_hollow,g.forward_attenuation_vs_air_hollow_db,'o-',color=colors[int(design)],label=f'{design:.0f} nm')
  for _,r in g.iterrows():
   if r.fill_k in (0.003,0.01,0.03):D.annotate(f"{r.fill_k:g}",(r.backward_integral_retention_vs_air_hollow,r.forward_attenuation_vs_air_hollow_db),xytext=(2,3),textcoords='offset points',fontsize=5)
 D.axvline(.9,color='.45',ls=':',lw=.8);D.set(xlabel='Backward-integral retention vs air hollow',ylabel='Forward attenuation vs air hollow [dB]',title='d  Melanin-like fill trade-off');D.legend()
 for xax in ax.flat:xax.grid(alpha=.16)
 for ext in ('pdf','png'):fig.savefig(a.output_dir/f'Figure7_real_material_PS_PMMA.{ext}',dpi=600 if ext=='png' else None,bbox_inches='tight')
 plt.close(fig)
 pd.DataFrame(audit).to_csv(a.output_dir/'Figure7_numerical_audit.csv',index=False)
 # Compact main table.
 main=hollow[['design_nm','n_layers','hollow_layers','remaining_layers','diameter_nm','backward_integral_retention','spectral_correlation','delta_E76','colour_performance_retention','hex']].copy()
 main=main.merge(intact[['design_nm','n_PS_design','n_PMMA_design','delta_n_design']],on='design_nm')
 main.to_csv(a.output_dir/'Table_main_real_material.csv',index=False)
 main.to_latex(a.output_dir/'Table_main_real_material.tex',index=False,float_format='%.4g',escape=False,caption='Selected dispersive PS/PMMA geometries and hollowing performance.',label='tab:real_material_main')
 # Complete SI table.
 si=intact.merge(hollow[['design_nm','hollow_layers','remaining_layers','backward_integral_retention','backward_peak_retention','spectral_correlation','delta_E76','colour_performance_retention','hex']],on='design_nm',suffixes=('_intact','_hollow'))
 si.to_csv(a.output_dir/'Table_SI_real_material_complete.csv',index=False)
 si.to_latex(a.output_dir/'Table_SI_real_material_complete.tex',index=False,float_format='%.5g',escape=False,caption='Complete selected PS/PMMA intact and hollow geometries.',label='tab:real_material_si')
 manifest={'inputs':{str(x):sha(x) for x in (a.intact,a.hollow,a.melanin)},'outputs':[],'melanin_baseline':'selected air-hollow geometry','numerical_screening':'nonfinite only; isolated bounded single-point interpolation for figure copies'}
 manifest['outputs']=[x.name for x in sorted(a.output_dir.iterdir())];(a.output_dir/'Figure7_manifest.json').write_text(json.dumps(manifest,indent=2))
 print('Saved',a.output_dir)
if __name__=='__main__':main()
