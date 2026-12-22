import sys, numpy as np, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/user/mie_bragg_onion/src')
from bragg_onion.spectrum_colour_props import compute_color_properties
def metrics(wl, q):
    m=(wl>=380)&(wl<=780)
    r=compute_color_properties(np.asarray(wl[m],float), np.asarray(q[m],float), normalize_input=False)
    out={}
    for k,v in r.items():
        if isinstance(v,dict): out.update(v)
    e=dict(eta_C=out['eta_C'],eta_L=out['eta_L'],L=out.get('L'),C=out.get('C'),hue=out.get('hue_deg',out.get('h')))
    e['d_opt']=float(np.hypot(1-e['eta_C'],1-e['eta_L']))
    wm=wl[m]; e['lam_max']=float(wm[np.argmax(q[m])]); e['qmax']=float(np.max(q[m])); e['integral']=float(np.trapezoid(q[m],wm))
    return e
