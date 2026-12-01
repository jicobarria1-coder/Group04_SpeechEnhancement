import os
HERE=os.path.dirname(os.path.abspath(__file__))
OUT=os.path.join(HERE,"..","results","figures"); os.makedirs(OUT,exist_ok=True)
import csv, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],"font.size":8,"mathtext.fontset":"stix"})
rows=list(csv.DictReader(open(os.path.join(HERE,"..","results","summary.csv"))))
REN={"Method":"method","mean_pesq":"pesq","mean_stoi":"stoi","mean_sisdr_db":"sisdr"}
rows=[{REN.get(k,k):v for k,v in r.items()} for r in rows]
M=[("Noisy","Noisy input","#9E9E9E","o",":"),("B1_SpecSub","B1 spectral subtraction","#E69F00","s","--"),("B2_Wiener","B2 Wiener (DD)","#0072B2","^","--"),("Ablation_FF","Ablation (no GRU)","#999933","v","-."),("Proposed","Proposed","#D55E00","D","-")]
fig,axs=plt.subplots(1,3,figsize=(7.16,2.25))
for ax,(k,lab,sc) in zip(axs,[("pesq","PESQ (wide-band)",1),("stoi","STOI (%)",100),("sisdr","SI-SDR (dB)",1)]):
    for m,name,c,mk,ls in M:
        r=sorted([x for x in rows if x["method"]==m],key=lambda x:float(x["snr_db"]))
        ax.plot([float(x["snr_db"]) for x in r],[float(x[k])*sc for x in r],color=c,marker=mk,ls=ls,lw=1.1 if m=="Proposed" else 0.9,ms=3.2,label=name)
    ax.set_xlabel("Input SNR (dB)"); ax.set_ylabel(lab); ax.set_xticks([-5,0,5,10,15]); ax.grid(alpha=0.3,lw=0.4)
    for s in ("top","right"): ax.spines[s].set_visible(False)
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,loc="upper center",ncol=5,frameon=False,fontsize=7,bbox_to_anchor=(0.5,1.06))
fig.tight_layout(rect=(0,0,1,0.93),w_pad=1.2)
for e in ("png","pdf"): fig.savefig(os.path.join(OUT,f"Fig2_metrics_vs_snr.{e}"),dpi=600,bbox_inches="tight",pad_inches=0.03)
