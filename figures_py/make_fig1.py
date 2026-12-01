import os
HERE=os.path.dirname(os.path.abspath(__file__))
OUT=os.path.join(HERE,"..","results","figures"); os.makedirs(OUT,exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],"font.size":8,"mathtext.fontset":"stix"})
fig, ax = plt.subplots(figsize=(7.16,2.3)); ax.set_xlim(0,100); ax.set_ylim(-3,30); ax.axis("off")
DSP="#FFFFFF"; NN="#D9D9D9"
def box(x,y,w,h,t,fc=DSP):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.25,rounding_size=0.8",fc=fc,ec="black",lw=0.8))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=7.2,linespacing=1.15)
def arr(x1,y1,x2,y2,lab=None,off=1.3,ha="center"):
    ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="-|>",lw=0.8,color="black",shrinkA=0,shrinkB=0,mutation_scale=7))
    if lab: ax.text((x1+x2)/2,(y1+y2)/2+off,lab,ha=ha,va="bottom",fontsize=7.2,style="italic")
# top row (signal path)
ty,th=22,7
ax.text(1.5,ty+th/2,r"$y(t)$",ha="center",va="center",fontsize=8)
box(5,ty,14,th,"Framing\n√Hann, 32 ms")
box(23,ty,11,th,"FFT\n512 points")
mx=60; ax.add_patch(plt.Circle((mx,ty+th/2),2.0,fc="white",ec="black",lw=0.8)); ax.text(mx,ty+th/2,"×",ha="center",va="center",fontsize=10)
box(70,ty,17,th,"IFFT + overlap-\nadd, 16 ms hop")
ax.text(97.5,ty+th/2,r"$\hat{s}(t)$",ha="center",va="center",fontsize=8)
arr(3,ty+th/2,5,ty+th/2); arr(19,ty+th/2,23,ty+th/2)
arr(34,ty+th/2,mx-2,ty+th/2,r"$Y(k,l)$")
arr(mx+2,ty+th/2,70,ty+th/2,r"$\hat{S}(k,l)$"); arr(87.5,ty+th/2,95.5,ty+th/2)
# bottom row (gain estimation)
by,bh=3,8
bx=41; ax.plot(bx,ty+th/2,"ko",ms=2.5)
xs=[(4,12,"ERB pooling\n|·|², B = 32",DSP),(19,7,"log",DSP),(29,10,"FC 64\n+ ReLU",NN),(42,8,"GRU\n64",NN),(53,8,"GRU\n64",NN),(64,11,"FC 32\n+ sigmoid",NN),(78,14,"Band→bin\ninterp. + floor",DSP)]
for x,w,t,fc in xs: box(x,by,w,bh,t,fc)
ax.plot([bx,bx],[ty+th/2,15.5],color="black",lw=0.8); ax.plot([bx,10],[15.5,15.5],color="black",lw=0.8); arr(10,15.5,10,by+bh+0.3)
for (x1,w1,*_),(x2,*__) in zip(xs[:-1],xs[1:]): arr(x1+w1+0.3,by+bh/2,x2-0.3,by+bh/2)
ax.text(27.2,by+bh/2+0.9,r"$E_b$",ha="center",va="bottom",fontsize=7.2,style="italic")
ax.text(76.6,by+bh/2+0.9,r"$g_b$",ha="center",va="bottom",fontsize=7.2,style="italic")
# gain up to multiplier
gx=85; ax.plot([gx,gx],[by+bh+0.3,15.5],color="black",lw=0.8); ax.plot([gx,mx],[15.5,15.5],color="black",lw=0.8); arr(mx,15.5,mx,ty+th/2-2.0)
ax.text(mx+1.2,17.2,r"$G(k,l)$",ha="left",va="bottom",fontsize=7.2,style="italic")
# legend
ax.add_patch(plt.Rectangle((40,-2.2),2.5,1.8,fc=NN,ec="black",lw=0.6)); ax.text(43.3,-1.3,"learned (53,728 parameters)",va="center",fontsize=6.8)
ax.add_patch(plt.Rectangle((70,-2.2),2.5,1.8,fc=DSP,ec="black",lw=0.6)); ax.text(73.3,-1.3,"fixed DSP",va="center",fontsize=6.8)
fig.savefig(os.path.join(OUT,"Fig1_block_diagram.png"),dpi=600,bbox_inches="tight",pad_inches=0.03)
fig.savefig(os.path.join(OUT,"Fig1_block_diagram.svg"),bbox_inches="tight",pad_inches=0.03)
fig.savefig(os.path.join(OUT,"Fig1_block_diagram.pdf"),bbox_inches="tight",pad_inches=0.03)
