"""Illustrate the four-state calculation and the full paired decoder diagnostic."""
from pathlib import Path
import csv
import hashlib
import json
import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, INK, TEAL = "#144E88", "#B5460A", "#132F46", "#097965"
mpl.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
                    "font.size":13,"axes.titlesize":14,"axes.titleweight":"bold",
                    "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":1.1,
                    "text.color":INK,"axes.labelcolor":INK,"axes.edgecolor":INK,
                    "xtick.color":INK,"ytick.color":INK,"svg.fonttype":"none","pdf.fonttype":42})


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(fig,name):
    fig.savefig(HERE/(name+".pdf"), bbox_inches="tight",pad_inches=.07,
                metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(HERE/(name+".png"),dpi=350,bbox_inches="tight",pad_inches=.07)
    plt.close(fig)


def states():
    level = np.array([-1,-1,1,1])
    trend = np.array([-1,1,-1,1])
    H = np.column_stack([np.ones(4),level,trend,level*trend])
    np.testing.assert_array_equal(H.T@H,4*np.eye(4))
    kernels = []
    for a,b in [(.40,.39),(.39,.40),(.395,.395)]:
        K = (1+a*np.outer(level,level)+b*np.outer(trend,trend))/4
        np.testing.assert_allclose(K@H, H*np.array([1,a,b,0]), atol=1e-14)
        np.testing.assert_allclose(K.sum(axis=1),1)
        np.testing.assert_allclose(K,K.T)
        if K.min() < 0:
            raise ValueError("Invalid kernel")
        kernels.append(K)
    A,B,_ = kernels
    op = np.linalg.norm(A-B,2)
    rms = min(np.mean((level-sign*trend)**2)**.5 for sign in [-1,1])
    np.testing.assert_allclose([op,rms],[.01,2**.5])
    np.testing.assert_array_equal(H[:,1:3][:,::-1] @ np.array([[0,1],[1,0]]),H[:,1:3])
    (HERE/"states.json").write_text(json.dumps(dict(states=H[:,1:3].tolist(),
        kernels=[K.tolist() for K in kernels], operator_difference=op, best_signed_rms=rms),
        indent=2)+"\n",encoding="utf8")
    fig,(ax,bx)=plt.subplots(1,2,figsize=(9.3,2.95),gridspec_kw={"width_ratios":[1.13,1]})
    fig.subplots_adjust(wspace=.32)
    ax.set_title("A   Which signal persists?",loc="left",pad=13)
    for y,c,m,label,style in [([.40,.39],BLUE,"o","Level","-"),([.39,.40],ORANGE,"s","Trend","--")]:
        ax.plot([0,1],y,marker=m,ms=8,color=c,lw=2.5,ls=style)
        ax.text(.05, y[0] + (-.0028 if m=="s" else .0015), label, color=c, weight="bold")
    ax.scatter([.5],[.395],s=58,c="white",edgecolors=INK,zorder=5)
    ax.set(xlim=(-.1,1.1),ylim=(.385,.405),xticks=[0,.5,1],xticklabels=["Rule A","Tie","Rule B"],
           yticks=[.39,.395,.40],ylabel="Nonconstant eigenvalue")
    ax.grid(axis="y",lw=.65,color="#D7E1E7")
    ax.set_axisbelow(True)
    bx.set_title("B   Same marginal, different codes",loc="left",pad=13)
    bx.set(xlim=(-1.8,1.8),ylim=(-1.73,1.76))
    bx.axis("off")
    for row,(label,y) in enumerate([("Level",level),("Trend",trend),("A",level),("B",trend)]):
        height=1.3-.85*row
        bx.text(-1.77,height,label,va="center",weight="bold")
        for col,sign in enumerate(y):
            x=-.47+.63*col
            bx.add_patch(plt.Rectangle((x-.29,height-.36),.58,.72,
                         color=("#D9EAF6" if sign<0 else "#FFE4CB")))
            bx.text(x,height,"−1" if sign<0 else "+1",ha="center",va="center",color=INK)
    bx.axhline(0,color=INK,lw=.9)
    save(fig,"pair_rules")


def audit():
    with (HERE/"corrections.csv").open(encoding="utf8",newline="") as stream:
        rows=list(csv.DictReader(stream))
    fig,axs=plt.subplots(1,2,figsize=(9.35,3.5),sharey=True)
    fig.subplots_adjust(wspace=.15)
    handles=[]
    lines=[r"\begin{tabular}{@{}lrrrrrrr@{}}",r"\toprule",
           r"Data & $m$ & Rank & Null share & Transfer & Fix scores & Fix null & Above \\",
           r"\midrule"]
    options=[("transfer_mse","Affine",INK,"o"),("fix_reader_mse","Fix scores",BLUE,"s"),
             ("fix_null_mse","Fix null",ORANGE,"^")]
    for field,name,c,m in options:
        handles.append(Line2D([],[],ls="",marker=m,ms=8,color=c,label=name))
    for col,(ds,title) in enumerate([("mnist","MNIST"),("etth1","ETTh1")]):
        ax=axs[col]
        ax.set_title(("A   " if col==0 else "B   ")+title,loc="left",pad=10)
        ax.axhline(1,color=TEAL,ls="--",lw=1.6)
        ax.axvline(3,color="#D1DBE1",lw=1.0)
        ax.set(ylim=(.74,2.40),xlim=(-.42,6.42),xticks=[1,5],xticklabels=["Width 8","Width 32"],
               yticks=[.8,1.,1.4,1.8,2.2])
        ax.grid(axis="y",color="#DEE5EC",lw=.6)
        ax.set_axisbelow(True)
        for j,width in enumerate([8,32]):
            group=[r for r in rows if r["dataset"]==ds and int(r["width"])==width]
            if len(group)!=30 or len(set(r["rank"] for r in group))!=1:
                raise ValueError("Unexpected reader audit group")
            rank=int(group[0]["rank"])
            share=np.median([float(r["null_fraction"]) for r in group])
            med=[]
            for i,(field,name,c,m) in enumerate(options):
                ratios=np.array([float(r[field])/float(r["native_mse"]) for r in group])
                if not (.74<ratios.min() and ratios.max()<2.4):
                    raise ValueError((ds,width,ratios.min(),ratios.max()))
                x=i+4*j
                ax.scatter(x+np.linspace(-.19,.19,30),ratios,s=22,alpha=.59,marker=m,
                           c=c,edgecolors="white",lw=.22)
                med.append(np.median(ratios))
                ax.plot([x-.33,x+.33],[med[-1]]*2,c=c,lw=3.6,solid_capstyle="round")
                if field=="fix_reader_mse":
                    above=int(np.sum(ratios>1+1e-6))
            lines.append(f"{title} & {width} & {rank} & {100*share:.1f}\\% & {med[0]:.3f} & "
                         f"{med[1]:.3f} & {med[2]:.3f} & {above}/30 "+r"\\")
    axs[0].set_ylabel("MSE / native MSE")
    handles.append(Line2D([],[],color=TEAL,ls="--",lw=1.6,label="Native"))
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.51,.025),ncol=4,
               frameon=False,handletextpad=.35,columnspacing=1.8)
    save(fig,"corrections")
    lines.extend([r"\bottomrule",r"\end{tabular}"])
    (HERE/"table.tex").write_text("\n".join(lines)+"\n",encoding="utf8")


def image_example():
    with np.load(HERE/"digit.npz") as sample:
        assert int(sample["sample_id"])==60001
        images,errors,scores=sample["images"],sample["mse"],sample["scores"]
    np.testing.assert_allclose(errors, ((images[1:]-images[0])**2).mean((1,2)))
    np.testing.assert_allclose(scores[:2],scores[2:],atol=1e-11,rtol=0)
    fig,axs=plt.subplots(1,5,figsize=(9.35,1.45))
    names=["Input","Native","Affine","Fix scores","Fix null"]
    for k,(ax,name,pixels) in enumerate(zip(axs,names,images)):
        ax.imshow(pixels,cmap="gray_r",vmin=0,vmax=1,interpolation="nearest")
        ax.set_title(name,fontsize=14,pad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("ID 60001" if k==0 else f"MSE {errors[k-1]:.4f}",fontsize=12)
    print("ID 60001",errors, "argmax", scores.argmax(axis=1))
    save(fig,"digit")


if __name__=="__main__":
    states()
    audit()
    image_example()
    files=[Path(__file__).name,"corrections.csv","audit.json","table.tex","states.json",
           "corrections.pdf","corrections.png","pair_rules.pdf","pair_rules.png","digit.pdf","digit.png"]
    (HERE/"manifest.json").write_text(json.dumps(dict(files={n:sha(HERE/n) for n in files},
        numpy=np.__version__,matplotlib=mpl.__version__),indent=2)+"\n",encoding="utf8")
