"""Render the labeled HJB boundary slices from the frozen surface table."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np


def render(input_path, out):
    with input_path.open(newline="",encoding="utf8") as f:
        rows=[{k:float(v) for k,v in a.items()} for a in csv.DictReader(f)]
    views=[("u_hjb","Exact HJB\n(unconstrained slice)"),("u_hjb_clipped","Clipped HJB\n(feasible heuristic)"),
           ("u_nominal_mpc","Nominal MPC\n(ignores extra intensity)"),("u_aware_mpc","Intensity-aware MPC\n(frozen intensity)")]
    x=np.unique([r["signal_x"] for r in rows]); q=np.unique([r["inventory_q"] for r in rows])
    lam=np.unique([r["lambda0_hat"] for r in rows])
    extent=3.1
    fig,axes=plt.subplots(len(x),4,figsize=(12,7.5),sharex=True,sharey=True,layout="constrained")
    for i,v in enumerate(x):
        for j,(k,title) in enumerate(views):
            ax=axes[i,j]
            panel=np.array([[next(r[k] for r in rows if r["signal_x"]==v and
                                         r["inventory_q"]==z and r["lambda0_hat"]==l)
                            for z in q] for l in lam])
            im=ax.pcolormesh(q,lam,panel,shading="gouraud",cmap="RdBu_r",rasterized=True,
                             norm=TwoSlopeNorm(vmin=-extent,vcenter=0,vmax=extent))
            if panel.min()<0<panel.max():
                ax.contour(q,lam,panel,levels=[0],colors=["#253049"],linewidths=.85)
            ax.set(xlim=(-1.2,1.2),xticks=[-1.2,0,1.2],yticks=[lam[0],lam[2],lam[-1]])
            ax.axvline(0,color="#526176",lw=.6,ls=":")
            if i==0:ax.set_title(title,fontsize=10,weight="bold")
            if j==0:ax.set_ylabel(f"Signal x = {v:+.0f}\nChannel 0 intensity",fontsize=9)
            if i==len(x)-1:ax.set_xlabel("Inventory q",fontsize=9)
    fig.suptitle("Inventory policy at the hard caps\n2-unit horizon, fixed signal and intensity slices",fontsize=15,weight="bold")
    fig.colorbar(im,ax=axes,label="First execution rate",extend="both",shrink=.8)
    fig.savefig(out,format="svg",metadata={"Date":None})
    svg=out.read_text(encoding="utf-8")
    out.write_text("\n".join(line.rstrip() for line in svg.splitlines())+"\n",encoding="utf-8",newline="\n")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv",type=Path,default=Path("results/stress/hjbsurface.csv"))
    p.add_argument("--out",type=Path,default=Path("results/stress/hjbsurface.svg"))
    a=p.parse_args()
    matplotlib.rcParams["svg.hashsalt"]="edfc-inventory-surface"
    render(a.csv,a.out)
