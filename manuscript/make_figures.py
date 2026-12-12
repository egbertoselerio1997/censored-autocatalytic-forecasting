"""Regenerate all manuscript figures and embedded tables from the article CSVs."""

import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parent
BASIS = PAPER / "data"
ARTICLE = PAPER / "manuscript.tex"
TABLES = ("panel","volume","subsets","paired","restrictions","distribution")
FIGURES = ("fig01_mechanism","fig02_laboratories","graphical_abstract")
BEGIN = "%% BEGIN AUTO:evidence"
END = "%% END AUTO:evidence"
BLUE, RUST, GREEN = "#194d70", "#ac501e", "#518548"


def table_rows():
    tables=defaultdict(list)
    cells=pd.read_csv(BASIS/"table_cells.csv",dtype={"value":str},keep_default_na=False)
    if set(cells.table)!=set(TABLES) or cells.duplicated(["table","row","column"]).any():
        raise ValueError("Missing tables or duplicated cells in the manuscript basis")
    for (tag,n),block in cells.sort_values(["row","column"]).groupby(["table","row"],sort=False):
        if n!=len(tables[tag])+1 or list(block.column)!=list(range(1,len(block)+1)):
            raise ValueError(f"Missing cells in {tag}, row {n}")
        tables[tag].append(" & ".join(block.value)+r" \\")
    return tables


def embed(tables):
    auto=[]
    with (BASIS/"quoted_values.csv").open(encoding="utf-8",newline="") as stream:
        seen=set()
        for r in csv.DictReader(stream):
            name=r["name"]
            if not re.fullmatch(r"[A-Za-z]+",name) or name in seen:
                raise ValueError(f"Duplicate or invalid TeX macro: {name}")
            auto.append(rf"\newcommand{{\{name}}}{{{r['value']}}}")
            seen.add(name)
    for tag in TABLES:
        auto.extend([rf"\expandafter\def\csname table:{tag}\endcsname{{%", *tables[tag], "}"])
    source=ARTICLE.read_text(encoding="utf-8")
    if source.count(BEGIN)!=1 or source.count(END)!=1:
        raise ValueError("The article must have exactly one generated evidence block")
    prefix,rest=source.split(BEGIN,1)
    _,suffix=rest.split(END,1)
    output=f"{prefix}{BEGIN}\n"+"\n".join(auto)+f"\n{END}{suffix}"
    if source!=output:
        ARTICLE.write_text(output,encoding="utf-8",newline="\n")


def save(fig,name):
    fig.savefig(PAPER/f"{name}.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)



def mechanism():
    fig,ax=plt.subplots(1,2,figsize=(7,2.9),layout="constrained")
    x=np.linspace(0,3,301)
    ax[0].plot(x,x,ls="--",color="#737373",label="Unadjusted reserve")
    ax[0].plot(x,np.hypot(x,.5),color=BLUE,label="Activity-adjusted")
    ax[0].set(xlabel="Pooled reserve / recent increment",
              ylabel="Effective reserve / recent increment",title="(a) Remaining capacity")
    z=np.linspace(-2,2,201)
    ax[1].plot(z,z,ls="--",color="#737373",label="Symmetric")
    ax[1].plot(z,np.minimum(z,.75*z),color=RUST,label="Asymmetric")
    ax[1].set(xlabel="Log ratio of successive rates",ylabel="Log multiplier / trend exponent",
              title="(b) Rate extrapolation")
    for a in ax:
        a.legend(loc="upper left",frameon=False,fontsize=8)
        a.grid(alpha=.12)
    save(fig,"fig01_mechanism")


def laboratories():
    d=pd.read_csv(BASIS/"laboratories.csv")
    fig,axes=plt.subplots(2,2,figsize=(7,5.5),layout="constrained")
    for ax,key,name in zip(axes.flat,("development","holdout","global","reference"),
                          ("Development","Holdout","Evaluation","Reference"),strict=True):
        g=d[d["sample"]==key].copy()
        g["delta"]=g.activity_odds-g.loaded_extra_trees
        g=g.sort_values("delta")
        ax.bar(g.lab.astype(str),g.delta,color=np.where(g.delta<0,BLUE,RUST),width=.8)
        ax.axhline(0,color="#555555",lw=.65)
        ax.set_title(name,loc="left",weight="bold")
        ax.tick_params(axis="x",labelrotation=90,labelsize=6.5)
        ax.grid(axis="y",alpha=.15)
        ax.margins(x=.02,y=.1)
    fig.supylabel("Laboratory MAE difference (proposed minus ExtraTrees)",fontsize=9)
    save(fig,"fig02_laboratories")


def graphical_abstract():
    labs=pd.read_csv(BASIS/"laboratories.csv")
    fig=plt.figure(figsize=(12,5),facecolor="#f6f6ef")
    fig.text(.05,.87,"Forecasting the next increment of a saturating process",fontsize=23,
             color=BLUE,weight="bold")
    fig.text(.05,.77,"Activity-adjusted odds continuation   /   Methane production from day 7 to near day 14",
             fontsize=14,color="#334c53")
    for y,title,body in [(.61,"Pool capacity","Condition on production already observed."),
                         (.41,"Estimate the local rate","Use two recent increments and damp acceleration."),
                         (.21,"Check the log-odds domain","Use a gross first-order fit if the net state is invalid.")]:
        fig.text(.05,y,title,fontsize=14,weight="bold",color=BLUE)
        fig.text(.05,y-.07,body,fontsize=11,color="#334c53")
    a=fig.add_axes([.60,.17,.31,.47],facecolor="none")
    for offset,method,color,label in [(.18,"activity_odds",BLUE,"Proposed"),(-.18,"loaded_extra_trees",RUST,"ExtraTrees")]:
        scores=labs.groupby("sample")[method].mean().loc[["holdout","global","reference"]]
        bars=a.barh(np.array([2,1,0])+offset,scores,height=.31,color=color,label=label)
        a.bar_label(bars,fmt="%.3f",padding=4,fontsize=10)
    a.set_yticks([2,1,0],["Holdout","Evaluation","Reference"],fontsize=11)
    a.set_xlim(0,.217)
    a.set_xticks([])
    a.set_xlabel("Lab-balanced absolute fractional error",fontsize=11)
    a.legend(ncol=2,loc="lower center",bbox_to_anchor=(.5,.97),frameon=False,fontsize=10)
    a.spines[["left","bottom"]].set_visible(False)
    a.tick_params(length=0)
    save(fig,"graphical_abstract")


def run():
    embed(table_rows())
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    mechanism()
    laboratories()
    graphical_abstract()


if __name__=="__main__":
    run()
