import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def export(private, output):
    output.mkdir(exist_ok=True,parents=True)
    models = {"fmcib":"FMCIB", "vista":"VISTA3D", "flexict_3d":"FlexiCT-3D"}
    rows = []
    norm_rows = []
    for key,model in models.items():
        r = json.loads((private/key/"summary.json").read_text())
        assert r["model"]==key and r["pairs"]==61 and r["n_train"]==1264 and not r["test_used"] and not r["smoke"]
        assert r["max_pair_replay_error"]<0.005
        equal = json.loads((private/key/"equal_norm.json").read_text())
        assert equal["model"]==key and equal["pairs"]==61
        norm_row = {"model":model,"n_pairs":61,"sae_larger_edit_patients":equal["sae_larger_edit_patients"]}
        for stat,(point,lo,hi) in equal["stats"].items():
            norm_row[stat],norm_row[stat+"_lo"],norm_row[stat+"_hi"] = point,lo,hi
        norm_rows.append(norm_row)
        for edit in ["zero","training_mean"]:
            o = r["outcomes"][edit]
            row = {"model":model,"site":r["site"],"replacement":edit,"n_train":r["n_train"],"n_pairs":r["pairs"]}
            for k in ("sae","raw"):
                for stat in ("id","width","eligible","rho"):
                    row[k+"_"+stat] = r["selection"][k][stat]
                row[k+"_agreement"] = r["outcomes"]["boundary_order_agreement"][k]
                j = (0 if edit=="zero" else 2) + int(k=="raw")
                row[k+"_edit_rms_norm"] = r["outcomes"]["mean_edit_l2_rms"][j]
                row[k+"_shrink_pct"] = 100*o[k+"_shrink"][0]/abs(o["baseline"][0])
            for stat,(point,lo,hi) in o.items():
                row[stat],row[stat+"_lo"],row[stat+"_hi"] = point,lo,hi
            rows.append(row)
    data = pd.DataFrame(rows)
    data.to_csv(output/"development.csv",index=False)
    pd.DataFrame(norm_rows).to_csv(output/"equal_norm.csv",index=False)
    fig, axes = plt.subplots(1,2,figsize=(10.2,3.7),layout="constrained")
    for ax,edit,title in zip(axes,["zero","training_mean"],["Zero replacement","Training-mean replacement"]):
        subset = data[data.replacement==edit]
        y = np.arange(len(subset))
        for k,offset,color in [("sae",-0.12,"#005A88"),("raw",0.12,"#B64920")]:
            v = subset[k+"_shrink"]
            ax.errorbar(v,y+offset,xerr=[v-subset[k+"_shrink_lo"],subset[k+"_shrink_hi"]-v],
                        fmt="o",capsize=3,color=color,label="SAE feature" if k=="sae" else "Raw channel")
        ax.axvline(0,color="#888888",lw=.8)
        ax.set_yticks(y,subset.model)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("Reduction in absolute group gap (logit)")
    axes[1].legend(loc="best",frameon=False)
    fig.savefig(output/"development.png",dpi=180)
    plt.close(fig)
    print(data[["model","replacement","sae_id","raw_id","baseline","sae_gap","raw_gap","sae_shrink","raw_shrink",
                "sae_minus_raw","sae_minus_raw_lo","sae_minus_raw_hi","sae_agreement","raw_agreement"]].round(4).to_string(index=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("private",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    export(args.private,args.output)
