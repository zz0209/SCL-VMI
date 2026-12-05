import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def compare_previous(folder,model,feature,ids,d):
    runs=folder.parent
    if model=="flexict_3d":
        head=runs/"20261019_flexict_luna25/mayo/heads/flexict_3d/f32_b10/flexict_3d_max_c1_s2025"
        original=pd.read_csv(head/"development_predictions.csv").sort_values("identifier").reset_index(drop=True)
        earlier=pd.read_csv(runs/"20261023_flexict_text/contributions/f32_b10_effects.csv.gz")
        change=np.zeros(len(original))
        selected=earlier[earlier.feature==feature]
        change[selected.record.to_numpy()]=-selected.effect.to_numpy()
        index=pd.Index(original.identifier)
    else:
        site="layer2" if model=="fmcib" else "stage2"
        with np.load(runs/"20261017_sae_radiomics"/f"effects_{model}_{site}.npz") as old:
            index=pd.Index(old["identifiers"].astype(str))
            where=np.flatnonzero(old["top"]==feature)
            assert len(where)==1
            change=old["exact_logit_change"][:,where[0]]
    hi,lo=index.get_indexer(ids[:,0]),index.get_indexer(ids[:,1])
    assert index.is_unique and (hi>=0).all() and (lo>=0).all()
    observed=d[:,1]-d[:,0]
    cached=change[hi]-change[lo]
    diff=observed-cached
    metrics={"max_abs":float(np.abs(diff).max()),"mean_signed":float(diff.mean()),
             "rms":float(np.sqrt(np.mean(diff**2))),"correlation":float(np.corrcoef(observed,cached)[0,1])}
    print("Historical exact removal replay",model,feature,metrics,flush=True)
    return metrics


def export(primary, anatomical, destination):
    destination.mkdir(parents=True,exist_ok=True)
    rows, direction_rows, diagnostics = [], [], {}
    for key,folder in [("Low attenuation",primary),("Lung boundary",anatomical)]:
        matched = None
        for model in ["fmcib","vista","flexict_3d"]:
            path=folder if model=="flexict_3d" else folder/model
            info=json.loads((path/"summary.json").read_text())
            assert info["model"]==model and not info["smoke"] and not info["test_used"]
            with np.load(path/"pairs.npz",allow_pickle=False) as saved:
                ids, d = saved["identifiers"],saved["paired_differences"]
            if matched is not None:
                assert np.array_equal(matched,ids)
            matched=ids
            assert len(np.unique(ids))==ids.size and np.isfinite(d).all()
            controls=len(info["selection"]["controls"])
            assert d.shape==(len(ids),2+controls)
            g=d.mean(0)
            shrink=abs(g[0])-abs(g[1])
            assert np.isclose(shrink,info["outcomes"]["shrinkage"]["value"])
            replay_error=compare_previous(folder,model,info["target"],ids,d)
            row={"grouping":key,"model":model,"feature":info["target"],"pairs":len(ids),"matched_controls":controls,
                 "max_probability_replay_error":info["max_probability_error"],
                 **{"previous_exact_ablation_"+k:v for k,v in replay_error.items()}}
            for measure,value in info["outcomes"].items():
                row.update({measure:value["value"],measure+"_lo":value["ci95"][0],measure+"_hi":value["ci95"][1]})
            row["relative_shrinkage_percent"]=100*shrink/abs(g[0])
            rows.append(row)
            diagnostics[f"{key}/{model}"]={**{k:info[k] for k in ["match","selection","code_sha256","config_sha256","dictionary_sha256","seconds","test_used"]},
                                           "environment":dict(zip(["python","torch","numpy","scipy","gpu"],info["environment"][1:],strict=True))}
        dose = json.loads((primary/"dose_control"/("air.json" if key=="Low attenuation" else "anatomical.json")).read_text())
        assert dose["pairs"]==len(matched) and not dose["smoke"] and not dose["test_used"]
        dr={"grouping":key,"model":"fmcib","feature":3015,"pairs":len(matched),"directions":len(dose["control_feature_decoder_ids"])}
        for measure,value in dose["outcomes"].items():
            dr.update({measure:value["value"],measure+"_lo":value["ci95"][0],measure+"_hi":value["ci95"][1]})
        direction_rows.append(dr)
        diagnostics[key+"/direction_check"]={k:dose[k] for k in ["code_sha256","dictionary_sha256","control_feature_decoder_ids","original_and_target_paired_logit_max_abs_error"]}
    table=pd.DataFrame(rows)
    table.to_csv(destination/"development.csv",index=False)
    pd.DataFrame(direction_rows).to_csv(destination/"direction_controls.csv",index=False)
    (destination/"diagnostics.json").write_text(json.dumps(diagnostics,indent=2),encoding="utf-8")
    fig,axes=plt.subplots(1,2,figsize=(9,3.1),sharex=True,sharey=True,layout="constrained")
    for ax,(group,part) in zip(axes,table.groupby("grouping",sort=False)):
        for j,(_,row) in enumerate(part.iterrows()):
            val=row.shrinkage
            ax.errorbar(val,2-j,xerr=[[val-row.shrinkage_lo],[row.shrinkage_hi-val]],fmt="o",color="#136075",capsize=4)
        ax.axvline(0,color="#666",lw=0.8)
        ax.set_yticks([2,1,0],["FMCIB","VISTA3D","FlexiCT-3D"])
        ax.set_ylim(-.6,2.6)
        ax.set_title(f"{group} · {int(part.pairs.iloc[0])} patient pairs",fontsize=11)
        ax.set_xlabel("Reduction in absolute logit gap")
        ax.grid(axis="y",alpha=.15)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Development cohort  |  Single-feature removal, paired 95% intervals",fontsize=13)
    fig.savefig(destination/"gap_reduction.png",dpi=180)
    plt.close(fig)
    print(table[["grouping","model","feature","pairs","matched_controls","original_gap","removed_gap","shrinkage","max_probability_replay_error"]].to_string(index=False))
    print(pd.DataFrame(direction_rows).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ["primary","anatomical","destination"]:
        parser.add_argument("--"+arg,required=True,type=Path)
    args=parser.parse_args()
    export(args.primary,args.anatomical,args.destination)
