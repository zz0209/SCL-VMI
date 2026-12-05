import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from sclvmi.sae import SpatialDictionary
from sclvmi.sae_concepts import dictionaries, paths
from sclvmi.sae_sites import SpatialEncoder
from tissue_gap_20261129 import summarize, write


@torch.inference_mode()
def evaluate(primary, anatomical, smoke):
    # The true spatial dose is held fixed; only the trained dictionary direction is randomized.
    _,_,root,previous,_ = paths()
    entry = dictionaries(root,"fmcib","layer2",2025)[0]
    weight = root/"runs"/entry["run_id"]/"dictionary.pt"
    dictionary = SpatialDictionary(weight)
    with np.load(root/"stability"/entry["stability_group"]/"features.npz") as s:
        pool = np.flatnonzero(s["reappearance"][0]>=6)
    target = 3015
    random_ids = np.random.default_rng(20261129).choice(pool[pool!=target],32,replace=False)
    ids = np.r_[target, random_ids]
    decoder = dictionary.weights["W_dec"][ids]*dictionary.scale
    directions = decoder*(decoder[0].norm()/decoder.norm(dim=1,keepdim=True))
    assert torch.allclose(directions[0],decoder[0]) and torch.allclose(directions.norm(dim=1),decoder[0].norm().expand(len(ids)),atol=1e-5)
    encoder = SpatialEncoder("fmcib")
    encoder.model.eval()
    groups = {}
    for name,folder in [("air",primary),("anatomical",anatomical)]:
        with np.load(folder/"fmcib"/"pairs.npz") as s:
            groups[name] = (s["identifiers"],s["paired_differences"][:,:2])
    out = primary/("dose_control_smoke" if smoke else "dose_control")
    out.mkdir(exist_ok=True)
    cases = out/"patients"
    cases.mkdir(exist_ok=True)
    source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    digest = hashlib.sha256(weight.read_bytes()).hexdigest()
    for name,(pairs,dref) in groups.items():
        if smoke:
            pairs,dref=pairs[:3],dref[:3]
        values = {}
        for i,identifier in enumerate(pairs.flatten(),1):
            path=cases/(source[:12]+"_"+identifier+".npz")
            if not path.exists():
                with np.load(previous/"fmcib"/"cases"/(identifier+".npz")) as data:
                    a=torch.as_tensor(data["layer2"],device="cuda")
                    prob=float(data["probability"][0])
                x=a.flatten(1).T.contiguous()
                dose=dictionary.encode(x)[:,target]
                original=encoder.logit(encoder.forward_from("layer2",a[None]))
                result=[original]
                for unit in directions.split(4):
                    changed=x[None]-dose[None,:,None]*unit[:,None,:]
                    batch=changed.transpose(1,2).reshape(len(unit),*a.shape)
                    result.append(encoder.logit(encoder.forward_from("layer2",batch)))
                row=torch.cat(result).cpu().numpy()
                assert np.isfinite(row).all() and abs(expit(row[0])-prob)<=0.005
                tmp=path.with_suffix(".partial.npz")
                np.savez(tmp,logits=row)
                tmp.replace(path)
            with np.load(path) as saved:
                values[identifier]=saved["logits"].astype(float)
            if i%25==0:
                print(name,i,"/",pairs.size,"patients",flush=True)
        differences=np.stack([values[h]-values[l] for h,l in pairs])
        err=float(np.max(np.abs(differences[:,:2]-dref)))
        assert err < 5e-4,err
        report={"analysis":name,"pairs":len(pairs),"smoke":smoke,"seed":20261129,"target":target,
                "control_feature_decoder_ids":random_ids.tolist(),"test_used":False,"code_sha256":source,
                "dictionary_sha256":digest,"original_and_target_paired_logit_max_abs_error":err,
                "outcomes":summarize(differences,np.random.default_rng(20261129),5000)}
        write(out/(name+".json"),report)
        np.savez_compressed(out/(name+".npz"),identifiers=pairs,paired_differences=differences,features=ids)
        print(name,report["outcomes"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--primary",type=Path,required=True)
    parser.add_argument("--anatomical",type=Path,required=True)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    evaluate(args.primary,args.anatomical,args.smoke)
