import argparse
import json
from pathlib import Path

import numpy as np
import torch

from compare_tissue_channels import SEED, SITES, SpatialDictionary, assets, cases, digest, measures, readout, write


@torch.inference_mode()
def run(args):
    site = SITES[args.model]
    dest = args.folder/(args.model+("_smoke" if args.smoke else ""))
    primary = json.loads((dest/"summary.json").read_text())
    selection = primary["selection"]
    s,c = selection["sae"]["id"],selection["raw"]["id"]
    weight,locations = assets(args,site)
    assert digest(weight)==primary["inputs"]["dictionary"]
    dictionary = SpatialDictionary(weight)
    direction = dictionary.weights["W_dec"][s]*dictionary.scale
    forward,_ = readout(args.model,site,locations)
    with np.load(dest/"paired.npz") as saved:
        ids,full = saved["identifiers"],saved["outputs"]
    names = ids.reshape(-1)
    scores = {}
    for k in range(0,len(names),20):
        group = names[k:k+20]
        for name,x,_,shape,_ in cases(args.model,site,locations,group):
            z = dictionary.encode(x)[:,s]
            sae = z[:,None]*direction
            raw = x[:,c]
            sn = sae.square().sum(1).mean().sqrt().item()
            cn = raw.square().mean().sqrt().item()
            target = min(sn,cn)
            edited_s = x-sae*(target/sn if sn else 0.)
            edited_c = x.clone()
            edited_c[:,c] -= raw*(target/cn if cn else 0.)
            batch = torch.stack((x,edited_s,edited_c))
            actual = (batch[1:]-x).square().sum(2).mean(1).sqrt()
            assert torch.allclose(actual, torch.full_like(actual,target),rtol=2e-5,atol=1e-6)
            scores[name] = [*forward(batch,shape).flatten().cpu().tolist(),sn,cn]
        print(args.model,"equal norm",k+len(group),"/",len(names),flush=True)
    arr = np.stack([scores[n] for n in names]).reshape(len(ids),2,5)
    assert np.isfinite(arr).all()
    err = abs(arr[:,:,0]-full[:,:,0]).max()
    assert err < 0.005 and np.allclose(arr[:,:,3:],full[:,:,8:10],rtol=1e-4,atol=1e-6)
    for j in (1,2):
        smaller = arr[:,:,j+2]<=arr[:,:,5-j]
        assert np.max(abs(arr[:,:,j]-full[:,:,j])[smaller],initial=0)<0.005
    differences = arr[:,0,:3]-arr[:,1,:3]
    points = measures(differences.mean(0))
    draws = np.random.default_rng(SEED).integers(len(ids),size=(5000,len(ids)))
    lo,hi = np.quantile(measures(differences[draws].mean(1)),[.025,.975],axis=0)
    stats = dict(zip(["baseline","sae_gap","raw_gap","sae_shrink","raw_shrink","sae_minus_raw"],zip(points,lo,hi)))
    record = {"model":args.model,"pairs":len(ids),"max_baseline_error":err,"stats":stats,
              "sae_larger_edit_patients":int((arr[:,:,3]>arr[:,:,4]).sum()),"source_sha256":digest(Path(__file__)),
              "primary_summary_sha256":digest(dest/"summary.json")}
    np.savez_compressed(dest/"equal_norm_pairs.npz",identifiers=ids,outputs=arr)
    write(dest/"equal_norm.json",record)
    print(args.model,"equal norm SAE minus raw",stats["sae_minus_raw"],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model",required=True,choices=SITES)
    p.add_argument("--folder",required=True,type=Path)
    p.add_argument("--flex-base",type=Path)
    p.add_argument("--smoke",action="store_true")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    run(p.parse_args())
