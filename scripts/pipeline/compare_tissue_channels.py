import argparse
import hashlib
import platform
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy
import torch
from scipy.special import expit

from sclvmi.sae import SpatialDictionary
from tissue_gap_20261129 import flex_assets, flex_rows, matched_pairs, partial, write


TISSUE = "contact__margin_0_4mm_outside_lung_fraction"
SITES = {"fmcib": "layer2", "vista": "stage2", "flexict_3d": "f32_b10"}
SEED = 20261129


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assets(args, site):
    if args.model == "flexict_3d":
        weight, _, directory, distances, run = flex_assets(args.flex_base)
        return weight, (directory, distances, run)
    from sclvmi.sae_concepts import dictionaries, paths

    _, _, root, previous, _ = paths()
    row = dictionaries(root, args.model, site, 2025)[0]
    return root/"runs"/row["run_id"]/"dictionary.pt", (previous/args.model/"cases", root/"cases"/args.model)


def cases(model, site, locations, names):
    if model == "flexict_3d":
        directory, distances, _ = locations
        with h5py.File(distances) as h:
            index = pd.Index(h["records/identifier"][:].astype(str))
            for name, x in flex_rows(directory, set(names)):
                mask = h["records/f32"][index.get_loc(name)].reshape(-1) <= 4
                yield name, x, mask, None, None
        return
    activation_dir, distance_dir = locations
    for name in names:
        with np.load(activation_dir/(name+".npz")) as a, np.load(distance_dir/(name+".npz")) as b:
            activation = torch.as_tensor(a[site], device="cuda", dtype=torch.float32)
            mask = b[site+"_distance"].reshape(-1) <= 4
            yield name, activation.flatten(1).T.contiguous(), mask, activation.shape, float(a["probability"][0])


def training_blocks(args, train, site, locations, dictionary, dest):
    blocks = []
    for start in range(0, len(train), 64):
        ids = train.identifier.iloc[start:start+64].to_numpy(dtype=str)
        path = dest/f"train_{start:04}.npz"
        if not path.exists():
            roi, global_sum = {}, None
            for name, x, mask, _, _ in cases(args.model, site, locations, ids):
                assert mask.any() and len(mask) == len(x)
                codes = dictionary.encode(x)
                roi[name] = torch.cat((codes[mask].mean(0), x[mask].mean(0))).cpu().numpy()
                means = torch.cat((codes.mean(0), x.mean(0))).double().cpu().numpy()
                global_sum = means if global_sum is None else global_sum + means
            tmp = path.with_suffix(".partial.npz")
            np.savez_compressed(tmp, identifiers=ids, values=np.stack([roi[n] for n in ids]), global_sum=global_sum)
            tmp.replace(path)
            print(args.model, "training", start+len(ids), "/", len(train), flush=True)
        with np.load(path) as b:
            assert np.array_equal(b["identifiers"], ids)
            blocks.append((b["values"], b["global_sum"]))
    means = np.sum([b[1] for b in blocks], axis=0)/len(train)
    values = np.concatenate([b[0] for b in blocks])
    assert np.isfinite(means).all() and np.isfinite(values).all()
    return values, means


def select(train, values):
    cov = np.column_stack([np.log(train.volume_mm3), train.hu_mean])
    y = train[TISSUE].to_numpy()
    halves = np.array_split(np.random.default_rng(SEED).permutation(len(train)), 2)
    r = partial(values, y, cov)
    a,b = [partial(values[i],y[i],cov[i]) for i in halves]
    keep = ((np.abs(values)>1e-8).sum(0)>=30) & (np.ptp(values,axis=0)>1e-8)
    keep &= (a*b>0) & (np.minimum(abs(a),abs(b))>=0.2)
    if not keep.any():
        raise ValueError("No eligible coordinate under the training rule")
    idx = int(np.argmax(np.where(keep, abs(r), -1)))
    return {"id":idx, "rho":r[idx], "halves":[a[idx],b[idx]], "eligible":int(keep.sum()), "width":len(r)}


def readout(model, site, locations):
    if model == "flexict_3d":
        from sclvmi.frozen_heads import SpatialHead

        run = locations[2]
        head = SpatialHead(864, "max", np.zeros(864,np.float32), np.ones(864,np.float32)).cuda().eval()
        head.load_state_dict(torch.load(run/"best.pt", weights_only=True, map_location="cpu"))
        probs = pd.read_csv(run/"development_predictions.csv").set_index("identifier").probability
        return lambda x, shape: head(x), probs
    from sclvmi.sae_sites import SpatialEncoder

    enc = SpatialEncoder(model)
    enc.model.eval()
    if isinstance(enc.head,torch.nn.Module):
        enc.head.eval()
    def forward(x, shape):
        batch = x.transpose(1,2).reshape(len(x), *shape)
        return enc.logit(enc.forward_from(site, batch))
    return forward, None


def score_cases(args, site, locations, dictionary, pairs, selected, centers, dest):
    s,c = [selected[k]["id"] for k in ("sae","raw")]
    direction = dictionary.weights["W_dec"][s]*dictionary.scale
    ids = pairs.reshape(-1)
    rows = {}
    forward, probs = readout(args.model, site, locations)
    for start in range(0, len(ids), 20):
        group = ids[start:start+20]
        path = dest/f"dev_{start:03}.npz"
        if not path.exists():
            for n,x,mask,shape,prob in cases(args.model,site,locations,group):
                z = dictionary.encode(x)[:,s]
                baseline = forward(x[None],shape).item()
                error = abs(expit(baseline)-(probs[n] if probs is not None else prob))
                assert error <= 0.005 and mask.any()
                scores, norms = [], []
                for sm,cm in [(0.,0.),centers]:
                    delta = (z-sm)[:,None]*direction
                    raw = x.clone()
                    raw[:,c] = cm
                    batch = torch.stack((x-delta,raw))
                    scores.extend(forward(batch,shape).flatten().cpu().tolist())
                    norms.extend([delta.square().sum(1).mean().sqrt().item(), (x[:,c]-cm).square().mean().sqrt().item()])
                rows[n] = [baseline,*scores,z[mask].mean().item(),x[mask,c].mean().item(),error,*norms]
            tmp = path.with_suffix(".partial.npz")
            np.savez(tmp, identifiers=group, rows=np.stack([rows[n] for n in group]))
            tmp.replace(path)
            print(args.model,"development",start+len(group),"/",len(ids),flush=True)
        with np.load(path) as b:
            assert np.array_equal(b["identifiers"],group)
            rows.update(zip(group,b["rows"]))
    arr = np.stack([rows[n] for n in ids]).reshape(len(pairs),2,-1)
    assert np.isfinite(arr).all()
    return arr


def measures(g):
    s = np.abs(g[...,0])-np.abs(g[...,1])
    c = np.abs(g[...,0])-np.abs(g[...,2])
    return np.stack((g[...,0],g[...,1],g[...,2],s,c,s-c),axis=-1)


def analyze(arr, selection):
    d = arr[:,0]-arr[:,1]
    sample = np.random.default_rng(SEED).integers(len(d),size=(5000,len(d)))
    result = {}
    for key,ix in [("zero",[0,1,2]),("training_mean",[0,3,4])]:
        v = d[:,ix]
        point = measures(v.mean(0))
        lo,hi = np.quantile(measures(v[sample].mean(1)),[.025,.975],axis=0)
        names = ["baseline","sae_gap","raw_gap","sae_shrink","raw_shrink","sae_minus_raw"]
        result[key] = {n:[a,b,c] for n,a,b,c in zip(names,point,lo,hi)}
    result["boundary_order_agreement"] = {}
    for i,k in enumerate(("sae","raw")):
        diff = -np.sign(selection[k]["rho"])*d[:,5+i]
        result["boundary_order_agreement"][k] = float(((diff>0)+0.5*(diff==0)).mean())
    result["mean_edit_l2_rms"] = arr[:,:,8:].mean((0,1)).tolist()
    return result


@torch.inference_mode()
def run(args):
    start = time.monotonic()
    site = SITES[args.model]
    frame = pd.read_csv(args.prior/"members.csv",dtype={"identifier":str})
    assert frame.identifier.is_unique and frame.split.value_counts().to_dict()=={"train":1264,"development":422}
    train = frame[frame.split=="train"].reset_index(drop=True)
    pairs, _ = matched_pairs(frame,TISSUE,True)
    pairs = pairs.to_numpy(dtype=str)
    with np.load(args.prior_pairs) as prior:
        assert pairs.shape==(61,2) and np.array_equal(prior["identifiers"],pairs)
        old = prior["paired_differences"][:,0]
    weight, locations = assets(args,site)
    dictionary = SpatialDictionary(weight)
    width = dictionary.weights["W_dec"].shape[0]
    dest = args.folder/(args.model+("_smoke" if args.smoke else ""))
    dest.mkdir(parents=True,exist_ok=True)
    label = {"code":digest(Path(__file__)), "helper":digest(Path(__file__).with_name("tissue_gap_20261129.py")),
             "dictionary":digest(weight),"members":digest(args.prior/"members.csv"),"prior_pairs":digest(args.prior_pairs)}
    import json
    if (dest/"inputs.json").exists():
        assert json.loads((dest/"inputs.json").read_text())==label
    write(dest/"inputs.json",label)
    if args.smoke:
        train,pairs,old = train.iloc[:128],pairs[:3],old[:3]
    values, means = training_blocks(args,train,site,locations,dictionary,dest)
    selection = {k:select(train,v) for k,v in [("sae",values[:,:width]),("raw",values[:,width:])]}
    centers = [means[selection["sae"]["id"]], means[width+selection["raw"]["id"]]]
    write(dest/"selection.json",selection)
    arr = score_cases(args,site,locations,dictionary,pairs,selection,centers,dest)
    replay = abs(arr[:,0,0]-arr[:,1,0]-old).max()
    assert replay<0.005, replay
    np.savez_compressed(dest/"paired.npz", identifiers=pairs, outputs=arr)
    result = {"model":args.model,"site":site,"n_train":len(train),"pairs":len(pairs),"selection":selection,
              "centers":centers,"max_pair_replay_error":replay,"max_probability_error":arr[:,:,7].max(),
              "outcomes":analyze(arr,selection),"seconds":time.monotonic()-start,"inputs":label,
              "environment":[platform.node(),platform.python_version(),torch.__version__,np.__version__,scipy.__version__,torch.cuda.get_device_name(0)],
              "seed":SEED,"test_used":False,"smoke":args.smoke}
    write(dest/"summary.json",result)
    print(args.model,selection,result["outcomes"]["zero"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",required=True,choices=SITES)
    for name in ("prior","prior-pairs","folder","flex-base"):
        parser.add_argument("--"+name,type=Path,required=name!="flex-base")
    parser.add_argument("--smoke",action="store_true")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    run(parser.parse_args())
