import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy
import torch
from scipy.optimize import linear_sum_assignment
from scipy.special import expit
from scipy.stats import rankdata


def write(path, value):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def cohort(folder, config):
    from sclvmi.context import context

    runs = Path(context()[0]["runs"])
    root = runs/"20261014_sae_interpretation"
    radiomics = runs/"20261017_sae_radiomics"
    frame = pd.read_csv(root/"profiles/fmcib_layer2/members.csv", usecols=["identifier","split","PatientID"], dtype={"PatientID":str})
    assert len(frame) == 1686 and frame.PatientID.is_unique and frame.identifier.is_unique
    ref = pd.read_csv(root / "nodule_references.csv", usecols=["identifier", "volume_mm3", "hu_mean"])
    tissue = config["tissue"]
    properties = pd.read_csv(radiomics / "radiomics_features.csv", usecols=["identifier", tissue])
    frame = frame.merge(ref, validate="one_to_one").merge(properties, validate="one_to_one")
    assert frame.split.value_counts().to_dict() == {"train":1264, "development":422}
    frame = frame.drop(columns="PatientID").sort_values("identifier")
    assert np.isfinite(frame[["volume_mm3", "hu_mean", tissue]]).all().all() and frame.volume_mm3.min() > 0
    frame.to_csv(folder / "members.csv", index=False)


def matched_pairs(frame, tissue, anatomical=False):
    train = frame[frame.split == "train"]
    dev = frame[frame.split == "development"]
    if anatomical:
        lo, hi = 0.0, float(train.loc[train[tissue]>0,tissue].median())
    else:
        lo, hi = train[tissue].quantile([1/3, 2/3])
    assert hi > lo
    low, high = dev[dev[tissue] <= lo], dev[dev[tissue] >= hi]
    if anatomical:
        high, low = low, high
    dv = np.subtract.outer(np.log(high.volume_mm3.to_numpy()), np.log(low.volume_mm3.to_numpy())) / np.log(1.25)
    dh = np.subtract.outer(high.hu_mean.to_numpy(), low.hu_mean.to_numpy()) / 40
    valid = (np.abs(dv) <= 1) & (np.abs(dh) <= 1)
    cost = np.where(valid, dv*dv + dh*dh, 1e6)
    i, j = linear_sum_assignment(cost)
    use = valid[i,j]
    h, l = high.iloc[i[use]], low.iloc[j[use]]
    pairs = pd.DataFrame({"high":h.identifier.to_numpy(), "low":l.identifier.to_numpy()})
    assert len(pairs) >= 3 and pairs.to_numpy().size == len(set(pairs.to_numpy().flatten()))
    balance = {}
    for name, transform in [(tissue, lambda x:x), ("volume_mm3",np.log), ("hu_mean", lambda x:x)]:
        a,b = transform(h[name].to_numpy()), transform(l[name].to_numpy())
        balance[name] = {"high_mean":float(a.mean()), "low_mean":float(b.mean()), "max_paired_abs_difference":float(np.abs(a-b).max()),
                         "smd":float((a.mean()-b.mean()) / np.sqrt((a.var(ddof=1)+b.var(ddof=1))/2))}
    return pairs, {"cutoffs":[lo,hi], "eligible_high_low":[len(high),len(low)], "pairs":len(pairs), "balance":balance}


def local_training(model, site, train):
    from sclvmi.sae_concepts import dictionaries, paths

    _, _, root, previous, radiomics = paths()
    row = dictionaries(root,model,site,2025)[0]
    with np.load(root/"stability"/row["stability_group"]/"features.npz") as s:
        recurrent = s["reappearance"][0] >= 6
    with np.load(radiomics/f"activations_{model}_{site}.npz") as s:
        ix = pd.Index(s["identifiers"]).get_indexer(train.identifier)
        assert (ix >= 0).all()
        vals = s["trained"][ix,:,0].copy()
    return vals, recurrent, root/"runs"/row["run_id"]/"dictionary.pt", previous


def flex_assets(base):
    campaign = base/"runs/20261021_flexict_sae"
    record = json.loads((campaign/"report/production.json").read_text())["sites"]["flexict_3d:f32_b10"]
    entry = record["dictionaries"][0]
    assert entry["seed"] == 2025
    with np.load(campaign/"stability"/record["group"]/"features.npz") as s:
        recurrent = s["reappearance"][0] >= 6
    suite = base/"runs/20261019_flexict_luna25"
    features = Path(json.loads((suite/"flexict_3d_features.json").read_text())["directory"])
    evaluation = json.loads((campaign/"evaluation"/(record["group"]+".json")).read_text())
    return campaign/entry["path"], recurrent, features, campaign/"distances.h5", Path(evaluation["classifier"]["head_run"])


def flex_rows(directory, wanted):
    seen = set()
    for path in sorted(directory.glob("batch_*.h5")):
        with h5py.File(path) as h:
            names = h["identifier"][:].astype(str)
            for i in np.flatnonzero(np.isin(names, list(wanted))):
                name = names[i]
                assert name not in seen
                seen.add(name)
                yield name, torch.as_tensor(h["f32/block_10"][i], dtype=torch.float32, device="cuda")
    assert seen == wanted, (len(seen), len(wanted))


def flex_training(folder, train, assets, dictionary):
    out = folder/"flex_training.npz"
    if out.exists():
        with np.load(out) as s:
            assert np.array_equal(s["identifiers"],train.identifier)
            return s["values"]
    _, _, directory, distances, _ = assets
    with h5py.File(distances) as h:
        index = pd.Index(h["records/identifier"][:].astype(str))
        wanted = set(train.identifier)
        means = {}
        for name, x in flex_rows(directory, wanted):
            dist = h["records/f32"][index.get_loc(name)].reshape(-1)
            assert (dist<=4).any()
            means[name] = dictionary.encode(x[dist<=4]).mean(0).cpu().numpy()
            if len(means)%200==0:
                print("FlexiCT training patients",len(means),"/",len(train),flush=True)
    vals = np.stack([means[name] for name in train.identifier])
    np.savez_compressed(out, identifiers=train.identifier.to_numpy(dtype=str), values=vals)
    return vals


def partial(x,y,cov):
    z = np.column_stack([np.ones(len(y)),rankdata(cov,axis=0)])
    q = np.linalg.qr(z)[0]
    a,b = rankdata(x,axis=0), rankdata(y)
    a -= q@(q.T@a)
    b -= q@(q.T@b)
    return (b@a)/np.maximum(1e-10,np.linalg.norm(b)*np.linalg.norm(a,axis=0))


def select(train, vals, recurrent, target, config):
    enabled = vals>0
    count = enabled.sum(0)
    freq = count/len(train)
    rms = np.sqrt(np.square(vals.astype("float64")).sum(0)/np.maximum(1,count))
    eligible = recurrent & (count>=30)
    target_info = {}
    if target is None:
        cov = np.column_stack([np.log(train.volume_mm3),train.hu_mean])
        y = train[config["tissue"]].to_numpy()
        order = np.random.default_rng(config["seed"]).permutation(len(train))
        halves = [partial(vals[ix], y[ix],cov[ix]) for ix in np.array_split(order,2)]
        rho = partial(vals,y,cov)
        keep = eligible & (np.sign(halves[0])==np.sign(halves[1])) & (np.minimum(np.abs(halves[0]),np.abs(halves[1]))>=0.2)
        if not keep.any():
            return None,[],{"status":"no_train_candidate"}
        target = int(np.argmax(np.where(keep,np.abs(rho),-1)))
        target_info = {"training_rho":float(rho[target]), "training_half_rhos":[float(r[target]) for r in halves], "eligible_candidates":int(keep.sum())}
    assert eligible[target]
    dp = freq-freq[target]
    lr = np.log(np.maximum(rms,1e-12)/rms[target])
    control_candidates = count>=30 if config.get("include_nonrecurrent_controls") else eligible
    allowed = control_candidates & (np.abs(dp)<=0.15) & (np.abs(lr)<=np.log(2))
    allowed[target] = False
    dist = (dp/0.15)**2+(lr/np.log(2))**2
    pool = np.flatnonzero(allowed)
    near = pool[np.argsort(dist[pool],kind="stable")[:30]]
    controls = sorted(np.random.default_rng(config["seed"]).choice(near,min(20,len(near)),replace=False).tolist())
    alternatives = np.flatnonzero(control_candidates & (np.arange(len(count))!=target))
    nearest = int(alternatives[np.argmin(dist[alternatives])])
    return target, controls, {**target_info,"eligible_controls":len(pool),"target_prevalence":float(freq[target]),"target_conditional_rms":float(rms[target]),
                             "nearest_other":{"id":nearest,"prevalence":float(freq[nearest]),"rms_ratio":float(rms[nearest]/rms[target])},
                             "controls":[{"id":k,"prevalence":float(freq[k]),"rms_ratio":float(rms[k]/rms[target])} for k in controls]}


def local_scores(model,site,previous,ids,features,dictionary):
    from sclvmi.sae_sites import SpatialEncoder

    encoder = SpatialEncoder(model)
    encoder.model.eval()
    if isinstance(encoder.head,torch.nn.Module):
        encoder.head.eval()
    for name in ids:
        with np.load(previous/model/"cases"/(name+".npz")) as data:
            activation = torch.as_tensor(data[site],device="cuda")
            prob = float(data["probability"][0])
        tokens = activation.flatten(1).T.contiguous()
        def forward(z):
            x = z.transpose(1,2).reshape(len(z),*activation.shape)
            return encoder.logit(encoder.forward_from(site,x))
        yield name, prob, score(tokens,features,dictionary,forward)


def score(x, features, dictionary, forward):
    base = forward(x[None])
    idx = torch.as_tensor(features,device=x.device)
    code = dictionary.encode(x)[:,idx].T
    direction = dictionary.weights["W_dec"][idx]*dictionary.scale
    changed = []
    for first in range(0,len(idx),4):
        delta = code[first:first+4,:,None]*direction[first:first+4,None,:]
        changed.append(forward(x[None]-delta))
    return torch.cat([base,*changed]).cpu().numpy()


def flex_scores(assets,ids,features,dictionary):
    from sclvmi.frozen_heads import SpatialHead

    _,_,directory,_,run = assets
    state = torch.load(run/"best.pt",weights_only=True,map_location="cpu")
    head = SpatialHead(864,"max",np.zeros(864,np.float32),np.ones(864,np.float32)).cuda().eval()
    head.load_state_dict(state)
    probs = pd.read_csv(run/"development_predictions.csv").set_index("identifier").probability
    for name,x in flex_rows(directory,set(ids)):
        yield name,float(probs[name]),score(x,features,dictionary,head)


def summarize(d, rng, nboot):
    def measures(g):
        shrink = np.abs(g[...,0,None])-np.abs(g[...,1:])
        cols = [g[...,0],g[...,1],shrink[...,0]]
        if shrink.shape[-1]>1:
            median = np.median(shrink[...,1:],axis=-1)
            cols.extend([median,shrink[...,0]-median])
        return np.stack(cols,axis=-1)
    point = measures(d.mean(0))
    boot = np.concatenate([measures(d[rng.integers(len(d),size=(min(100,nboot-i),len(d)))].mean(1)) for i in range(0,nboot,100)])
    keys = ["original_gap","removed_gap","shrinkage","median_control_shrinkage","excess_shrinkage"]
    return {key:{"value":float(v),"ci95":np.quantile(boot[:,i],[.025,.975]).tolist()} for i,(key,v) in enumerate(zip(keys,point))}


@torch.inference_mode()
def run(args, config):
    from sclvmi.sae import SpatialDictionary

    folder = args.folder
    frame = pd.read_csv(folder/"members.csv", dtype={"identifier":str})
    assert frame.split.value_counts().to_dict()=={"train":1264,"development":422} and frame.identifier.is_unique
    train = frame[frame.split=="train"].reset_index(drop=True)
    pairs, match = matched_pairs(frame,config["tissue"], config.get("anatomical",False))
    if args.smoke:
        pairs = pairs.iloc[:3]
    site,target = config["sites"][args.model]
    if args.model=="flexict_3d":
        assets = flex_assets(args.flex_base)
        weight, recurrent, *_ = assets
        dictionary = SpatialDictionary(weight)
        vals = flex_training(folder,train,assets,dictionary)
    else:
        vals,recurrent,weight,previous = local_training(args.model,site,train)
        dictionary = SpatialDictionary(weight)
    target,controls,selection = select(train,vals,recurrent,target,config)
    dest = folder/(args.model+("_smoke" if args.smoke else ""))
    dest.mkdir(exist_ok=True)
    results = {"model":args.model,"site":site,"target":target,"match":match,"selection":selection,
               "dictionary":str(weight),"dictionary_sha256":hashlib.file_digest(weight.open("rb"),"sha256").hexdigest(),
               "test_used":False,"smoke":args.smoke,"config_sha256":hashlib.sha256(args.config.read_bytes()).hexdigest(),
               "code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "environment":[platform.node(),platform.python_version(),torch.__version__,np.__version__,scipy.__version__,torch.cuda.get_device_name(0)]}
    if target is None:
        write(dest/"summary.json",results)
        return
    ids = pairs.to_numpy().flatten().tolist()
    features = [target,*controls]
    print(args.model,"target",target,"controls",len(controls),"pairs",len(pairs),flush=True)
    data = {}
    errors = []
    cache = dest/"patients"
    cache.mkdir(exist_ok=True)
    cachekey = hashlib.sha256((results["code_sha256"]+results["config_sha256"]+str(features)+results["dictionary_sha256"]).encode()).hexdigest()[:12]
    existing = {name:cache/(cachekey+"_"+name+".npz") for name in ids}
    missing = [name for name,path in existing.items() if not path.exists()]
    scores = flex_scores(assets,missing,features,dictionary) if args.model=="flexict_3d" else local_scores(args.model,site,previous,missing,features,dictionary)
    start = time.monotonic()
    for i,(name,prob,row) in enumerate(scores,1):
        error = abs(float(expit(row[0]))-prob)
        assert np.isfinite(row).all() and error<=0.005,(args.model,error)
        path = existing[name]
        tmp = path.with_suffix(".partial.npz")
        np.savez(tmp,row=row,prob=prob)
        tmp.replace(path)
        if i%20==0:
            print(args.model,i,"/",len(missing),"patients,",round(time.monotonic()-start),"s",flush=True)
    for name,path in existing.items():
        with np.load(path) as record:
            data[name]=record["row"].astype(float)
            errors.append(abs(expit(data[name][0])-float(record["prob"])))
    d=np.stack([data[h]-data[l] for h,l in pairs.itertuples(index=False,name=None)])
    np.savez_compressed(dest/"pairs.npz",identifiers=pairs.to_numpy(dtype=str),features=features,paired_differences=d)
    results.update({"patients_scored":len(data),"max_probability_error":max(errors),"seconds":time.monotonic()-start,
                    "outcomes":summarize(d,np.random.default_rng(config["seed"]),config["bootstrap"]),
                    "control_shrinkages":(abs(d[:,0].mean())-np.abs(d[:,2:].mean(0))).tolist()})
    write(dest/"summary.json",results)
    print(args.model,results["outcomes"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--folder",type=Path,required=True)
    parser.add_argument("--flex-base",type=Path)
    parser.add_argument("--model",choices=["cohort","fmcib","vista","flexict_3d"],required=True)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    args.folder.mkdir(parents=True,exist_ok=True)
    config=json.loads(args.config.read_text(encoding="utf-8"))
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if args.model=="cohort":
        cohort(args.folder,config)
    else:
        run(args,config)
