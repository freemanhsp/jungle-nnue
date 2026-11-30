#!/usr/bin/env python3
"""Recompute saved source-value evidence independently, using only stdlib."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import statistics


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root, folder, output):
    if output.exists():
        raise ValueError("preserve existing verification")
    result = json.loads((folder/"result.json").read_text())
    config = result["protocol"]
    dataset = root/config["dataset"]
    if sha(dataset/"manifest.json") != config["dataset_manifest_sha256"]:
        raise ValueError("dataset manifest changed")
    manifest = json.loads((dataset/"manifest.json").read_text())
    training = root/config["training"]
    if sha(training/"result.json") != config["training_result_sha256"]:
        raise ValueError("frozen training result changed")
    budget = json.loads((training/"result.json").read_text())
    if result["prior_wld"] != {k:budget["baselines"]["medium"][k]["wld"] for k in ("row","group")}:
        raise ValueError("frozen priors changed")
    if sha(dataset/"dev.jsonl") != manifest["splits"]["dev"]["sha256"]:
        raise ValueError("development rows changed")
    dev = [json.loads(line) for line in (dataset/"dev.jsonl").read_text().splitlines()]
    file = folder/result["matched_file"]["path"]
    if sha(file) != result["matched_file"]["sha256"]:
        raise ValueError("matched evidence changed")
    with gzip.open(file, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != config["rows"] or len(dev) != len(rows):
        raise ValueError("row count mismatch")
    for row, original in zip(rows, dev):
        if any(row[k] != original[k] for k in original):
            raise ValueError("prepared row identity changed")
    if set(result["prediction_files"]) != set(map(str,config["seeds"])):
        raise ValueError("frozen seed set changed")
    for seed, info in result["prediction_files"].items():
        path = root/info["path"]
        trials = [t for t in budget["trials"] if t["model_id"]=="f1-h64" and str(t["seed"])==seed]
        if len(trials)!=1 or path != training/trials[0]["directory"]/"dev-selected.jsonl.gz":
            raise ValueError("F1 file binding changed")
        if (sha(path) != info["sha256"] or info["sha256"] != trials[0]["artifacts"][path.name]["sha256"]
                or info["selected_step"] != trials[0]["selected_step"]):
            raise ValueError("F1 source changed")
        with gzip.open(path, "rt") as stream:
            p = json.load(stream)["probabilities"]
        if any(row["f1_wld"][seed] != value for row,value in zip(rows,p)) or len(p) != len(rows):
            raise ValueError("F1 ordering changed")
    cells = defaultdict(list)
    for i,row in enumerate(rows):
        cells[row["group_id"]].append(i)
    errors = []
    for row in rows:
        y = row["target_wld"][0]-row["target_wld"][1]
        values = {"raw_nn": row["raw_nn_winloss"], "search": row["search_wld"][0]-row["search_wld"][1],
            "zero": 0., **{k+"_prior":p[0]-p[1] for k,p in result["prior_wld"].items()},
            **{"f1_seed"+s:p[0]-p[1] for s,p in row["f1_wld"].items()}}
        e = {k: {"mse":(v-y)**2, "mae":abs(v-y), "bias":v-y} for k,v in values.items()}
        e["f1_seed_mean"] = {k: math.fsum(e["f1_seed"+str(s)][k] for s in config["seeds"])/len(config["seeds"])
                             for k in ("mse","mae","bias")}
        errors.append(e)
    maximum = 0.
    def check(actual, expected):
        nonlocal maximum
        if not math.isfinite(actual) or not math.isfinite(expected):
            raise ValueError("nonfinite summary")
        maximum = max(maximum, abs(actual-expected))
        if abs(actual-expected)>1e-10:
            raise ValueError("saved summary differs from independent arithmetic")
    check(len(cells),config["groups"])
    check(len(cells),result["groups"])
    check(len(rows),result["rows"])
    if set(result["metrics"]) != set(errors[0]):
        raise ValueError("metric series changed")
    group_mse = {}
    for name in result["metrics"]:
        group_mse[name] = {}
        for metric in ("mse","mae","bias"):
            grouped = {g: math.fsum(rows[i]["weight"]*errors[i][name][metric] for i in ids)/
                          math.fsum(rows[i]["weight"] for i in ids) for g,ids in cells.items()}
            check(math.fsum(grouped.values())/len(cells), result["metrics"][name]["group_"+metric])
            check(math.fsum(r["weight"]*e[name][metric] for r,e in zip(rows,errors))/
                  math.fsum(r["weight"] for r in rows), result["metrics"][name]["row_"+metric])
            if metric=="mse":
                group_mse[name] = grouped
                for g,v in grouped.items():
                    check(v,result["group_mse"][name][g])
    keys = sorted(cells)
    differences = {a+"_minus_"+b:[group_mse[a][g]-group_mse[b][g] for g in keys]
                   for a,b in (("search","raw_nn"),("f1_seed_mean","raw_nn"),("f1_seed_mean","search"))}
    rng = random.Random(config["bootstrap"]["seed"])
    samples = {name:[] for name in differences}
    for _ in range(config["bootstrap"]["resamples"]):
        ids = rng.choices(range(len(keys)),k=len(keys))
        for name,values in differences.items():
            samples[name].append(math.fsum(values[i] for i in ids)/len(keys))
    for name,values in differences.items():
        check(statistics.mean(values),result["comparisons"][name]["mean_group_mse_difference"])
        ordered = sorted(samples[name])
        for index,value in zip(config["bootstrap"]["indices"],result["comparisons"][name]["descriptive_95_interval"]):
            check(ordered[index],value)

    totals = {g:math.fsum(rows[i]["weight"] for i in ids) for g,ids in cells.items()}
    mass = [r["weight"]/totals[r["group_id"]]/len(cells) for r in rows]
    weight = math.fsum(r["weight"] for r in rows)
    for c in range(3):
        check(math.fsum(m*r["target_wld"][c] for m,r in zip(mass,rows)),result["group_wld"][c])
        check(math.fsum(r["weight"]*r["target_wld"][c] for r in rows)/weight,result["row_wld"][c])
    check(math.fsum(m*(r["raw_nn_winloss"]-r["search_wld"][0]+r["search_wld"][1])**2
                   for m,r in zip(mass,rows)),result["raw_search_mse"])

    for axis in config["slices"]:
        partition = defaultdict(list)
        for i,row in enumerate(rows):
            if axis=="outcome":
                key=("win","loss","draw")[row["target_wld"].index(1)]
            elif axis=="pieces":
                n=sum(bool(p) for p in row["board"])
                key="01-08" if n<=8 else "09-12" if n<=12 else "13-16"
            elif axis=="turn_after_start":
                t=row["metadata"]["turn_after_start"]
                key="000-063" if t<=63 else "064-127" if t<=127 else "128+"
            elif axis=="utility":
                u=row["common_globals"][-1]
                key="negative" if u<-.05 else "positive" if u>.05 else "near_zero"
            elif axis=="visits":
                v=row["source"]["visits"]
                key="000-128" if v<=128 else "129-512" if v<=512 else "513+"
            elif axis=="period":
                key=str(row["source"]["training_step"])
            else:
                raise ValueError("unknown slice axis")
            partition[key].append(i)
        if set(partition)!=set(result["slices"][axis]):
            raise ValueError("slice categories changed")
        for key,ids in partition.items():
            saved=result["slices"][axis][key]
            amount=math.fsum(mass[i] for i in ids)
            check(amount,saved["group_mass"])
            check(len(ids),saved["rows"])
            check(len({rows[i]["group_id"] for i in ids}),saved["groups"])
            for name in errors[0]:
                check(math.fsum(mass[i]*errors[i][name]["mse"] for i in ids)/amount,saved["group_mse"][name])

    wld={}
    series={"search":[r["search_wld"] for r in rows],
            **{"f1_seed"+s:[r["f1_wld"][s] for r in rows] for s in map(str,config["seeds"])},
            **{k+"_prior":[p]*len(rows) for k,p in result["prior_wld"].items()}}
    for name,predictions in series.items():
        for p in predictions:
            if len(p)!=3 or any(not math.isfinite(v) or v<0 for v in p) or abs(math.fsum(p)-1)>1e-6:
                raise ValueError("invalid saved probabilities")
        losses=[-math.log(max(1e-12,p[r["target_wld"].index(1)])) for r,p in zip(rows,predictions)]
        wld[name]={"equal_group_cross_entropy":math.fsum(m*ce for m,ce in zip(mass,losses)),
            "cross_entropy":math.fsum(r["weight"]*ce for r,ce in zip(rows,losses))/weight,
            "accuracy":math.fsum(r["weight"]*(p.index(max(p))==r["target_wld"].index(1))
                                  for r,p in zip(rows,predictions))/weight,
            "brier_sum_3_classes":math.fsum(r["weight"]*math.fsum((v-t)**2 for v,t in zip(p,r["target_wld"]))
                                            for r,p in zip(rows,predictions))/weight,
            "rows":len(rows),"groups":len(cells),"weight_sum":weight}
    wld["f1_seed_mean"]={k:math.fsum(wld["f1_seed"+str(s)][k] for s in config["seeds"])/len(config["seeds"])
                         for k in ("equal_group_cross_entropy","cross_entropy","accuracy","brier_sum_3_classes")}
    for name,metrics in wld.items():
        for metric,value in metrics.items():
            check(value,result["wld_metrics"][name][metric])

    hints=[i for i,r in enumerate(rows) if r["metadata"]["initial_hint_row"]]
    check(len(hints),result["initial_hint_rows"])
    if dict(Counter(str(r["metadata"]["mode"]) for r in rows))!=result["source_modes"]:
        raise ValueError("source modes differ")
    clean=[i for i in range(len(rows)) if i not in hints]
    if hints and clean:
        clean_groups=defaultdict(list)
        for i in clean:
            clean_groups[rows[i]["group_id"]].append(i)
        for name in errors[0]:
            for metric in ("mse","mae","bias"):
                values=[math.fsum(rows[i]["weight"]*errors[i][name][metric] for i in ids)/
                        math.fsum(rows[i]["weight"] for i in ids) for ids in clean_groups.values()]
                check(math.fsum(values)/len(values),result["without_initial_hint_metrics"][name]["group_"+metric])
                check(math.fsum(rows[i]["weight"]*errors[i][name][metric] for i in clean)/
                      math.fsum(rows[i]["weight"] for i in clean),result["without_initial_hint_metrics"][name]["row_"+metric])
    elif result["without_initial_hint_metrics"] is not None:
        raise ValueError("unexpected hint sensitivity result")

    source=root/config["source"]
    if sha(source/"manifest.json")!=config["source_manifest_sha256"]:
        raise ValueError("source inventory changed")
    members={Path(m["path"]).name:m for m in json.loads((source/"manifest.json").read_text())["members"]}
    shard_rows=Counter(r["source"]["npz"] for r in rows)
    if {Path(m["path"]).name for m in result["source_inventory"]}!=set(shard_rows):
        raise ValueError("matched shard population changed")
    for item in result["source_inventory"]:
        name=Path(item["path"]).name
        if any(item[k]!=v for k,v in members[name].items()):
            raise ValueError("shard provenance changed")
        check(item["matched_rows"],shard_rows[name])
    check(sum(members[n]["bytes"] for n in shard_rows),result["source_compressed_bytes"])
    evidence = {"rows_checked":len(rows),"groups_checked":len(cells),"max_metric_difference":maximum,
                "result_sha256":sha(folder/"result.json"),"matched_sha256":sha(file),
                "prediction_order_verified":True,"slices_and_wld_verified":True,"test_files_opened":False,
                "raw_source_note":"collection validated NPZ hashes and decoded identities; verification reuses saved matched evidence"}
    output.write_text(json.dumps(evidence,indent=2,allow_nan=False)+chr(10))
    return evidence


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    print(verify(Path(__file__).resolve().parents[1],args.run,args.output))
