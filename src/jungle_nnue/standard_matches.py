"""Cost-bound common-depth games for four frozen teacher-study evaluators."""
from collections import Counter
import json
import statistics
import subprocess
import time
from .data.development import sha256_file
from .data.standard_training_inputs import load
from .data.supervision_study import committed_config
from .engine.cnn_match import play_game, summarize
from .engine.context import observation
from .engine.depth_match import deep_accepted
from .engine.depth_match_verification import audit_turn
from .engine.decision_verification import TerminalProof
from .engine.evaluation import handcrafted
from .engine.game import Game
from .engine.rules import Position
from .engine.search import search
from .engine.teacher import write_json
from .engine.verification import digest, replay
from .standard_confirmation import bound_inputs
from .standard_evaluation import CONDITIONS, PortableEvaluator


def models(root, cfg):
    freeze = bound_inputs(root, cfg)
    values = {c: PortableEvaluator(root, next(m for m in freeze["models"] if m["condition"]==c and m["seed"]==1729), freeze["protocol_sha256"]) for c in CONDITIONS}
    values["handcrafted"] = handcrafted
    return values


def estimates(search_rows, cfg):
    result = {}
    for depth in (2,4):
        rows = [r for r in search_rows if r["depth"]==depth]
        medians = {name: statistics.median(r["search"]["seconds"] for r in rows if r["evaluator"]==name) for name in [*CONDITIONS,"handcrafted"]}
        forecast = cfg["safety_factor"]*cfg["max_player_turns"]*(8*sum(medians[c] for c in CONDITIONS)+32*medians["handcrafted"])
        result[str(depth)] = {"complete":all(deep_accepted(r["search"],depth) for r in rows), "median_seconds":medians,"forecast_32_games_seconds":forecast}
    return result


def openings(package):
    result = []
    for episode in package["games"]:
        if package["split_plan"]["assignments"].get(episode["id"],{}).get("role")!="confirmation":
            continue
        game = Game(Position.from_dict(episode["log"]["initial"]))
        full = Game.replay(episode["log"])
        for move in full.moves[:16]:
            game.push(move)
        result.append({"episode_id":episode["id"],"game":game.to_dict()})
    if len(result)!=4:
        raise ValueError("requires four predetermined confirmation openings")
    return result


def probe(root, protocol):
    cfg=committed_config(root,protocol); evaluators=models(root,cfg)
    output=root/cfg["output"]; output.mkdir(parents=True)
    manifest=json.loads((root/cfg["inputs"]["manifest"]["path"]).read_text()); dev=load(root,manifest)["dev"]
    cases=[]
    for episode in sorted({r["episode_id"] for r in dev}):
        row=min((r for r in dev if r["episode_id"]==episode and r["sample_kind"]=="anchor"),key=lambda r:r["position"]["ply"])
        cases.append(row["position"])
    rows=[]; start=time.perf_counter(); deadline=start+cfg["probe_seconds"]
    for depth in (2,4):
        for index,p in enumerate(cases):
            for name,evaluator in evaluators.items():
                remaining=deadline-time.perf_counter()
                if remaining<=0: raise ValueError("cost probe exceeded budget")
                s=search(Position.from_dict(p),evaluator,max_depth=depth,max_nodes=250000,time_limit=min(10.,remaining))
                rows.append({"case":index,"position":p,"depth":depth,"evaluator":name,"search":s.to_dict()})
    costs=estimates(rows,cfg)
    depth=4 if costs["4"]["complete"] and costs["4"]["forecast_32_games_seconds"]<=cfg["match_seconds"] else 2
    if not costs[str(depth)]["complete"] or costs[str(depth)]["forecast_32_games_seconds"]>cfg["match_seconds"]:
        raise ValueError("no common completed depth fits budget")
    result={"protocol_sha256":sha256_file(protocol),"search_rows":rows,"estimates":costs,"chosen_common_depth":depth,"elapsed_seconds":time.perf_counter()-start}
    write_json(output/"cost.json",result); return result


def run(root,protocol):
    cfg=committed_config(root,protocol); evaluators=models(root,cfg); base=root/cfg["output"]
    committed_cost=subprocess.check_output(["git","show","HEAD:"+cfg["cost_archive"]],cwd=root)
    if committed_cost!=(base/"cost.json").read_bytes(): raise ValueError("commit the actual cost result before matches")
    cost=json.loads(committed_cost)
    if cost["protocol_sha256"]!=sha256_file(protocol): raise ValueError("cost protocol differs")
    selected=openings(json.loads((root/cfg["inputs"]["package"]["path"]).read_text()))
    settings={"max_depth":cost["chosen_common_depth"],"max_nodes":250000,"time_limit":10.}
    pairs=[[c,"handcrafted"] for c in CONDITIONS]; output=base/"games";output.mkdir()
    start=time.perf_counter();deadline=start+cfg["match_seconds"]; games=[]; used=0
    for pair_index,(first,second) in enumerate(pairs):
        for index,opening in enumerate(selected):
            for swap in (0,1):
                identifier=f"pair{pair_index}-opening{index}-swap{swap}";path=output/(identifier+".json")
                black,white=(first,second) if swap else (second,first)
                record,nodes=play_game(opening["game"],black,white,evaluators,settings,deadline,cfg["match_nodes"]-used,lambda r:write_json(path,r))
                record.update(schema="jungle-standard-feature-match-v1",id=identifier,pair=[first,second],opening_index=index,swap=swap)
                write_json(path,record);used+=nodes
                item={"id":identifier,"pair":[first,second],"opening_index":index,"swap":swap,"black":black,"white":white,
                      "path":path.relative_to(root).as_posix(),"sha256":sha256_file(path),"complete":record["complete"],
                      "result":record["log"]["result"],"turns":len(record["turns"]),"nodes":nodes}
                games.append(item);write_json(base/"progress.json",{"games":games,"nodes":used})
                print(identifier,item["result"],flush=True)
                if not record["complete"]:
                    raise ValueError("match interrupted; preserve partial game and progress")
    result={"schema":"jungle-standard-feature-matches-v1","protocol_path":protocol.relative_to(root).as_posix(),"protocol_sha256":sha256_file(protocol),
            "cost_sha256":sha256_file(base/"cost.json"),"settings":settings,"games":games,"pairs":pairs,
            "summary":summarize(games,pairs),"nodes":used,"elapsed_seconds":time.perf_counter()-start,"complete":len(games)==32}
    result["artifact_bytes"]=sum(p.stat().st_size for p in base.rglob("*") if p.is_file())
    if result["artifact_bytes"]>cfg["artifact_bytes"]: raise ValueError("match storage budget exceeded")
    write_json(base/"result.json",result);return result


def verify(root,protocol):
    cfg=committed_config(root,protocol); evaluators=models(root,cfg); base=root/cfg["output"];target=base/"verification.json"
    if target.exists(): raise ValueError("preserve previous match verification")
    report=json.loads((base/"result.json").read_text());cost=json.loads((base/"cost.json").read_text())
    if report["protocol_sha256"]!=sha256_file(protocol) or report["cost_sha256"]!=sha256_file(base/"cost.json") or estimates(cost["search_rows"],cfg)!=cost["estimates"]:
        raise ValueError("match cost/protocol changed")
    if report["pairs"]!=[[c,"handcrafted"] for c in CONDITIONS]: raise ValueError("predeclared pairs differ")
    expected_depth=4 if cost["estimates"]["4"]["complete"] and cost["estimates"]["4"]["forecast_32_games_seconds"]<=cfg["match_seconds"] else 2
    if report["settings"]["max_depth"]!=expected_depth: raise ValueError("cost-based depth differs")
    inventory=[f"pair{k}-opening{i}-swap{s}" for k in range(4) for i in range(4) for s in (0,1)]
    if [g["id"] for g in report["games"]]!=inventory or not report["complete"]:
        raise ValueError("match inventory differs")
    selected=openings(json.loads((root/cfg["inputs"]["package"]["path"]).read_text()))
    start=time.perf_counter();proof=TerminalProof(start+cfg["verification_seconds"]);counts=Counter();maximum=0.
    for row in cost["search_rows"]:
        p=row["position"];name=row["evaluator"];t={"ply_before":p["ply"],"side":p["side"],"evaluator":name,"search":row["search"]}
        a=audit_turn(p,t,name,"probe",{"max_depth":row["depth"],"max_nodes":250000},evaluators[name],proof)
        counts["probe_searches"]+=1;maximum=max(maximum,a["score_error"])
    for item in report["games"]:
        path=root/item["path"]
        if sha256_file(path)!=item["sha256"]: raise ValueError("match changed")
        record=json.loads(path.read_text());states=replay(record["log"]);opening=selected[item["opening_index"]]["game"];offset=16
        first,second=report["pairs"][int(item["id"].split("-")[0][4:])];black,white=(first,second) if item["swap"] else (second,first)
        if item["pair"]!=[first,second] or record["pair"]!=[first,second] or (item["black"],item["white"])!=(black,white):
            raise ValueError("pair metadata differs")
        if record["log"]["initial"]!=opening["initial"] or record["log"]["moves"][:offset]!=opening["moves"] or (record["black"],record["white"])!=(black,white) or len(record["turns"])!=len(states)-1-offset:
            raise ValueError("match color/opening/turn binding differs")
        if states[offset]!=opening["final"] or record["opening_sha256"]!=digest(states[offset]):
            raise ValueError("opening state differs")
        for index,t in enumerate(record["turns"]):
            p=states[offset+index];name=black if p["side"]==1 else white
            if t["position_sha256"]!=digest(p) or not deep_accepted(t["search"],expected_depth) or t["limits"]["max_depth"]!=expected_depth:
                raise ValueError("match state or completed depth differs")
            a=audit_turn(p,t,name,"common",report["settings"],evaluators[name],proof,record["log"]["moves"][offset+index]["move"])
            counts["turns"]+=1;counts["pv_moves"]+=a["pv_moves"];counts["terminal_proofs"]+=a["terminal_proofs"];maximum=max(maximum,a["score_error"])
        if item["result"]!=record["log"]["result"] or not record["complete"] or item["nodes"]!=sum(t["search"]["nodes"] for t in record["turns"]):
            raise ValueError("match summary differs")
    if report["summary"]!=summarize(report["games"],report["pairs"]) or report["nodes"]!=sum(g["nodes"] for g in report["games"]):
        raise ValueError("aggregate match summary differs")
    result={"games":32,"checks":dict(counts),"maximum_score_error":maximum,"terminal_proof_states":proof.states,"verification_seconds":time.perf_counter()-start,"result_sha256":sha256_file(base/"result.json"),"training_performed":False}
    write_json(target,result);return result
