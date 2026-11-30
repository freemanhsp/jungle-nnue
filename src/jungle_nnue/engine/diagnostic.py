"""Predeclared tactical and paired-opening development games, without training."""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import subprocess
import time

from ..captures import DENS
from ..data.development import sha256_file
from ..data.supervision_study import committed_config
from .evaluation import FrozenEvaluator, HANDCRAFTED_SCHEMA, handcrafted
from .game import Game, position_hash
from .rules import Move, Position, Rules, adjudicate, initial_position, legal_moves, play
from .search import search


def write_json(path: Path, value: dict):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def load_evaluators(root: Path, manifest: dict) -> dict:
    models={'handcrafted':handcrafted}
    for item in manifest['models']:
        models[item['condition']]=FrozenEvaluator.load(root/item['path'],item['sha256'])
    return models


def opening_games(config: dict) -> list[Game]:
    openings=[]
    for index,length in enumerate(config['opening_lengths']):
        game=Game(initial_position(Rules.from_dict(config['rules'])))
        rng=random.Random(config['opening_seed']+index)
        for _ in range(length):
            game.push(rng.choice(legal_moves(game.position)))
        openings.append(game)
    return openings


def position_repeats(game: Game) -> int:
    counts=Counter((p.board,p.side) for p in game.positions)
    return sum(n-1 for n in counts.values())


def play_match(opening: Game, black: str, white: str, evaluators: dict, settings: dict,
               deadline: float) -> dict:
    game=Game.replay(opening.to_dict())
    turns=[]
    labels={1:black,-1:white}
    avoidable=[]
    while adjudicate(game.position) is None:
        if time.perf_counter() >= deadline:
            return {'log':game.to_dict(),'turns':turns,'complete':False,
                    'avoidable_immediate_den':avoidable,'board_side_repeats':position_repeats(game)}
        p=game.position
        result=search(p,evaluators[labels[p.side]],**settings)
        chosen=result.move
        if chosen not in legal_moves(p):
            raise ValueError("search chose an illegal move")
        child=play(p,chosen)
        # Diagnose a specifically avoidable one-move den loss; does not assess all tactics.
        if adjudicate(child) is None and any(m.target==DENS[p.side] for m in legal_moves(child)):
            safe=[]
            for alternative in legal_moves(p):
                next_p=play(p,alternative)
                terminal=adjudicate(next_p)
                if ((terminal is not None and terminal.winner in (0,p.side)) or
                        (terminal is None and not any(m.target==DENS[p.side] for m in legal_moves(next_p)))):
                    safe.append(alternative.to_list())
            if safe:
                avoidable.append({'ply':p.ply,'side':p.side,'chosen':chosen.to_list(),
                                  'safe_alternatives':safe})
        turns.append({'ply_before':p.ply,'side':p.side,'evaluator':labels[p.side],
                      'search':result.to_dict()})
        game.push(chosen)
    return {'log':game.to_dict(),'turns':turns,'complete':True,
            'avoidable_immediate_den':avoidable,'board_side_repeats':position_repeats(game)}


def run(root: Path, protocol: Path, exports_path: Path) -> dict:
    config=committed_config(root,protocol)
    if config['schema']!='jungle-rules-search-diagnostic-v1':
        raise ValueError("unknown diagnostic protocol")
    exports=json.loads(exports_path.read_text())
    expected=json.loads((root/'docs/experiments/rules-search-baseline/exports.json').read_text())
    if exports!=expected:
        raise ValueError("portable exports differ from the checked evidence")
    output=root/config['output']
    if output.exists():
        raise ValueError("preserve existing diagnostic results")
    models=load_evaluators(root,exports)
    output.mkdir(parents=True)
    start=time.perf_counter()
    deadline=start+config['runtime_limit_seconds']
    openings=opening_games(config)
    write_json(output/'openings.json',{'schema':'jungle-diagnostic-openings-v1',
                                      'games':[g.to_dict() for g in openings]})
    tactics=[]
    for case in config['cases']:
        p=Position.from_dict(case['position'])
        for label,evaluator in models.items():
            for depth in config['tactical_depths']:
                result=search(p,evaluator,max_depth=depth,max_nodes=config['tactical_nodes'])
                tactics.append({'case':case['id'],'evaluator':label,'requested_depth':depth,
                                'expected_moves':case['best_moves'],'required_depth':case['required_depth'],
                                'matches_expected':result.move.to_list() in case['best_moves'],
                                'search':result.to_dict()})
    write_json(output/'tactics.json',{'schema':'jungle-tactical-diagnostic-v1','rows':tactics})
    # Bounded throughput probe uses this same standard opening and recipe.
    probe=[]
    for label in ('handcrafted','f1-h64-hard','f1-h64-soft'):
        result=search(openings[0].position,models[label],**config['search'])
        probe.append({'evaluator':label,**result.to_dict()})
    games=[]
    complete=True
    for pair_index,pair in enumerate(config['pairs']):
        for opening_index,opening in enumerate(openings):
            for swap in (False,True):
                black,white=pair[::-1] if swap else pair
                identifier=f'pair{pair_index}-opening{opening_index}-swap{int(swap)}'
                match=play_match(opening,black,white,models,config['search'],deadline)
                match.update({'schema':'jungle-search-game-v1','id':identifier,'pair':pair,
                              'opening_index':opening_index,'opening_plies':len(opening.moves),
                              'black':black,'white':white,'opening_sha256':position_hash(opening.position)})
                path=output/(identifier+'.json')
                write_json(path,match)
                depths=Counter(str(t['search']['completed_depth']) for t in match['turns'])
                outcome=match['log']['result']
                games.append({'id':identifier,'path':str(path.relative_to(root)),
                              'sha256':sha256_file(path),'black':black,'white':white,'pair':pair,
                              'opening_index':opening_index,'complete':match['complete'],'result':outcome,
                              'plies_played':len(match['turns']),'nodes':sum(t['search']['nodes'] for t in match['turns']),
                              'seconds':sum(t['search']['seconds'] for t in match['turns']),
                              'completed_depth_counts':dict(depths),'board_side_repeats':match['board_side_repeats'],
                              'avoidable_immediate_den':len(match['avoidable_immediate_den'])})
                print(json.dumps({'game':identifier,'plies':len(match['turns']),'result':outcome}),flush=True)
                write_json(output/'progress.json',{'completed_games':len(games),'games':games})
                size=sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
                if size+sum(item['bytes'] for item in exports['models']) > config['max_artifact_bytes']:
                    raise ValueError("artifact budget exceeded; preserve current output")
                if not match['complete']:
                    complete=False
                    break
            if not complete: break
        if not complete: break
    code_paths=sorted((root/'src/jungle_nnue/engine').glob('*.py')) + [
        root/'src/jungle_nnue/captures.py',root/'src/jungle_nnue/features.py',root/'src/jungle_nnue/inference.py',
        root/'scripts/run_engine_diagnostic.py',root/'scripts/verify_engine_diagnostic.py']
    report={'schema':'jungle-rules-search-result-v1','created_utc':datetime.now(timezone.utc).isoformat(),
            'git_head':subprocess.run(['git','rev-parse','HEAD'],cwd=root,capture_output=True,text=True,check=True).stdout.strip(),
            'protocol_path':str(protocol.relative_to(root)),'protocol_sha256':sha256_file(protocol),'protocol':config,
            'code_sha256':{str(p.relative_to(root)):sha256_file(p) for p in code_paths},
            'export_manifest_sha256':sha256_file(exports_path),'handcrafted_schema':HANDCRAFTED_SCHEMA,
            'python':platform.python_version(),'platform':platform.platform(),'complete':complete,
            'tactics_path':str((output/'tactics.json').relative_to(root)),
            'tactics_sha256':sha256_file(output/'tactics.json'),'tactics':tactics,
            'openings_path':str((output/'openings.json').relative_to(root)),
            'openings_sha256':sha256_file(output/'openings.json'),'games':games,'throughput_probe':probe,
            'total_seconds':time.perf_counter()-start,'new_training':False,'old_e_opened':False,
            'scope':'development games, paired related openings, fixed node budget; no human/strong-engine or independent feature-strength claim'}
    report['artifact_bytes']=sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
    write_json(output/'result.json',report)
    for _ in range(3):
        size=sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
        if size==report['artifact_bytes']: break
        report['artifact_bytes']=size
        write_json(output/'result.json',report)
    return report
