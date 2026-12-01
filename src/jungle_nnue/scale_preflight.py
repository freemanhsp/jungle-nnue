"""Bounded source-label audit and actual original-teacher playing check."""
from collections import Counter, defaultdict
import io
import json
import random
import time
import zipfile

import numpy as np

from .data.development import sha256_file
from .data.standard_dataset import family, verify_generation
from .data.supervision_study import committed_config, provenance
from .data.teacher_session import TeacherSession
from .engine.evaluation import handcrafted
from .engine.game import Game
from .engine.rules import Move, adjudicate, initial_position, legal_moves
from .engine.search import MATE, search
from .engine.teacher import write_json
from .engine.teacher_v2 import label


def source_audit(root, protocol):
    cfg = committed_config(root, protocol)
    output = root / cfg['output']; output.mkdir(parents=True, exist_ok=True)
    destination = output / 'source-audit.json'
    if destination.exists():
        raise ValueError('preserve source audit')
    archive = root / cfg['archive']
    if archive.stat().st_size != cfg['archive_bytes']:
        raise ValueError('source archive size differs')
    tick = time.perf_counter()
    with zipfile.ZipFile(archive) as outer:
        periods = defaultdict(list)
        for name in outer.namelist():
            if name.endswith('.npz'):
                periods[name.split('/')[0]].append(name)
        keys = sorted(periods)
        indices = sorted({round((len(keys)-1)*q) for q in (0,.2,.4,.6,.8,1)})
        selected = [name for i in indices for name in sorted(periods[keys[i]])[:3]]
        # Read only global inputs first; no old held-out targets or board arrays.
        reports = []
        for name in selected:
            payload = outer.read(name)
            with zipfile.ZipFile(io.BytesIO(payload)) as inner:
                names=[n for n in inner.namelist() if n in ('globalInputNC','globalInputNC.npy')]
                if len(names)!=1:
                    raise ValueError('missing or ambiguous global input member')
                globals_ = np.load(io.BytesIO(inner.read(names[0])), allow_pickle=False)
            g = globals_
            if g.ndim != 2 or g.shape[1] != 64 or not np.isfinite(g).all():
                raise ValueError('unsupported source globals')
            neutral = np.all(g[:,23:26] == 0, axis=1)
            masks = [np.ones(len(g),dtype=bool), g[:,0] == 0,
                (g[:,6] == 0) & (g[:,7] == 0),
                (g[:,26] == 0) & (g[:,27] == 0) & (g[:,28] == 1),
                (g[:,8] == 1) & (g[:,15] == 1), neutral]
            running = masks[0].copy(); funnel = []
            for mask in masks:
                running &= mask; funnel.append(int(running.sum()))
            reports.append({'member':name, 'member_sha256':__import__('hashlib').sha256(payload).hexdigest(),
                'rows':len(g), 'neutral_context_rows':int(neutral.sum()), 'funnel':funnel})
            print('source audit',name,len(g),'necessary compatible',funnel[-1],flush=True)
    result = {**provenance(root,protocol),'schema':'jungle-scale-source-audit-v1',
        'archive_bytes':archive.stat().st_size,'archive_identity':'previously verified fixed archive; size rechecked',
        'selection':'first three sorted NPZ in six equally spaced training directories, globals only',
        'members':reports,'checked_rows':sum(r['rows'] for r in reports),
        'funnel_names':['all','stage0','scoring0','draw/NONE','400/200 limits enabled','exact neutral advantage/draw utility'],
        'necessary_compatible_rows':sum(r['funnel'][-1] for r in reports),
        'directly_usable_labels':0,'direct_reuse_verified':False,
        'limits':'necessary conditions only; teacher revision/visits, counters, inventory and standard reachability not certified; do not extrapolate to whole archive',
        'decision':'use already verified standard labels; newly generated legal histories require fresh fixed-teacher labels',
        'elapsed_seconds':time.perf_counter()-tick}
    write_json(destination,result); return result


def teacher_check(root, protocol):
    cfg = committed_config(root, protocol)
    output = root / cfg['output']; destination = output / 'teacher-quality.json'
    if destination.exists():
        raise ValueError('preserve teacher quality result')
    teacher = json.loads((root / cfg['teacher_protocol']).read_text())
    start = time.perf_counter(); deadline = start + cfg['teacher_seconds']
    games = []; turns = []; unsafe = []; resignations = []
    with TeacherSession(root, teacher, output / 'teacher-transport', deadline) as native:
        for depth in cfg['opponent_depths']:
            for oi in range(cfg['openings_per_depth']):
                opening = Game(initial_position()); rng = random.Random(cfg['opening_seed']+oi)
                for _ in range(16):
                    opening.push(rng.choice(legal_moves(opening.position)))
                for side in (1,-1):
                    game = Game.replay(opening.to_dict()); identifier=f'd{depth}-o{oi}-s{side}'
                    game_turns=[]; resignation=None
                    while adjudicate(game.position) is None:
                        if time.perf_counter() >= deadline:
                            raise TimeoutError('teacher quality budget exhausted')
                        p=game.position
                        if p.side == side:
                            req={'id':identifier+f'-t{p.ply}','initial':game.positions[0].to_dict(),
                                'moves':[m.to_list() for m in game.moves],'mode':'recommend','visits':64}
                            response=native.ask(req,independent=True)
                            move=response['chosen_move']
                            if move is None:
                                resignation={'ply':p.ply,'side':side,'target_wld':label(response)}
                                resignations.append(resignation); break
                            move=Move(*move)
                            # Exact two-complete-turn mate check, independent of heuristic quality.
                            selected_child=__import__('jungle_nnue.engine.rules',fromlist=['play']).play(p,move)
                            forced=search(selected_child,lambda _:0.,max_depth=1,max_nodes=100000)
                            if forced.value is not None and forced.value >= MATE-1:
                                safe=[]
                                for alternative in legal_moves(p):
                                    child=__import__('jungle_nnue.engine.rules',fromlist=['play']).play(p,alternative)
                                    s=search(child,lambda _:0.,max_depth=1,max_nodes=100000)
                                    if s.value is not None and s.value < MATE-1:
                                        safe.append(alternative.to_list())
                                if safe:
                                    unsafe.append({'id':req['id'],'move':move.to_list(),'safe':safe})
                            entry={'ply':p.ply,'side':p.side,'teacher_response':req['id'],'move':move.to_list()}
                        else:
                            s=search(p,handcrafted,max_depth=depth,max_nodes=5000000)
                            if s.completed_depth != depth and s.stop_reason != 'proven_win':
                                raise ValueError('handcrafted comparison search incomplete')
                            move=s.move; entry={'ply':p.ply,'side':p.side,'search':s.to_dict(),'move':move.to_list()}
                        game.push(move); game_turns.append(entry)
                        if len(game_turns)%32 == 0:
                            print('teacher match',identifier,'ply',game.position.ply,flush=True)
                    outcome=game.to_dict()['result']; winner=-side if resignation else outcome['winner']
                    record={'id':identifier,'depth':depth,'teacher_side':side,'log':game.to_dict(),
                        'turns':game_turns,'resignation':resignation,'winner':winner}
                    write_json(output/(identifier+'.json'),record)
                    # Validate all actual moves/outcomes using the separate reference implementation.
                    if not resignation:
                        verify_generation({'games':[{'id':identifier,'log':record['log']}],'candidates':[]})
                    games.append({'id':identifier,'depth':depth,'teacher_side':side,'winner':winner,
                        'teacher_score':.5 if winner==0 else float(winner==side),'plies':game.position.ply,
                        'path':(output/(identifier+'.json')).relative_to(root).as_posix(),
                        'sha256':sha256_file(output/(identifier+'.json'))})
                    print('teacher completed',identifier,'winner',winner,flush=True)
                    write_json(output/'teacher-progress.json',{'games':games,'unsafe':unsafe})
    summary={}
    for depth in cfg['opponent_depths']:
        subset=[g for g in games if g['depth']==depth]
        summary[str(depth)]={'games':len(subset),'wins':sum(g['teacher_score']==1 for g in subset),
            'draws':sum(g['teacher_score']==.5 for g in subset),'losses':sum(g['teacher_score']==0 for g in subset),
            'score':sum(g['teacher_score'] for g in subset)/len(subset)}
    gates={'no_avoidable_one_move_mate':not unsafe,
        'no_premature_resignation':all(r['target_wld'][1]>=.99 for r in resignations),
        'not_inferior_to_depth2_hand':summary['2']['score']>=.5,
        'complete_paired_matches':len(games)==len(cfg['opponent_depths'])*cfg['openings_per_depth']*2}
    result={**provenance(root,protocol),'schema':'jungle-scale-teacher-quality-v1','games':games,
        'summary':summary,'unsafe':unsafe,'resignations':resignations,'gates':gates,
        'passed':all(gates.values()),'elapsed_seconds':time.perf_counter()-start,
        'interpretation':'bounded supervisor viability check; native two-stage 64-visit MCTS vs full-depth alpha-beta; not equal compute or human-strength certification'}
    write_json(destination,result); return result
