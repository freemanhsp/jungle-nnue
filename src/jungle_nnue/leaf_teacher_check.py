"""Direct, history-preserving teacher qualification of observed tactical leaves."""
import json
import time

from .data.standard_dataset import native_config, inputs as bindings
from .data.teacher_session import TeacherSession
from .data.teacher_pv_prefix import audited_copy
from .data.supervision_study import committed_config, provenance
from .engine.decision_verification import TerminalProof
from .engine.teacher import write_json
from .engine.teacher_v2 import label
from .engine.verification import independent_play


def qualified_target(target, forced_loss=False, forced_win=False):
    """A proved outcome must be the teacher's modal class, with correct utility."""
    if forced_loss:
        return target[1] > max(target[0], target[2]) and target[1] > target[0]
    if forced_win:
        return target[0] > max(target[1], target[2]) and target[0] > target[1]
    return True


def checked_leaf_request(root, case, leaf, identifier, visits):
    source = json.loads((root / case['source']['path']).read_text())['log']
    prefix = [row['move'] for row in source['moves'][:case['slot']]]
    p = source['initial']
    for move in prefix:
        p = independent_play(p, move)
    if p != case['position']:
        raise ValueError('saved parent is not attached to its complete source history')
    moves = [*prefix, *leaf['source_PV']]
    for move in leaf['source_PV']:
        p = independent_play(p, move)
    if p != leaf['position']:
        raise ValueError('leaf history replay differs from the diagnosed complete state')
    return {'id': identifier, 'initial': source['initial'], 'moves': moves,
            'visits': visits, 'mode': 'root'}


def ask_checked(native, request):
    """Preserve native bytes; only complete the independently proved PV prefix."""
    try:
        response = native.ask(request, independent=True)
        changes = []
    except ValueError as error:
        if str(error) != 'immobile source requires immediate surrender':
            raise
        saved = json.loads((native.folder / 'responses.jsonl').read_text().splitlines()[-1])
        response, changes, _ = audited_copy(request, saved)
    return response, changes


def run(root, protocol):
    cfg = committed_config(root, protocol)
    bindings(root, cfg)
    output = root / cfg['output']
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    deadline = started + cfg['limits']['seconds']
    leaves = json.loads((root / cfg['inputs']['leaf_audit']['path']).read_text())['rows']
    cases = {c['id']: c for c in json.loads((root / cfg['inputs']['cases']['path']).read_text())}
    forced = [r for r in leaves if r['forced_loss_within_two_more_plies'] or r['forced_win_within_two_more_plies']]
    if len(forced) != cfg['expected_proved_leaves']:
        raise ValueError('predeclared tactical leaf inventory differs')
    controls = [r for r in leaves if r not in forced][:cfg['control_leaves']]
    proof = TerminalProof(deadline)
    entries, completions = [], []
    with TeacherSession(root, native_config(root, cfg), output / 'transport', deadline) as native:
        for index, leaf in enumerate([*forced, *controls]):
            p = leaf['position']
            loss = proof.can_force(p, -p['side'], 2)
            win = proof.can_force(p, p['side'], 2)
            if loss != leaf['forced_loss_within_two_more_plies'] or win != leaf['forced_win_within_two_more_plies']:
                raise ValueError('independent tactical outcome differs from saved diagnosis')
            scores = {}
            for visits in cfg['visits']:
                request = checked_leaf_request(root, cases[leaf['case']], leaf, f'leaf-gate-{index}-v{visits}', visits)
                response, changes = ask_checked(native, request)
                target = label(response)
                if changes:
                    completions.append({'request_id': request['id'], 'changes': changes})
                scores[str(visits)] = {'target_wld': target, 'utility': target[0] - target[1],
                                      'qualified': qualified_target(target, loss, win)}
            entries.append({'case': leaf['case'], 'position': p, 'forced_loss': loss, 'forced_win': win,
                            'student_wld': leaf['probabilities']['C'], 'teacher': scores})
            write_json(output / 'progress.json', entries)
            print('leaf teacher check', index + 1, '/', len(forced) + len(controls), flush=True)
    primary = str(cfg['primary_visits'])
    failures = [r['case'] for r in entries if not r['teacher'][primary]['qualified']]
    result = {**provenance(root, protocol), 'schema': 'jungle-leaf-teacher-check-v1',
              'passed': not failures, 'failed_proved_cases': failures, 'rows': entries,
              'direct_teacher_calls': len(entries) * len(cfg['visits']), 'proof_states': proof.states,
              'prefix_audit_completions': completions, 'elapsed_seconds': time.perf_counter() - started,
              'training_performed': False, 'scope': 'observed diagnostic leaves only; not fresh generalization or human strength evidence'}
    write_json(output / 'result.json', result)
    return result
