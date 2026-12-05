"""Incrementally extend existing metadata exclusions, without rereading labels."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from jungle_nnue.data.development import sha256_file
from jungle_nnue.data.supervision_study import committed_config, provenance
from jungle_nnue.engine.game import Game
from jungle_nnue.restart_matches import _binding, _family, _write


def main():
    protocol = ROOT / 'configs/experiments/large-data-matches-v1.json'
    cfg = committed_config(ROOT, protocol)
    output = ROOT / 'artifacts/runs/misty-scale/v1/preparation/opening-exclusion.json'
    if output.exists():
        raise ValueError('preserve existing scale opening exclusions')
    output.parent.mkdir(parents=True, exist_ok=True)
    previous = json.loads(_binding(ROOT, cfg['forbidden']).read_text())
    if previous['schema'] != 'jungle-large-data-opening-exclusion-v1':
        raise ValueError('base exclusion schema differs')
    result_path = ROOT / 'artifacts/runs/large-data/v1/matches/result.json'
    check_path = ROOT / 'artifacts/runs/large-data/v1/matches/verification.json'
    checked = json.loads(check_path.read_text()); result = json.loads(result_path.read_text())
    if not checked['passed'] or checked['result_sha256'] != sha256_file(result_path) or not result['complete']:
        raise ValueError('require completed verified scale matches')
    families = set(previous['families']); sources = []; states = 0
    paths = {_binding(ROOT, item) for item in result['games']}
    paths.update((ROOT / 'artifacts/runs/large-data/v1/failed-match-interface/games').glob('*.json'))
    for path in sorted(paths):
        document = json.loads(path.read_text())
        game = Game.replay(document['log'])
        families.update(_family(p) for p in game.positions[9:])
        states += max(0, len(game.positions) - 9)
        sources.append({'path': path.relative_to(ROOT).as_posix(), 'sha256': sha256_file(path)})
    report = {'schema': 'jungle-misty-scale-opening-exclusion-v1', 'record_date': '2026-12-05',
        **provenance(ROOT, protocol), 'base_exclusions': cfg['forbidden'],
        'previous_matches': {'path': result_path.relative_to(ROOT).as_posix(), 'sha256': sha256_file(result_path)},
        'previous_verification': {'path': check_path.relative_to(ROOT).as_posix(), 'sha256': sha256_file(check_path)},
        'base_family_count': len(previous['families']), 'families': sorted(families),
        'source_inputs': sources, 'additional_games_read': len(sources),
        'additional_nonpublic_states_read': states, 'public_prefix_plies': 8,
        'teacher_calls': 0, 'confirmation_opened': False, 'label_files_read': 0}
    _write(output, report)
    print(json.dumps({'families': len(families), 'new_games': len(sources), 'states': states}))


if __name__ == '__main__':
    main()
