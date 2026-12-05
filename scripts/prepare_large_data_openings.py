"""Build metadata-only exclusions for new scale-study match openings."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from jungle_nnue.data.development import sha256_file
from jungle_nnue.data.research import row_family
from jungle_nnue.data.supervision_study import committed_config, provenance
from jungle_nnue.engine.game import Game
from jungle_nnue.restart_matches import _family


def main():
    root = Path(__file__).resolve().parents[1]
    protocol = root / 'configs/experiments/large-data-training-v1.json'
    cfg = committed_config(root, protocol)
    output = root / 'artifacts/runs/large-data/v1/preparation/opening-exclusion.json'
    if output.exists():
        raise ValueError('preserve existing opening exclusions')
    families = set(); inputs = []; source_games = 0; states = 0
    for name in ('natural', 'dev', 'c100000'):
        item = cfg['inputs'][name]; path = root / item['path']
        if sha256_file(path) != item['sha256']:
            raise ValueError('training metadata changed')
        with path.open() as stream:
            for line in stream:
                families.add(row_family(json.loads(line)))
        inputs.append(item)
    old_cfg = json.loads((root / 'configs/experiments/capacity-restart-v1.json').read_text())
    item = old_cfg['inputs']['r10000']; path = root / item['path']
    if sha256_file(path) != item['sha256']:
        raise ValueError('historical restart metadata changed')
    with path.open() as stream:
        for line in stream:
            families.add(row_family(json.loads(line)))
    inputs.append(item)
    # Known match directories only; no reserve/confirmation label files are read.
    names = ('capacity-restart/v1/matches', 'f1-restart/v1/matches',
             'search-leaf-transfer/v1/matches', 'search-optimization/v1',
             'misty-ladder/v2', 'dandelion-matches/v1', 'den-extension/v2')
    paths = []
    paths.extend((root / 'artifacts/runs').glob('*/*/matches/games/*.json'))
    paths.extend((root / 'artifacts/runs').glob('*/*/confirmation/matches/games/*.json'))
    for name in names:
        base = root / 'artifacts/runs' / name
        paths.extend((base / 'games').glob('*.json'))
        paths.extend(base.glob('pair*-opening*-swap*.json'))
        paths.extend(base.glob('o*-Misty-*-swap*.json'))
    for path in sorted(set(paths)):
        if path.name.endswith('-audit.json'):
            continue
        document = json.loads(path.read_text())
        if 'log' not in document:
            continue
        game = Game.replay(document['log'])
        families.update(_family(p) for p in game.positions[9:])
        source_games += 1; states += max(0, len(game.positions) - 9)
        inputs.append({'path': path.relative_to(root).as_posix(), 'sha256': sha256_file(path)})
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {'schema': 'jungle-large-data-opening-exclusion-v1', 'record_date': '2026-12-05',
        **provenance(root, protocol), 'families': sorted(families), 'source_inputs': inputs,
        'previous_games_read': source_games, 'previous_nonpublic_states_read': states,
        'public_prefix_plies': 8, 'teacher_calls': 0, 'confirmation_opened': False}
    output.write_text(json.dumps(report, indent=2) + chr(10))
    print({'families': len(families), 'previous_games': source_games, 'states': states})


if __name__ == '__main__':
    main()
