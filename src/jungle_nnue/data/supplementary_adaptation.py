"""Offline source decoding and strict replay; no role assignment or teacher calls."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import html
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile
import time

from .grouping import GameGroups
from .label_production import immutable_jsonl
from .standard_dataset import family
from .supplementary_download import chapter_moves, digest
from ..engine.game import Game, position_hash
from ..engine.rules import Move, Position, adjudicate, initial_position
from ..engine.verification import replay as independent_replay

ATTRIBUTES = ['white_piece0_strength numeric', 'white_piece0_file numeric',
              'white_piece0_rank numeric', 'black_piece0_strength numeric',
              'black_piece0_file numeric', 'black_piece0_rank numeric', 'class {w,b,d}']
SOURCE_ANIMALS = ('rat', 'cat', 'wolf', 'dog', 'leopard', 'tiger', 'lion', 'elephant')
TARGET_RANK = dict(zip(('rat', 'cat', 'dog', 'wolf', 'leopard', 'tiger', 'lion', 'elephant'), range(1, 9)))
PUBLIC_PREFIX = 16
ELIGIBLE_REPLAY_STATUSES = {'verified', 'verified_terminal_side_normalized'}


def source_square(text):
    if not re.fullmatch(r'[a-g][1-9]', text):
        raise ValueError('invalid source coordinate')
    return 62 - ((int(text[1]) - 1) * 7 + ord(text[0]) - ord('a'))


def parse_fen(text):
    """Decode all four Mistboard fields without guessed defaults."""
    fields = text.split()
    if len(fields) != 4 or fields[1] not in ('r', 'b'):
        raise ValueError('expected explicit four-field Jungle FEN')
    if not all(re.fullmatch(r'0|[1-9][0-9]*', s) for s in fields[2:]) or int(fields[3]) < 1:
        raise ValueError('invalid FEN clocks')
    ranks = fields[0].split('/')
    if len(ranks) != 9:
        raise ValueError('FEN must have nine ranks')
    cells = []
    for rank in ranks:
        row = []
        for ch in rank:
            if ch in '1234567':
                row.extend([0] * int(ch))
            elif ch in 'RCDWPTLErcdwptle':
                row.append(('RCDWPTLE'.index(ch.upper()) + 1) * (1 if ch.isupper() else -1))
            else:
                raise ValueError('unknown FEN piece or empty count')
        if len(row) != 7:
            raise ValueError('FEN rank width differs')
        cells.extend(reversed(row))
    return {'board': cells, 'side': 1 if fields[1] == 'r' else -1,
            'no_capture': int(fields[2]), 'move_number': int(fields[3])}


def mistboard_record(raw, provenance):
    text = raw.decode('utf-8-sig')
    if len(re.findall(r'<h2[^>]*>\s*Moves\s*</h2>', text, re.I)) != 1:
        raise ValueError('expected one explicit Moves section')
    fens = re.findall(r'<p[^>]*>\s*FEN:\s*<code[^>]*>([^<]+)</code>\s*</p>', text, re.I)
    if len(fens) != 1:
        raise ValueError('expected one explicit final FEN')
    moves = chapter_moves(raw)
    source_fen = html.unescape(fens[0]).strip()
    decoded = parse_fen(source_fen)
    game = Game(initial_position())
    error = None
    for ply, move in enumerate(moves, 1):
        try:
            game.push(Move(source_square(move[:2]), source_square(move[2:])))
        except ValueError as exc:
            error = {'ply': ply, 'move': move, 'error': str(exc)}
            break
    log = game.to_dict()
    independent_replay(log)
    checks = {'board': decoded['board'] == list(game.position.board),
              'side': decoded['side'] == game.position.side,
              'no_capture': decoded['no_capture'] == game.position.no_capture,
              'move_number': decoded['move_number'] == len(game.moves) // 2 + 1}
    status = 'illegal_replay' if error else 'verified' if all(checks.values()) else 'final_metadata_conflict'
    normalization = None
    if (error is None and not checks['side']
            and all(checks[field] for field in ('board', 'no_capture', 'move_number'))
            and log['result'] is not None and log['result']['reason'] == 'den'
            and log['result']['winner'] == decoded['side'] == -game.position.side):
        # The final board proves den entry in both replay implementations. Only
        # the source terminal side is normalized; all earlier states remain intact.
        fields = source_fen.split()
        fields[1] = 'r' if game.position.side == 1 else 'b'
        normalization = {'schema': 'jungle-terminal-side-normalization-v1',
                         'field': 'side', 'source_value': decoded['side'],
                         'replayed_value': game.position.side,
                         'normalized_fen': ' '.join(fields),
                         'reason': 'independently-verified-den-entry-with-source-mover-side',
                         'terminal_outcome': log['result'], 'terminal_position_sha256': position_hash(game.position),
                         'candidate_scope': 'verified-nonterminal-states-before-final'}
        status = 'verified_terminal_side_normalized'
    return {'schema': 'jungle-external-replay-v1', 'source': 'mistboard',
            'source_game_id': provenance['source_game_id'], 'provenance': provenance,
            'role': 'unassigned', 'status': status, 'full_replay_verified': error is None,
            'source_moves': moves, 'source_fen': source_fen, 'decoded_source_final': decoded,
            'final_checks': checks, 'replay_error': error, 'log': log,
            'terminal_side_normalization': normalization,
            'source_result_reused': False, 'teacher_labels': 0}


def openml_records(raw, provenance):
    parts = re.split(r'(?im)^\s*@data\s*$', raw.decode('utf-8-sig'), maxsplit=1)
    if len(parts) != 2:
        raise ValueError('missing ARFF data section')
    attributes = re.findall(r'(?im)^\s*@attribute\s+(.+)$', parts[0])
    if [s.strip() for s in attributes] != ATTRIBUTES:
        raise ValueError('unexpected OpenML raw-endgame attributes')
    index = 0
    for line in parts[1].splitlines():
        if not line.strip() or line.lstrip().startswith('%'):
            continue
        values = next(csv.reader([line]))
        if len(values) != 7 or values[-1].strip() not in ('w', 'b', 'd'):
            raise ValueError('invalid ARFF row or source class')
        if not all(re.fullmatch(r'[0-9]+', value.strip()) for value in values[:6]):
            raise ValueError('source attributes must be explicit unsigned integers')
        numbers = [int(value) for value in values[:6]]
        pieces = []
        occupied = set()
        for color, offset in (('white', 0), ('black', 3)):
            strength, file, rank = numbers[offset:offset + 3]
            if not (0 <= strength < 8 and 0 <= file < 7 and 0 <= rank < 9):
                raise ValueError('source piece attributes out of bounds')
            if (file, rank) in occupied:
                raise ValueError('two source pieces occupy one square')
            occupied.add((file, rank))
            animal = SOURCE_ANIMALS[strength]
            pieces.append({'source_color': color, 'source_strength': strength,
                           'source_file': file, 'source_rank': rank, 'animal': animal})
        yield {'schema': 'jungle-external-position-candidate-v1', 'source': 'openml',
               'source_game_id': '41027', 'candidate_id': f'openml41027-row{index}',
               'provenance': {**provenance, 'row_index': index}, 'pieces': pieces,
               'board_candidate': None, 'source_class': values[-1].strip(),
               'side': None, 'ply': None, 'no_capture': None, 'history': None,
               'role': 'unassigned', 'ready_for_standard_labeling': False,
               'missing_contract': ['dataset-numeric-rank-direction', 'dataset-specific-side-convention',
                                    'target-counters', 'initial-history'],
               'source_rules_differ': ['wolf-dog-strength-order', 'stalemate-is-draw', 'tablebase-no-target-clocks'],
               'source_class_is_standard_teacher_label': False}
        index += 1


def sustech_records(raw, provenance):
    parts = re.split(r'(?m)^Board\s+(\d+):', raw.decode('utf-8-sig'))
    ids = [int(parts[i]) for i in range(1, len(parts), 2)]
    if not ids or ids != list(range(1, len(ids) + 1)):
        raise ValueError('noncontiguous or missing teaching board identifiers')
    for i in range(1, len(parts), 2):
        section = parts[i + 1]
        start = section.find('final Builder builder = new Builder();')
        if start < 0:
            raise ValueError('missing explicit teaching builder')
        description = section[:start].strip()
        code = section[start:]
        matches = list(re.finditer(r'builder\.setPiece\(new (Rat|Cat|Dog|Wolf|Leopard|Tiger|Lion|Elephant)\((\d+),\s*PlayerColor\.(BLUE|RED)\)\);', code))
        sides = re.findall(r'builder\.setNextMovePlayer\(PlayerColor\.(BLUE|RED)\);', code)
        if not matches or len(sides) != 1:
            raise ValueError('missing teaching pieces or explicit side')
        residual = code.replace('final Builder builder = new Builder();', '')
        residual = re.sub(r'builder\.setNextMovePlayer\(PlayerColor\.(BLUE|RED)\);', '', residual)
        residual = residual.replace('return builder.build();', '').replace('--- THE END ---', '')
        residual = re.sub(r'builder\.setPiece\(new (Rat|Cat|Dog|Wolf|Leopard|Tiger|Lion|Elephant)\((\d+),\s*PlayerColor\.(BLUE|RED)\)\);', '', residual)
        if residual.strip():
            raise ValueError('unrecognized teaching statement; refusing partial parse')
        board = [0] * 63
        for match in matches:
            square = int(match[2])
            if not 0 <= square < 63 or board[square]:
                raise ValueError('invalid or multiply occupied teaching square')
            board[square] = TARGET_RANK[match[1].lower()] * (1 if match[3] == 'BLUE' else -1)
        side = 1 if sides[0] == 'BLUE' else -1
        # Only board geometry/inventory is checked; these temporary zero counters
        # never establish or leave this function as a complete external state.
        Position(tuple(board), side=side)
        standard_start = int(parts[i]) == 1 and description == 'Standard starting position' and board == list(initial_position().board) and side == 1
        yield {'schema': 'jungle-external-position-candidate-v1', 'source': 'sustech',
               'source_game_id': 'teaching-board-' + parts[i], 'candidate_id': 'sustech-board-' + parts[i],
               'provenance': {**provenance, 'board_section': int(parts[i])},
               'description': description, 'board_candidate': board, 'side': side,
               'ply': 0 if standard_start else None, 'no_capture': 0 if standard_start else None,
               'history': Game(initial_position()).to_dict() if standard_start else None, 'role': 'unassigned',
               'target_board_geometry_verified': True, 'ready_for_standard_labeling': False,
               'missing_contract': [] if standard_start else ['target-counters', 'initial-history'],
               'exclusion_reason': 'public-standard-opening' if standard_start else 'unknown-history-counters',
               'standard_initial_board': standard_start}


class Acquisition:
    def __init__(self, path):
        self.root = Path(path).resolve()
        raw = (self.root / 'acquisition.json').read_bytes()
        self.sha256 = digest(raw)
        self.state = json.loads(raw)
        if self.state.get('schema') != 'jungle-supplementary-acquisition-v1':
            raise ValueError('unknown acquisition manifest')
        self.resources = self.state['resources']

    def read(self, url):
        entry = self.resources[url]
        path = (self.root / entry['path']).resolve()
        if not path.is_relative_to(self.root) or entry['http_status'] != 200 or not entry['complete']:
            raise ValueError('invalid source binding')
        raw = path.read_bytes()
        if digest(raw) != entry['sha256'] or len(raw) != entry['bytes']:
            raise ValueError('source raw bytes changed: ' + url)
        return raw, {'source_url': url, 'raw_sha256': digest(raw), 'raw_bytes': len(raw),
                     'acquisition_sha256': self.sha256}


def replay_candidates(records):
    graph = GameGroups()
    for record in records:
        if not record.get('full_replay_verified'):
            continue
        game = Game.replay(record['log'])
        for position in game.positions[PUBLIC_PREFIX + 1:]:
            graph.add(record['source_game_id'], family(position))
    membership = {game: group for group, members in graph.components().items() for game in members}
    rows = []
    for record in records:
        if record['status'] not in ELIGIBLE_REPLAY_STATUSES:
            continue
        game = Game.replay(record['log'])
        moves = [move.to_list() for move in game.moves]
        for ply in range(PUBLIC_PREFIX + 1, len(game.positions)):
            position = game.positions[ply]
            if adjudicate(position) is not None:
                continue
            identifier = record['source_game_id'] + '-t' + str(ply)
            provenance = {**record['provenance'], 'source': 'mistboard',
                          'candidate_id': identifier, 'history_origin': 'complete-verified-source-replay'}
            if record.get('terminal_side_normalization') is not None:
                provenance['terminal_side_normalization'] = record['terminal_side_normalization']
            rows.append({'schema': 'jungle-external-replay-candidate-v1', 'role': 'unassigned',
                         'local_group_id': membership[record['source_game_id']],
                         'request': {'id': identifier, 'initial': game.positions[0].to_dict(),
                                     'moves': moves[:ply], 'mode': 'root', 'visits': 64},
                         'position': position.to_dict(), 'position_sha256': position_hash(position),
                         'provenance': provenance,
                         'ready_for_standard_labeling': False,
                         'missing_contract': ['joint-historical-grouping', 'frozen-role-assignment']})
    return rows, graph.report()


def run(acquisition_path, output, *, repository_root, brainking=None, mistboard_only=False):
    started = time.perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    acquired = Acquisition(acquisition_path)
    # Verify all raw bindings once before publishing any parsed rows.
    for url in acquired.resources:
        acquired.read(url)
    records = []
    for study in acquired.state['summaries']['mistboard']['studies']:
        for url in study['chapter_urls']:
            raw, provenance = acquired.read(url)
            provenance['source_game_id'] = 'mistboard-' + '/'.join(url.split('/')[-2:])
            try:
                records.append(mistboard_record(raw, provenance))
            except ValueError as exc:
                records.append({'source': 'mistboard', 'source_game_id': provenance['source_game_id'],
                                'provenance': provenance, 'status': 'parse_error', 'error': str(exc)})
    openml = teaching = []
    if not mistboard_only:
        openml_url = acquired.state['summaries']['openml']['data_url']
        raw, provenance = acquired.read(openml_url)
        openml = list(openml_records(raw, provenance))
        teaching_url = next(url for url in acquired.resources if url.endswith('/board_positions.txt'))
        raw, provenance = acquired.read(teaching_url)
        teaching = list(sustech_records(raw, provenance))
    candidates, grouping = replay_candidates(records)
    files = {}
    outputs = [('mistboard-replays', records), ('mistboard-candidates', candidates)]
    if not mistboard_only:
        outputs.extend([('openml-positions', openml), ('sustech-positions', teaching)])
    for name, rows in outputs:
        entry = immutable_jsonl(output / (name + '.jsonl'), rows)
        files[name] = {**entry, 'path': name + '.jsonl'}
    archive = Path(repository_root) / 'docs/references/archives/retrograde.tgz'
    archive_raw = archive.read_bytes()
    source_manifest = json.loads((Path(repository_root) / 'docs/references/manifest.json').read_text())
    entries = source_manifest['documents']
    archive_entry = next(entry for entry in entries if entry['id'] == 'recovered/retrograde.tgz')
    if digest(archive_raw) != archive_entry['sha256'] or archive_entry['generated_tablebase_included']:
        raise ValueError('Leiden archive differs from frozen source-only manifest')
    with tarfile.open(fileobj=io.BytesIO(archive_raw), mode='r:*') as source:
        members = [{'name': m.name, 'bytes': m.size} for m in source.getmembers()]
    brainking_count = None
    brainking_hash = None
    if brainking is not None:
        candidate_file = Path(brainking) / 'candidate_games.jsonl'
        data = candidate_file.read_bytes()
        brainking_hash = digest(data)
        brainking_count = sum(1 for line in data.splitlines() if line.strip())
    summary = {'schema': 'jungle-supplementary-adaptation-v1',
               'recorded_utc': datetime.now(timezone.utc).isoformat(),
               'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repository_root, text=True).strip(),
               'acquisition_sha256': acquired.sha256, 'verified_raw_resources': len(acquired.resources),
               'source_scope': 'mistboard' if mistboard_only else 'all',
               'mistboard': {'chapters': len(records),
                   'replay_verified': sum(bool(r.get('full_replay_verified')) for r in records),
                   'notation_plies': sum(len(r.get('source_moves', [])) for r in records),
                   'status_counts': dict(Counter(r['status'] for r in records)),
                   'final_field_mismatches': {field: sum(r.get('final_checks', {}).get(field) is False for r in records)
                                              for field in ('board', 'side', 'no_capture', 'move_number')},
                   'post_prefix_nonterminal_candidates': len(candidates), 'public_prefix_plies': PUBLIC_PREFIX,
                   'local_grouping': grouping, 'joint_historical_grouping_complete': False},
               'openml': {'parsed_rows': len(openml), 'source_classes': dict(Counter(r['source_class'] for r in openml)),
                          'complete_target_states': 0, 'source_labels_reused': 0},
               'sustech': {'parsed_boards': len(teaching), 'known_side_boards': len(teaching),
                           'complete_target_states': sum(r['standard_initial_board'] for r in teaching),
                           'statistics_are_teacher_labels': False},
               'leiden': {'archive_sha256': digest(archive_raw), 'members': members,
                          'status': 'reference_source_archive', 'generated_tablebase_included': False},
               'brainking': {'candidate_rows_snapshot': brainking_count, 'snapshot_sha256': brainking_hash,
                            'status': ('not-inspected' if brainking is None else
                                       'no_game_records' if not brainking_count else 'source_contract_unverified'),
                            'collector_or_database_modified': False},
               'files': files, 'teacher_calls': 0, 'training_runs': 0,
               'ready_for_training': False, 'elapsed_seconds': time.perf_counter() - started}
    summary['implementation_sha256'] = {path.name: digest(path.read_bytes()) for path in
        (Path(__file__), Path(repository_root) / 'scripts/adapt_supplementary_data.py')}
    if mistboard_only:
        summary['openml'] = summary['sustech'] = {'status': 'not-reprocessed'}
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if any(r['status'] in ('parse_error', 'illegal_replay') for r in records):
        raise ValueError('source parsing/replay failures retained in report')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--acquisition', default='artifacts/data/jungle-extra-data')
    parser.add_argument('--output', required=True, help='new output directory; existing results are immutable')
    parser.add_argument('--brainking', help='optional read-only snapshot of collector candidate_games.jsonl')
    parser.add_argument('--mistboard-only', action='store_true', help='rebuild only Mistboard outputs; preserve other source artifacts')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    run(root / args.acquisition, root / args.output, repository_root=root,
        brainking=None if args.brainking is None else root / args.brainking, mistboard_only=args.mistboard_only)


if __name__ == '__main__':
    main()
