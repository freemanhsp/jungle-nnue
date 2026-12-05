"""Offline Misty snapshot protocol; project squares retain numeric identity."""
import os
from pathlib import Path
import re
import selectors
import subprocess
import time

from .rules import Position, Move, legal_moves


def fen(position: Position):
    letters = '?RCDWPTLE'
    ranks = []
    for y in range(8, -1, -1):
        row, empty = '', 0
        for piece in position.board[7*y:7*y+7]:
            if not piece:
                empty += 1
                continue
            if empty:
                row += str(empty); empty = 0
            letter = letters[abs(piece)]
            row += letter.lower() if piece > 0 else letter
        if empty:
            row += str(empty)
        ranks.append(row)
    return '/'.join(ranks) + (' b ' if position.side == 1 else ' r ') + str(position.no_capture) + ' ' + str(position.ply//2+1)


def parse_reply(lines, position, limits):
    best = [line for line in lines if line.startswith('bestmove ')]
    infos = [line for line in lines if line.startswith('info ') and ' score cp ' in line]
    if len(best) != 1 or len(infos) != 1 or any('invalid go' in line for line in lines):
        raise ValueError('Misty missing or ambiguous move/score response')
    text = best[0].removeprefix('bestmove ')
    if not re.fullmatch('[a-g][1-9][a-g][1-9]', text):
        raise ValueError('Misty returned no move on a playing project state')
    square = lambda f, r: (int(r)-1)*7 + ord(f)-ord('a')
    move = Move(square(text[0],text[1]), square(text[2],text[3]))
    if move not in legal_moves(position):
        raise ValueError('Misty move is illegal under project rules')
    fields = infos[0].split()
    def integer(key):
        if fields.count(key) != 1:
            raise ValueError('Misty missing or repeated measured field '+key)
        return int(fields[fields.index(key)+1])
    depth, nodes, milliseconds = integer('depth'), integer('nodes'), integer('time')
    score = integer('cp')
    # PVS/LMR can tick twice per ancestor while unwinding an aborted search.
    slack = 2*limits['depth']+1
    if not 1 <= depth <= limits['depth'] or not 0 <= nodes <= limits['nodes']+slack or milliseconds < 0:
        raise ValueError('Misty incomplete iteration or invalid consumption')
    if fields.count('pv') != 1 or fields[-1] != text or fields[-2] != 'pv':
        raise ValueError('Misty root PV does not match returned move')
    return {'move':move.to_list(),'completed_depth':depth,'nodes':nodes,
            'reported_milliseconds':milliseconds,'score_cp':score,'score_perspective':'side_to_move',
            'uci':text,'pv_is_root_move_only':True,'node_cap_overshoot':max(0,nodes-limits['nodes'])}


class Misty:
    def __init__(self, binary, stderr_path):
        self.stderr = Path(stderr_path).open('xb')
        self.process = subprocess.Popen([str(binary)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                        stderr=self.stderr,bufsize=0)
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout,selectors.EVENT_READ)
        self.buffer = b''
        try:
            self.send('uci')
            self.handshake = self.until(lambda line:line=='uciok',5)
            for field in ('id name MistyJungle 0.0.7','info string progress_limit 200',
                          'info string draw_contempt 80','info string classical_skill 1'):
                if field not in self.handshake:
                    raise ValueError('Misty handshake differs: '+field)
            self.send('isready')
            self.until(lambda line:line=='readyok',5)
        except BaseException:
            self.close(); raise

    def send(self, text):
        if chr(10) in text or chr(13) in text:
            raise ValueError('single protocol command required')
        self.process.stdin.write((text+chr(10)).encode());self.process.stdin.flush()

    def until(self, finished, seconds):
        deadline = time.perf_counter()+seconds; lines=[]; count=0; lf=bytes([10])
        while True:
            while lf in self.buffer:
                line,self.buffer = self.buffer.split(lf,1)
                value = line.decode('utf8').strip(); lines.append(value)
                if hasattr(self,'latest'):
                    self.latest['response_lines']=list(lines)
                if finished(value):
                    return lines
            remaining = deadline-time.perf_counter()
            if remaining <= 0 or not self.selector.select(remaining):
                raise TimeoutError('Misty protocol deadline exceeded')
            chunk = os.read(self.process.stdout.fileno(),65536)
            if not chunk:
                raise ValueError('Misty process ended before complete response')
            count += len(chunk)
            if count > 65536:
                raise ValueError('Misty response exceeds protocol bound')
            self.buffer += chunk

    def choose(self, position, limits, deadline=None):
        current = fen(position)
        command = f"go depth {limits['depth']} movetime {limits['movetime']} nodes {limits['nodes']} noise 0 seed 1729"
        started = time.perf_counter()
        self.latest = {'request_fen':current,'request_go':command,'response_lines':[],
                       'reps_supplied':False}
        self.send('position fen '+current)
        self.send(command)
        watchdog = 2+limits['movetime']/1000
        if deadline is not None:
            watchdog = min(watchdog,deadline-time.perf_counter())
        try:
            lines = self.until(lambda line:line.startswith('bestmove '),watchdog)
        except BaseException:
            self.latest['seconds']=time.perf_counter()-started
            raise
        elapsed = time.perf_counter()-started
        self.latest.update(response_lines=lines,seconds=elapsed)
        return {**parse_reply(lines,position,limits),'seconds':elapsed,
                **self.latest}

    def close(self):
        if self.process.poll() is None:
            try:
                self.send('quit');self.process.wait(timeout=.5)
            except (OSError,subprocess.TimeoutExpired):
                self.process.kill();self.process.wait(timeout=2)
        self.selector.close()
        for pipe in (self.process.stdin,self.process.stdout):
            pipe.close()
        self.stderr.close()

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.close()
