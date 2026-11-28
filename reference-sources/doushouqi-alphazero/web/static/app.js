const ROWS = 9, COLS = 7;
const CELL = 70;
const PAD = 30; // padding around the board
const NONE = 16;

const TERRAIN = [
  [0,0,3,5,3,0,0],
  [0,0,0,3,0,0,0],
  [0,0,0,0,0,0,0],
  [0,1,1,0,1,1,0],
  [0,1,1,0,1,1,0],
  [0,1,1,0,1,1,0],
  [0,0,0,0,0,0,0],
  [0,0,0,2,0,0,0],
  [0,0,2,4,2,0,0],
];

// terrain types: 0=floor, 1=water, 2=white_trap, 3=black_trap, 4=white_den, 5=black_den

const PIECE_CHINESE = {
  0: '鼠', 1: '鼠', 2: '猫', 3: '猫', 4: '狼', 5: '狼',
  6: '狗', 7: '狗', 8: '豹', 9: '豹', 10: '虎', 11: '虎',
  12: '狮', 13: '狮', 14: '象', 15: '象',
};

const PIECE_RANK = {
  0: '1', 1: '1', 2: '2', 3: '2', 4: '3', 5: '3',
  6: '4', 7: '4', 8: '5', 9: '5', 10: '6', 11: '6',
  12: '7', 13: '7', 14: '8', 15: '8',
};

const RANK_LABELS = ['9','8','7','6','5','4','3','2','1'];
const FILE_LABELS = ['a','b','c','d','e','f','g'];

const TERRAIN_COLORS = {
  0: '#c4a36e',  // floor
  1: '#4a7fb5',  // water
  2: '#b85450',  // white trap
  3: '#b85450',  // black trap
  4: '#444',     // white den
  5: '#444',     // black den
};

const canvas = document.getElementById('board');
const ctx = canvas.getContext('2d');
canvas.width = COLS * CELL + PAD * 2;
canvas.height = ROWS * CELL + PAD * 2;

let state = null;
let selected = null;  // {piece, row, col}
let legalTargets = []; // [[row, col], ...]

// WebSocket
const gameId = 'default';
const wsProtocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
const ws = new WebSocket(`${wsProtocol}//${location.host}/ws/${gameId}`);

// Helper: convert flat location index (0-62) to [row, col]
function locToRC(loc) {
  return [Math.floor(loc / COLS), loc % COLS];
}

// Helper: convert [row, col] to flat location index
function rcToLoc(row, col) {
  return row * COLS + col;
}

// Helper: read board at [row, col] from flat array
function boardAt(row, col) {
  return state.board[row * COLS + col];
}

ws.onmessage = (event) => {
  const data = JSON.parse(event.data);
  if (data.type === 'error') {
    console.error(data.message);
    return;
  }
  state = data;
  selected = null;
  legalTargets = [];
  draw();
  updateInfo();
};

ws.onclose = () => {
  document.getElementById('status-msg').textContent = '(disconnected)';
};

// Controls
document.getElementById('undo-btn').addEventListener('click', () => {
  ws.send(JSON.stringify({ action: 'undo' }));
});

document.getElementById('reset-btn').addEventListener('click', () => {
  ws.send(JSON.stringify({ action: 'reset' }));
});

// Board click
canvas.addEventListener('click', (e) => {
  if (!state || state.is_terminal) return;

  const rect = canvas.getBoundingClientRect();
  const x = e.clientX - rect.left - PAD;
  const y = e.clientY - rect.top - PAD;
  const col = Math.floor(x / CELL);
  const row = Math.floor(y / CELL);

  if (row < 0 || row >= ROWS || col < 0 || col >= COLS) return;

  if (selected) {
    // Check if clicking a legal target
    const isTarget = legalTargets.some(t => t[0] === row && t[1] === col);
    if (isTarget) {
      ws.send(JSON.stringify({
        action: 'move',
        piece: selected.piece,
        from: [selected.row, selected.col],
        to: [row, col],
      }));
      return;
    }

    // Deselect if clicking same piece
    if (row === selected.row && col === selected.col) {
      selected = null;
      legalTargets = [];
      draw();
      return;
    }
  }

  // Try to select a piece
  const piece = boardAt(row, col);
  const loc = rcToLoc(row, col);
  if (piece !== NONE && (piece & 1) === state.turn) {
    selected = { piece, row, col };
    legalTargets = state.legal_moves
      .filter(m => m.piece === piece && m.from === loc)
      .map(m => locToRC(m.to));
    draw();
  } else {
    selected = null;
    legalTargets = [];
    draw();
  }
});

function draw() {
  if (!state) return;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Background
  ctx.fillStyle = '#2a2a3e';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // Draw coordinates
  ctx.fillStyle = '#666';
  ctx.font = '12px monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';

  for (let c = 0; c < COLS; c++) {
    const x = PAD + c * CELL + CELL / 2;
    ctx.fillText(FILE_LABELS[c], x, PAD / 2);
    ctx.fillText(FILE_LABELS[c], x, PAD + ROWS * CELL + PAD / 2);
  }
  for (let r = 0; r < ROWS; r++) {
    const y = PAD + r * CELL + CELL / 2;
    ctx.fillText(RANK_LABELS[r], PAD / 2, y);
    ctx.fillText(RANK_LABELS[r], PAD + COLS * CELL + PAD / 2, y);
  }

  // Draw terrain
  for (let r = 0; r < ROWS; r++) {
    for (let c = 0; c < COLS; c++) {
      const x = PAD + c * CELL;
      const y = PAD + r * CELL;
      const terrain = TERRAIN[r][c];

      ctx.fillStyle = TERRAIN_COLORS[terrain];
      ctx.fillRect(x, y, CELL, CELL);

      // Grid line
      ctx.strokeStyle = '#5a5a6e';
      ctx.lineWidth = 0.5;
      ctx.strokeRect(x, y, CELL, CELL);

      // Den marker
      if (terrain === 4 || terrain === 5) {
        ctx.fillStyle = 'rgba(255,255,255,0.15)';
        ctx.font = '28px serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('穴', x + CELL/2, y + CELL/2);
      }

      // Trap marker
      if (terrain === 2 || terrain === 3) {
        ctx.fillStyle = 'rgba(255,255,255,0.15)';
        ctx.font = '20px serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('陷', x + CELL/2, y + CELL/2);
      }

      // Water wave
      if (terrain === 1) {
        ctx.fillStyle = 'rgba(255,255,255,0.1)';
        ctx.font = '28px serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('〰', x + CELL/2, y + CELL/2);
      }
    }
  }

  // Highlight selected piece
  if (selected) {
    const x = PAD + selected.col * CELL;
    const y = PAD + selected.row * CELL;
    ctx.fillStyle = 'rgba(240, 208, 96, 0.35)';
    ctx.fillRect(x, y, CELL, CELL);
    ctx.strokeStyle = '#f0d060';
    ctx.lineWidth = 3;
    ctx.strokeRect(x + 1.5, y + 1.5, CELL - 3, CELL - 3);
  }

  // Highlight legal targets
  for (const [tr, tc] of legalTargets) {
    const x = PAD + tc * CELL + CELL / 2;
    const y = PAD + tr * CELL + CELL / 2;

    const targetPiece = boardAt(tr, tc);
    if (targetPiece !== NONE) {
      // Capture target — red highlight
      ctx.fillStyle = 'rgba(220, 60, 60, 0.35)';
      ctx.fillRect(PAD + tc * CELL, PAD + tr * CELL, CELL, CELL);
    } else {
      // Empty target — green dot
      ctx.fillStyle = 'rgba(100, 200, 100, 0.5)';
      ctx.beginPath();
      ctx.arc(x, y, 10, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Draw pieces
  for (let r = 0; r < ROWS; r++) {
    for (let c = 0; c < COLS; c++) {
      const piece = boardAt(r, c);
      if (piece === NONE) continue;

      const x = PAD + c * CELL + CELL / 2;
      const y = PAD + r * CELL + CELL / 2;
      const isWhite = (piece & 1) === 0;
      const radius = CELL * 0.38;

      // Piece circle
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fillStyle = isWhite ? '#c62828' : '#1565c0';
      ctx.fill();
      ctx.strokeStyle = isWhite ? '#ff5252' : '#42a5f5';
      ctx.lineWidth = 2;
      ctx.stroke();

      // Chinese character
      ctx.fillStyle = '#fff';
      ctx.font = 'bold 24px serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(PIECE_CHINESE[piece], x, y - 2);

      // Small rank number
      ctx.fillStyle = 'rgba(255,255,255,0.5)';
      ctx.font = '10px monospace';
      ctx.fillText(PIECE_RANK[piece], x, y + 16);
    }
  }
}

function updateInfo() {
  if (!state) return;

  const turnEl = document.getElementById('turn-indicator');
  const moveEl = document.getElementById('move-count');
  const statusEl = document.getElementById('status-msg');
  const capWhiteEl = document.getElementById('captured-white');
  const capBlackEl = document.getElementById('captured-black');

  if (state.turn === 0) {
    turnEl.innerHTML = '<span style="color:#ff5252">● WHITE</span> to move';
  } else {
    turnEl.innerHTML = '<span style="color:#42a5f5">● BLACK</span> to move';
  }

  moveEl.textContent = `Move ${state.move_count}`;

  if (state.is_won) {
    const w = state.winner === 0 ? 'WHITE' : 'BLACK';
    const color = state.winner === 0 ? '#ff5252' : '#42a5f5';
    statusEl.innerHTML = `<span style="color:${color}">${w} WINS!</span>`;
  } else if (state.is_draw) {
    statusEl.textContent = 'DRAW!';
  } else {
    statusEl.textContent = '';
  }

  // Captured pieces
  const whiteCaptured = state.captured.filter(p => (p & 1) === 0).map(p => PIECE_CHINESE[p]);
  const blackCaptured = state.captured.filter(p => (p & 1) === 1).map(p => PIECE_CHINESE[p]);
  capWhiteEl.textContent = whiteCaptured.join(' ') || '—';
  capBlackEl.textContent = blackCaptured.join(' ') || '—';
}
