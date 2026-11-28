import asyncio
import json
import os

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

app = FastAPI()

static_dir = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=static_dir), name="static")

ENGINE = os.path.join(os.path.dirname(__file__), "..", "play")

# Piece symbol lookup: piece_id → character used by the engine protocol
PIECE_SYMBOL = "RrCcWwDdPpTtLlEe"

# File labels (col index → letter) and rank labels (row index → digit)
FILE_LABELS = "abcdefg"
RANK_LABELS = "987654321"


def translate_web_to_engine(data: dict) -> dict:
    """Translate web client message to engine protocol command."""
    action = data.get("action")

    if action == "move":
        piece_id = data["piece"]
        to_row, to_col = data["to"]
        symbol = PIECE_SYMBOL[piece_id]
        file_ch = FILE_LABELS[to_col]
        rank_ch = RANK_LABELS[to_row]
        return {"cmd": "move", "move": f"{symbol}{file_ch}{rank_ch}"}

    if action == "undo":
        return {"cmd": "undo"}

    if action == "reset":
        return {"cmd": "init"}

    return {"cmd": "state"}


async def engine_cmd(proc: asyncio.subprocess.Process, cmd: dict) -> dict:
    """Send a JSON command to the engine and read the JSON response."""
    line = json.dumps(cmd) + "\n"
    proc.stdin.write(line.encode())
    await proc.stdin.drain()
    resp_line = await proc.stdout.readline()
    if not resp_line:
        return {"type": "error", "message": "Engine process terminated"}
    return json.loads(resp_line)


@app.get("/")
async def index():
    return FileResponse(os.path.join(static_dir, "index.html"))


@app.websocket("/ws/{game_id}")
async def websocket_endpoint(websocket: WebSocket, game_id: str):
    await websocket.accept()

    proc = await asyncio.create_subprocess_exec(
        ENGINE, "--json",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )

    try:
        # Send initial state
        state = await engine_cmd(proc, {"cmd": "init"})
        await websocket.send_json(state)

        while True:
            data = await websocket.receive_json()
            cmd = translate_web_to_engine(data)
            resp = await engine_cmd(proc, cmd)
            await websocket.send_json(resp)

    except WebSocketDisconnect:
        pass
    finally:
        proc.kill()
        await proc.wait()
