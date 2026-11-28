"""Reusable grouping for games sharing board/reflection observations."""
from __future__ import annotations
from collections import Counter
import hashlib

class GameGroups:
    """Connect games sharing any board/reflection family, conservatively."""

    def __init__(self):
        self.parent: dict[str, str] = {}
        self.sizes: dict[str, int] = {}
        self.board_owner: dict[str, str] = {}
        self.game_rows: Counter = Counter()
        self.board_rows: Counter = Counter()
        self.shared_board_links = 0

    def _find(self, game: str) -> str:
        root = game
        while self.parent[root] != root:
            root = self.parent[root]
        while game != root:
            parent = self.parent[game]
            self.parent[game] = root
            game = parent
        return root

    def add(self, game: str, board: str) -> None:
        if game not in self.parent:
            self.parent[game] = game
            self.sizes[game] = 1
        if board in self.board_owner:
            other = self.board_owner[board]
            if other != game:
                self.shared_board_links += 1
            first, second = self._find(game), self._find(other)
            if first != second:
                if self.sizes[first] < self.sizes[second]:
                    first, second = second, first
                self.parent[second] = first
                self.sizes[first] += self.sizes.pop(second)
        else:
            self.board_owner[board] = game
        self.game_rows[game] += 1
        self.board_rows[board] += 1

    def components(self) -> dict[str, tuple[str, ...]]:
        """Canonical membership, stable independently of union order."""
        components: dict[str, list[str]] = {}
        for game in self.game_rows:
            components.setdefault(self._find(game), []).append(game)
        return {min(games): tuple(sorted(games)) for games in components.values()}

    def split_assignments(self, seed: int, train_fraction: float) -> dict[str, tuple[str, str]]:
        """Stable by component membership, independent of union/insertion order."""
        if type(seed) is not int or not 0 < train_fraction < 1:
            raise ValueError("invalid split seed or train fraction")
        components = self.components()
        if len(components) < 2:
            raise ValueError("at least two independent components are needed for train/dev")
        ordered = sorted(components, key=lambda group: hashlib.sha256(f"{seed}:{group}".encode()).digest())
        train_count = max(1, min(len(ordered) - 1, int(len(ordered) * train_fraction)))
        training = set(ordered[:train_count])
        return {game: (group, "train" if group in training else "dev")
                for group, games in components.items() for game in games}

    def report(self) -> dict:
        rows: Counter = Counter()
        games: Counter = Counter()
        for game, count in self.game_rows.items():
            root = self._find(game)
            rows[root] += count
            games[root] += 1
        total = sum(rows.values())
        return {
            "unique_games": len(self.game_rows), "board_reflection_families": len(self.board_rows),
            "repeated_board_family_rows": sum(c - 1 for c in self.board_rows.values()),
            "cross_game_board_links": self.shared_board_links,
            "connected_components": len(rows),
            "largest_component_rows": max(rows.values(), default=0),
            "largest_component_fraction": max(rows.values(), default=0) / total if total else 0,
            "largest_component_games": max(games.values(), default=0),
            "top_component_row_counts": sorted(rows.values(), reverse=True)[:10],
            "scope": "sample only; board-only grouping includes x-reflection and ignores history/context, conservatively",
        }
