"""Maia-3 policy: how likely a human of a given rating is to play each legal move.

The Maia-3 UCI engine does not report probabilities, so the model is called directly.
"""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import chess
import torch
from maia3.dataset import get_historical_tokens, get_legal_moves_mask, tokenize_board
from maia3.model_registry import resolve_model_spec
from maia3.models import MAIA3Model
from maia3.utils import get_all_possible_moves, mirror_move

from farrook.paths import maia_weights_path

MIN_ELO = 0
MAX_ELO = 5000
# Rating bins used in training; see docs/architecture.md.
SUPPORTED_ELO = range(600, 2601)


@dataclass(frozen=True)
class MaiaQuery:
    """A position with its move stack, and the ratings of the mover and the opponent."""

    board: chess.Board
    self_elo: int
    oppo_elo: int


class MaiaModel:
    """A loaded Maia-3 model."""

    def __init__(
        self,
        name: str = "maia3-5m",
        *,
        weights: Path | None = None,
        device: str = "cpu",
    ) -> None:
        self.name = name
        self.device = torch.device(device)
        self._config = SimpleNamespace(**resolve_model_spec(name).config)
        self._moves: list[str] = get_all_possible_moves()
        self._index = {move: i for i, move in enumerate(self._moves)}
        self._model = MAIA3Model(self._config)
        state = torch.load(
            weights or maia_weights_path(name), map_location="cpu", weights_only=True
        )
        state = state.get("model_state_dict", state)
        # Older checkpoints call the attention bias "smolgen". Strict loading rejects any mismatch.
        self._model.load_state_dict({k.replace("smolgen", "gab"): v for k, v in state.items()})
        self._model.to(self.device).eval()

    def probabilities(
        self, board: chess.Board, self_elo: int, oppo_elo: int
    ) -> dict[chess.Move, float]:
        """Return the probability of every legal move, most likely first."""
        return self.probabilities_batch([MaiaQuery(board, self_elo, oppo_elo)])[0]

    def probabilities_batch(self, queries: Sequence[MaiaQuery]) -> list[dict[chess.Move, float]]:
        """Evaluate several positions at once. Every position must have a legal move."""
        if not queries:
            return []
        for query in queries:
            for elo in (query.self_elo, query.oppo_elo):
                if not MIN_ELO <= elo <= MAX_ELO:
                    raise ValueError(f"Rating {elo} is outside {MIN_ELO}-{MAX_ELO}.")
        masks = torch.stack([get_legal_moves_mask(q.board, self._index) for q in queries])
        if not bool(masks.any(dim=1).all()):
            raise ValueError("A position has no legal moves.")
        tokens = torch.stack([self._tokens(q.board) for q in queries]).to(self.device)
        self_elos = torch.tensor([q.self_elo for q in queries], device=self.device)
        oppo_elos = torch.tensor([q.oppo_elo for q in queries], device=self.device)
        with torch.inference_mode():
            logits = self._model(tokens, self_elos, oppo_elos)[0].float().cpu()
        policy = torch.softmax(logits.masked_fill(~masks, float("-inf")), dim=-1)
        return [
            self._to_moves(query.board, row, mask)
            for query, row, mask in zip(queries, policy, masks, strict=True)
        ]

    def _tokens(self, board: chess.Board) -> torch.Tensor:
        """Encode the last positions of the game, oldest first."""
        replay = board.copy(stack=self._config.history - 1)
        history = deque([tokenize_board(replay)])
        while replay.move_stack:
            replay.pop()
            history.appendleft(tokenize_board(replay))
        tokens: torch.Tensor = get_historical_tokens(history, self._config, 0.0, 0.0, 0.0, 0.0)
        return tokens

    def _to_moves(
        self, board: chess.Board, policy: torch.Tensor, mask: torch.Tensor
    ) -> dict[chess.Move, float]:
        """Map model outputs back to moves; the model always sees White to move."""
        result: dict[chess.Move, float] = {}
        for index in mask.nonzero().flatten().tolist():
            uci = self._moves[index]
            if board.turn == chess.BLACK:
                uci = mirror_move(uci)
            result[chess.Move.from_uci(uci)] = float(policy[index])
        return dict(sorted(result.items(), key=lambda item: item[1], reverse=True))
