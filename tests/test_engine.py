"""Tests for win percentages, Stockfish and Maia-3."""

import random
import sys
from pathlib import Path

import chess
import chess.engine
import pytest

from farrook.engine import EngineFailure, MaiaModel, MaiaQuery, StockfishEvaluator, win_percent
from farrook.policy import MaiaPlayer


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (chess.engine.Cp(0), 50.0),
        (chess.engine.Cp(100), 59.10),
        (chess.engine.Cp(-100), 40.90),
        (chess.engine.Cp(5000), 97.54),
        (chess.engine.Mate(3), 100.0),
        (chess.engine.Mate(-3), 0.0),
        (chess.engine.Mate(0), 0.0),
        (chess.engine.MateGiven, 100.0),
    ],
)
def test_win_percent(score: chess.engine.Score, expected: float) -> None:
    assert win_percent(score) == pytest.approx(expected, abs=0.01)


def test_engine_that_never_starts_gives_a_clear_error() -> None:
    broken = StockfishEvaluator(path=Path("/usr/bin/true"), max_restarts=1)
    with pytest.raises(EngineFailure, match="2 times"):
        broken.best_move(chess.Board())
    assert broken.restarts == 2


@pytest.mark.engines
def test_stockfish_finds_mate_and_measures_loss(stockfish: StockfishEvaluator) -> None:
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1")
    mate, quiet = chess.Move.from_uci("a1a8"), chess.Move.from_uci("a1a2")
    with stockfish:
        result = stockfish.evaluate(board, [quiet, mate])
    assert list(result) == [quiet, mate]
    assert result[mate].win_percent == 100.0
    assert result[mate].loss == 0.0
    assert result[quiet].loss > 0.0


@pytest.mark.engines
def test_stockfish_scores_are_from_the_movers_side(stockfish: StockfishEvaluator) -> None:
    # Black is a queen up and to move.
    board = chess.Board("3qk3/8/8/8/8/8/4P3/4K3 b - - 0 1")
    with stockfish:
        result = stockfish.evaluate(board, [chess.Move.from_uci("d8d5")])
    assert result[chess.Move.from_uci("d8d5")].win_percent > 80.0


@pytest.mark.engines
def test_stockfish_is_reproducible_and_survives_a_crash(stockfish: StockfishEvaluator) -> None:
    board = chess.Board()
    moves = list(board.legal_moves)
    with stockfish:
        first = stockfish.evaluate(board, moves)
        assert stockfish.evaluate(board, moves) == first
        assert stockfish._engine is not None
        stockfish._engine.close()
        assert stockfish.evaluate(board, moves) == first
    assert stockfish.restarts == 1


@pytest.mark.engines
def test_tiny_node_budget_still_scores_every_move() -> None:
    # 218 legal moves, the largest number known in chess.
    board = chess.Board("R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1")
    moves = list(board.legal_moves)
    assert len(moves) == 218
    with StockfishEvaluator(nodes=1000) as stockfish:
        assert set(stockfish.evaluate(board, moves)) == set(moves)
        assert stockfish.restarts == 0


@pytest.mark.engines
def test_illegal_candidates_are_rejected(stockfish: StockfishEvaluator) -> None:
    with stockfish, pytest.raises(ValueError, match="e2e5"):
        stockfish.evaluate(chess.Board(), [chess.Move.from_uci("e2e5")])


SPECIAL_POSITIONS = [
    chess.STARTING_FEN,
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
    "1n5k/P7/8/8/8/8/p7/1N5K w - - 0 1",
    "1n5k/P7/8/8/8/8/p7/1N5K b - - 0 1",
]


@pytest.mark.engines
@pytest.mark.parametrize("fen", SPECIAL_POSITIONS)
def test_maia_covers_exactly_the_legal_moves(maia: MaiaModel, fen: str) -> None:
    board = chess.Board(fen)
    policy = maia.probabilities(board, 1500, 1500)
    assert set(policy) == set(board.legal_moves)
    assert sum(policy.values()) == pytest.approx(1.0, abs=1e-4)


@pytest.mark.engines
def test_maia_batch_equals_single_queries(maia: MaiaModel) -> None:
    boards = [chess.Board(fen) for fen in SPECIAL_POSITIONS]
    batch = maia.probabilities_batch([MaiaQuery(b, 1200, 1800) for b in boards])
    for board, policy in zip(boards, batch, strict=True):
        single = maia.probabilities(board, 1200, 1800)
        assert policy == pytest.approx(single, abs=1e-4)


@pytest.mark.engines
def test_maia_uses_ratings_and_history(maia: MaiaModel) -> None:
    board = chess.Board()
    for san in ["e4", "e5", "Nf3", "Nc6", "Bc4", "Nf6", "Ng5"]:
        board.push_san(san)
    base = maia.probabilities(board, 1500, 1500)
    assert maia.probabilities(board, 700, 1500) != base
    assert maia.probabilities(board, 1500, 700) != base
    assert maia.probabilities(chess.Board(board.fen()), 1500, 1500) != base
    assert len(board.move_stack) == 7


@pytest.mark.engines
def test_maia_rejects_bad_input(maia: MaiaModel) -> None:
    with pytest.raises(ValueError, match="outside"):
        maia.probabilities(chess.Board(), 6000, 1500)
    with pytest.raises(ValueError, match="legal moves"):
        maia.probabilities(chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1"), 1500, 1500)


@pytest.mark.engines
def test_maia_matches_the_official_uci_engine(maia: MaiaModel) -> None:
    from farrook.paths import maia_weights_path

    command = [sys.executable, "-m", "maia3.uci", "--model", "maia3-5m", "--temperature", "0"]
    command += ["--checkpoint-path", str(maia_weights_path("maia3-5m").resolve())]
    command += ["--use-uci-history"]
    rng = random.Random(7)
    board = chess.Board()
    with chess.engine.SimpleEngine.popen_uci(command, timeout=60) as official:
        official.configure({"SelfElo": 1300, "OppoElo": 1700})
        for _ in range(40):
            policy = maia.probabilities(board, 1300, 1700)
            lines = official.analyse(board, chess.engine.Limit(nodes=1), multipv=5)
            assert [line["pv"][0] for line in lines] == list(policy)[:5]
            board.push(rng.choices(list(policy), weights=list(policy.values()))[0])
            if board.is_game_over():
                break


@pytest.mark.engines
def test_player_is_reproducible_and_logs_losses(
    maia: MaiaModel, stockfish: StockfishEvaluator
) -> None:
    def decide() -> tuple[chess.Move, list[float | None]]:
        player = MaiaPlayer(maia, elo=1500, oppo_elo=1500, rng=random.Random(3), judge=stockfish)
        decision = player.choose(chess.Board())
        assert decision.move in [c.move for c in decision.candidates]
        return decision.move, [c.loss for c in decision.candidates]

    with stockfish:
        first = decide()
        assert decide() == first
    assert all(loss is not None and loss >= 0 for loss in first[1])
