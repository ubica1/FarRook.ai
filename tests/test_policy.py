"""Tests for the move-choice formula, settings, style features and calibration."""

import math
import random
import warnings

import chess
import pytest
from pydantic import ValidationError

from farrook.engine import MaiaModel, StockfishEvaluator
from farrook.policy import (
    AccuracyWarning,
    AgentSettings,
    Calibration,
    build_player,
    load_preset,
    load_style_model,
    move_weights,
    pick,
    resolve_beta,
)
from farrook.policy import calibration as calibration_module
from farrook.policy.style import FEATURES, StyleModel, exchange_gain, move_features

A, B, C = (chess.Move.from_uci(m) for m in ("e2e4", "d2d4", "a2a3"))
P = {A: 0.6, B: 0.3, C: 0.1}


def test_neutral_settings_keep_maia_probabilities() -> None:
    assert move_weights(P) == pytest.approx(P)
    losses = {A: 20.0, B: 0.0, C: 5.0}
    assert move_weights(P, losses=losses) == pytest.approx(P)


def test_weights_follow_the_formula() -> None:
    losses = {A: 10.0, B: 0.0, C: 2.0}
    styles = {A: 0.0, B: 1.0, C: -1.0}
    found = move_weights(
        P, losses=losses, styles=styles, beta=0.1, style_lambda=0.5, temperature=2.0
    )
    raw = {m: P[m] ** 0.5 * math.exp(0.5 * styles[m] - 0.1 * losses[m]) for m in P}
    total = sum(raw.values())
    assert found == pytest.approx({m: w / total for m, w in raw.items()})


def test_moves_above_max_loss_are_dropped() -> None:
    found = move_weights(P, losses={A: 40.0, B: 1.0, C: 0.0}, max_loss=30)
    assert found == pytest.approx({A: 0.0, B: 0.75, C: 0.25})


def test_least_bad_move_is_played_when_all_exceed_max_loss() -> None:
    found = move_weights(P, losses={A: 40.0, B: 31.0, C: 35.0}, max_loss=30)
    assert found == {A: 0.0, B: 1.0, C: 0.0}


def test_extreme_values_do_not_overflow() -> None:
    found = move_weights({A: 1e-30, B: 1.0}, losses={A: 0.0, B: 100.0}, beta=50.0, temperature=0.05)
    assert sum(found.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("wrong", [{"beta": 1.0}, {"max_loss": 10.0}, {"style_lambda": 1.0}])
def test_missing_inputs_are_reported(wrong: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="needed"):
        move_weights(P, **wrong)  # type: ignore[arg-type]


def test_pick_follows_weights_and_seed() -> None:
    rng = random.Random(1)
    picks = [pick(P, rng) for _ in range(5000)]
    assert picks.count(A) / 5000 == pytest.approx(0.6, abs=0.03)
    assert [pick(P, random.Random(9)) for _ in range(3)] == [pick(P, random.Random(9))] * 3


@pytest.mark.parametrize(
    "wrong", [{"elo": -1}, {"style": 2}, {"accuracy": 101}, {"max_loss": 0}, {"unknown": 1}]
)
def test_invalid_settings_are_rejected(wrong: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        AgentSettings(**wrong)  # type: ignore[arg-type,unused-ignore]


def test_presets() -> None:
    assert load_preset("human") == AgentSettings()
    assert load_preset("attacker", elo=1800).style > 0
    assert load_preset("positional").style < 0
    assert load_preset("max_strength").engine == "stockfish"
    with pytest.raises(ValueError, match="Unknown preset"):
        load_preset("wizard")


def features(fen: str, move: str) -> dict[str, float]:
    parsed = chess.Move.from_uci(move)
    board = chess.Board(fen)
    result = move_features(board, [parsed])[parsed]
    assert board.fen() == chess.Board(fen).fen()
    assert set(result) == set(FEATURES)
    return result


def test_attacking_features() -> None:
    greek_gift = "r1bq1rk1/pppn1ppp/4pn2/3p4/1b1P4/2NBPN2/PPP2PPP/R1BQK2R w KQ - 0 1"
    sacrifice = features(greek_gift, "d3h7")
    assert sacrifice["check"] == 1
    assert sacrifice["sacrifice"] == 1
    assert features(greek_gift, "e1g1")["sacrifice"] == 0
    # A queen trade counts against the attacker.
    assert features("3qk3/8/8/8/8/8/8/3QK3 w - - 0 1", "d1d8")["keeps_queens"] == -1


def test_positional_features() -> None:
    assert features("4k3/8/8/8/8/8/4PPPP/4K2R w K - 0 1", "e1g1")["king_safety"] > 0
    # The knight lands on a protected square that no black pawn can attack.
    assert features("4k3/pp4pp/8/8/2P5/2N5/8/4K3 w - - 0 1", "c3d5")["outposts"] == 1
    assert features("4k3/pp2p1pp/8/8/2P5/2N5/8/4K3 w - - 0 1", "c3d5")["outposts"] == 0


@pytest.mark.parametrize("seed", range(3))
def test_features_are_symmetric_for_both_colours(seed: int) -> None:
    rng = random.Random(seed)
    board = chess.Board()
    for _ in range(40):
        moves = list(board.legal_moves)
        if not moves:
            break
        mirrored = {
            chess.Move(
                chess.square_mirror(m.from_square), chess.square_mirror(m.to_square), m.promotion
            ): f
            for m, f in move_features(board.mirror(), board.mirror().legal_moves).items()
        }
        assert move_features(board, moves) == mirrored
        board.push(rng.choice(moves))


@pytest.mark.parametrize(
    ("fen", "square", "gain"),
    [
        ("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", chess.D5, 1),
        ("4k3/8/4p3/3p4/4P3/8/8/4K3 w - - 0 1", chess.D5, 0),
        ("4k3/8/4p3/3n4/4P3/8/8/4K3 w - - 0 1", chess.D5, 2),
        ("4k3/8/4p3/3p4/8/8/3Q4/4K3 w - - 0 1", chess.D5, 0),
        ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", chess.D5, 0),
    ],
)
def test_static_exchange(fen: str, square: chess.Square, gain: int) -> None:
    assert exchange_gain(chess.Board(fen), square) == gain


def test_style_model_checks_its_tables() -> None:
    model = load_style_model()
    zero = dict.fromkeys(FEATURES, 0.0)
    assert model.score({**zero, "check": 1.0}, 1.0) > 0
    assert model.score({**zero, "check": 1.0}, -1.0) == 0
    assert model.score({**zero, "outposts": 1.0}, -1.0) > 0
    with pytest.raises(ValueError, match="cover exactly"):
        StyleModel(weights={"check": 1.0}, scales=model.scales)


TABLE = Calibration(
    elos=(1000, 2000),
    betas=(0.0, 0.1, 0.5),
    accuracy=((60, 80, 90), (80, 90, 96)),
    human_elos=(1000, 2000),
    human_high=(85, 92),
)


def test_calibration_inverts_the_table() -> None:
    assert TABLE.reachable(1500) == (70, 93)
    assert TABLE.beta_for(1000, 80) == pytest.approx(0.1)
    assert TABLE.beta_for(1500, 77.5) == pytest.approx(0.05)
    assert TABLE.beta_for(1000, 10) == 0.0
    assert TABLE.beta_for(1000, 99) == 0.5


@pytest.mark.parametrize(
    ("accuracy", "message"), [(50, "below the natural"), (99, "out of reach"), (88, "look human")]
)
def test_unusual_accuracy_gives_a_warning(
    monkeypatch: pytest.MonkeyPatch, accuracy: float, message: str
) -> None:
    monkeypatch.setattr(calibration_module.Calibration, "load", lambda _: TABLE)
    with pytest.warns(AccuracyWarning, match=message):
        resolve_beta(AgentSettings(elo=1000, accuracy=accuracy), "any")


def test_normal_accuracy_gives_no_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(calibration_module.Calibration, "load", lambda _: TABLE)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert resolve_beta(AgentSettings(elo=1000, accuracy=70), "any") == pytest.approx(0.05)
        assert resolve_beta(AgentSettings(), "any") == 0.0


@pytest.mark.engines
def test_player_logs_every_number_and_is_reproducible(
    maia: MaiaModel, stockfish: StockfishEvaluator
) -> None:
    settings = load_preset("attacker")

    def decide() -> list[tuple[object, ...]]:
        player = build_player(
            settings, model=maia, judge=stockfish, oppo_elo=1500, rng=random.Random(3)
        )
        decision = player.choose(chess.Board())
        assert decision.move in [c.move for c in decision.candidates]
        assert sum(c.weight for c in decision.candidates) == pytest.approx(1.0)
        return [(c.move, c.probability, c.loss, c.style, c.weight) for c in decision.candidates]

    with stockfish:
        first = decide()
        assert decide() == first
    assert all(None not in row for row in first)


@pytest.mark.engines
def test_max_strength_finds_mate(maia: MaiaModel, stockfish: StockfishEvaluator) -> None:
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1")
    with stockfish:
        player = build_player(
            load_preset("max_strength"),
            model=maia,
            judge=stockfish,
            oppo_elo=1500,
            rng=random.Random(0),
        )
        assert player.choose(board).move.uci() == "a1a8"


@pytest.mark.engines
def test_accuracy_without_stockfish_is_an_error(maia: MaiaModel) -> None:
    with pytest.raises(ValueError, match="need Stockfish"):
        build_player(AgentSettings(), model=maia, judge=None, oppo_elo=1500, rng=random.Random(0))
