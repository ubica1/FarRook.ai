"""Style features: how attacking or how positional a move is.

Every feature is a change caused by the move, seen from the mover's side. Scales and weights are
kept in ``configs/style.toml``.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import chess

ATTACKING = ("king_pressure", "check", "sacrifice", "open_lines", "activity", "keeps_queens")
POSITIONAL = ("pawn_structure", "king_safety", "outposts", "space", "restriction", "trades")
FEATURES = ATTACKING + POSITIONAL

VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,
}
_PRESSURE = {chess.PAWN: 1, chess.KNIGHT: 2, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 5}
_CLIP = 3.0


@dataclass(frozen=True)
class _Side:
    """Static features of one side in one position."""

    pressure: int
    mobility: int
    open_lines: int
    pawns: int
    shield: int
    outposts: int
    space: int


def _side(board: chess.Board, us: chess.Color) -> _Side:
    them = not us
    own = board.occupied_co[us]
    own_pawns = board.pawns & own
    their_pawns = board.pawns & board.occupied_co[them]
    king, target = board.king(us), board.king(them)
    zone = chess.BB_KING_ATTACKS[target] | chess.BB_SQUARES[target] if target is not None else 0
    pressure = mobility = outposts = 0
    for square in chess.scan_forward(own & ~board.kings):
        piece = board.piece_type_at(square)
        assert piece is not None
        attacks = board.attacks_mask(square)
        pressure += _PRESSURE[piece] * chess.popcount(attacks & zone)
        if piece != chess.PAWN:
            mobility += chess.popcount(attacks & ~own)
        if piece in (chess.KNIGHT, chess.BISHOP) and _is_outpost(
            square, us, own_pawns, their_pawns
        ):
            outposts += 1
    pawn_attacks = _pawn_attacks(own_pawns, us)
    far_half = (
        chess.BB_RANK_5 | chess.BB_RANK_6 | chess.BB_RANK_7
        if us == chess.WHITE
        else chess.BB_RANK_4 | chess.BB_RANK_3 | chess.BB_RANK_2
    )
    lines = 0
    if target is not None and board.occupied_co[us] & (board.rooks | board.queens):
        for file in _near_files(target):
            if not own_pawns & chess.BB_FILES[file]:
                lines += 1 if their_pawns & chess.BB_FILES[file] else 2
    shield = 0
    if king is not None:
        front = chess.BB_KING_ATTACKS[king]
        front |= front << 8 if us == chess.WHITE else front >> 8
        shield = chess.popcount(front & own_pawns & chess.BB_ALL)
    return _Side(
        pressure=pressure,
        mobility=mobility,
        open_lines=lines,
        pawns=_pawn_score(own_pawns, their_pawns, us),
        shield=shield,
        outposts=outposts,
        space=chess.popcount(pawn_attacks & far_half),
    )


def _near_files(square: chess.Square) -> range:
    file = chess.square_file(square)
    return range(max(0, file - 1), min(7, file + 1) + 1)


def _pawn_attacks(pawns: chess.Bitboard, color: chess.Color) -> chess.Bitboard:
    if color == chess.WHITE:
        return ((pawns << 7) & ~chess.BB_FILE_H | (pawns << 9) & ~chess.BB_FILE_A) & chess.BB_ALL
    return (pawns >> 7) & ~chess.BB_FILE_A | (pawns >> 9) & ~chess.BB_FILE_H


def _ahead(square: chess.Square, color: chess.Color) -> chess.Bitboard:
    """All ranks in front of a square."""
    rank = chess.square_rank(square)
    if color == chess.WHITE:
        return chess.BB_ALL & ~((1 << 8 * (rank + 1)) - 1)
    return (1 << 8 * rank) - 1


def _side_files(square: chess.Square) -> chess.Bitboard:
    file = chess.square_file(square)
    mask = chess.BB_EMPTY
    for near in (file - 1, file + 1):
        if 0 <= near <= 7:
            mask |= chess.BB_FILES[near]
    return mask


def _is_outpost(
    square: chess.Square,
    color: chess.Color,
    own_pawns: chess.Bitboard,
    their_pawns: chess.Bitboard,
) -> bool:
    """A protected square on ranks 4-6 that no enemy pawn can ever attack."""
    rank = chess.square_rank(square)
    relative = rank if color == chess.WHITE else 7 - rank
    return (
        3 <= relative <= 5
        and bool(_pawn_attacks(own_pawns, color) & chess.BB_SQUARES[square])
        and not their_pawns & _side_files(square) & _ahead(square, color)
    )


def _pawn_score(own: chess.Bitboard, their: chess.Bitboard, color: chess.Color) -> int:
    """Passed pawns minus isolated and doubled ones."""
    score = 0
    for square in chess.scan_forward(own):
        file = chess.BB_FILES[chess.square_file(square)]
        sides = _side_files(square)
        ahead = _ahead(square, color)
        score += not their & (file | sides) & ahead
        score -= not own & sides
        score -= bool(own & file & ahead)
    return score


def exchange_gain(board: chess.Board, square: chess.Square) -> int:
    """Material the side to move can win by capturing on ``square`` (static exchange)."""
    victim = board.piece_type_at(square)
    if victim is None or board.color_at(square) == board.turn:
        return 0
    captures = [chess.Move(origin, square) for origin in board.attackers(board.turn, square)]
    captures.sort(key=lambda move: VALUES[board.piece_type_at(move.from_square) or chess.KING])
    for move in captures:
        if (
            chess.square_rank(square) in (0, 7)
            and board.piece_type_at(move.from_square) == chess.PAWN
        ):
            move.promotion = chess.QUEEN
        if not board.is_legal(move):
            continue
        board.push(move)
        gain = VALUES[victim] - exchange_gain(board, square)
        board.pop()
        return max(0, gain)
    return 0


def _material(board: chess.Board, us: chess.Color) -> int:
    return sum(
        value * (len(board.pieces(piece, us)) - len(board.pieces(piece, not us)))
        for piece, value in VALUES.items()
        if piece != chess.KING
    )


def _offers_queen_trade(board: chess.Board, us: chess.Color) -> bool:
    """Whether the queens attack each other."""
    own = board.queens & board.occupied_co[us]
    return any(
        board.attacks_mask(square) & own
        for square in chess.scan_forward(board.queens & board.occupied_co[not us])
    )


def move_features(
    board: chess.Board, moves: Iterable[chess.Move]
) -> dict[chess.Move, dict[str, float]]:
    """Compute raw features for several legal moves of one position."""
    us = board.turn
    board = board.copy(stack=False)
    own_before, their_before = _side(board, us), _side(board, not us)
    balance = _material(board, us)
    trade_before = _offers_queen_trade(board, us)
    result = {}
    for move in moves:
        captured = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
        if board.is_castling(move):
            captured = None
        taken = VALUES[captured] if captured else 0
        mover = board.piece_type_at(move.from_square)
        castles = board.is_castling(move)
        board.push(move)
        own, their = _side(board, us), _side(board, not us)
        given = exchange_gain(board, move.to_square)
        queen_trade = (captured == chess.QUEEN and mover == chess.QUEEN) or (
            not trade_before and _offers_queen_trade(board, us)
        )
        even_trade = taken > 0 and abs(taken - given) <= 1 and given > 0
        result[move] = {
            "king_pressure": float(own.pressure - own_before.pressure),
            "check": float(board.is_check()),
            "sacrifice": float(max(0, given - taken - 1)),
            "open_lines": float(own.open_lines - own_before.open_lines),
            "activity": float(own.mobility - own_before.mobility),
            "keeps_queens": -float(queen_trade),
            "pawn_structure": float(
                own.pawns - own_before.pawns - their.pawns + their_before.pawns
            ),
            "king_safety": float(
                own.shield - own_before.shield - (their.pressure - their_before.pressure) / 3
            )
            + 2.0 * castles,
            "outposts": float(own.outposts - own_before.outposts),
            "space": float(own.space - own_before.space),
            "restriction": float(their_before.mobility - their.mobility),
            "trades": (1.0 if balance > 0 else 0.5) * even_trade,
        }
        board.pop()
    return result


@dataclass(frozen=True)
class StyleModel:
    """Weights and scales that turn raw features into one score."""

    weights: Mapping[str, float]
    scales: Mapping[str, float]

    def __post_init__(self) -> None:
        for name, table in (("weights", self.weights), ("scales", self.scales)):
            if set(table) != set(FEATURES):
                raise ValueError(f"Style {name} must cover exactly: {', '.join(FEATURES)}")
        if min(self.scales.values()) <= 0:
            raise ValueError("Style scales must be positive.")

    def axis(self, raw: Mapping[str, float], names: Iterable[str]) -> float:
        """Weighted sum of normalised features; each is limited to three scales."""
        return sum(
            self.weights[n] * max(-_CLIP, min(_CLIP, raw[n] / self.scales[n])) for n in names
        )

    def score(self, raw: Mapping[str, float], style: float) -> float:
        """Blend the axes: +1 is fully attacking, -1 fully positional, 0 is neutral."""
        if style >= 0:
            return style * self.axis(raw, ATTACKING)
        return -style * self.axis(raw, POSITIONAL)
