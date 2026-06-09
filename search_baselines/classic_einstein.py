from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


BOARD_SIZE = 5
PIECE_NUMBERS = (1, 2, 3, 4, 5, 6)
TOP_LEFT_PLAYER = "player_1"
BOTTOM_RIGHT_PLAYER = "player_2"
PLAYERS = (TOP_LEFT_PLAYER, BOTTOM_RIGHT_PLAYER)

SETUP_CELLS = {
    TOP_LEFT_PLAYER: ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 0)),
    BOTTOM_RIGHT_PLAYER: ((4, 4), (4, 3), (4, 2), (3, 4), (3, 3), (2, 4)),
}

MOVE_DIRECTIONS = {
    TOP_LEFT_PLAYER: ((0, 1), (1, 0), (1, 1)),
    BOTTOM_RIGHT_PLAYER: ((0, -1), (-1, 0), (-1, -1)),
}


def other_player(player: str) -> str:
    return BOTTOM_RIGHT_PLAYER if player == TOP_LEFT_PLAYER else TOP_LEFT_PLAYER


def normalize_player(player: str) -> str:
    aliases = {
        TOP_LEFT_PLAYER: TOP_LEFT_PLAYER,
        BOTTOM_RIGHT_PLAYER: BOTTOM_RIGHT_PLAYER,
        "top_left": TOP_LEFT_PLAYER,
        "bottom_right": BOTTOM_RIGHT_PLAYER,
        "p1": TOP_LEFT_PLAYER,
        "p2": BOTTOM_RIGHT_PLAYER,
    }
    if player not in aliases:
        raise ValueError(f"Unknown player: {player}")
    return aliases[player]


def goal_square(player: str) -> Tuple[int, int]:
    player = normalize_player(player)
    return (4, 4) if player == TOP_LEFT_PLAYER else (0, 0)


def goal_distance(player: str, pos: Tuple[int, int]) -> int:
    goal_r, goal_c = goal_square(player)
    row, col = pos
    return max(abs(goal_r - row), abs(goal_c - col))


def roll_die(rng: Optional[random.Random] = None) -> int:
    roller = rng or random
    return roller.randint(1, 6)


@dataclass(frozen=True, slots=True)
class Move:
    player: str
    piece: int
    from_row: int
    from_col: int
    to_row: int
    to_col: int
    dice_roll: Optional[int] = None
    captured_piece: int = 0

    @property
    def from_pos(self) -> Tuple[int, int]:
        return (self.from_row, self.from_col)

    @property
    def to_pos(self) -> Tuple[int, int]:
        return (self.to_row, self.to_col)

    def to_dict(self) -> Dict[str, object]:
        return {
            "player": self.player,
            "piece": self.piece,
            "from": [self.from_row, self.from_col],
            "to": [self.to_row, self.to_col],
            "dice_roll": self.dice_roll,
            "captured_piece": self.captured_piece,
        }


class EinsteinGame:
    def __init__(
        self,
        board: Sequence[Sequence[int]],
        positions: Dict[str, Dict[int, Tuple[int, int]]],
        current_player: str = TOP_LEFT_PLAYER,
        winner: Optional[str] = None,
        win_reason: Optional[str] = None,
        move_count: int = 0,
    ) -> None:
        self.board = [list(row) for row in board]
        self.positions = {
            TOP_LEFT_PLAYER: dict(positions[TOP_LEFT_PLAYER]),
            BOTTOM_RIGHT_PLAYER: dict(positions[BOTTOM_RIGHT_PLAYER]),
        }
        self.current_player = normalize_player(current_player)
        self.winner = winner
        self.win_reason = win_reason
        self.move_count = move_count
        self._validate_state()

    @classmethod
    def new_random_game(
        cls,
        seed: Optional[int] = None,
        *,
        starting_player: str = TOP_LEFT_PLAYER,
        top_left_layout: Optional[Sequence[int]] = None,
        bottom_right_layout: Optional[Sequence[int]] = None,
    ) -> "EinsteinGame":
        rng = random.Random(seed)
        board = [[0 for _ in range(BOARD_SIZE)] for _ in range(BOARD_SIZE)]
        positions = {TOP_LEFT_PLAYER: {}, BOTTOM_RIGHT_PLAYER: {}}

        layouts = {
            TOP_LEFT_PLAYER: cls._resolve_layout(rng, top_left_layout),
            BOTTOM_RIGHT_PLAYER: cls._resolve_layout(rng, bottom_right_layout),
        }

        for player in PLAYERS:
            sign = 1 if player == TOP_LEFT_PLAYER else -1
            for piece, cell in zip(layouts[player], SETUP_CELLS[player]):
                row, col = cell
                board[row][col] = sign * piece
                positions[player][piece] = cell

        return cls(board, positions, current_player=starting_player)

    @staticmethod
    def _resolve_layout(
        rng: random.Random, layout: Optional[Sequence[int]]
    ) -> List[int]:
        if layout is None:
            out = list(PIECE_NUMBERS)
            rng.shuffle(out)
            return out

        out = [int(piece) for piece in layout]
        if sorted(out) != list(PIECE_NUMBERS):
            raise ValueError(
                f"Layout must be a permutation of {PIECE_NUMBERS}, got {layout}"
            )
        return out

    def clone(self) -> "EinsteinGame":
        return EinsteinGame(
            self.board,
            self.positions,
            current_player=self.current_player,
            winner=self.winner,
            win_reason=self.win_reason,
            move_count=self.move_count,
        )

    def _validate_state(self) -> None:
        if len(self.board) != BOARD_SIZE or any(len(row) != BOARD_SIZE for row in self.board):
            raise ValueError("Board must be 5x5")

        seen = {TOP_LEFT_PLAYER: set(), BOTTOM_RIGHT_PLAYER: set()}
        for row in range(BOARD_SIZE):
            for col in range(BOARD_SIZE):
                cell = int(self.board[row][col])
                if cell == 0:
                    continue
                player = TOP_LEFT_PLAYER if cell > 0 else BOTTOM_RIGHT_PLAYER
                piece = abs(cell)
                if piece not in PIECE_NUMBERS:
                    raise ValueError(f"Illegal piece number on board: {cell}")
                seen[player].add(piece)
                if self.positions[player].get(piece) != (row, col):
                    raise ValueError(
                        f"Position mismatch for {player} piece {piece}: "
                        f"{self.positions[player].get(piece)} vs {(row, col)}"
                    )

        for player in PLAYERS:
            if set(self.positions[player]) != seen[player]:
                raise ValueError(f"Positions mismatch for {player}")

    def board_key(self) -> Tuple[Tuple[int, ...], ...]:
        return tuple(tuple(int(cell) for cell in row) for row in self.board)

    def state_key(self) -> Tuple[Tuple[Tuple[int, ...], ...], str]:
        return self.board_key(), self.current_player

    def piece_owner(self, piece_value: int) -> str:
        return TOP_LEFT_PLAYER if piece_value > 0 else BOTTOM_RIGHT_PLAYER

    def candidate_pieces(self, player: str, dice_roll: int) -> List[int]:
        player = normalize_player(player)
        if dice_roll not in PIECE_NUMBERS:
            raise ValueError(f"dice_roll must be between 1 and 6, got {dice_roll}")

        alive = self.positions[player]
        if not alive:
            return []

        if dice_roll in alive:
            return [dice_roll]

        lower = None
        higher = None
        for piece in range(dice_roll - 1, 0, -1):
            if piece in alive:
                lower = piece
                break
        for piece in range(dice_roll + 1, 7):
            if piece in alive:
                higher = piece
                break

        out: List[int] = []
        if lower is not None:
            out.append(lower)
        if higher is not None:
            out.append(higher)
        return out

    def selectable_rolls(self, player: str, piece: int) -> Tuple[int, ...]:
        player = normalize_player(player)
        if piece not in self.positions[player]:
            return ()
        return tuple(
            roll for roll in PIECE_NUMBERS if piece in self.candidate_pieces(player, roll)
        )

    def piece_valid_directions(self, player: str, piece: int) -> List[Tuple[int, int]]:
        player = normalize_player(player)
        if piece not in self.positions[player]:
            return []

        row, col = self.positions[player][piece]
        valid = []
        for delta_row, delta_col in MOVE_DIRECTIONS[player]:
            new_row = row + delta_row
            new_col = col + delta_col
            if 0 <= new_row < BOARD_SIZE and 0 <= new_col < BOARD_SIZE:
                valid.append((delta_row, delta_col))
        return valid

    def legal_moves(self, player: Optional[str], dice_roll: int) -> List[Move]:
        who = normalize_player(player or self.current_player)
        moves: List[Move] = []
        for piece in self.candidate_pieces(who, dice_roll):
            start_row, start_col = self.positions[who][piece]
            for delta_row, delta_col in self.piece_valid_directions(who, piece):
                new_row = start_row + delta_row
                new_col = start_col + delta_col
                moves.append(
                    Move(
                        player=who,
                        piece=piece,
                        from_row=start_row,
                        from_col=start_col,
                        to_row=new_row,
                        to_col=new_col,
                        dice_roll=dice_roll,
                        captured_piece=int(self.board[new_row][new_col]),
                    )
                )
        return moves

    def coerce_move(
        self, move: Move | Dict[str, object], expected_player: Optional[str] = None
    ) -> Move:
        if isinstance(move, Move):
            out = move
        else:
            player_value = move.get("player", expected_player or self.current_player)
            piece = int(move["piece"])
            to_row, to_col = self._coerce_pos(move["to"], "to")
            start_pos = move.get("from")
            if start_pos is None:
                player = normalize_player(str(player_value))
                if piece not in self.positions[player]:
                    raise ValueError(f"{player} piece {piece} is not on the board")
                from_row, from_col = self.positions[player][piece]
            else:
                from_row, from_col = self._coerce_pos(start_pos, "from")

            out = Move(
                player=normalize_player(str(player_value)),
                piece=piece,
                from_row=from_row,
                from_col=from_col,
                to_row=to_row,
                to_col=to_col,
                dice_roll=(
                    None if move.get("dice_roll") is None else int(move["dice_roll"])
                ),
                captured_piece=int(move.get("captured_piece", 0)),
            )

        if expected_player is not None and out.player != normalize_player(expected_player):
            raise ValueError(f"Expected move for {expected_player}, got {out.player}")
        return out

    def apply_move(
        self,
        move: Move | Dict[str, object],
        *,
        expected_player: Optional[str] = None,
        validate_turn: bool = True,
        require_dice_match: bool = False,
    ) -> Move:
        parsed = self.coerce_move(move, expected_player=expected_player)
        if self.winner is not None:
            raise ValueError("Game is already finished")
        if validate_turn and parsed.player != self.current_player:
            raise ValueError(
                f"It is {self.current_player}'s turn, cannot apply move for {parsed.player}"
            )

        if parsed.piece not in self.positions[parsed.player]:
            raise ValueError(f"{parsed.player} piece {parsed.piece} is not on the board")

        current_row, current_col = self.positions[parsed.player][parsed.piece]
        if (current_row, current_col) != parsed.from_pos:
            raise ValueError(
                f"Move starts from {parsed.from_pos}, but piece is at {(current_row, current_col)}"
            )

        delta = (parsed.to_row - parsed.from_row, parsed.to_col - parsed.from_col)
        if delta not in MOVE_DIRECTIONS[parsed.player]:
            raise ValueError(f"Illegal direction {delta} for {parsed.player}")
        if not (0 <= parsed.to_row < BOARD_SIZE and 0 <= parsed.to_col < BOARD_SIZE):
            raise ValueError(f"Target square {parsed.to_pos} is outside the board")

        if require_dice_match and parsed.dice_roll is None:
            raise ValueError("dice_roll is required for this move")
        if parsed.dice_roll is not None:
            legal_with_roll = {
                (
                    legal_move.piece,
                    legal_move.from_pos,
                    legal_move.to_pos,
                )
                for legal_move in self.legal_moves(parsed.player, parsed.dice_roll)
            }
            if (
                parsed.piece,
                parsed.from_pos,
                parsed.to_pos,
            ) not in legal_with_roll:
                raise ValueError(
                    f"Move {parsed.to_dict()} is not legal for dice {parsed.dice_roll}"
                )

        target_value = int(self.board[parsed.to_row][parsed.to_col])
        target_owner = None if target_value == 0 else self.piece_owner(target_value)
        target_piece = abs(target_value)

        if target_owner is not None:
            self.positions[target_owner].pop(target_piece, None)

        self.board[parsed.from_row][parsed.from_col] = 0
        self.board[parsed.to_row][parsed.to_col] = (
            parsed.piece if parsed.player == TOP_LEFT_PLAYER else -parsed.piece
        )
        self.positions[parsed.player][parsed.piece] = parsed.to_pos
        self.move_count += 1

        resolved_move = Move(
            player=parsed.player,
            piece=parsed.piece,
            from_row=parsed.from_row,
            from_col=parsed.from_col,
            to_row=parsed.to_row,
            to_col=parsed.to_col,
            dice_roll=parsed.dice_roll,
            captured_piece=target_value,
        )

        self._update_winner()
        if self.winner is None:
            self.current_player = other_player(parsed.player)
        return resolved_move

    def _update_winner(self) -> None:
        if self.board[4][4] > 0:
            self.winner = TOP_LEFT_PLAYER
            self.win_reason = "goal"
            return
        if self.board[0][0] < 0:
            self.winner = BOTTOM_RIGHT_PLAYER
            self.win_reason = "goal"
            return
        if not self.positions[TOP_LEFT_PLAYER]:
            self.winner = BOTTOM_RIGHT_PLAYER
            self.win_reason = "capture_all"
            return
        if not self.positions[BOTTOM_RIGHT_PLAYER]:
            self.winner = TOP_LEFT_PLAYER
            self.win_reason = "capture_all"
            return
        self.winner = None
        self.win_reason = None

    def immediate_winning_moves(self, player: str, dice_roll: int) -> List[Move]:
        winners: List[Move] = []
        for move in self.legal_moves(player, dice_roll):
            next_state = self.clone()
            next_state.apply_move(
                move,
                expected_player=player,
                validate_turn=False,
                require_dice_match=True,
            )
            if next_state.winner == normalize_player(player):
                winners.append(move)
        return winners

    def _coerce_pos(
        self, value: object, field_name: str
    ) -> Tuple[int, int]:
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError(f"{field_name} must be a pair, got {value}")
        row = int(value[0])
        col = int(value[1])
        return row, col

    def render(self) -> str:
        rows = []
        for row in self.board:
            rows.append(" ".join(f"{cell:+d}" for cell in row))
        return "\n".join(rows)

    def __str__(self) -> str:
        return self.render()
