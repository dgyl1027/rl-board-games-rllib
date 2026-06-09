from __future__ import annotations

from typing import Dict, List, Optional, Tuple

try:
    from .classic_einstein import (
        BOTTOM_RIGHT_PLAYER,
        PIECE_NUMBERS,
        TOP_LEFT_PLAYER,
        EinsteinGame,
        Move,
        goal_distance,
        normalize_player,
        other_player,
    )
except ImportError:
    from classic_einstein import (
        BOTTOM_RIGHT_PLAYER,
        PIECE_NUMBERS,
        TOP_LEFT_PLAYER,
        EinsteinGame,
        Move,
        goal_distance,
        normalize_player,
        other_player,
    )


class DeterministicEinsteinBot:
    """
    Deterministic bot for EinStein Würfelt Nicht! based on depth-limited expectiminimax.

    The bot keeps its own copy of the board. A turn is handled with:
    - `play_turn(dice_roll=...)` when the bot moves first;
    - `play_turn(dice_roll=..., opponent_move=...)` when the bot first receives the
      opponent move and then answers with its own move.
    """

    TERMINAL_SCORE = 1_000_000.0

    def __init__(
        self,
        player: str = TOP_LEFT_PLAYER,
        *,
        level: int = 2,
        game: Optional[EinsteinGame] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.player = normalize_player(player)
        self.opponent = other_player(self.player)
        self.level = max(1, int(level))
        self.game = game.clone() if game is not None else EinsteinGame.new_random_game(seed)
        self._search_cache: Dict[Tuple[Tuple[Tuple[int, ...], ...], str, int, int], float] = {}
        self._eval_cache: Dict[Tuple[Tuple[Tuple[int, ...], ...], str], float] = {}

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        game: Optional[EinsteinGame] = None,
    ) -> EinsteinGame:
        self.game = game.clone() if game is not None else EinsteinGame.new_random_game(seed)
        self._search_cache.clear()
        self._eval_cache.clear()
        return self.game.clone()

    def current_state(self) -> EinsteinGame:
        return self.game.clone()

    def set_level(self, level: int) -> None:
        self.level = max(1, int(level))
        self._search_cache.clear()

    def record_opponent_move(self, opponent_move: Move | Dict[str, object]) -> Move:
        move = self.game.apply_move(
            opponent_move,
            expected_player=self.opponent,
            validate_turn=True,
            require_dice_match=False,
        )
        self._search_cache.clear()
        self._eval_cache.clear()
        return move

    def choose_move(self, dice_roll: int) -> Move:
        if self.game.winner is not None:
            raise ValueError(f"Game is already finished: winner={self.game.winner}")
        if self.game.current_player != self.player:
            raise ValueError(
                f"It is {self.game.current_player}'s turn, bot plays {self.player}"
            )

        legal_moves = self.game.legal_moves(self.player, dice_roll)
        if not legal_moves:
            raise ValueError(f"No legal moves for {self.player} on dice {dice_roll}")

        best_value = float("-inf")
        best_move = legal_moves[0]
        for move in self._ordered_moves(self.game, legal_moves):
            next_state = self.game.clone()
            resolved_move = next_state.apply_move(
                move,
                expected_player=self.player,
                require_dice_match=True,
            )
            if next_state.winner is not None or self.level == 1:
                value = self._evaluate(next_state)
            else:
                value = self._chance_value(next_state, self.level - 1)

            if value > best_value or (
                value == best_value and self._tie_break_key(resolved_move) < self._tie_break_key(best_move)
            ):
                best_value = value
                best_move = resolved_move

        return best_move

    def play_turn(
        self,
        *,
        dice_roll: int,
        opponent_move: Optional[Move | Dict[str, object]] = None,
    ) -> Move:
        if opponent_move is not None:
            self.record_opponent_move(opponent_move)

        chosen = self.choose_move(dice_roll)
        self.game.apply_move(
            chosen,
            expected_player=self.player,
            require_dice_match=True,
        )
        self._search_cache.clear()
        self._eval_cache.clear()
        return chosen

    def _chance_value(self, game: EinsteinGame, depth: int) -> float:
        if game.winner is not None or depth <= 0:
            return self._evaluate(game)

        total = 0.0
        for dice_roll in PIECE_NUMBERS:
            total += self._search_roll(game, dice_roll, depth)
        return total / 6.0

    def _search_roll(self, game: EinsteinGame, dice_roll: int, depth: int) -> float:
        cache_key = (*game.state_key(), dice_roll, depth)
        cached = self._search_cache.get(cache_key)
        if cached is not None:
            return cached

        legal_moves = game.legal_moves(game.current_player, dice_roll)
        if not legal_moves:
            score = -self.TERMINAL_SCORE if game.current_player == self.player else self.TERMINAL_SCORE
            self._search_cache[cache_key] = score
            return score

        maximizing = game.current_player == self.player
        best_value = float("-inf") if maximizing else float("inf")

        for move in self._ordered_moves(game, legal_moves):
            next_state = game.clone()
            next_state.apply_move(
                move,
                expected_player=game.current_player,
                require_dice_match=True,
            )
            if next_state.winner is not None or depth == 1:
                value = self._evaluate(next_state)
            else:
                value = self._chance_value(next_state, depth - 1)

            if maximizing:
                if value > best_value:
                    best_value = value
            else:
                if value < best_value:
                    best_value = value

        self._search_cache[cache_key] = best_value
        return best_value

    def _evaluate(self, game: EinsteinGame) -> float:
        state_key = game.state_key()
        cached = self._eval_cache.get(state_key)
        if cached is not None:
            return cached

        if game.winner == self.player:
            score = self.TERMINAL_SCORE - game.move_count
            self._eval_cache[state_key] = score
            return score
        if game.winner == self.opponent:
            score = -self.TERMINAL_SCORE + game.move_count
            self._eval_cache[state_key] = score
            return score

        own_positions = game.positions[self.player]
        opp_positions = game.positions[self.opponent]

        own_piece_count = len(own_positions)
        opp_piece_count = len(opp_positions)

        own_min_distance = min(goal_distance(self.player, pos) for pos in own_positions.values())
        opp_min_distance = min(goal_distance(self.opponent, pos) for pos in opp_positions.values())

        own_progress = self._progress_score(game, self.player)
        opp_progress = self._progress_score(game, self.opponent)

        own_roll_coverage = self._roll_coverage_score(game, self.player)
        opp_roll_coverage = self._roll_coverage_score(game, self.opponent)

        own_mobility = self._expected_mobility(game, self.player)
        opp_mobility = self._expected_mobility(game, self.opponent)

        own_threats = self._winning_rolls(game, self.player)
        opp_threats = self._winning_rolls(game, self.opponent)

        own_capture_pressure = self._capture_rolls(game, self.player)
        opp_capture_pressure = self._capture_rolls(game, self.opponent)

        score = 0.0
        score += 650.0 * (own_piece_count - opp_piece_count)
        score += 240.0 * (opp_min_distance - own_min_distance)
        score += 70.0 * (own_progress - opp_progress)
        score += 28.0 * (own_roll_coverage - opp_roll_coverage)
        score += 22.0 * (own_mobility - opp_mobility)
        score += 180.0 * (own_threats - opp_threats)
        score += 55.0 * (own_capture_pressure - opp_capture_pressure)

        self._eval_cache[state_key] = score
        return score

    def _progress_score(self, game: EinsteinGame, player: str) -> float:
        score = 0.0
        for piece, pos in game.positions[player].items():
            distance = goal_distance(player, pos)
            advancement = 4 - distance
            score += 6.0 * advancement * advancement
            score += 2.0 * advancement
            score += 0.2 * piece
        return score

    def _roll_coverage_score(self, game: EinsteinGame, player: str) -> float:
        score = 0.0
        for piece, pos in game.positions[player].items():
            distance = goal_distance(player, pos)
            coverage = len(game.selectable_rolls(player, piece))
            score += coverage * (5.0 - distance)
        return score

    def _expected_mobility(self, game: EinsteinGame, player: str) -> float:
        total = 0.0
        for dice_roll in PIECE_NUMBERS:
            total += len(game.legal_moves(player, dice_roll))
        return total / 6.0

    def _winning_rolls(self, game: EinsteinGame, player: str) -> int:
        wins = 0
        for dice_roll in PIECE_NUMBERS:
            if game.immediate_winning_moves(player, dice_roll):
                wins += 1
        return wins

    def _capture_rolls(self, game: EinsteinGame, player: str) -> int:
        total = 0
        for dice_roll in PIECE_NUMBERS:
            if any(move.captured_piece != 0 for move in game.legal_moves(player, dice_roll)):
                total += 1
        return total

    def _ordered_moves(self, game: EinsteinGame, moves: List[Move]) -> List[Move]:
        return sorted(
            moves,
            key=lambda move: (
                -self._move_priority(game, move),
                self._tie_break_key(move),
            ),
        )

    def _move_priority(self, game: EinsteinGame, move: Move) -> float:
        player = move.player
        before = goal_distance(player, move.from_pos)
        after = goal_distance(player, move.to_pos)
        priority = 12.0 * (before - after)
        if move.captured_piece != 0:
            captured_owner = TOP_LEFT_PLAYER if move.captured_piece > 0 else BOTTOM_RIGHT_PLAYER
            priority += 20.0 if captured_owner != player else -10.0
        if move.to_pos == (4, 4) and player == TOP_LEFT_PLAYER:
            priority += 10_000.0
        if move.to_pos == (0, 0) and player == BOTTOM_RIGHT_PLAYER:
            priority += 10_000.0
        priority += 0.1 * move.piece
        return priority

    def _tie_break_key(self, move: Move) -> Tuple[int, int, int, int, int]:
        return (move.piece, move.to_row, move.to_col, move.from_row, move.from_col)
