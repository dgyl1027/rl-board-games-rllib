import random
from typing import Dict, Tuple

import numpy as np

from search_baselines.classic_einstein import (
    BOTTOM_RIGHT_PLAYER,
    MOVE_DIRECTIONS,
    TOP_LEFT_PLAYER,
    EinsteinGame,
    Move,
)
from search_baselines.deterministic_bot import DeterministicEinsteinBot


POSITIONS_TYPE = Dict[str, Dict[int, Tuple[int, int]]]


def _legal_actions(obs) -> list[int]:
    mask = np.asarray(obs["action_mask"], dtype=np.float32)
    return np.flatnonzero(mask > 0.0).astype(int).tolist()


def _canonical_game_from_obs(obs) -> EinsteinGame:
    board = np.asarray(obs["board"], dtype=int).reshape(5, 5)
    positions: POSITIONS_TYPE = {
        TOP_LEFT_PLAYER: {},
        BOTTOM_RIGHT_PLAYER: {},
    }

    for row in range(5):
        for col in range(5):
            value = int(board[row, col])
            if value > 0:
                positions[TOP_LEFT_PLAYER][value] = (row, col)
            elif value < 0:
                positions[BOTTOM_RIGHT_PLAYER][abs(value)] = (row, col)

    return EinsteinGame(
        board.tolist(),
        positions,
        current_player=TOP_LEFT_PLAYER,
    )


def _move_to_action(obs, move: Move) -> int:
    candidates = np.asarray(obs["candidates"], dtype=int).reshape(-1).tolist()
    dice_roll = int(np.asarray(obs["dice"], dtype=int).reshape(-1)[0])

    slot = None
    for idx, piece in enumerate(candidates[:2]):
        if int(piece) == int(move.piece):
            slot = idx
            break
    if slot is None:
        raise ValueError(
            f"Move piece {move.piece} is not selectable for dice {dice_roll}: "
            f"candidates={candidates[:2]}"
        )

    delta = (move.to_row - move.from_row, move.to_col - move.from_col)
    directions = list(MOVE_DIRECTIONS[TOP_LEFT_PLAYER])
    if delta not in directions:
        raise ValueError(f"Unexpected move direction {delta}")

    return slot * 3 + directions.index(delta)


def greedy_einstein_action(obs) -> int:
    legal = _legal_actions(obs)
    if not legal:
        return 0

    phase = int(np.asarray(obs.get("phase", [1]), dtype=int).reshape(-1)[0])
    if phase == 0:
        return int(legal[0])

    board = np.asarray(obs["board"], dtype=int).reshape(5, 5)
    candidates = np.asarray(obs["candidates"], dtype=int).reshape(-1)
    directions = list(MOVE_DIRECTIONS[TOP_LEFT_PLAYER])

    best_action = int(legal[0])
    best_score = -float("inf")

    for action in legal:
        slot, dir_idx = divmod(int(action), 3)
        if slot >= len(candidates) or dir_idx >= len(directions):
            continue

        piece = int(candidates[slot])
        if piece <= 0:
            continue

        found = np.argwhere(board == piece)
        if len(found) == 0:
            continue

        row, col = (int(x) for x in found[0])
        delta_row, delta_col = directions[dir_idx]
        new_row = row + delta_row
        new_col = col + delta_col
        if not (0 <= new_row < 5 and 0 <= new_col < 5):
            continue

        target = int(board[new_row, new_col])
        old_dist = max(4 - row, 4 - col)
        new_dist = max(4 - new_row, 4 - new_col)
        score = 10.0 * (old_dist - new_dist) - 0.5 * new_dist
        if target < 0:
            score += 20.0 + abs(target)
        elif target > 0:
            score -= 10.0 + abs(target)
        if (new_row, new_col) == (4, 4):
            score += 100.0

        if score > best_score:
            best_score = score
            best_action = int(action)

    return best_action


def expectiminimax_action(obs, *, level: int = 2, deterministic: bool = True) -> int:
    legal = _legal_actions(obs)
    if not legal:
        return 0

    phase = int(np.asarray(obs.get("phase", [1]), dtype=int).reshape(-1)[0])
    if phase == 0:
        return int(legal[0] if deterministic else random.choice(legal))

    dice_roll = int(np.asarray(obs["dice"], dtype=int).reshape(-1)[0])
    if dice_roll < 1 or dice_roll > 6:
        return greedy_einstein_action(obs)

    try:
        game = _canonical_game_from_obs(obs)
        bot = DeterministicEinsteinBot(
            player=TOP_LEFT_PLAYER,
            level=level,
            game=game,
        )
        action = _move_to_action(obs, bot.choose_move(dice_roll))
        if action in legal:
            return int(action)
    except (KeyError, ValueError, IndexError):
        pass

    return int(greedy_einstein_action(obs))
