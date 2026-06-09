import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import ray
from ray.tune.registry import register_env
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.models import ModelCatalog
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.policy.policy import Policy, PolicySpec
from ray.rllib.utils.framework import try_import_torch

from einstein_env import EinsteinEnv
from einstein_minimax_utils import expectiminimax_action

torch, nn = try_import_torch()

TRAIN_POLICY_ID = "main_policy"
RANDOM_POLICY_ID = "random_policy"
HEURISTIC_POLICY_ID = "heuristic_policy"
MINIMAX_POLICY_ID = "minimax_policy"

HISTORY_POOL_SIZE = 3
HISTORY_POLICY_IDS = [f"hist_policy_{i}" for i in range(HISTORY_POOL_SIZE)]
MAIN_POLICY_SECOND_BUCKETS = 5
MINIMAX_TRAIN_LEVEL = 1
MINIMAX_EVAL_LEVEL = 2
OPPONENT_SCHEMES = ("mixed", "minimax_heavy", "minimax_only")
HISTORY_UPDATE_MODES = ("current", "best")
BEST_SELECTION_MODES = ("robust", "minimax_win", "minimax_worst")
MODEL_ARCHES = ("mlp", "cnn", "rescnn")
PERIODIC_EVAL_OPPONENT_MODES = ("all", "minimax")
EXPERT_ROLLIN_POLICIES = ("teacher", "model", "mixed")
EXPERT_SETUP_POLICIES = ("random", "first")
SETUP_MODES = ("learned", "fixed", "random")

ENV_CONFIG = {
    "max_steps": 200,
    "illegal_move_loss": True,
    "random_setup": False,
    "learn_setup": True,
    "win_reward": 1.0,
    "loss_reward": -1.0,
    "capture_reward": 0.03,
    "self_capture_penalty": -0.2,
    "progress_reward_scale": 0.08,
    "step_penalty": -0.01,
    "illegal_move_penalty": -1.0,
}


def apply_setup_mode(setup_mode):
    if setup_mode == "learned":
        ENV_CONFIG["learn_setup"] = True
        ENV_CONFIG["random_setup"] = False
    elif setup_mode == "fixed":
        ENV_CONFIG["learn_setup"] = False
        ENV_CONFIG["random_setup"] = False
    elif setup_mode == "random":
        ENV_CONFIG["learn_setup"] = False
        ENV_CONFIG["random_setup"] = True
    else:
        raise ValueError(f"Unknown setup mode: {setup_mode}")
    return ENV_CONFIG


class EinsteinActionMaskModel(TorchModelV2, nn.Module):
    """
    Masked MLP model for EinStein Wuerfelt Nicht!.

    The board is encoded as discrete channels instead of raw signed numbers:
    empty + own pieces 1..6 + opponent pieces 1..6.
    Dice and candidates are also encoded as one-hot features.
    """

    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        TorchModelV2.__init__(
            self, obs_space, action_space, num_outputs, model_config, name
        )
        nn.Module.__init__(self)

        board_dim = 25 * 13
        dice_dim = 7
        candidates_dim = 2 * 7
        setup_piece_dim = 7
        phase_dim = 2
        input_dim = board_dim + dice_dim + candidates_dim + setup_piece_dim + phase_dim

        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 128)

        self.policy_head = nn.Linear(128, action_space.n)
        self.value_head = nn.Linear(128, 1)

        self._value_out = None

    def forward(self, input_dict, state, seq_lens):
        obs = input_dict["obs"]

        board = obs["board"].long()
        batch_size = board.shape[0]
        flat_board = board.reshape(batch_size, -1)

        board_channels = [(flat_board == 0).float()]
        for piece_num in range(1, 7):
            board_channels.append((flat_board == piece_num).float())
        for piece_num in range(1, 7):
            board_channels.append((flat_board == -piece_num).float())
        board_features = torch.cat(board_channels, dim=1)

        dice_idx = obs["dice"].long().squeeze(1).clamp(0, 6)
        dice_features = torch.nn.functional.one_hot(dice_idx, num_classes=7).float()

        candidates = obs["candidates"].long().clamp(0, 6)
        candidate_features = (
            torch.nn.functional.one_hot(candidates, num_classes=7)
            .float()
            .reshape(batch_size, -1)
        )

        setup_piece_idx = obs["setup_piece"].long().squeeze(1).clamp(0, 6)
        setup_piece_features = torch.nn.functional.one_hot(
            setup_piece_idx, num_classes=7
        ).float()

        phase_idx = obs["phase"].long().squeeze(1).clamp(0, 1)
        phase_features = torch.nn.functional.one_hot(phase_idx, num_classes=2).float()

        action_mask = obs["action_mask"].float()

        x = torch.cat(
            [
                board_features,
                dice_features,
                candidate_features,
                setup_piece_features,
                phase_features,
            ],
            dim=1,
        )
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))

        logits = self.policy_head(x)
        self._value_out = self.value_head(x).squeeze(1)

        mask_sum = action_mask.sum(dim=1, keepdim=True)
        safe_mask = torch.where(mask_sum > 0, action_mask, torch.ones_like(action_mask))
        masked_logits = logits + (1.0 - safe_mask) * -1e9

        return masked_logits, state

    def value_function(self):
        return self._value_out


def board_to_channels(board):
    batch_size = board.shape[0]
    board_grid = board.long().reshape(batch_size, 5, 5)
    channels = [(board_grid == 0).float()]
    for piece_num in range(1, 7):
        channels.append((board_grid == piece_num).float())
    for piece_num in range(1, 7):
        channels.append((board_grid == -piece_num).float())
    return torch.stack(channels, dim=1)


def auxiliary_features(obs, batch_size):
    dice_idx = obs["dice"].long().squeeze(1).clamp(0, 6)
    dice_features = torch.nn.functional.one_hot(dice_idx, num_classes=7).float()

    candidates = obs["candidates"].long().clamp(0, 6)
    candidate_features = (
        torch.nn.functional.one_hot(candidates, num_classes=7)
        .float()
        .reshape(batch_size, -1)
    )

    setup_piece_idx = obs["setup_piece"].long().squeeze(1).clamp(0, 6)
    setup_piece_features = torch.nn.functional.one_hot(
        setup_piece_idx,
        num_classes=7,
    ).float()

    phase_idx = obs["phase"].long().squeeze(1).clamp(0, 1)
    phase_features = torch.nn.functional.one_hot(phase_idx, num_classes=2).float()

    return torch.cat(
        [
            dice_features,
            candidate_features,
            setup_piece_features,
            phase_features,
        ],
        dim=1,
    )


def apply_action_mask(logits, action_mask):
    mask_sum = action_mask.sum(dim=1, keepdim=True)
    safe_mask = torch.where(mask_sum > 0, action_mask, torch.ones_like(action_mask))
    return logits + (1.0 - safe_mask) * -1e9


class EinsteinCNNActionMaskModel(TorchModelV2, nn.Module):
    """
    Masked CNN model for Einstein.

    The 5x5 board is kept spatial as 13 channels, while dice/candidates/setup
    metadata are embedded separately and fused before policy/value heads.
    """

    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        TorchModelV2.__init__(
            self, obs_space, action_space, num_outputs, model_config, name
        )
        nn.Module.__init__(self)

        self.board_net = nn.Sequential(
            nn.Conv2d(13, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 5 * 5, 128),
            nn.ReLU(),
        )
        self.aux_net = nn.Sequential(
            nn.Linear(30, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(128 + 64, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(128, action_space.n)
        self.value_head = nn.Linear(128, 1)

        self._value_out = None

    def forward(self, input_dict, state, seq_lens):
        obs = input_dict["obs"]
        board = obs["board"].long()
        batch_size = board.shape[0]
        action_mask = obs["action_mask"].float()

        board_features = self.board_net(board_to_channels(board))
        aux = self.aux_net(auxiliary_features(obs, batch_size))
        x = self.fusion(torch.cat([board_features, aux], dim=1))

        logits = self.policy_head(x)
        self._value_out = self.value_head(x).squeeze(1)
        return apply_action_mask(logits, action_mask), state

    def value_function(self):
        return self._value_out


class ResidualConvBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, channels),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.net(x))


class EinsteinResCNNActionMaskModel(TorchModelV2, nn.Module):
    """
    Residual CNN for Einstein.

    This is the recommended larger architecture for the current experiments:
    it keeps the board as a spatial tensor, uses residual blocks for stable
    deeper convolutional features, and fuses board features with dice/candidate
    metadata before policy and value heads.
    """

    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        TorchModelV2.__init__(
            self, obs_space, action_space, num_outputs, model_config, name
        )
        nn.Module.__init__(self)

        channels = 96
        self.board_net = nn.Sequential(
            nn.Conv2d(13, channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, channels),
            nn.ReLU(),
            ResidualConvBlock(channels),
            ResidualConvBlock(channels),
            ResidualConvBlock(channels),
            ResidualConvBlock(channels),
            nn.Flatten(),
            nn.Linear(channels * 5 * 5, 256),
            nn.ReLU(),
        )
        self.aux_net = nn.Sequential(
            nn.Linear(30, 96),
            nn.ReLU(),
            nn.Linear(96, 96),
            nn.ReLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(256 + 96, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(128, action_space.n)
        self.value_head = nn.Linear(128, 1)

        self._value_out = None

    def forward(self, input_dict, state, seq_lens):
        obs = input_dict["obs"]
        board = obs["board"].long()
        batch_size = board.shape[0]
        action_mask = obs["action_mask"].float()

        board_features = self.board_net(board_to_channels(board))
        aux = self.aux_net(auxiliary_features(obs, batch_size))
        x = self.fusion(torch.cat([board_features, aux], dim=1))

        logits = self.policy_head(x)
        self._value_out = self.value_head(x).squeeze(1)
        return apply_action_mask(logits, action_mask), state

    def value_function(self):
        return self._value_out


def env_creator(config):
    return EinsteinEnv(config)


def _obs_from_dict_batch(obs_batch):
    mask_arr = np.asarray(obs_batch["action_mask"])

    if mask_arr.ndim == 1:
        return [
            {
                "board": np.asarray(obs_batch["board"]),
                "dice": np.asarray(obs_batch["dice"]),
                "candidates": np.asarray(obs_batch["candidates"]),
                "action_mask": mask_arr,
                "phase": np.asarray(obs_batch["phase"]),
                "setup_piece": np.asarray(obs_batch["setup_piece"]),
            }
        ]

    out = []
    for i in range(mask_arr.shape[0]):
        out.append(
            {
                "board": np.asarray(obs_batch["board"])[i],
                "dice": np.asarray(obs_batch["dice"])[i],
                "candidates": np.asarray(obs_batch["candidates"])[i],
                "action_mask": mask_arr[i],
                "phase": np.asarray(obs_batch["phase"])[i],
                "setup_piece": np.asarray(obs_batch["setup_piece"])[i],
            }
        )
    return out


def _split_flat_obs(flat):
    arr = np.asarray(flat)
    if arr.shape[0] != 36:
        raise TypeError(f"Unexpected flattened Einstein obs shape: {arr.shape}")

    layouts = [
        # Common sorted Dict order: action_mask, board, candidates, dice, phase, setup_piece.
        (arr[:6], arr[6:31], arr[31:33], arr[33:34], arr[34:35], arr[35:36]),
        # Env insertion order: board, dice, candidates, action_mask, phase, setup_piece.
        (arr[28:34], arr[:25], arr[26:28], arr[25:26], arr[34:35], arr[35:36]),
        # Alternate old-stack order: board, candidates, dice, action_mask, phase, setup_piece.
        (arr[28:34], arr[:25], arr[25:27], arr[27:28], arr[34:35], arr[35:36]),
    ]

    for mask, board, candidates, dice, phase, setup_piece in layouts:
        if not np.all(np.isin(mask, [0, 1])):
            continue
        if not np.all((board >= -6) & (board <= 6)):
            continue
        if not np.all((candidates >= 0) & (candidates <= 6)):
            continue
        if not np.all((dice >= 0) & (dice <= 6)):
            continue
        if not np.all(np.isin(phase, [0, 1])):
            continue
        if not np.all((setup_piece >= 0) & (setup_piece <= 6)):
            continue

        return {
            "board": board.astype(np.int32).reshape(5, 5),
            "dice": dice.astype(np.int32),
            "candidates": candidates.astype(np.int32),
            "action_mask": mask.astype(np.float32),
            "phase": phase.astype(np.int32),
            "setup_piece": setup_piece.astype(np.int32),
        }

    raise TypeError(f"Unable to split flattened Einstein obs: {arr.tolist()}")


def unpack_obs_batch(obs_batch):
    if isinstance(obs_batch, dict):
        return _obs_from_dict_batch(obs_batch)

    if isinstance(obs_batch, (list, tuple)):
        return list(obs_batch)

    if isinstance(obs_batch, np.ndarray):
        if obs_batch.dtype == object:
            return list(obs_batch)

        arr = np.asarray(obs_batch)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim == 2:
            return [_split_flat_obs(arr[i]) for i in range(arr.shape[0])]

    raise TypeError(f"Unsupported obs_batch type: {type(obs_batch)}")


class RandomMaskedPolicy(Policy):
    def compute_actions(
        self,
        obs_batch,
        state_batches=None,
        prev_action_batch=None,
        prev_reward_batch=None,
        info_batch=None,
        episodes=None,
        **kwargs,
    ):
        obs_list = unpack_obs_batch(obs_batch)
        actions = []

        for obs in obs_list:
            mask = np.asarray(obs["action_mask"])
            legal = np.flatnonzero(mask).tolist()
            actions.append(random.choice(legal) if legal else 0)

        return np.array(actions, dtype=np.int64), [], {}

    def learn_on_batch(self, samples):
        return {}

    def get_weights(self):
        return {}

    def set_weights(self, weights):
        pass


def heuristic_action_from_obs(obs):
    mask = np.asarray(obs["action_mask"])
    legal = np.flatnonzero(mask).tolist()
    if not legal:
        return 0

    phase = int(np.asarray(obs.get("phase", [1])).reshape(-1)[0])
    if phase == 0:
        return int(legal[0])

    board = np.asarray(obs["board"])
    candidates = np.asarray(obs["candidates"]).reshape(-1)
    directions = [(0, 1), (1, 0), (1, 1)]

    best_action = int(legal[0])
    best_score = -float("inf")

    for action in legal:
        slot, dir_idx = divmod(int(action), 3)
        if slot >= len(candidates) or dir_idx >= len(directions):
            continue

        piece_num = int(candidates[slot])
        if piece_num <= 0:
            continue

        positions = np.argwhere(board == piece_num)
        if len(positions) == 0:
            continue

        r, c = (int(x) for x in positions[0])
        dr, dc = directions[dir_idx]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < 5 and 0 <= nc < 5):
            continue

        target_cell = int(board[nr, nc])

        old_dist = max(4 - r, 4 - c)
        new_dist = max(4 - nr, 4 - nc)
        progress_delta = old_dist - new_dist

        score = 10.0 * progress_delta - 0.5 * new_dist
        if target_cell < 0:
            score += 20.0 + abs(target_cell)
        elif target_cell > 0:
            score -= 10.0 + abs(target_cell)
        if (nr, nc) == (4, 4):
            score += 100.0

        if score > best_score:
            best_score = score
            best_action = int(action)

    return best_action


class HeuristicMaskedPolicy(Policy):
    def compute_actions(
        self,
        obs_batch,
        state_batches=None,
        prev_action_batch=None,
        prev_reward_batch=None,
        info_batch=None,
        episodes=None,
        **kwargs,
    ):
        obs_list = unpack_obs_batch(obs_batch)
        actions = [heuristic_action_from_obs(obs) for obs in obs_list]
        return np.array(actions, dtype=np.int64), [], {}

    def learn_on_batch(self, samples):
        return {}

    def get_weights(self):
        return {}

    def set_weights(self, weights):
        pass


class EinsteinMinimaxPolicy(Policy):
    def __init__(self, observation_space, action_space, config):
        config = config or {}
        super().__init__(observation_space, action_space, config)
        self.level = int(config.get("level", MINIMAX_TRAIN_LEVEL))

    def compute_actions(
        self,
        obs_batch,
        state_batches=None,
        prev_action_batch=None,
        prev_reward_batch=None,
        info_batch=None,
        episodes=None,
        **kwargs,
    ):
        obs_list = unpack_obs_batch(obs_batch)
        actions = [
            expectiminimax_action(obs, level=self.level)
            for obs in obs_list
        ]
        return np.array(actions, dtype=np.int64), [], {}

    def learn_on_batch(self, samples):
        return {}

    def get_weights(self):
        return {}

    def set_weights(self, weights):
        pass


def get_episode_hash(episode):
    raw_episode_id = getattr(episode, "id_", None)
    if raw_episode_id is None:
        raw_episode_id = getattr(episode, "episode_id", None)
    if raw_episode_id is None:
        raw_episode_id = str(episode)
    return hash(str(raw_episode_id))


def choose_opponent_policy(episode_hash, main_as_second=False, opponent_scheme="mixed"):
    if opponent_scheme == "minimax_only":
        return MINIMAX_POLICY_ID

    bucket = episode_hash % 12

    if opponent_scheme == "minimax_heavy":
        if bucket < 6:
            return MINIMAX_POLICY_ID
        if bucket < 8:
            return HEURISTIC_POLICY_ID
        if bucket < 10:
            return RANDOM_POLICY_ID

        hist_idx = (episode_hash // 12) % HISTORY_POOL_SIZE
        return HISTORY_POLICY_IDS[hist_idx]

    if main_as_second:
        if bucket < 4:
            return MINIMAX_POLICY_ID
        if bucket < 7:
            return HEURISTIC_POLICY_ID
        if bucket < 9:
            return RANDOM_POLICY_ID

        hist_idx = (episode_hash // 12) % HISTORY_POOL_SIZE
        return HISTORY_POLICY_IDS[hist_idx]

    if bucket < 3:
        return RANDOM_POLICY_ID

    if bucket < 6:
        return HEURISTIC_POLICY_ID

    if bucket < 9:
        return MINIMAX_POLICY_ID

    hist_idx = (episode_hash // 12) % HISTORY_POOL_SIZE
    return HISTORY_POLICY_IDS[hist_idx]


def make_policy_mapping_fn(opponent_scheme="mixed"):
    def mapping_fn(agent_id, episode, worker=None, **kwargs):
        episode_hash = get_episode_hash(episode)
        main_as_second = episode_hash % 10 < MAIN_POLICY_SECOND_BUCKETS
        opponent_policy_id = choose_opponent_policy(
            episode_hash,
            main_as_second,
            opponent_scheme=opponent_scheme,
        )

        if main_as_second:
            return TRAIN_POLICY_ID if agent_id == "player_2" else opponent_policy_id

        return TRAIN_POLICY_ID if agent_id == "player_1" else opponent_policy_id

    return mapping_fn


def policy_mapping_fn(agent_id, episode, worker=None, **kwargs):
    episode_hash = get_episode_hash(episode)
    main_as_second = episode_hash % 10 < MAIN_POLICY_SECOND_BUCKETS
    opponent_policy_id = choose_opponent_policy(
        episode_hash,
        main_as_second,
        opponent_scheme="mixed",
    )

    if main_as_second:
        return TRAIN_POLICY_ID if agent_id == "player_2" else opponent_policy_id

    return TRAIN_POLICY_ID if agent_id == "player_1" else opponent_policy_id


def summarize_role_stats(stats):
    total = sum(stats.values())
    if total == 0:
        return {"total": 0, "win_rate": 0.0, "non_loss_rate": 0.0}

    return {
        "total": total,
        "win_rate": stats["win"] / total,
        "non_loss_rate": (stats["win"] + stats["draw"]) / total,
    }


def random_action(obs):
    legal = np.flatnonzero(obs["action_mask"]).tolist()
    return random.choice(legal) if legal else 0


def heuristic_action(obs):
    return heuristic_action_from_obs(obs)


def minimax_action(obs, level=MINIMAX_EVAL_LEVEL):
    return expectiminimax_action(obs, level=level)


def model_action(algo, obs):
    action = algo.compute_single_action(
        obs,
        policy_id=TRAIN_POLICY_ID,
        explore=False,
    )
    if isinstance(action, tuple):
        action = action[0]
    return int(action)


def evaluate_against_opponent(algo, opponent_action_fn, opponent_name, num_games=200):
    first_stats = {"win": 0, "draw": 0, "loss": 0}
    second_stats = {"win": 0, "draw": 0, "loss": 0}
    reason_stats = {}
    step_list = []

    for game_idx in range(num_games):
        env = EinsteinEnv(ENV_CONFIG)
        obs, _ = env.reset()

        model_player = "player_1" if game_idx % 2 == 0 else "player_2"
        role_stats = first_stats if model_player == "player_1" else second_stats

        done = False
        while not done:
            player = env.current_player
            current_obs = obs.get(player)
            if current_obs is None:
                current_obs = env._get_obs(player)

            if player == model_player:
                action = model_action(algo, current_obs)
            else:
                action = opponent_action_fn(current_obs)

            obs, rewards, terminateds, truncateds, infos = env.step({player: action})
            done = terminateds["__all__"] or truncateds["__all__"]

        step_list.append(env.step_count)
        reason = env.win_reason or "draw_or_truncated"
        reason_stats[reason] = reason_stats.get(reason, 0) + 1

        if env.winner == model_player:
            role_stats["win"] += 1
        elif env.winner is None:
            role_stats["draw"] += 1
        else:
            role_stats["loss"] += 1

    win = first_stats["win"] + second_stats["win"]
    draw = first_stats["draw"] + second_stats["draw"]
    loss = first_stats["loss"] + second_stats["loss"]
    avg_steps = sum(step_list) / len(step_list) if step_list else 0.0
    first_summary = summarize_role_stats(first_stats)
    second_summary = summarize_role_stats(second_stats)
    win_rate = win / num_games
    non_loss_rate = (win + draw) / num_games
    worst_role_win_rate = min(first_summary["win_rate"], second_summary["win_rate"])
    worst_role_non_loss_rate = min(
        first_summary["non_loss_rate"], second_summary["non_loss_rate"]
    )

    print(f"\n================ 评估结果：对{opponent_name} ================")
    print(f"总对局数: {num_games}")
    print(f"胜: {win} | 平/截断: {draw} | 负: {loss}")
    print(f"胜率: {win_rate:.3f}")
    print(f"不败率: {non_loss_rate:.3f}")
    print(f"先后手最弱胜率: {worst_role_win_rate:.3f}")
    print(f"先后手最弱不败率: {worst_role_non_loss_rate:.3f}")
    print(f"平均步数: {avg_steps:.2f}")
    print(f"结束原因: {reason_stats}")

    print("\n--- 模型先手(player_1) ---")
    if first_summary["total"] > 0:
        print(
            f"胜: {first_stats['win']} | 平/截断: {first_stats['draw']} | 负: {first_stats['loss']} "
            f"| 胜率: {first_summary['win_rate']:.3f} "
            f"| 不败率: {first_summary['non_loss_rate']:.3f}"
        )

    print("\n--- 模型后手(player_2) ---")
    if second_summary["total"] > 0:
        print(
            f"胜: {second_stats['win']} | 平/截断: {second_stats['draw']} | 负: {second_stats['loss']} "
            f"| 胜率: {second_summary['win_rate']:.3f} "
            f"| 不败率: {second_summary['non_loss_rate']:.3f}"
        )

    print("====================================================\n")
    return {
        "wins": win,
        "draws": draw,
        "losses": loss,
        "opponent_name": opponent_name,
        "avg_steps": avg_steps,
        "reason_stats": reason_stats,
        "first_stats": first_stats,
        "second_stats": second_stats,
        "first_win_rate": first_summary["win_rate"],
        "second_win_rate": second_summary["win_rate"],
        "first_non_loss_rate": first_summary["non_loss_rate"],
        "second_non_loss_rate": second_summary["non_loss_rate"],
        "worst_role_win_rate": worst_role_win_rate,
        "worst_role_non_loss_rate": worst_role_non_loss_rate,
        "win_rate": win_rate,
        "non_loss_rate": non_loss_rate,
    }


def evaluate_against_random(algo, num_games=200):
    return evaluate_against_opponent(
        algo,
        random_action,
        "随机玩家",
        num_games=num_games,
    )


def evaluate_against_heuristic(algo, num_games=200):
    return evaluate_against_opponent(
        algo,
        heuristic_action,
        "启发式玩家",
        num_games=num_games,
    )


def evaluate_against_minimax(algo, num_games=200, level=MINIMAX_EVAL_LEVEL):
    return evaluate_against_opponent(
        algo,
        lambda obs: minimax_action(obs, level=level),
        f"expectiminimax(level={level})",
        num_games=num_games,
    )


def nested_get(d, path, default=None):
    cur = d
    for key in path.split("/"):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def training_record(result, iteration):
    env_stats = result.get("env_runners", {})
    if not env_stats:
        env_stats = result.get("sampler_results", {})
    learner = nested_get(result, "info/learner/main_policy/learner_stats", {}) or {}
    policy_rewards = env_stats.get("policy_reward_mean", {})

    return {
        "iteration": iteration,
        "time_total_s": result.get("time_total_s"),
        "num_env_steps_sampled": result.get("num_env_steps_sampled"),
        "episode_return_mean": env_stats.get("episode_return_mean"),
        "episode_reward_mean": env_stats.get("episode_reward_mean"),
        "episode_len_mean": env_stats.get("episode_len_mean"),
        "episodes_this_iter": env_stats.get("episodes_this_iter"),
        "main_policy_reward_mean": policy_rewards.get(TRAIN_POLICY_ID),
        "random_policy_reward_mean": policy_rewards.get(RANDOM_POLICY_ID),
        "heuristic_policy_reward_mean": policy_rewards.get(HEURISTIC_POLICY_ID),
        "minimax_policy_reward_mean": policy_rewards.get(MINIMAX_POLICY_ID),
        "hist_policy_0_reward_mean": policy_rewards.get("hist_policy_0"),
        "hist_policy_1_reward_mean": policy_rewards.get("hist_policy_1"),
        "hist_policy_2_reward_mean": policy_rewards.get("hist_policy_2"),
        "total_loss": learner.get("total_loss"),
        "policy_loss": learner.get("policy_loss"),
        "vf_loss": learner.get("vf_loss"),
        "entropy": learner.get("entropy"),
    }


def flatten_eval_stats(stats, iteration, checkpoint_path=None):
    first = stats.get("first_stats", {})
    second = stats.get("second_stats", {})

    return {
        "iteration": iteration,
        "opponent_name": stats.get("opponent_name"),
        "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
        "wins": stats.get("wins"),
        "draws": stats.get("draws"),
        "losses": stats.get("losses"),
        "win_rate": stats.get("win_rate"),
        "non_loss_rate": stats.get("non_loss_rate"),
        "avg_steps": stats.get("avg_steps"),
        "first_win": first.get("win"),
        "first_draw": first.get("draw"),
        "first_loss": first.get("loss"),
        "first_win_rate": stats.get("first_win_rate"),
        "first_non_loss_rate": stats.get("first_non_loss_rate"),
        "second_win": second.get("win"),
        "second_draw": second.get("draw"),
        "second_loss": second.get("loss"),
        "second_win_rate": stats.get("second_win_rate"),
        "second_non_loss_rate": stats.get("second_non_loss_rate"),
        "worst_role_win_rate": stats.get("worst_role_win_rate"),
        "worst_role_non_loss_rate": stats.get("worst_role_non_loss_rate"),
    }


def reason_rows(stats, iteration):
    return [
        {
            "iteration": iteration,
            "opponent_name": stats.get("opponent_name"),
            "reason": reason,
            "count": count,
        }
        for reason, count in (stats.get("reason_stats") or {}).items()
    ]


def selection_score(random_stats, heuristic_stats, minimax_stats, mode="robust"):
    if mode == "minimax_win":
        return (
            minimax_stats["win_rate"],
            minimax_stats["worst_role_win_rate"],
        )

    if mode == "minimax_worst":
        return (
            minimax_stats["worst_role_win_rate"],
            minimax_stats["win_rate"],
        )

    return (
        min(
            random_stats["worst_role_win_rate"],
            heuristic_stats["worst_role_win_rate"],
            minimax_stats["worst_role_win_rate"],
        ),
        min(
            random_stats["win_rate"],
            heuristic_stats["win_rate"],
            minimax_stats["win_rate"],
        ),
    )


def checkpoint_result_path(save_result):
    checkpoint = getattr(save_result, "checkpoint", None)
    if checkpoint is not None:
        path = getattr(checkpoint, "path", None)
        if path is not None:
            return str(path)
    return str(save_result)


def write_csv(path, rows):
    if not rows:
        return

    fieldnames = list(rows[0].keys())
    for row in rows[1:]:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_histories(
    train_history,
    eval_history,
    reason_history,
    training_csv,
    eval_csv,
    reason_csv,
):
    write_csv(training_csv, train_history)
    write_csv(eval_csv, eval_history)
    write_csv(reason_csv, reason_history)


def clone_obs(obs):
    return {key: np.asarray(value).copy() for key, value in obs.items()}


def legal_actions_from_obs(obs):
    mask = np.asarray(obs["action_mask"], dtype=np.float32)
    return np.flatnonzero(mask > 0.0).astype(int).tolist()


def setup_rollin_action(obs, rng, setup_policy="random"):
    legal = legal_actions_from_obs(obs)
    if not legal:
        return 0
    if setup_policy == "first":
        return int(legal[0])
    return int(rng.choice(legal))


def safe_model_action(algo, obs, fallback_action):
    legal = legal_actions_from_obs(obs)
    if not legal:
        return 0

    try:
        action = model_action(algo, obs)
    except Exception:
        action = fallback_action

    if action in legal:
        return int(action)
    return int(fallback_action if fallback_action in legal else legal[0])


def expert_rollin_action(algo, obs, teacher_action, rng, rollin_policy, teacher_prob):
    if rollin_policy == "teacher" or algo is None:
        return int(teacher_action)
    if rollin_policy == "model":
        return safe_model_action(algo, obs, teacher_action)
    if rng.random() < teacher_prob:
        return int(teacher_action)
    return safe_model_action(algo, obs, teacher_action)


def collect_labeled_expert_dataset(
    algo,
    num_episodes,
    level,
    seed=None,
    include_setup=False,
    max_examples=None,
    setup_policy="random",
    rollin_policy="teacher",
    rollin_teacher_prob=0.5,
    progress_every=50,
):
    """
    Collect state -> minimax-action labels.

    This is the Expert Iteration / DAgger-style part of the pipeline:
    the minimax teacher labels every play-phase state, while the roll-in
    policy controls which state distribution we see.
    """

    rng = random.Random(seed)
    dataset = []
    started_at = time.time()

    for episode_idx in range(num_episodes):
        env = EinsteinEnv(ENV_CONFIG)
        reset_seed = None if seed is None else seed + episode_idx
        obs, _ = env.reset(seed=reset_seed)
        episode_samples = []
        done = False

        while not done:
            player = env.current_player
            current_obs = obs.get(player)
            if current_obs is None:
                current_obs = env._get_obs(player)

            phase = int(np.asarray(current_obs.get("phase", [1])).reshape(-1)[0])
            legal = legal_actions_from_obs(current_obs)
            if not legal:
                action = 0
            elif phase == 0:
                action = setup_rollin_action(current_obs, rng, setup_policy)
                if include_setup:
                    episode_samples.append(
                        {
                            "obs": clone_obs(current_obs),
                            "action": int(action),
                            "player": player,
                        }
                    )
            else:
                teacher_action = minimax_action(current_obs, level=level)
                if teacher_action not in legal:
                    teacher_action = int(legal[0])
                action = expert_rollin_action(
                    algo,
                    current_obs,
                    teacher_action,
                    rng,
                    rollin_policy,
                    rollin_teacher_prob,
                )
                episode_samples.append(
                    {
                        "obs": clone_obs(current_obs),
                        "action": int(teacher_action),
                        "player": player,
                    }
                )

            obs, rewards, terminateds, truncateds, infos = env.step({player: action})
            done = terminateds["__all__"] or truncateds["__all__"]

        for sample in episode_samples:
            if env.winner is None:
                value_target = 0.0
            elif env.winner == sample["player"]:
                value_target = 1.0
            else:
                value_target = -1.0
            sample["value"] = value_target
            dataset.append(sample)

        if max_examples is not None and len(dataset) >= max_examples:
            return dataset[:max_examples]

        if progress_every > 0 and (
            (episode_idx + 1) % progress_every == 0
            or episode_idx + 1 == num_episodes
        ):
            elapsed = time.time() - started_at
            eps_per_sec = (episode_idx + 1) / elapsed if elapsed > 0 else 0.0
            print(
                "[expert_collect] "
                f"episodes={episode_idx + 1}/{num_episodes} | "
                f"samples={len(dataset)} | "
                f"last_steps={env.step_count} | "
                f"elapsed={elapsed / 60:.1f}min | "
                f"eps/s={eps_per_sec:.2f}",
                flush=True,
            )

    return dataset


def samples_to_torch_batch(samples, indices, device):
    keys = ("board", "dice", "candidates", "action_mask", "phase", "setup_piece")
    obs_batch = {}
    for key in keys:
        arr = np.stack([samples[i]["obs"][key] for i in indices])
        dtype = torch.float32 if key == "action_mask" else torch.long
        obs_batch[key] = torch.as_tensor(arr, dtype=dtype, device=device)

    actions = torch.as_tensor(
        [samples[i]["action"] for i in indices],
        dtype=torch.long,
        device=device,
    )
    values = torch.as_tensor(
        [samples[i]["value"] for i in indices],
        dtype=torch.float32,
        device=device,
    )
    return obs_batch, actions, values


def masked_cross_entropy(logits, actions, action_mask, label_smoothing=0.0):
    if label_smoothing <= 0.0:
        return torch.nn.functional.cross_entropy(logits, actions)

    log_probs = torch.nn.functional.log_softmax(logits, dim=1)
    legal_mask = action_mask.float()
    legal_count = legal_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    target = label_smoothing * legal_mask / legal_count
    rows = torch.arange(actions.shape[0], device=actions.device)
    target[rows, actions] += 1.0 - label_smoothing
    return -(target * log_probs).sum(dim=1).mean()


def expert_epoch_metrics(
    model,
    samples,
    indices,
    batch_size,
    device,
    value_loss_coeff,
    label_smoothing,
):
    if len(indices) == 0:
        return {
            "loss": None,
            "policy_loss": None,
            "value_loss": None,
            "action_acc": None,
        }

    model.eval()
    totals = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0}
    correct = 0
    seen = 0

    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            obs_batch, actions, values = samples_to_torch_batch(
                samples,
                batch_indices,
                device,
            )
            logits, _ = model({"obs": obs_batch}, [], None)
            policy_loss = masked_cross_entropy(
                logits,
                actions,
                obs_batch["action_mask"],
                label_smoothing=label_smoothing,
            )
            value_pred = model.value_function()
            value_loss = torch.nn.functional.mse_loss(value_pred, values)
            loss = policy_loss + value_loss_coeff * value_loss

            batch_n = len(batch_indices)
            totals["loss"] += float(loss.item()) * batch_n
            totals["policy_loss"] += float(policy_loss.item()) * batch_n
            totals["value_loss"] += float(value_loss.item()) * batch_n
            correct += int((logits.argmax(dim=1) == actions).sum().item())
            seen += batch_n

    return {
        "loss": totals["loss"] / seen,
        "policy_loss": totals["policy_loss"] / seen,
        "value_loss": totals["value_loss"] / seen,
        "action_acc": correct / seen,
    }


def sync_algorithm_weights(algo, policy_ids=None):
    weights = algo.get_policy(TRAIN_POLICY_ID).get_weights()
    algo.set_weights({TRAIN_POLICY_ID: weights})

    if policy_ids is None:
        policy_ids = [TRAIN_POLICY_ID]

    env_runner_group = getattr(algo, "env_runner_group", None)
    if env_runner_group is not None and hasattr(env_runner_group, "sync_weights"):
        try:
            env_runner_group.sync_weights(policies=policy_ids)
        except TypeError:
            env_runner_group.sync_weights()
        return

    workers = getattr(algo, "workers", None)
    if workers is not None and hasattr(workers, "sync_weights"):
        try:
            workers.sync_weights(policies=policy_ids)
        except TypeError:
            workers.sync_weights()


def supervised_pretrain_from_minimax(
    algo,
    num_episodes,
    epochs,
    batch_size,
    lr,
    level,
    seed=None,
    include_setup=False,
    max_examples=None,
    setup_policy="random",
    rollin_policy="teacher",
    rollin_teacher_prob=0.5,
    value_loss_coeff=0.25,
    label_smoothing=0.05,
    grad_clip=5.0,
    progress_every=50,
    phase_name="initial",
):
    if num_episodes <= 0 or epochs <= 0:
        return []

    print(
        "\n===== minimax 专家监督阶段 =====\n"
        f"phase={phase_name} | episodes={num_episodes} | "
        f"level={level} | rollin={rollin_policy} | "
        f"include_setup={include_setup}",
        flush=True,
    )
    samples = collect_labeled_expert_dataset(
        algo=algo,
        num_episodes=num_episodes,
        level=level,
        seed=seed,
        include_setup=include_setup,
        max_examples=max_examples,
        setup_policy=setup_policy,
        rollin_policy=rollin_policy,
        rollin_teacher_prob=rollin_teacher_prob,
        progress_every=progress_every,
    )
    if not samples:
        print("没有收集到专家样本，跳过监督阶段。", flush=True)
        return []

    policy = algo.get_policy(TRAIN_POLICY_ID)
    model = policy.model
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    rng = np.random.default_rng(seed)
    indices = np.arange(len(samples))
    rng.shuffle(indices)
    val_size = max(1, int(0.1 * len(indices))) if len(indices) >= 20 else 0
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]
    if len(train_indices) == 0:
        train_indices = indices
        val_indices = np.array([], dtype=np.int64)

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        rng.shuffle(train_indices)

        totals = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0}
        correct = 0
        seen = 0

        for start in range(0, len(train_indices), batch_size):
            batch_indices = train_indices[start : start + batch_size]
            obs_batch, actions, values = samples_to_torch_batch(
                samples,
                batch_indices,
                device,
            )

            logits, _ = model({"obs": obs_batch}, [], None)
            policy_loss = masked_cross_entropy(
                logits,
                actions,
                obs_batch["action_mask"],
                label_smoothing=label_smoothing,
            )
            value_pred = model.value_function()
            value_loss = torch.nn.functional.mse_loss(value_pred, values)
            loss = policy_loss + value_loss_coeff * value_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            batch_n = len(batch_indices)
            totals["loss"] += float(loss.item()) * batch_n
            totals["policy_loss"] += float(policy_loss.item()) * batch_n
            totals["value_loss"] += float(value_loss.item()) * batch_n
            correct += int((logits.argmax(dim=1) == actions).sum().item())
            seen += batch_n

        train_metrics = {
            "loss": totals["loss"] / seen,
            "policy_loss": totals["policy_loss"] / seen,
            "value_loss": totals["value_loss"] / seen,
            "action_acc": correct / seen,
        }
        val_metrics = expert_epoch_metrics(
            model,
            samples,
            val_indices,
            batch_size,
            device,
            value_loss_coeff,
            label_smoothing,
        )
        row = {
            "phase": phase_name,
            "epoch": epoch,
            "examples": len(samples),
            "train_examples": len(train_indices),
            "val_examples": len(val_indices),
            "rollin_policy": rollin_policy,
            "teacher_level": level,
            "train_loss": train_metrics["loss"],
            "train_policy_loss": train_metrics["policy_loss"],
            "train_value_loss": train_metrics["value_loss"],
            "train_action_acc": train_metrics["action_acc"],
            "val_loss": val_metrics["loss"],
            "val_policy_loss": val_metrics["policy_loss"],
            "val_value_loss": val_metrics["value_loss"],
            "val_action_acc": val_metrics["action_acc"],
        }
        history.append(row)
        print(
            f"[expert:{phase_name}:{epoch:02d}] "
            f"loss={train_metrics['loss']:.4f} | "
            f"acc={train_metrics['action_acc']:.3f} | "
            f"val_acc={val_metrics['action_acc']}",
            flush=True,
        )

    sync_algorithm_weights(algo, [TRAIN_POLICY_ID])
    return history


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Einstein PPO with mixed baseline opponents."
    )
    parser.add_argument("--train-iters", type=int, default=1000)
    parser.add_argument("--eval-games", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument(
        "--save-train-every",
        type=int,
        default=10,
        help="Write training_history.csv every N PPO iterations; 0 only saves during evaluation.",
    )
    parser.add_argument("--periodic-eval-games", type=int, default=500)
    parser.add_argument(
        "--periodic-eval-opponents",
        choices=PERIODIC_EVAL_OPPONENT_MODES,
        default="all",
        help="Use all opponents for periodic eval, or only minimax for faster target selection.",
    )
    parser.add_argument("--num-env-runners", type=int, default=2)
    parser.add_argument("--num-gpus", type=float, default=0)
    parser.add_argument("--train-batch-size", type=int, default=4000)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--num-epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--entropy-coeff", type=float, default=0.01)
    parser.add_argument(
        "--entropy-coeff-schedule",
        default=None,
        help=(
            "Optional RLlib entropy schedule as 'timestep:coeff,timestep:coeff'. "
            "Example: '0:0.005,500000:0.001,1500000:0.0'."
        ),
    )
    parser.add_argument(
        "--clip-param",
        type=float,
        default=None,
        help="Optional PPO policy clip parameter; leave unset for RLlib default.",
    )
    parser.add_argument(
        "--kl-coeff",
        type=float,
        default=None,
        help="Optional PPO KL loss coefficient; leave unset for RLlib default.",
    )
    parser.add_argument(
        "--kl-target",
        type=float,
        default=None,
        help="Optional PPO target KL; leave unset for RLlib default.",
    )
    parser.add_argument(
        "--vf-loss-coeff",
        type=float,
        default=None,
        help="Optional PPO value loss coefficient; leave unset for RLlib default.",
    )
    parser.add_argument(
        "--vf-clip-param",
        type=float,
        default=None,
        help="Optional PPO value-function clip parameter; leave unset for RLlib default.",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=None,
        help="Optional PPO gradient clipping threshold; leave unset for RLlib default.",
    )
    parser.add_argument(
        "--use-kl-loss",
        action="store_true",
        default=None,
        help="Enable PPO KL loss explicitly when using conservative fine-tuning.",
    )
    parser.add_argument(
        "--model-arch",
        choices=MODEL_ARCHES,
        default="mlp",
        help="Neural network architecture for the trainable policy.",
    )
    parser.add_argument(
        "--setup-mode",
        choices=SETUP_MODES,
        default="learned",
        help=(
            "Setup handling: learned = full rules with setup actions; "
            "fixed = standard deterministic setup without setup actions; "
            "random = random automatic setup without setup actions."
        ),
    )
    parser.add_argument("--minimax-train-level", type=int, default=MINIMAX_TRAIN_LEVEL)
    parser.add_argument("--minimax-eval-level", type=int, default=MINIMAX_EVAL_LEVEL)
    parser.add_argument(
        "--opponent-scheme",
        choices=OPPONENT_SCHEMES,
        default="mixed",
        help="Training opponent selection: mixed pool or minimax-only.",
    )
    parser.add_argument(
        "--history-update-mode",
        choices=HISTORY_UPDATE_MODES,
        default="current",
        help="Whether history opponents track the current policy or the best policy so far.",
    )
    parser.add_argument(
        "--best-selection",
        choices=BEST_SELECTION_MODES,
        default="robust",
        help="Metric used to choose the checkpoint restored for final evaluation.",
    )
    parser.add_argument(
        "--early-stop-patience-evals",
        type=int,
        default=0,
        help=(
            "Stop PPO fine-tuning after this many periodic evaluations without "
            "a new best checkpoint. 0 disables early stopping."
        ),
    )
    parser.add_argument(
        "--early-stop-min-iters",
        type=int,
        default=0,
        help="Do not early-stop before this PPO iteration.",
    )
    parser.add_argument(
        "--expert-pretrain-episodes",
        type=int,
        default=0,
        help="Episodes used for minimax-labeled supervised warm start before PPO.",
    )
    parser.add_argument("--expert-pretrain-epochs", type=int, default=6)
    parser.add_argument("--expert-pretrain-batch-size", type=int, default=512)
    parser.add_argument("--expert-pretrain-lr", type=float, default=3e-4)
    parser.add_argument(
        "--expert-pretrain-level",
        type=int,
        default=MINIMAX_EVAL_LEVEL,
        help="Minimax level used as the supervised teacher.",
    )
    parser.add_argument(
        "--expert-pretrain-max-examples",
        type=int,
        default=0,
        help="Optional cap on supervised examples; 0 means no cap.",
    )
    parser.add_argument(
        "--expert-rollin-policy",
        choices=EXPERT_ROLLIN_POLICIES,
        default="teacher",
        help="Policy that plays games while collecting initial expert labels.",
    )
    parser.add_argument(
        "--expert-rollin-teacher-prob",
        type=float,
        default=0.5,
        help="Teacher roll-in probability when --expert-rollin-policy=mixed.",
    )
    parser.add_argument(
        "--expert-include-setup",
        action="store_true",
        help="Also imitate setup actions; off by default to keep setup exploratory.",
    )
    parser.add_argument(
        "--expert-setup-policy",
        choices=EXPERT_SETUP_POLICIES,
        default="random",
        help="Legal setup policy used while collecting expert games.",
    )
    parser.add_argument("--expert-value-loss-coeff", type=float, default=0.25)
    parser.add_argument("--expert-label-smoothing", type=float, default=0.05)
    parser.add_argument("--expert-grad-clip", type=float, default=5.0)
    parser.add_argument(
        "--expert-progress-every",
        type=int,
        default=50,
        help="Print expert dataset collection progress every N episodes; 0 disables it.",
    )
    parser.add_argument(
        "--expert-refresh-every",
        type=int,
        default=0,
        help="Run a small DAgger-style supervised refresh every N PPO iterations.",
    )
    parser.add_argument("--expert-refresh-episodes", type=int, default=0)
    parser.add_argument("--expert-refresh-epochs", type=int, default=2)
    parser.add_argument(
        "--expert-refresh-rollin-policy",
        choices=EXPERT_ROLLIN_POLICIES,
        default="mixed",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--restore-checkpoint",
        default=None,
        help="Optional checkpoint path to restore before training.",
    )
    parser.add_argument(
        "--skip-final-eval",
        action="store_true",
        help="Save CSV/checkpoints but skip the final random/heuristic/minimax evaluation.",
    )
    parser.add_argument(
        "--checkpoint-root",
        default="./checkpoints_einstein_setup",
        help="Directory where checkpoints are saved.",
    )
    parser.add_argument(
        "--output-dir",
        default="./notebook_outputs/einstein",
        help="Directory where CSV/JSON outputs are saved.",
    )
    return parser.parse_args()


def parse_entropy_coeff_schedule(schedule_text):
    if schedule_text is None:
        return None
    text = schedule_text.strip()
    if not text or text.lower() in {"none", "null", "off"}:
        return None

    schedule = []
    for item in text.split(","):
        point = item.strip()
        if not point:
            continue
        if ":" not in point:
            raise ValueError(
                "Entropy schedule points must use 'timestep:coeff' format; "
                f"got {point!r}."
            )
        timestep_text, coeff_text = point.split(":", 1)
        timestep = int(float(timestep_text.strip()))
        coeff = float(coeff_text.strip())
        if timestep < 0:
            raise ValueError("Entropy schedule timesteps must be non-negative.")
        if coeff < 0:
            raise ValueError("Entropy coefficients must be non-negative.")
        schedule.append([timestep, coeff])

    if not schedule:
        return None
    if schedule[0][0] != 0:
        raise ValueError("Entropy schedule must start at timestep 0.")
    for prev, curr in zip(schedule, schedule[1:]):
        if curr[0] <= prev[0]:
            raise ValueError("Entropy schedule timesteps must be strictly increasing.")
    return schedule


def build_ppo_config(
    env_name="einstein_env",
    model_name="einstein_action_mask_model",
    include_heuristic_policy=True,
    include_minimax_policy=True,
    num_env_runners=2,
    num_gpus=0,
    train_batch_size=4000,
    minibatch_size=256,
    num_epochs=10,
    lr=1e-4,
    entropy_coeff=0.01,
    entropy_coeff_schedule=None,
    clip_param=None,
    kl_coeff=None,
    kl_target=None,
    vf_loss_coeff=None,
    vf_clip_param=None,
    grad_clip=None,
    use_kl_loss=None,
    model_arch="mlp",
    minimax_train_level=MINIMAX_TRAIN_LEVEL,
    opponent_scheme="mixed",
    seed=None,
):
    register_env(env_name, env_creator)
    if model_arch == "rescnn":
        model_cls = EinsteinResCNNActionMaskModel
        model_name = "einstein_rescnn_action_mask_model"
    elif model_arch == "cnn":
        model_cls = EinsteinCNNActionMaskModel
        model_name = "einstein_cnn_action_mask_model"
    else:
        model_cls = EinsteinActionMaskModel
    ModelCatalog.register_custom_model(model_name, model_cls)

    temp_env = EinsteinEnv(ENV_CONFIG)
    obs_space = temp_env.observation_space
    act_space = temp_env.action_space
    policies = {
        TRAIN_POLICY_ID: PolicySpec(None, obs_space, act_space, {}),
        RANDOM_POLICY_ID: PolicySpec(
            policy_class=RandomMaskedPolicy,
            observation_space=obs_space,
            action_space=act_space,
            config={},
        ),
        **{
            pid: PolicySpec(None, obs_space, act_space, {})
            for pid in HISTORY_POLICY_IDS
        },
    }

    if include_heuristic_policy:
        policies[HEURISTIC_POLICY_ID] = PolicySpec(
            policy_class=HeuristicMaskedPolicy,
            observation_space=obs_space,
            action_space=act_space,
            config={},
        )

    if include_minimax_policy:
        policies[MINIMAX_POLICY_ID] = PolicySpec(
            policy_class=EinsteinMinimaxPolicy,
            observation_space=obs_space,
            action_space=act_space,
            config={"level": minimax_train_level},
        )

    training_kwargs = {
        "gamma": 0.99,
        "lr": lr,
        "train_batch_size": train_batch_size,
        "minibatch_size": minibatch_size,
        "num_epochs": num_epochs,
        "entropy_coeff": entropy_coeff,
        "model": {"custom_model": model_name},
    }
    if entropy_coeff_schedule is not None:
        training_kwargs["entropy_coeff_schedule"] = entropy_coeff_schedule
    optional_training_kwargs = {
        "clip_param": clip_param,
        "kl_coeff": kl_coeff,
        "kl_target": kl_target,
        "vf_loss_coeff": vf_loss_coeff,
        "vf_clip_param": vf_clip_param,
        "grad_clip": grad_clip,
        "use_kl_loss": use_kl_loss,
    }
    training_kwargs.update(
        {
            key: value
            for key, value in optional_training_kwargs.items()
            if value is not None
        }
    )

    return (
        PPOConfig()
        .api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        .environment(env=env_name, env_config=ENV_CONFIG)
        .framework("torch")
        .env_runners(
            num_env_runners=num_env_runners,
            num_gpus_per_env_runner=0,
        )
        .resources(num_gpus=num_gpus)
        .training(**training_kwargs)
        .multi_agent(
            policies=policies,
            policy_mapping_fn=make_policy_mapping_fn(opponent_scheme),
            policies_to_train=[TRAIN_POLICY_ID],
        )
        .debugging(seed=seed)
    )


if __name__ == "__main__":
    args = parse_args()
    TRAIN_ITERS = args.train_iters
    EVAL_GAMES = args.eval_games
    EVAL_EVERY = args.eval_every
    PERIODIC_EVAL_GAMES = args.periodic_eval_games
    minimax_eval_level = args.minimax_eval_level
    active_env_config = apply_setup_mode(args.setup_mode)
    entropy_coeff_schedule = parse_entropy_coeff_schedule(args.entropy_coeff_schedule)
    effective_entropy_coeff = (
        entropy_coeff_schedule[0][1]
        if entropy_coeff_schedule is not None
        else args.entropy_coeff
    )

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    CHECKPOINT_ROOT = Path(args.checkpoint_root).absolute()
    OUTPUT_DIR = Path(args.output_dir)
    TRAINING_CSV = OUTPUT_DIR / "training_history.csv"
    EVAL_CSV = OUTPUT_DIR / "eval_history.csv"
    REASON_CSV = OUTPUT_DIR / "reason_history.csv"
    EXPERT_CSV = OUTPUT_DIR / "expert_pretrain_history.csv"
    FINAL_STATS_JSON = OUTPUT_DIR / "final_stats.json"

    print("========================================")
    print(f"检测到 GPU 数量: {torch.cuda.device_count()}")
    print(f"PyTorch CUDA 是否可用: {torch.cuda.is_available()}")
    print("========================================")

    ray.init(ignore_reinit_error=True, include_dashboard=False)

    config = build_ppo_config(
        num_env_runners=args.num_env_runners,
        num_gpus=args.num_gpus,
        train_batch_size=args.train_batch_size,
        minibatch_size=args.minibatch_size,
        num_epochs=args.num_epochs,
        lr=args.lr,
        entropy_coeff=effective_entropy_coeff,
        entropy_coeff_schedule=entropy_coeff_schedule,
        clip_param=args.clip_param,
        kl_coeff=args.kl_coeff,
        kl_target=args.kl_target,
        vf_loss_coeff=args.vf_loss_coeff,
        vf_clip_param=args.vf_clip_param,
        grad_clip=args.grad_clip,
        use_kl_loss=args.use_kl_loss,
        model_arch=args.model_arch,
        minimax_train_level=args.minimax_train_level,
        opponent_scheme=args.opponent_scheme,
        seed=args.seed,
    )

    algo = config.build_algo()
    if args.restore_checkpoint:
        print(f"恢复 checkpoint 后继续训练: {args.restore_checkpoint}", flush=True)
        algo.restore(args.restore_checkpoint)

    print("开始训练 Einstein PPO...")
    print(f"对手池模式: {args.opponent_scheme}")
    print(f"历史池更新模式: {args.history_update_mode}")
    print(f"最佳 checkpoint 选择标准: {args.best_selection}")
    print(f"周期评估对手: {args.periodic_eval_opponents}")
    print(f"模型结构: {args.model_arch}")
    print(f"setup 模式: {args.setup_mode} | env_config: {active_env_config}")
    print(f"学习率: {args.lr}")
    print(f"entropy_coeff: {effective_entropy_coeff}")
    print(f"entropy_coeff_schedule: {entropy_coeff_schedule}")
    print(
        "PPO 约束: "
        f"clip_param={args.clip_param}, "
        f"kl_coeff={args.kl_coeff}, "
        f"kl_target={args.kl_target}, "
        f"vf_loss_coeff={args.vf_loss_coeff}, "
        f"vf_clip_param={args.vf_clip_param}, "
        f"grad_clip={args.grad_clip}, "
        f"use_kl_loss={args.use_kl_loss}"
    )
    if args.expert_pretrain_episodes > 0:
        print(
            "专家预训练: "
            f"{args.expert_pretrain_episodes} episodes, "
            f"{args.expert_pretrain_epochs} epochs, "
            f"teacher level={args.expert_pretrain_level}"
        )

    CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"checkpoint 保存目录: {CHECKPOINT_ROOT}")
    print(f"训练输出目录: {OUTPUT_DIR.absolute()}")

    expert_history = []
    if args.expert_pretrain_episodes > 0:
        expert_history.extend(
            supervised_pretrain_from_minimax(
                algo=algo,
                num_episodes=args.expert_pretrain_episodes,
                epochs=args.expert_pretrain_epochs,
                batch_size=args.expert_pretrain_batch_size,
                lr=args.expert_pretrain_lr,
                level=args.expert_pretrain_level,
                seed=args.seed,
                include_setup=args.expert_include_setup,
                max_examples=args.expert_pretrain_max_examples or None,
                setup_policy=args.expert_setup_policy,
                rollin_policy=args.expert_rollin_policy,
                rollin_teacher_prob=args.expert_rollin_teacher_prob,
                value_loss_coeff=args.expert_value_loss_coeff,
                label_smoothing=args.expert_label_smoothing,
                grad_clip=args.expert_grad_clip,
                progress_every=args.expert_progress_every,
                phase_name="initial",
            )
        )
        write_csv(EXPERT_CSV, expert_history)

    main_weights = algo.get_policy(TRAIN_POLICY_ID).get_weights()
    algo.set_weights({pid: main_weights for pid in HISTORY_POLICY_IDS})

    best_score = -1.0
    best_win_rate = -1.0
    best_checkpoint_path = None
    best_main_weights = None
    no_improve_evals = 0
    early_stop_triggered = False
    early_stop_iteration = None
    history_update_idx = 0
    train_history = []
    eval_history = []
    reason_history = []

    for i in range(TRAIN_ITERS):
        result = algo.train()
        iteration = i + 1
        train_history.append(training_record(result, iteration))

        if iteration % 10 == 0:
            rec = train_history[-1]
            print(
                f"[{iteration:04d}] "
                f"return_mean={rec['episode_return_mean']} | "
                f"len_mean={rec['episode_len_mean']} | "
                f"main_reward={rec['main_policy_reward_mean']}"
            )

        if args.save_train_every > 0 and iteration % args.save_train_every == 0:
            write_csv(TRAINING_CSV, train_history)

        if (
            args.expert_refresh_every > 0
            and args.expert_refresh_episodes > 0
            and iteration % args.expert_refresh_every == 0
        ):
            expert_history.extend(
                supervised_pretrain_from_minimax(
                    algo=algo,
                    num_episodes=args.expert_refresh_episodes,
                    epochs=args.expert_refresh_epochs,
                    batch_size=args.expert_pretrain_batch_size,
                    lr=args.expert_pretrain_lr,
                    level=args.expert_pretrain_level,
                    seed=None if args.seed is None else args.seed + 100000 + iteration,
                    include_setup=args.expert_include_setup,
                    max_examples=args.expert_pretrain_max_examples or None,
                    setup_policy=args.expert_setup_policy,
                    rollin_policy=args.expert_refresh_rollin_policy,
                    rollin_teacher_prob=args.expert_rollin_teacher_prob,
                    value_loss_coeff=args.expert_value_loss_coeff,
                    label_smoothing=args.expert_label_smoothing,
                    grad_clip=args.expert_grad_clip,
                    progress_every=args.expert_progress_every,
                    phase_name=f"refresh_{iteration}",
                )
            )
            write_csv(EXPERT_CSV, expert_history)

        if iteration % EVAL_EVERY == 0:
            print(f"\n===== 第 {iteration} 轮后开始评估 =====")
            random_stats = None
            heuristic_stats = None
            if args.periodic_eval_opponents == "all":
                random_stats = evaluate_against_random(
                    algo,
                    num_games=PERIODIC_EVAL_GAMES,
                )
                heuristic_stats = evaluate_against_heuristic(
                    algo,
                    num_games=PERIODIC_EVAL_GAMES,
                )
            minimax_stats = evaluate_against_minimax(
                algo,
                num_games=PERIODIC_EVAL_GAMES,
                level=minimax_eval_level,
            )

            checkpoint_dir = CHECKPOINT_ROOT / f"iter_{iteration:04d}"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_result = algo.save(str(checkpoint_dir))
            checkpoint_path = checkpoint_result_path(checkpoint_result)
            print(f"已保存 checkpoint: {checkpoint_path}")

            if random_stats is not None:
                eval_history.append(
                    flatten_eval_stats(random_stats, iteration, checkpoint_path)
                )
                reason_history.extend(reason_rows(random_stats, iteration))
            if heuristic_stats is not None:
                eval_history.append(
                    flatten_eval_stats(heuristic_stats, iteration, checkpoint_path)
                )
                reason_history.extend(reason_rows(heuristic_stats, iteration))
            eval_history.append(
                flatten_eval_stats(minimax_stats, iteration, checkpoint_path)
            )
            reason_history.extend(reason_rows(minimax_stats, iteration))

            if random_stats is None or heuristic_stats is None:
                if args.best_selection == "minimax_win":
                    score, win_rate = (
                        minimax_stats["win_rate"],
                        minimax_stats["worst_role_win_rate"],
                    )
                else:
                    score, win_rate = (
                        minimax_stats["worst_role_win_rate"],
                        minimax_stats["win_rate"],
                    )
            else:
                score, win_rate = selection_score(
                    random_stats,
                    heuristic_stats,
                    minimax_stats,
                    mode=args.best_selection,
                )
            improved = score > best_score or (
                score == best_score and win_rate > best_win_rate
            )
            if improved:
                best_score = score
                best_win_rate = win_rate
                best_checkpoint_path = checkpoint_path
                best_main_weights = algo.get_policy(TRAIN_POLICY_ID).get_weights()
                no_improve_evals = 0
                print(
                    "新的最佳模型！"
                    f"selection_score = {best_score:.3f} | "
                    f"selection_tie_break = {best_win_rate:.3f}"
                )
            else:
                no_improve_evals += 1
                print(
                    "本次未刷新最佳模型："
                    f"no_improve_evals={no_improve_evals}, "
                    f"current_score={score:.3f}, "
                    f"best_score={best_score:.3f}"
                )

            target_hist_pid = HISTORY_POLICY_IDS[history_update_idx % HISTORY_POOL_SIZE]
            main_weights = algo.get_policy(TRAIN_POLICY_ID).get_weights()
            history_weights = main_weights
            if args.history_update_mode == "best" and best_main_weights is not None:
                history_weights = best_main_weights
            algo.set_weights({target_hist_pid: history_weights})
            print(f"已将 {args.history_update_mode} policy 同步到 {target_hist_pid}")
            history_update_idx += 1

            save_histories(
                train_history,
                eval_history,
                reason_history,
                TRAINING_CSV,
                EVAL_CSV,
                REASON_CSV,
            )
            if (
                args.early_stop_patience_evals > 0
                and iteration >= args.early_stop_min_iters
                and no_improve_evals >= args.early_stop_patience_evals
            ):
                early_stop_triggered = True
                early_stop_iteration = iteration
                print(
                    "触发 early stopping："
                    f"iteration={iteration}, "
                    f"no_improve_evals={no_improve_evals}, "
                    f"patience={args.early_stop_patience_evals}"
                )
                break

    final_checkpoint_dir = CHECKPOINT_ROOT / "final"
    final_checkpoint_dir.mkdir(parents=True, exist_ok=True)
    final_checkpoint = checkpoint_result_path(algo.save(str(final_checkpoint_dir)))
    print(f"\n最终 checkpoint 已保存: {final_checkpoint}")
    print(f"\n最佳 checkpoint: {best_checkpoint_path}")
    print(f"最佳选择分数: {best_score:.3f}")
    print(f"最佳选择 tie-break: {best_win_rate:.3f}")

    if args.skip_final_eval:
        with open(FINAL_STATS_JSON, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "env_config": ENV_CONFIG,
                    "setup_mode": args.setup_mode,
                    "opponent_scheme": args.opponent_scheme,
                    "history_update_mode": args.history_update_mode,
                    "best_selection": args.best_selection,
                    "periodic_eval_opponents": args.periodic_eval_opponents,
                    "model_arch": args.model_arch,
                    "lr": args.lr,
                    "entropy_coeff": effective_entropy_coeff,
                    "entropy_coeff_schedule": entropy_coeff_schedule,
                    "ppo_constraints": {
                        "clip_param": args.clip_param,
                        "kl_coeff": args.kl_coeff,
                        "kl_target": args.kl_target,
                        "vf_loss_coeff": args.vf_loss_coeff,
                        "vf_clip_param": args.vf_clip_param,
                        "grad_clip": args.grad_clip,
                        "use_kl_loss": args.use_kl_loss,
                    },
                    "restore_checkpoint": args.restore_checkpoint,
                    "final_checkpoint": str(final_checkpoint),
                    "best_checkpoint": str(best_checkpoint_path)
                    if best_checkpoint_path
                    else None,
                    "best_score": best_score,
                    "best_win_rate": best_win_rate,
                    "early_stopping": {
                        "patience_evals": args.early_stop_patience_evals,
                        "min_iters": args.early_stop_min_iters,
                        "triggered": early_stop_triggered,
                        "iteration": early_stop_iteration,
                    },
                    "final_eval_skipped": True,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        save_histories(
            train_history,
            eval_history,
            reason_history,
            TRAINING_CSV,
            EVAL_CSV,
            REASON_CSV,
        )
        algo.stop()
        ray.shutdown()
        raise SystemExit(0)

    algo.stop()

    if best_checkpoint_path is None:
        print("没有找到最佳 checkpoint，跳过最终评估。")
        save_histories(
            train_history,
            eval_history,
            reason_history,
            TRAINING_CSV,
            EVAL_CSV,
            REASON_CSV,
        )
        ray.shutdown()
    else:
        best_algo = config.build_algo()
        print(f"开始恢复最佳 checkpoint 进行最终评估: {best_checkpoint_path}", flush=True)
        best_algo.restore(best_checkpoint_path)

        print("最终评估 1/3: 对随机玩家", flush=True)
        final_random_stats = evaluate_against_random(best_algo, num_games=EVAL_GAMES)
        print("最终评估 2/3: 对启发式玩家", flush=True)
        final_heuristic_stats = evaluate_against_heuristic(
            best_algo, num_games=EVAL_GAMES
        )
        print(
            f"最终评估 3/3: 对 expectiminimax(level={minimax_eval_level})",
            flush=True,
        )
        final_minimax_stats = evaluate_against_minimax(
            best_algo,
            num_games=EVAL_GAMES,
            level=minimax_eval_level,
        )
        print(f"最佳模型最终随机胜率: {final_random_stats['win_rate']:.3f}")
        print(f"最佳模型最终启发式胜率: {final_heuristic_stats['win_rate']:.3f}")
        print(f"最佳模型最终 expectiminimax 胜率: {final_minimax_stats['win_rate']:.3f}")
        print(
            "最佳模型最终鲁棒先后手最弱胜率: "
            f"{min(final_random_stats['worst_role_win_rate'], final_heuristic_stats['worst_role_win_rate'], final_minimax_stats['worst_role_win_rate']):.3f}"
        )

        with open(FINAL_STATS_JSON, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "env_config": ENV_CONFIG,
                    "setup_mode": args.setup_mode,
                    "opponent_scheme": args.opponent_scheme,
                    "history_update_mode": args.history_update_mode,
                    "best_selection": args.best_selection,
                    "periodic_eval_opponents": args.periodic_eval_opponents,
                    "save_train_every": args.save_train_every,
                    "model_arch": args.model_arch,
                    "lr": args.lr,
                    "entropy_coeff": effective_entropy_coeff,
                    "entropy_coeff_schedule": entropy_coeff_schedule,
                    "ppo_constraints": {
                        "clip_param": args.clip_param,
                        "kl_coeff": args.kl_coeff,
                        "kl_target": args.kl_target,
                        "vf_loss_coeff": args.vf_loss_coeff,
                        "vf_clip_param": args.vf_clip_param,
                        "grad_clip": args.grad_clip,
                        "use_kl_loss": args.use_kl_loss,
                    },
                    "expert_pretrain": {
                        "episodes": args.expert_pretrain_episodes,
                        "epochs": args.expert_pretrain_epochs,
                        "batch_size": args.expert_pretrain_batch_size,
                        "lr": args.expert_pretrain_lr,
                        "teacher_level": args.expert_pretrain_level,
                        "rollin_policy": args.expert_rollin_policy,
                        "rollin_teacher_prob": args.expert_rollin_teacher_prob,
                        "include_setup": args.expert_include_setup,
                        "setup_policy": args.expert_setup_policy,
                        "value_loss_coeff": args.expert_value_loss_coeff,
                        "label_smoothing": args.expert_label_smoothing,
                        "progress_every": args.expert_progress_every,
                        "refresh_every": args.expert_refresh_every,
                        "refresh_episodes": args.expert_refresh_episodes,
                        "refresh_epochs": args.expert_refresh_epochs,
                        "refresh_rollin_policy": args.expert_refresh_rollin_policy,
                    },
                    "final_checkpoint": str(final_checkpoint),
                    "best_checkpoint": str(best_checkpoint_path),
                    "best_score": best_score,
                    "best_win_rate": best_win_rate,
                    "early_stopping": {
                        "patience_evals": args.early_stop_patience_evals,
                        "min_iters": args.early_stop_min_iters,
                        "triggered": early_stop_triggered,
                        "iteration": early_stop_iteration,
                    },
                    "final_stats": {
                        "random_player": final_random_stats,
                        "heuristic_player": final_heuristic_stats,
                        "expectiminimax_player": final_minimax_stats,
                    },
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        save_histories(
            train_history,
            eval_history,
            reason_history,
            TRAINING_CSV,
            EVAL_CSV,
            REASON_CSV,
        )
        best_algo.stop()
        ray.shutdown()
