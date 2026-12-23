"""High-speed inference and optional PUCT search engine for Salmon."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import chess
import numpy as np
import torch
import torch.nn.functional as F

from .checkpoint import load_checkpoint
from .encoding import (
    NUM_MOVES,
    boards_to_tensors,
    decode_move,
    encode_move,
    legal_move_mask,
)
from .model import SalmonModel


@dataclass
class MovePrediction:
    move: chess.Move
    win_prob: float
    wdl: Tuple[float, float, float]
    top_moves: List[Tuple[str, float, Optional[float]]]  # (uci, policy_prob, q_win_prob)
    nodes: int = 1


class _PUCTNode:
    __slots__ = ("prior", "visits", "value_sum", "children", "expanded", "terminal_value")

    def __init__(self, prior: float = 0.0):
        self.prior: float = prior
        self.visits: int = 0
        self.value_sum: float = 0.0
        self.children: Dict[chess.Move, "_PUCTNode"] = {}
        self.expanded: bool = False
        self.terminal_value: Optional[float] = None  # in [0, 1] from node's side-to-move POV

    @property
    def q_value(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else 0.5


class SalmonEngine:
    """Inference wrapper supporting pure 1-forward-pass prediction, Policy+Q fusion, and PUCT search."""

    def __init__(
        self,
        model: SalmonModel,
        device: Union[str, torch.device] = "cuda" if torch.cuda.is_available() else "cpu",
        use_bf16: bool = True,
        q_fusion_alpha: float = 0.0,
    ):
        self.device = torch.device(device)
        self.use_bf16 = use_bf16 and (self.device.type == "cuda")
        self.model = model.to(self.device)
        self.model.eval()
        self.q_fusion_alpha = q_fusion_alpha

    @classmethod
    def from_pretrained(
        cls,
        ckpt_dir: str,
        device: Optional[str] = None,
        use_bf16: bool = True,
        q_fusion_alpha: float = 0.0,
    ) -> "SalmonEngine":
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = load_checkpoint(ckpt_dir, device=dev)
        return cls(model, device=dev, use_bf16=use_bf16, q_fusion_alpha=q_fusion_alpha)

    @torch.inference_mode()
    def evaluate_batch(
        self,
        boards: List[chess.Board],
    ) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray]:
        """Run a single batched forward pass on a list of chess.Boards.

        Returns:
            policy_logits: float32 [B, 1880]
            q_probs: float32 [B, 1880] in [0, 1] (or None if model has no Q-head)
            win_probs: float32 [B] in [0, 1]
            wdl_probs: float32 [B, 3]
        """
        sq, meta, ep = boards_to_tensors(boards, device=self.device)
        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.use_bf16,
        ):
            out = self.model(sq, meta, ep, return_aux=False)

        pol = out["policy_logits"].float().cpu().numpy()
        wp = out["win_prob"].float().cpu().numpy()
        wdl = F.softmax(out["wdl_logits"].float(), dim=-1).cpu().numpy()
        q_probs = torch.sigmoid(out["q_logits"].float()).cpu().numpy() if "q_logits" in out else None
        return pol, q_probs, wp, wdl

    def _combine_scores(
        self,
        pol_logits: np.ndarray,
        q_probs: Optional[np.ndarray],
        mask: np.ndarray,
        q_fusion_alpha: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute masked legal policy probabilities and fused selection scores."""
        alpha = self.q_fusion_alpha if q_fusion_alpha is None else q_fusion_alpha
        masked_pol = np.where(mask, pol_logits, -1e9)
        m = masked_pol.max()
        exps = np.where(mask, np.exp(masked_pol - m), 0.0)
        pol_probs = exps / max(exps.sum(), 1e-12)

        if alpha != 0.0 and q_probs is not None:
            # Fuse log policy probability with action-value Q-head logit / win-prob
            log_p = np.where(mask, masked_pol - m - math.log(max(exps.sum(), 1e-12)), -1e9)
            q_clipped = np.clip(q_probs, 1e-4, 1.0 - 1e-4)
            q_logit = np.log(q_clipped / (1.0 - q_clipped))
            scores = np.where(mask, log_p + alpha * q_logit, -1e9)
        else:
            scores = masked_pol
        return pol_probs, scores

    def predict_move(
        self,
        board: Union[chess.Board, str],
        search_nodes: int = 1,
        rerank_top_k: int = 0,
        q_fusion_alpha: Optional[float] = None,
        c_puct: float = 1.75,
        temperature: float = 0.0,
        top_k: int = 5,
    ) -> MovePrediction:
        """Predict the best next move for a board (or FEN string).

        search_nodes=1, rerank_top_k=0: pure single-forward-pass next-move prediction.
        search_nodes=1, rerank_top_k=K: single-batch 1-ply value-verified reranking of top-K policy moves (~1.5 ms on GPU).
        search_nodes>1: GPU-batched PUCT tree search with transposition cache using Salmon's Policy + Value heads.
        """
        if isinstance(board, str):
            board = chess.Board(board)
        if not any(board.legal_moves):
            raise ValueError(f"No legal moves in position: {board.fen()}")

        if search_nodes > 1:
            return self._puct_search(
                board,
                num_nodes=search_nodes,
                c_puct=c_puct,
                q_fusion_alpha=q_fusion_alpha,
                top_k=top_k,
            )

        pol_logits_b, q_probs_b, wp_b, wdl_b = self.evaluate_batch([board])
        pol_logits = pol_logits_b[0]
        q_probs = q_probs_b[0] if q_probs_b is not None else None
        wp = float(wp_b[0])
        wdl = tuple(float(x) for x in wdl_b[0])
        mask = legal_move_mask(board)
        pol_probs, scores = self._combine_scores(pol_logits, q_probs, mask, q_fusion_alpha)

        legal_indices = np.flatnonzero(mask)
        is_black = board.turn == chess.BLACK

        if rerank_top_k > 1 and len(legal_indices) > 1:
            k_eff = min(rerank_top_k, len(legal_indices))
            cand_indices = legal_indices[np.argsort(scores[legal_indices])[::-1][:k_eff]]
            cand_moves = [decode_move(int(i), is_black) for i in cand_indices]
            child_boards = []
            child_eval_indices = []
            cand_wps = np.zeros(k_eff, dtype=np.float64)
            for j, mv in enumerate(cand_moves):
                b2 = board.copy(stack=True)
                b2.push(mv)
                tv = self._terminal_value_stm(b2)
                if tv == 0.0:
                    # Delivered checkmate. Return it here: in the blend below, the policy tie-breaker
                    # could rank a merely winning move with a higher prior above it.
                    return MovePrediction(
                        move=mv,
                        win_prob=1.0,
                        wdl=(1.0, 0.0, 0.0),
                        top_moves=[(mv.uci(), float(pol_probs[cand_indices[j]]), 1.0)],
                        nodes=1,
                    )
                if tv is not None:
                    cand_wps[j] = 1.0 - tv
                else:
                    child_boards.append(b2)
                    child_eval_indices.append(j)
            if child_boards:
                _, _, c_wp, _ = self.evaluate_batch(child_boards)
                for pos_j, w_opp in zip(child_eval_indices, c_wp):
                    cand_wps[pos_j] = 1.0 - float(w_opp)
            # Small policy tie-breaker (+0.02 * policy_prob) avoids drifting among equal moves
            blended = cand_wps + 0.02 * pol_probs[cand_indices]
            order_local = np.argsort(blended)[::-1]
            best_move = cand_moves[int(order_local[0])]
            wp = float(cand_wps[int(order_local[0])])
            top_moves = [
                (cand_moves[int(j)].uci(), float(pol_probs[cand_indices[int(j)]]), float(cand_wps[int(j)]))
                for j in order_local[:top_k]
            ]
            return MovePrediction(move=best_move, win_prob=wp, wdl=wdl, top_moves=top_moves, nodes=1 + len(child_boards))

        if temperature > 0.0 and len(legal_indices) > 1:
            s = scores[legal_indices] / temperature
            s = s - s.max()
            p = np.exp(s)
            p /= p.sum()
            chosen_idx = int(np.random.choice(legal_indices, p=p))
        else:
            chosen_idx = int(legal_indices[np.argmax(scores[legal_indices])])

        best_move = decode_move(chosen_idx, is_black)

        order = legal_indices[np.argsort(scores[legal_indices])[::-1][:top_k]]
        top_moves = [
            (
                decode_move(int(i), is_black).uci(),
                float(pol_probs[i]),
                float(q_probs[i]) if q_probs is not None else None,
            )
            for i in order
        ]
        return MovePrediction(move=best_move, win_prob=wp, wdl=wdl, top_moves=top_moves, nodes=1)

    def _terminal_value_stm(self, board: chess.Board) -> Optional[float]:
        """If board is terminal (checkmate/stalemate/draw), return value in [0, 1] for side-to-move."""
        if board.is_checkmate():
            return 0.0  # Side to move is checkmated
        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.is_fifty_moves()
            or board.is_repetition(3)
        ):
            return 0.5
        return None

    def _puct_search(
        self,
        root_board: chess.Board,
        num_nodes: int = 64,
        c_puct: float = 1.75,
        batch_size: int = 16,
        q_fusion_alpha: Optional[float] = None,
        top_k: int = 5,
    ) -> MovePrediction:
        """GPU-batched PUCT tree search with transposition cache, mate-in-1 shortcut, and log c_puct."""
        # Instant mate-in-1 check at root (zero wasted simulations on forced mate-in-1!)
        for mv in root_board.legal_moves:
            root_board.push(mv)
            is_mate = root_board.is_checkmate()
            root_board.pop()
            if is_mate:
                return MovePrediction(
                    move=mv,
                    win_prob=1.0,
                    wdl=(1.0, 0.0, 0.0),
                    top_moves=[(mv.uci(), 1.0, 1.0)],
                    nodes=1,
                )

        root = _PUCTNode(prior=1.0)
        alpha = self.q_fusion_alpha if q_fusion_alpha is None else q_fusion_alpha
        # Transposition cache: fen4 -> (priors_dict[uci->float], win_prob)
        nn_cache: Dict[str, Tuple[Dict[str, float], float]] = {}

        def _backprop(path: List[_PUCTNode], val: float) -> None:
            v = val
            for n in reversed(path):
                n.visits += 1
                n.value_sum += v
                v = 1.0 - v

        def expand_batch(nodes_and_boards: List[Tuple[_PUCTNode, chess.Board, List[_PUCTNode]]]) -> None:
            eval_items = []
            for node, b, path in nodes_and_boards:
                # The root has legal moves, so it is always searched. The game may continue past a
                # draw that nobody has claimed, and the caller still needs a move.
                tv = None if node is root else self._terminal_value_stm(b)
                if tv is not None:
                    node.terminal_value = tv
                    node.expanded = True
                    _backprop(path, tv)
                    continue

                key = " ".join(b.fen().split()[:4])
                cached = nn_cache.get(key)
                if cached is not None:
                    priors_map, val = cached
                    if not node.expanded:
                        for mv in b.legal_moves:
                            node.children[mv] = _PUCTNode(prior=priors_map.get(mv.uci(), 1e-4))
                        node.expanded = True
                    _backprop(path, val)
                else:
                    eval_items.append((node, b, path, key))

            if not eval_items:
                return

            boards_to_eval = [b for _, b, _, _ in eval_items]
            pol_b, q_b, wp_b, _ = self.evaluate_batch(boards_to_eval)

            for i, (node, b, path, key) in enumerate(eval_items):
                mask = legal_move_mask(b)
                pol_probs, fused_scores = self._combine_scores(
                    pol_b[i],
                    q_b[i] if q_b is not None else None,
                    mask,
                    q_fusion_alpha=alpha,
                )
                if alpha != 0.0 and q_b is not None:
                    fs = np.where(mask, fused_scores, -1e9)
                    fs = fs - fs.max()
                    ex = np.where(mask, np.exp(fs), 0.0)
                    priors = ex / max(ex.sum(), 1e-12)
                else:
                    priors = pol_probs

                is_black = b.turn == chess.BLACK
                # Build the map even if an earlier item in this batch already expanded the node:
                # it is what the cache serves to later transpositions.
                priors_map: Dict[str, float] = {}
                for mv in b.legal_moves:
                    p_mv = float(priors[encode_move(mv, is_black)])
                    priors_map[mv.uci()] = p_mv
                    if not node.expanded:
                        node.children[mv] = _PUCTNode(prior=p_mv)
                node.expanded = True
                val = float(wp_b[i])
                if len(nn_cache) < 8192:
                    nn_cache[key] = (priors_map, val)
                _backprop(path, val)

        # Expand root first
        expand_batch([(root, root_board.copy(stack=False), [root])])
        nodes_done = 1

        # Dynamic batch size: smaller batches give deeper tactical tree search
        eff_batch = min(batch_size, 4 if num_nodes <= 64 else 8)

        # Batched PUCT simulations with virtual loss and AlphaZero/Lc0 log c_puct scaling
        while nodes_done < num_nodes:
            cur_batch = min(eff_batch, num_nodes - nodes_done)
            pending: List[Tuple[_PUCTNode, chess.Board, List[_PUCTNode]]] = []
            vl_paths: List[List[_PUCTNode]] = []

            for _ in range(cur_batch):
                node = root
                b = root_board.copy(stack=True)
                path = [root]

                while node.expanded and node.children and node.terminal_value is None:
                    sqrt_n = math.sqrt(max(1, node.visits))
                    c_eff = c_puct + math.log((node.visits + 19652.0 + 1.0) / 19652.0)
                    # node.q_value is already from node's STM POV; FPU reduction discourages unvisited low-prior moves
                    fpu = max(0.0, node.q_value - 0.20)
                    best_score = -1e9
                    best_mv = None
                    best_child = None
                    for mv, ch in node.children.items():
                        q_ours = (1.0 - ch.q_value) if ch.visits > 0 else fpu
                        u = c_eff * ch.prior * sqrt_n / (1.0 + ch.visits)
                        sc = q_ours + u
                        if sc > best_score:
                            best_score = sc
                            best_mv = mv
                            best_child = ch
                    assert best_mv is not None and best_child is not None
                    b.push(best_mv)
                    node = best_child
                    path.append(node)

                # Pure visit virtual loss (divides exploration bonus without distorting minimax sign)
                for n in path[1:]:
                    n.visits += 1
                    n.value_sum += 0.5
                vl_paths.append(path)
                pending.append((node, b, path))

            for path in vl_paths:
                for n in path[1:]:
                    n.visits -= 1
                    n.value_sum -= 0.5

            expand_batch(pending)
            nodes_done += cur_batch

        ranked = sorted(
            root.children.items(),
            key=lambda kv: (kv[1].visits, 1.0 - kv[1].q_value),
            reverse=True,
        )
        best_mv, best_child = ranked[0]
        total_v = max(1, sum(ch.visits for _, ch in ranked))
        top_moves = [
            (mv.uci(), ch.visits / total_v, 1.0 - ch.q_value)
            for mv, ch in ranked[:top_k]
        ]
        wp = 1.0 - best_child.q_value if best_child.visits > 0 else root.q_value
        return MovePrediction(
            move=best_mv,
            win_prob=float(wp),
            wdl=(float(wp), 0.0, float(1.0 - wp)),
            top_moves=top_moves,
            nodes=nodes_done,
        )
