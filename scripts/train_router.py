#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Train and evaluate AgentRouter (supports both ``RouterGNN`` and ``InductiveRouterGNN``,
optional LOBO backbone exclusion, and dynamic ``AgentRegistry`` injection).

Fully backward-compatible with all existing CLI flags used in ``colab_train_and_eval.ipynb``.
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agentrouter_train.evaluator import RouterEvaluator
from agentrouter_train.io_utils import load_pyg
from agentrouter_train.models.inductive_router import InductiveRouterGNN
from agentrouter_train.models.router_gnn import RouterGNN
from agentrouter_train.onboarding.graph_ops import filter_graph_agents
from agentrouter_train.onboarding.probe_selector import (
    extract_probe_graphs,
    load_probe_set,
    save_probe_set,
    select_probe_set,
)
from agentrouter_train.trainer import Trainer


def kl_to_target_dist(logits: torch.Tensor, target_dist: torch.Tensor) -> torch.Tensor:
    logp = F.log_softmax(logits, dim=-1)
    tgt = target_dist / (target_dist.sum() + 1e-9)
    return F.kl_div(logp, tgt, reduction="sum")


def task_supervised_ce(task_logits: torch.Tensor, qtype_id: Optional[int], label_smoothing: float = 0.05):
    if qtype_id is None or qtype_id < 0:
        return task_logits.new_tensor(0.0)
    target = torch.tensor([int(qtype_id)], device=task_logits.device, dtype=torch.long)
    return F.cross_entropy(task_logits.unsqueeze(0), target, label_smoothing=label_smoothing)


def skill_regularizers(model: RouterGNN, l1: float = 2e-4, orth: float = 1e-4) -> torch.Tensor:
    if not (hasattr(model, "_agent_task_skill_raw") and hasattr(model, "_bb_task_skill_raw")):
        return torch.tensor(0.0, device="cpu")
    S_agent_raw = model._agent_task_skill_raw
    S_bb_raw = model._bb_task_skill_raw
    reg = l1 * (S_agent_raw.abs().sum() + S_bb_raw.abs().sum())

    def _orth(mat: torch.Tensor) -> torch.Tensor:
        S = torch.relu(mat)
        S_norm = S / (S.norm(dim=1, keepdim=True) + 1e-6)
        G = torch.matmul(S_norm, S_norm.t())
        I = torch.eye(G.size(0), device=G.device)
        return ((G - I) ** 2).mean()

    return reg + orth * (_orth(S_agent_raw) + _orth(S_bb_raw))


def parse_args():
    parser = argparse.ArgumentParser(description="Train / Evaluate AgentRouter.")

    parser.add_argument("--config", type=str, default="", help="YAML config file")

    # Dataset paths
    parser.add_argument("--pt_path", type=str, default="data/2wiki_train_pyg.pt")
    parser.add_argument("--json_dir", type=str, default="data/2wiki_train_json")
    parser.add_argument("--out_dir", type=str, default="runs/2wiki")
    parser.add_argument("--cache_path", type=str, default="", help="Optional explicit cache JSONL path")
    parser.add_argument("--epochs", type=int, default=20)

    parser.add_argument("--val_pt_path", type=str, default="data/2wiki_val_pyg.pt")
    parser.add_argument("--val_json_dir", type=str, default="data/2wiki_val_json")
    parser.add_argument("--test_pt_path", type=str, default="data/2wiki_test_pyg.pt")
    parser.add_argument("--test_json_dir", type=str, default="data/2wiki_test_json")

    # Architecture & training hparams
    parser.add_argument("--router_arch", type=str, choices=["router_gnn", "inductive"], default="router_gnn")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--hid_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda", "mps"], default="cpu")

    # Few-shot onboarding / LOBO / Inductive Router flags
    parser.add_argument(
        "--exclude_backbones",
        nargs="*",
        default=None,
        help="Backbone IDs to exclude from graphs (for Leave-One-Backbone-Out experiments)",
    )
    parser.add_argument(
        "--enrolled_agents",
        type=str,
        default="",
        help="Path to agent_registry.pt to dynamically inject during evaluation",
    )
    parser.add_argument("--probe_qids", type=str, default="", help="Probe set JSON (used by --router_arch inductive)")
    parser.add_argument("--probe_size", type=int, default=40, help="Auto-selected probe count for inductive router")
    parser.add_argument("--probe_dropout", type=float, default=0.25)
    parser.add_argument("--score_noise_std", type=float, default=0.03)
    parser.add_argument("--agent_dropout", type=float, default=0.0)
    parser.add_argument("--edge_strategy", type=str, default="inherit_role_or_heuristic")

    # LLM
    parser.add_argument("--use_llm", type=int, default=1)
    parser.add_argument("--llm_model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--llm_temp", type=float, default=0.9)
    parser.add_argument("--llm_max_tokens", type=int, default=3000)
    parser.add_argument("--llm_delay", type=float, default=0.3)
    parser.add_argument("--agents_cfg", type=str, default="prompts/roles.json")
    parser.add_argument("--llm_workers_train", type=int, default=8)

    # Target distribution & regs
    parser.add_argument("--target_tau", type=float, default=0.25)
    parser.add_argument("--label_smooth", type=float, default=1e-3)
    parser.add_argument("--entropy_reg", type=float, default=0.001)
    parser.add_argument("--backbone_entropy", type=float, default=0.02)
    parser.add_argument("--bb_role_entropy", type=float, default=0.1)

    parser.add_argument("--topk_eval", type=int, default=3)
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["hotpotqa", "2wiki", "newsqa", "triviaqa"],
        default=None,
    )
    parser.add_argument("--resume", type=str, default="runs/2wiki/router.ckpt.pt")

    # Eval control
    parser.add_argument("--eval_allow_llm", type=int, default=1)
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--eval_split", type=str, choices=["val", "test", "both"], default="test")

    # Type / norm / debug
    parser.add_argument("--lambda_type_ce", type=float, default=0.3)
    parser.add_argument("--lambda_skill_l1", type=float, default=2e-4)
    parser.add_argument("--lambda_skill_orth", type=float, default=1e-4)
    parser.add_argument("--type_label_smoothing", type=float, default=0.05)
    parser.add_argument("--use_instance_norm", type=int, default=1)
    parser.add_argument("--verbose", type=int, default=1)
    parser.add_argument("--debug_every", type=int, default=50)
    parser.add_argument("--debug_every_eval", type=int, default=100)
    parser.add_argument("--log_p_task_topk", type=int, default=5)
    parser.add_argument("--log_agents_topk", type=int, default=5)

    args = parser.parse_args()

    if args.config and os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            yaml_cfg = yaml.safe_load(f) or {}
        for k, v in yaml_cfg.items():
            if hasattr(args, k) and getattr(args, k) == parser.get_default(k):
                setattr(args, k, v)

    return args


def _load_ckpt_into_trainer(trainer: Trainer, ckpt_path: str) -> Dict[str, Any]:
    if not (ckpt_path and os.path.exists(ckpt_path)):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")
    print(f"[ckpt] loading checkpoint from: {ckpt_path}")

    ckpt_arch = ckpt.get("router_arch")
    if ckpt_arch:
        trainer.router_arch = ckpt_arch

    if "metadata" in ckpt:
        trainer.metadata = ckpt["metadata"]
        trainer.model = trainer.build_model(metadata=trainer.metadata).to(trainer.device)
        print(f"[ckpt] model rebuilt ({trainer.router_arch}) with ckpt metadata")

    state = ckpt["model"]
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = trainer.model.load_state_dict(state, strict=False)
    print("[ckpt] load_state_dict -> missing:", missing, "unexpected:", unexpected)

    if isinstance(trainer.model, InductiveRouterGNN) and "probe_bank" in ckpt:
        trainer.model.load_probe_bank_state(ckpt["probe_bank"])
        if trainer.registry is not None:
            m_bank = int(trainer.model._probe_q_embs.size(0))
            for entry in trainer.registry.values():
                if m_bank > 0 and len(entry.probe_f1_scores) == m_bank:
                    trainer.model.register_agent_scores(entry.agent_id, entry.probe_f1_scores)

    return ckpt


def _maybe_filter_split(graphs, exclude_backbones):
    if not exclude_backbones:
        return graphs
    return [filter_graph_agents(g, exclude_backbones=exclude_backbones, clone=True) for g in graphs]


def _setup_inductive_probe_bank(trainer: Trainer, args) -> None:
    if not isinstance(trainer.model, InductiveRouterGNN):
        return
    if args.probe_qids and os.path.exists(args.probe_qids):
        probe_obj = load_probe_set(args.probe_qids)
    else:
        probe_obj = select_probe_set(
            graphs=trainer.graphs,
            cache_store=trainer.cache_store,
            num_probes=int(args.probe_size),
            strategy="stratified_variance_diverse",
        )
        out_probe_path = os.path.join(args.out_dir, "probe_qids.json")
        save_probe_set(probe_obj, out_probe_path)
        print(f"[Inductive] Auto-selected {probe_obj['num_probes']} probes -> {out_probe_path}")

    probe_graphs = extract_probe_graphs(trainer.graphs, probe_obj["probe_qids"])
    trainer.attach_probe_bank(probe_graphs)
    print(f"[Inductive] Attached probe bank with M={len(probe_graphs)} anchor questions.")


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    trainer = Trainer(args)

    if not (args.val_pt_path and os.path.exists(args.val_pt_path)):
        raise FileNotFoundError(f"val_pt_path not found: {args.val_pt_path}")
    if not (args.test_pt_path and os.path.exists(args.test_pt_path)):
        raise FileNotFoundError(f"test_pt_path not found: {args.test_pt_path}")

    val_graphs = _maybe_filter_split(load_pyg(args.val_pt_path), args.exclude_backbones)
    test_graphs = _maybe_filter_split(load_pyg(args.test_pt_path), args.exclude_backbones)

    print(f"[Datasets] train={len(trainer.graphs)} | val={len(val_graphs)} | test={len(test_graphs)}")

    # ====================== EVAL ONLY ======================
    if args.eval_only:
        _load_ckpt_into_trainer(trainer, args.resume)
        evaluator = RouterEvaluator(
            model=trainer.model,
            cache_store=trainer.cache_store,
            device=trainer.device,
            registry=trainer.registry,
            edge_strategy=args.edge_strategy,
        )

        # Keep legacy filename for notebook compatibility
        topk_results_path = os.path.join(args.out_dir, "eval_only_topk1_24_results.jsonl")
        if os.path.exists(topk_results_path):
            os.remove(topk_results_path)

        sample_names, _, _ = evaluator.score_graph(test_graphs[0])
        num_agents = len(sample_names)
        print(f"[eval_only] Running dynamic top-k sweep (1..{num_agents}) for split={args.eval_split}")

        with open(topk_results_path, "a", encoding="utf-8") as f:
            for k in range(1, num_agents + 1):
                if args.eval_split in ("val", "both"):
                    m_val = evaluator.evaluate_split(
                        val_graphs,
                        topk=k,
                        split_name="val",
                        allow_new_llm=bool(args.eval_allow_llm),
                        ok_log_path=trainer.val_correct_log,
                        bad_log_path=trainer.val_incorrect_log,
                    )
                    rec = {
                        "split": "val",
                        "topk": k,
                        "EM": m_val["EM"],
                        "F1": m_val["F1"],
                        "agents": [ag for ag, _ in m_val["top_selected_agents"][:k]],
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(f"[eval_only][val] topk={k} EM={m_val['EM']:.4f} F1={m_val['F1']:.4f}")

                if args.eval_split in ("test", "both"):
                    m_test = evaluator.evaluate_split(
                        test_graphs,
                        topk=k,
                        split_name="test",
                        allow_new_llm=bool(args.eval_allow_llm),
                        ok_log_path=trainer.test_correct_log,
                        bad_log_path=trainer.test_incorrect_log,
                    )
                    rec = {
                        "split": "test",
                        "topk": k,
                        "EM": m_test["EM"],
                        "F1": m_test["F1"],
                        "agents": [ag for ag, _ in m_test["top_selected_agents"][:k]],
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(f"[eval_only][test] topk={k} EM={m_test['EM']:.4f} F1={m_test['F1']:.4f}")

            if args.eval_split in ("test", "both"):
                per_agent_metrics = evaluator.compute_per_agent_metrics(
                    test_graphs, allow_new_llm=bool(args.eval_allow_llm)
                )
                f.write(
                    json.dumps(
                        {"split": "test", "topk": "per_agent", "per_agent_metrics": per_agent_metrics},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                print(f"[eval_only][test] per-agent metrics written ({len(per_agent_metrics)} agents).")

        print(f"[eval_only] Sweep results written to: {topk_results_path}")
        return

    # ====================== TRAIN + EVAL ======================
    ckpt_path = os.path.join(args.out_dir, "router.ckpt.pt")
    start_ep = 1
    best_val_f1 = -1.0
    best_val_epoch = 0
    best_val_em = -1.0

    if isinstance(trainer.model, InductiveRouterGNN):
        _setup_inductive_probe_bank(trainer, args)

    if getattr(args, "resume", "") and os.path.exists(args.resume):
        ckpt = _load_ckpt_into_trainer(trainer, args.resume)
        if "opt" in ckpt:
            try:
                trainer.opt.load_state_dict(ckpt["opt"])
                print("[resume] optimizer state restored")
            except Exception as e:
                print("[resume] optimizer restore failed:", repr(e))
        start_ep = int(ckpt.get("epoch", 0)) + 1
        best_val_f1 = float(ckpt.get("metrics", {}).get("val_F1", -1.0))
        best_val_em = float(ckpt.get("metrics", {}).get("val_EM", -1.0))
        best_val_epoch = int(ckpt.get("epoch", 0)) if best_val_f1 >= 0 else 0

    for ep in range(start_ep, args.epochs + 1):
        print(f"\n========== Epoch {ep} ==========")
        avg_loss, avg_em, avg_f1 = trainer.train(trainer.graphs, args.json_dir)
        print(f"[Epoch {ep}] Train: loss={avg_loss:.4f} EM={avg_em:.3f} F1={avg_f1:.3f}")

        val_em, val_f1 = trainer.evaluate(
            val_graphs,
            args.val_json_dir,
            split_name="val",
            allow_new_llm=bool(args.eval_allow_llm),
            edge_strategy=args.edge_strategy,
        )
        print(f"[Epoch {ep}] Val:   EM={val_em:.3f} F1={val_f1:.3f}")

        test_em, test_f1 = trainer.evaluate(
            test_graphs,
            args.test_json_dir,
            split_name="test",
            allow_new_llm=bool(args.eval_allow_llm),
            edge_strategy=args.edge_strategy,
        )
        print(f"[Epoch {ep}] Test:  EM={test_em:.3f} F1={test_f1:.3f}")

        if val_f1 > best_val_f1 + 1e-12:
            payload: Dict[str, Any] = {
                "model": trainer.model.state_dict(),
                "opt": trainer.opt.state_dict(),
                "args": vars(args),
                "epoch": ep,
                "metadata": trainer.metadata,
                "router_arch": trainer.router_arch,
                "bb_vocab": trainer.bb_vocab,
                "role_vocab": trainer.role_vocab,
                "exclude_backbones": trainer.exclude_backbones,
                "metrics": {
                    "train_loss": avg_loss,
                    "train_EM": avg_em,
                    "train_F1": avg_f1,
                    "val_EM": val_em,
                    "val_F1": val_f1,
                    "test_EM": test_em,
                    "test_F1": test_f1,
                },
            }
            if isinstance(trainer.model, InductiveRouterGNN):
                payload["probe_bank"] = trainer.model.export_probe_bank_state()
            torch.save(payload, ckpt_path)
            best_val_f1 = val_f1
            best_val_em = val_em
            best_val_epoch = ep
            print(f"[OK] new best on val -> F1={best_val_f1:.3f} (epoch {best_val_epoch}); saved {ckpt_path}")

        metrics_path = os.path.join(args.out_dir, "epoch_train_log.jsonl")
        rec = {
            "epoch": ep,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
            "train_loss": avg_loss,
            "train_EM": avg_em,
            "train_F1": avg_f1,
            "val_EM": val_em,
            "val_F1": val_f1,
            "test_EM": test_em,
            "test_F1": test_f1,
            "topk_eval": args.topk_eval,
        }
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[DONE] Training finished. Best VAL F1={best_val_f1:.4f} (EM={best_val_em:.4f}) @ epoch {best_val_epoch}.")
    final_test_em, final_test_f1 = trainer.evaluate(
        test_graphs,
        args.test_json_dir,
        split_name="test",
        allow_new_llm=bool(args.eval_allow_llm),
        edge_strategy=args.edge_strategy,
    )
    print(f"[FINAL TEST] EM={final_test_em:.4f} F1={final_test_f1:.4f}")


if __name__ == "__main__":
    main()
