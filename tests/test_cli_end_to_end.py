# -*- coding: utf-8 -*-
"""
Subprocess CLI integration tests covering the complete operational workflow:
  1. scripts/train_router.py (RouterGNN with --exclude_backbones + --eval_only)
  2. scripts/select_probe_set.py
  3. scripts/enroll_agent.py (frozen_inversion & closed_form on RouterGNN; auto/inductive on InductiveRouterGNN)
  4. scripts/eval_router.py (--registry, --topk_sweep, --per_agent, --out_json)
  5. scripts/train_router.py --router_arch inductive
"""

import json
import os
import subprocess
import sys

import torch
import yaml


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _run_cli(cmd):
    proc = subprocess.run(
        [sys.executable] + cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    return proc


def test_full_cli_pipeline_frozen_and_inductive(tmp_path):
    from tests.conftest import build_synthetic_dataset

    cache_path = str(tmp_path / "agent_answers_cache.jsonl")
    ds = build_synthetic_dataset(n_train=16, n_val=8, n_test=8, dim=16, cache_path=cache_path, seed=7)

    # Persist compact synthetic train/val/test .pt files for fast subprocess CLI testing
    train_pt = str(tmp_path / "train.pt")
    val_pt = str(tmp_path / "val.pt")
    test_pt = str(tmp_path / "test.pt")
    torch.save(ds["train"], train_pt)
    torch.save(ds["val"], val_pt)
    torch.save(ds["test"], test_pt)

    run_dir = str(tmp_path / "run_base")
    ckpt_path = os.path.join(run_dir, "router.ckpt.pt")

    # 1) Train base RouterGNN holding out BACKBONE::bb_specialist
    _run_cli([
        "scripts/train_router.py",
        "--pt_path", train_pt,
        "--val_pt_path", val_pt,
        "--test_pt_path", test_pt,
        "--json_dir", "",
        "--val_json_dir", "",
        "--test_json_dir", "",
        "--out_dir", run_dir,
        "--cache_path", cache_path,
        "--agents_cfg", "",
        "--dataset", "2wiki",
        "--exclude_backbones", "BACKBONE::bb_specialist",
        "--epochs", "2",
        "--hid_dim", "16",
        "--layers", "1",
        "--lr", "0.002",
        "--topk_eval", "1",
        "--device", "cpu",
        "--use_llm", "0",
        "--eval_allow_llm", "0",
        "--resume", "",
    ])
    assert os.path.isfile(ckpt_path)

    # 2) Select 8-question probe set excluding held-out backbone
    probe_path = os.path.join(run_dir, "probe_qids.json")
    _run_cli([
        "scripts/select_probe_set.py",
        "--pt_path", train_pt,
        "--cache_path", cache_path,
        "--exclude_backbones", "BACKBONE::bb_specialist",
        "--num_probes", "8",
        "--strategy", "stratified_variance_diverse",
        "--out", probe_path,
    ])
    assert os.path.isfile(probe_path)
    with open(probe_path, "r", encoding="utf-8") as f:
        pobj = json.load(f)
    assert pobj["num_probes"] == 8

    # 3) Write YAML spec for enrolling the unseen specialist agents & run enroll_agent.py
    agent_yaml = str(tmp_path / "new_specialist.yaml")
    with open(agent_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump({
            "agents": [
                {
                    "id": "BACKBONE::bb_specialist::AGENT::cot",
                    "backbone_id": "BACKBONE::bb_specialist",
                    "role": "cot",
                    "top_k": 3,
                },
                {
                    "id": "BACKBONE::bb_specialist::AGENT::raw",
                    "backbone_id": "BACKBONE::bb_specialist",
                    "role": "raw",
                    "top_k": 3,
                },
            ]
        }, f)

    reg_path = os.path.join(run_dir, "agent_registry.pt")
    _run_cli([
        "scripts/enroll_agent.py",
        "--agent_cfg", agent_yaml,
        "--ckpt", ckpt_path,
        "--probe_qids", probe_path,
        "--pt_path", train_pt,
        "--cache_path", cache_path,
        "--registry_out", reg_path,
        "--score_backend", "cache",
        "--method", "frozen_inversion",
        "--steps", "30",
        "--device", "cpu",
    ])
    assert os.path.isfile(reg_path)

    # 4) Evaluate with eval_router.py + --registry + --topk_sweep + --per_agent
    eval_out = os.path.join(run_dir, "eval_enrolled.json")
    _run_cli([
        "scripts/eval_router.py",
        "--ckpt", ckpt_path,
        "--pt_path", test_pt,
        "--cache_path", cache_path,
        "--registry", reg_path,
        "--topk", "1",
        "--topk_sweep",
        "--per_agent",
        "--device", "cpu",
        "--out_json", eval_out,
    ])
    assert os.path.isfile(eval_out)
    with open(eval_out, "r", encoding="utf-8") as f:
        eval_rep = json.load(f)
    # 9 base agents + 2 enrolled agents = 11 total in dynamic top-k sweep & per_agent
    assert len(eval_rep["topk_sweep"]) == 11
    assert len(eval_rep["per_agent"]) == 11
    assert eval_rep["summary"]["enrolled_analytics"]["num_enrolled"] == 2

    # 5) Verify legacy train_router.py --eval_only works with --enrolled_agents too
    _run_cli([
        "scripts/train_router.py",
        "--eval_only",
        "--resume", ckpt_path,
        "--pt_path", train_pt,
        "--val_pt_path", val_pt,
        "--test_pt_path", test_pt,
        "--json_dir", "",
        "--val_json_dir", "",
        "--test_json_dir", "",
        "--out_dir", run_dir,
        "--cache_path", cache_path,
        "--agents_cfg", "",
        "--dataset", "2wiki",
        "--exclude_backbones", "BACKBONE::bb_specialist",
        "--enrolled_agents", reg_path,
        "--hid_dim", "16",
        "--layers", "1",
        "--eval_split", "test",
        "--device", "cpu",
        "--use_llm", "0",
        "--eval_allow_llm", "0",
    ])
    assert os.path.isfile(os.path.join(run_dir, "eval_only_topk1_24_results.jsonl"))

    # 6) Train InductiveRouterGNN + zero-gradient enroll (--method auto) + eval
    ind_dir = str(tmp_path / "run_inductive")
    ind_ckpt = os.path.join(ind_dir, "router.ckpt.pt")
    ind_reg = os.path.join(ind_dir, "agent_registry.pt")
    _run_cli([
        "scripts/train_router.py",
        "--router_arch", "inductive",
        "--pt_path", train_pt,
        "--val_pt_path", val_pt,
        "--test_pt_path", test_pt,
        "--json_dir", "",
        "--val_json_dir", "",
        "--test_json_dir", "",
        "--out_dir", ind_dir,
        "--cache_path", cache_path,
        "--agents_cfg", "",
        "--dataset", "2wiki",
        "--exclude_backbones", "BACKBONE::bb_specialist",
        "--probe_qids", probe_path,
        "--agent_dropout", "0.2",
        "--epochs", "2",
        "--hid_dim", "16",
        "--layers", "1",
        "--lr", "0.002",
        "--topk_eval", "1",
        "--device", "cpu",
        "--use_llm", "0",
        "--eval_allow_llm", "0",
        "--resume", "",
    ])
    assert os.path.isfile(ind_ckpt)

    _run_cli([
        "scripts/enroll_agent.py",
        "--agent_cfg", agent_yaml,
        "--ckpt", ind_ckpt,
        "--probe_qids", probe_path,
        "--pt_path", train_pt,
        "--cache_path", cache_path,
        "--registry_out", ind_reg,
        "--score_backend", "cache",
        "--method", "auto",
        "--device", "cpu",
    ])
    assert os.path.isfile(ind_reg)

    ind_eval = os.path.join(ind_dir, "eval_inductive.json")
    _run_cli([
        "scripts/eval_router.py",
        "--ckpt", ind_ckpt,
        "--pt_path", test_pt,
        "--cache_path", cache_path,
        "--registry", ind_reg,
        "--topk", "1",
        "--device", "cpu",
        "--out_json", ind_eval,
    ])
    assert os.path.isfile(ind_eval)
