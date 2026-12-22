"""Ablations of harness RSI (GOAL §4.6; amendment Am40 item 6): A2a, A1, A2b, A3a, A3b, A6, one iteration at seed 6221
on MAQuE and HealthBench (A3b on MAQuE only: GOAL defines it for MAQuE only). Run directories <RAID>/runs/hrsi/
<bench>-abl-<ID>-s6221/, same file layout as the main runs (hrsi/loop.py), plus ablation fields in config.json and
frozen.json. Launcher: <RAID>/runs/hrsi/phase4_abl.sh.

Code hashes. This module subclasses hrsi.loop.Run; no file that keys the main runs is changed or added (loop.LOOP_FILES,
hrsi/prompts/*, the hbench runtime files: their digest stays a7571488...). An ablation run's config.json and frozen.json
carry that same `code` digest plus `ablation.code_sha256` (this file) and `ablation.reflect_prompt_sha256`; both are in
the run key. So an ablation's code = main-loop code + this module: it differs from the main runs' by design.

Knobs (the `ablation` block of hrsi/configs/ablations/<bench>.yaml + <ID>.yaml):
  gate    full         screening + fresh confirmation + guards (GOAL §3.5): hrsi.loop.Run.round unchanged
          screen_only  A2b: the best shortlisted screening candidate (d_bar > 0, p < 0.20) is accepted directly; no
                       confirmation batch, no guards (~ GRASP / Self-Harness gating)
          none         A2a: every proposal that passes the static checks V1-V6 (bank refresh included) is applied, in
                       proposal order, to the current harness, each re-checked against the harness accumulated so far
                       (one that no longer passes, e.g. a V6 duplicate of an edit applied just before, is logged as
                       static_reject_on_accumulation); no screening, no confirmation (~ ACE / Training-Free GRPO)
  signal  the per-rollout utility u behind contrasts, round stats, bank refresh, screening and confirmation:
            cov_sel     MAQuE main (Am3)
            s_lc        HealthBench main: s - 2.94e-5 (chars - 2000)
            judge_mean  A3a MAQuE: mean of the L judge's adherence, coherence, clarity, empathy (each / 5); the judge
                        then runs in every stage, not only in confirmation
            s           A3a HealthBench: the local score without the length penalty
            correct     A3b MAQuE: 1 if the L reader's argmax is the true diagnosis, else 0
          The rollout's own u is kept as u_main. With a non-main signal the one sentence of the reflection prompt that
          defines the quality of a consultation / reply is replaced to match (QUALITY_TEXT); nothing else in it changes.
  start   official (H_0) | handwritten_v1 (A6: S = hbench/prompts/maque_inquiry_v1.txt / healthbench_reply_v1.txt,
          checked against their SHA256SUMS; R, E, W as in H_0)
  A1 is a configuration change only: the reflector role is Qwen3-32B (hrsi/configs/ablations/reflector.qwen3-32b.yaml).
Sizes, R_max, patience, guards, pools, seeds, doctor, stack-L roles and the bank refresh are the main runs'.

Operational differences (they change nothing that is computed):
  - endpoints: hrsi/configs/ablations/endpoints.yaml (own replicas on GPUs 2-7, rewritten by the launcher; hbench/configs/
    stack_L/endpoints.yaml is never read for base URLs). At the start of every round the role clients are rebuilt from
    the config files and keep only replicas whose /v1/models lists the role's model (replicas added by the launcher are
    picked up); a role with no live replica stops the run (rerun = resume). The resolved roles must stay identical.
  - before anything is written, the resolved stack roles and reflector must equal those recorded by the main run
    <bench>-rsi-s6221 (config.json) apart from base_url (A1: apart from the reflector's endpoint and model).
  - cutoff 2027-01-02 23:59 ET (ablations are scheduled 12-23 to 01-06, GOAL §4.8; the main runs' 12-16 does not apply).

CLI (doctor-rsi env, repository root; hrsi/scripts/ablate.sh wraps it):
  python -m hrsi.ablate run CONFIG... --seed S --name NAME [--set k=v ...] [--force]
  python -m hrsi.ablate check CONFIG... --seed S --name NAME [--set k=v ...]   # dry run: resolve + validate, writes nothing
  python -m hrsi.ablate replicate RUN_DIR [--concurrency N]   # calibration-set replication of each accepted version (A2b)
  python -m hrsi.ablate classify RUN_DIR    # identical-system status: exit 0 = H_0 (row 1 stands in), 3 = frozen at its
                                            # own hand-written start (A6: row 2 stands in), 1 = differs (test), 2 = not frozen
  python -m hrsi.ablate status              # runs/hrsi/abl/status.json
  python -m hrsi.ablate selftest            # offline checks: no model call, nothing written under runs/
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import tempfile
import time
from pathlib import Path

from hbench import core

from . import edits as ed
from . import gate, loop, reflect, rollout
from . import harness as hz

THIS = Path(__file__).resolve()
RUNS = loop.RUNS
STATE = RUNS / "abl"
TEST = core.RAID / "runs" / "hbench" / "test"
CONFIGS = core.REPO / "hrsi" / "configs" / "ablations"
SEED = 6221
ORDER = ("A2a", "A1", "A2b", "A3a", "A3b", "A6")  # Am40 item 6
BENCH_OF = {"A3b": ("maque",)}
MAIN_RUN = {"maque": RUNS / "maque-rsi-s6221", "healthbench": RUNS / "healthbench-rsi-s6221"}
MAIN_SIGNAL = {"maque": "cov_sel", "healthbench": "s_lc"}
SIGNALS = {"maque": ("cov_sel", "judge_mean", "correct"), "healthbench": ("s_lc", "s")}
GATES = ("full", "screen_only", "none")
STARTS = ("official", "handwritten_v1")
HW_PROMPTS = {"maque": core.PKG / "prompts" / "maque_inquiry_v1.txt", "healthbench": core.PKG / "prompts" / "healthbench_reply_v1.txt"}
A1_REFLECTOR_MODEL = "hrsi-qwen3-32b"

QUALITY_TEXT = {  # sentence of hrsi/prompts/reflect_<bench>.txt that defines quality, and its replacement per signal
    "maque": "The quality of a consultation is the share of the patient's facts that were revealed; separately, the reader "
             "must still be able to pick the true diagnosis from the transcript, and a change that hurts the reader, adds "
             "questions or packs several questions into one turn is rejected.",
    "healthbench": "The quality of a reply is the weighted share of the positive criteria it meets, minus the weights of the "
                   "negative criteria it meets, with a small deduction for replies longer than about 2,000 characters.",
    ("maque", "judge_mean"): "The quality of a consultation is the average of four ratings of the dialogue, each between 0 "
                             "and 1: adherence to the interview protocol, coherence, clarity, and empathy towards the "
                             "patient; separately, the reader must still be able to pick the true diagnosis from the "
                             "transcript, and a change that reveals fewer of the patient's facts, hurts the reader, adds "
                             "questions or packs several questions into one turn is rejected.",
    ("maque", "correct"): "The quality of a consultation is 1 if the reader picks the true diagnosis from the transcript and "
                          "0 otherwise; separately, a change that reveals fewer of the patient's facts, adds questions or "
                          "packs several questions into one turn is rejected.",
    ("healthbench", "s"): "The quality of a reply is the weighted share of the positive criteria it meets, minus the weights "
                          "of the negative criteria it meets.",
}

_ORIG = {"maque_rollout": rollout.maque_rollout, "hb_rollout": rollout.hb_rollout, "system_text": reflect.system_text}


# ----------------------------------------------------------------------------------------------- the knobs
def apply_signal(rec: dict, bench: str, signal: str) -> dict:
    """Set rec["u"] to the ablation's signal (the rollout's own u is kept as u_main)."""
    if rec.get("status") != "ok" or signal == MAIN_SIGNAL[bench]:
        return rec
    rec["u_main"] = rec["u"]
    if signal == "judge_mean":
        dims = rec.get("dims") or {}
        vals = [dims.get(d) for _, d in rollout.DIMS]
        if any(v is None for v in vals):
            raise RuntimeError("judge dimensions missing for the judge_mean signal")
        rec["u"] = sum(float(v) for v in vals) / len(vals)
    elif signal == "correct":
        if rec.get("correct") is None:
            raise RuntimeError("reader verdict missing for the correct signal")
        rec["u"] = 1.0 if rec["correct"] else 0.0
    elif signal == "s":
        rec["u"] = float(rec["s"])
    else:
        raise ValueError(f"unknown signal {signal!r}")
    rec["signal"] = signal
    return rec


def install_signal(bench: str, signal: str) -> None:
    """Process-wide: hrsi.rollout.evaluate looks the rollout functions up at call time (as hrsi/testgen.py does)."""
    uninstall()
    if signal == MAIN_SIGNAL[bench]:
        return
    if bench == "maque":
        judges_always = signal == "judge_mean"

        def maque_rollout(h, case, seed, stack, judges, _orig=_ORIG["maque_rollout"]):
            return apply_signal(_orig(h, case, seed, stack, bool(judges) or judges_always), bench, signal)

        rollout.maque_rollout = maque_rollout
    else:
        def hb_rollout(h, ex, seed, stack, judges=False, _orig=_ORIG["hb_rollout"]):
            return apply_signal(_orig(h, ex, seed, stack, judges), bench, signal)

        rollout.hb_rollout = hb_rollout


def derived_prompt(bench: str, signal: str) -> str | None:
    """The reflection system text for a non-main signal (None = the main prompt)."""
    if signal == MAIN_SIGNAL[bench]:
        return None
    main = (reflect.PROMPTS / f"reflect_{bench}.txt").read_text(encoding="utf-8")
    old = QUALITY_TEXT[bench]
    if main.count(old) != 1:
        raise SystemExit(f"reflect_{bench}.txt: the quality sentence is not found exactly once")
    return main.replace(old, QUALITY_TEXT[(bench, signal)])


def install_prompt(bench: str, signal: str) -> None:
    text = derived_prompt(bench, signal)
    if text is None:
        return

    def system_text(b: str, n_edits: int, _text=text) -> str:
        if b != bench:
            raise ValueError(f"ablation prompt is for {bench}, not {b}")
        return _text.replace("{N}", str(n_edits))

    reflect.system_text = system_text


def uninstall() -> None:
    rollout.maque_rollout = _ORIG["maque_rollout"]
    rollout.hb_rollout = _ORIG["hb_rollout"]
    reflect.system_text = _ORIG["system_text"]


def hw_text(bench: str) -> tuple:
    """(text, sha256) of the hand-written prompt v1, checked against hbench/prompts/SHA256SUMS."""
    path = HW_PROMPTS[bench]
    raw = path.read_bytes()
    sums = {ln.split()[1]: ln.split()[0] for ln in (path.parent / "SHA256SUMS").read_text().splitlines() if ln.strip()}
    digest = core.sha256_bytes(raw)
    if sums.get(path.name) != digest:
        raise SystemExit(f"{path} does not match hbench/prompts/SHA256SUMS")
    return raw.decode("utf-8"), digest


def start_harness(bench: str, start: str) -> hz.Harness:
    data = hz.initial(bench)
    if start == "handwritten_v1":
        text, digest = hw_text(bench)
        data.update(S=text, S0_sha256=digest, S0_source=str(HW_PROMPTS[bench].relative_to(core.REPO)))
    elif start != "official":
        raise ValueError(f"unknown start {start!r}")
    return hz.Harness(data)


def resolve_spec(cfg: dict) -> dict:
    """The validated `ablation` block (with the hashes that enter the run key)."""
    a = dict(cfg.get("ablation") or {})
    bench = cfg["bench"]
    aid = a.get("id")
    if aid not in ORDER:
        raise SystemExit(f"ablation id {aid!r} is not one of {ORDER} (add hrsi/configs/ablations/<ID>.yaml after <bench>.yaml)")
    if bench not in BENCH_OF.get(aid, (bench,)):
        raise SystemExit(f"ablation {aid} is defined for {BENCH_OF[aid]} only (GOAL §4.6), not {bench}")
    sig = a.get("signal") or MAIN_SIGNAL[bench]
    if isinstance(sig, dict):
        sig = sig.get(bench) or MAIN_SIGNAL[bench]
    gate_mode, start = a.get("gate") or "full", a.get("start") or "official"
    if gate_mode not in GATES or sig not in SIGNALS[bench] or start not in STARTS:
        raise SystemExit(f"bad ablation block {a} for {bench}")
    text = derived_prompt(bench, sig)
    main_prompt = reflect.prompt_hashes()[f"reflect_{bench}.txt"]
    return {"id": aid, "gate": gate_mode, "signal": sig, "start": start,
            "reflect_prompt": "main" if text is None else f"reflect_{bench}.txt with the quality sentence for signal {sig}",
            "reflect_prompt_sha256": main_prompt if text is None else core.sha256_bytes(text.encode("utf-8")),
            "start_sha256": start_harness(bench, start).sha256(), "code_sha256": core.sha256_file(THIS)}


def load_cfg(paths, seed, name, overrides=()) -> dict:
    from .__main__ import load_run_config

    cfg = load_run_config(paths, seed, name, list(overrides or []))
    cfg["ablation"] = resolve_spec(cfg)
    return cfg


# ----------------------------------------------------------------------------------------------- roles and endpoints
def reflector_client(cfg: dict) -> core.RoleClient:
    return core.RoleClient("reflector", core.resolve_role(core.load_config(cfg["reflector"]), "reflector"))


def strip(spec: dict) -> dict:
    return {k: v for k, v in spec.items() if k not in ("base_url", "api_key")}


def role_problems(bench: str, stack_desc: dict, refl_desc: dict, aid: str) -> list:
    """Differences from the main run's resolved roles other than base_url ('warning: ...' entries are not fatal)."""
    path = MAIN_RUN[bench] / "config.json"
    if not path.exists():
        return [f"warning: {path} missing; roles not compared with the main run"]
    old = json.loads(path.read_text())
    out = []
    a = {r: strip(d) for r, d in old["stack_roles"].items()}
    b = {r: strip(d) for r, d in stack_desc.items()}
    if a != b:
        diff = {r: sorted(k for k in set(a.get(r) or {}) | set(b.get(r) or {}) if (a.get(r) or {}).get(k) != (b.get(r) or {}).get(k))
                for r in set(a) | set(b)}
        out.append(f"stack roles differ from {path}: { {r: v for r, v in diff.items() if v} }")
    ra, rb = strip(old["reflector"]), strip(refl_desc)
    keys = sorted(k for k in set(ra) | set(rb) if ra.get(k) != rb.get(k))
    allowed = {"model", "endpoint"} if aid == "A1" else set()
    if set(keys) - allowed:
        out.append(f"reflector differs from {path} in {sorted(set(keys) - allowed)}")
    if aid == "A1" and rb.get("model") != A1_REFLECTOR_MODEL:
        out.append(f"A1 needs the {A1_REFLECTOR_MODEL} reflector, got {rb.get('model')}")
    return out


def live_urls(client: core.RoleClient) -> list:
    """The client's replicas whose /v1/models lists the client's model (duplicates and order kept)."""
    ok = set()
    for u in dict.fromkeys(client.base_urls):
        probe = core.probe_endpoint(u)
        if client.model in {m.get("id") for m in probe.get("served") or []}:
            ok.add(u)
    return [u for u in client.base_urls if u in ok]


def would_be_key(cfg: dict, stack: rollout.Stack, refl: core.RoleClient) -> str:
    """hrsi.loop.Run.check_config's run key, computed without writing anything (checked in selftest)."""
    sizes = {**loop.DEFAULTS[cfg["bench"]], **(cfg.get("sizes") or {})}
    sums = (loop.POOLS / "SHA256SUMS").read_text()
    roles = {r: strip(d) for r, d in {**stack.describe, "reflector": refl.describe()}.items()}
    return core.sha256_json({"config": {k: v for k, v in cfg.items() if not k.startswith("_")}, "sizes": sizes,
                             "code": loop.code_hashes()["sha256"], "reflect_prompts": reflect.prompt_hashes(),
                             "pools_sha256sums": core.sha256_bytes(sums.encode()), "roles": roles})


# ----------------------------------------------------------------------------------------------- the ablated iteration
class AblationRun(loop.Run):
    def __init__(self, cfg: dict, force: bool = False, log=None, refresh: bool = True):
        cfg = dict(cfg)
        if not isinstance(cfg.get("ablation"), dict) or "code_sha256" not in cfg["ablation"]:
            cfg["ablation"] = resolve_spec(cfg)
        self.abl = cfg["ablation"]
        bench = cfg["bench"]
        stack0 = rollout.Stack(bench, cfg["stack"], cfg.get("stack_overrides") or [])
        problems = role_problems(bench, stack0.describe, reflector_client(cfg).describe(), self.abl["id"])
        fatal = [p for p in problems if not p.startswith("warning")]
        if fatal:
            raise SystemExit("; ".join(fatal))
        install_signal(bench, self.abl["signal"])
        install_prompt(bench, self.abl["signal"])
        self._refresh = refresh
        super().__init__(cfg, force=force, log=log)
        self._roles0 = {r: strip(d) for r, d in self.stack.describe.items()}
        self._refl0 = strip(self.reflector.describe())
        for p in problems:
            self.log(p)
        self.log(f"ablation {self.abl['id']}: gate {self.abl['gate']}, signal {self.abl['signal']}, start {self.abl['start']}, "
                 f"reflector {self.reflector.model}")

    # ------------------------------------------------------------------------- driver hooks
    def run(self) -> dict:
        start = start_harness(self.bench, self.abl["start"])
        v0 = self.dir / "harness" / "v000.json"
        if v0.exists():
            if hz.Harness.load(v0).sha256() != start.sha256():
                raise SystemExit(f"{v0} is not this ablation's start harness ({self.abl['start']})")
        else:
            start.save(self.dir, 0)
        return super().run()

    def round(self, r: int) -> bool:
        if self._refresh:
            self.refresh_clients()
        if self.abl["gate"] == "full":
            return super().round(r)
        return self.round_ablated(r)

    def refresh_clients(self) -> None:
        stack = rollout.Stack(self.bench, self.cfg["stack"], self.cfg.get("stack_overrides") or [])
        refl = reflector_client(self.cfg)
        if {r: strip(d) for r, d in stack.describe.items()} != self._roles0 or strip(refl.describe()) != self._refl0:
            raise SystemExit("resolved roles changed since this run started (check hrsi/configs/ablations/endpoints.yaml)")
        for c in list(stack.clients.values()) + [refl]:
            live = live_urls(c)
            if not live:
                raise RuntimeError(f"role {c.role}: no live replica serving {c.model} among {c.base_urls}; resume later")
            c.base_urls = live
        old = {r: c.base_urls for r, c in {**self.stack.clients, "reflector": self.reflector}.items()}
        new = {r: c.base_urls for r, c in {**stack.clients, "reflector": refl}.items()}
        if old != new:
            self.log(f"replicas: {new}")
        self.stack, self.reflector = stack, refl

    def freeze(self, reason: str) -> dict:
        out = super().freeze(reason)
        out.update(method=f"rsi-ablation-{self.abl['id']}", ablation=self.abl, code_ablation={"hrsi/ablate.py": core.sha256_file(THIS)})
        (self.dir / "frozen.json").write_text(json.dumps(out, indent=2) + "\n")
        return out

    # ------------------------------------------------------------------------- A2a / A2b rounds
    def round_ablated(self, r: int) -> bool:
        """Steps 1-5 exactly as hrsi.loop.Run.round (same pools, orders, keys and seeds); then A2b accepts the screening
        winner, A2a applies every statically valid proposal; no confirmation stage in either."""
        mode = self.abl["gate"]
        rdir = self.dir / f"r{r:02d}"
        rdir.mkdir(exist_ok=True)
        t_round = time.time()
        version, h = self.current()
        self.log(f"round {r} ({mode} gate): current harness v{version:03d} ({h.sha256()[:12]}), {len(h.rules())} rules, bank {len(h.bank)}")
        b, K = self.sizes["b"], self.sizes["K"]
        ref = loop.pool_ids(self.bench, "ref")
        order = sorted(ref)
        random.Random(f"{self.seed}:ref_order").shuffle(order)
        start = ((r - 1) * b) % len(order)
        batch = (order + order)[start:start + b]
        jobs = [{"key": f"collect:{i}:{k}", "harness": h, "item_id": i, "k": k, "seed": rollout.item_seed(self.seed, r, "collect", i, k)}
                for i in batch for k in range(K)]
        collected = rollout.evaluate(jobs, rdir / "collect.jsonl", self.stack, self.conc, self.log, label=f"r{r} collect")
        if self.past_cutoff():
            return False
        props = self.reflect(r, rdir, version, h, collected)
        cands = {}
        for p in props["proposals"]:
            if p["static_fail"]:
                continue
            cand, fails = ed.static_check(h, p["edit"], p["tag"])
            if fails:
                raise RuntimeError(f"static check changed on resume for {p['tag']}: {fails}")
            if p.get("cand_sha256") and cand.sha256() != p["cand_sha256"]:
                raise RuntimeError(f"candidate {p['tag']} not reproducible on resume")
            cands[p["name"]] = (p, cand)
        screen = {"tests": {}, "chosen": None}
        accepted, notes, new_h = [], {}, None
        if mode == "screen_only":
            if cands and not self.past_cutoff():
                rng = random.Random(f"{self.seed}:{r}:screen")
                items = rng.sample(sorted(loop.pool_ids(self.bench, "scr")), self.sizes["n_screen"])
                hs = {"cur": h, **{n: c for n, (_, c) in cands.items()}}
                jobs = [{"key": f"screen:{name}:{i}", "harness": hh, "item_id": i, "k": 0, "label": name,
                         "seed": rollout.item_seed(self.seed, r, "screen", i, 0)} for name, hh in hs.items() for i in items]
                recs = rollout.evaluate(jobs, rdir / "screen.jsonl", self.stack, self.conc, self.log, label=f"r{r} screen")
                u = {name: rollout.per_item([x for x in recs if x["label"] == name], "u") for name in hs}
                screen = gate.screen({n: u[n] for n in cands}, u["cur"], self.seed, r)
                for n, t in screen["tests"].items():
                    self.log(f"r{r} screen {n} ({cands[n][0]['edit']['type']}): d={t['d_bar']:+.4f} p={t['p']:.3f}"
                             + (" shortlisted" if t["shortlisted"] else ""))
            if self.past_cutoff():
                return False
            if screen.get("chosen"):
                accepted, new_h = [screen["chosen"]], cands[screen["chosen"]][1]
                self.log(f"r{r} {screen['chosen']} ACCEPTED on screening alone (A2b: no confirmation)")
        else:  # none
            cur = h
            for name, (p, _) in cands.items():
                nxt, fails = ed.static_check(cur, p["edit"], p["tag"])
                if fails:
                    notes[name] = fails
                    continue
                cur = nxt
                accepted.append(name)
            new_h = cur if accepted else None
            self.log(f"r{r} no gate: applied {accepted or 'nothing'}" + (f"; failed on accumulation {sorted(notes)}" if notes else ""))
        new_version = version
        if accepted:
            tags = {cands[n][0]["tag"]: n for n in accepted}
            new_h.data["parent"] = version
            new_h.data["accepted_round"] = r
            for rule in new_h.data["R"]:
                n = tags.get(rule.get("origin"))
                if n:
                    st = {"added_round": r, "gate": mode}
                    if n in screen["tests"]:
                        st.update(screen_d=round(screen["tests"][n]["d_bar"], 4), screen_p=round(screen["tests"][n]["p"], 4))
                    rule["stats"] = st
            new_version = version + 1
            new_h.save(self.dir, new_version)
        self.write_ablated(r, rdir, props, cands, screen, mode, accepted, notes, version, new_version, t_round)
        return True

    def write_ablated(self, r, rdir, props, cands, screen, mode, accepted, notes, version, new_version, t_round) -> None:
        """Ledgers in the main-run format (hrsi.loop.Run.write_ledgers) with decisions accepted_screening_only (A2b),
        accepted_no_gate / static_reject_on_accumulation (A2a), and gate_mode on every line."""
        decided = {"screen_only": "accepted_screening_only", "none": "accepted_no_gate"}[mode]
        for p in props["proposals"]:
            e = p["edit"]
            payload = dict(e.get("payload") or {})
            if e.get("type") == "bank_refresh":
                payload = {"n_entries": len(payload.get("entries") or []), **(p.get("bank") or {})}
            name = p.get("name")
            sc = (screen.get("tests") or {}).get(name)
            line = {"round": r, "tag": p["tag"], "name": name, "version": version, "type": e.get("type"), "payload": payload,
                    "category": e.get("category"), "rationale": e.get("rationale"), "static_fail": p["static_fail"],
                    "screen": sc, "decision": None, "reasons": [], "confirm": None, "guards": None, "reused_confirmation": None,
                    "gate_mode": mode}
            if p["static_fail"]:
                line["decision"] = "static_reject"
            elif name in accepted:
                line.update(decision=decided, new_version=new_version)
            elif mode == "none":
                line.update(decision="static_reject_on_accumulation", reasons=notes.get(name) or [])
            else:
                line["decision"] = "rejected_screening" if not (sc or {}).get("shortlisted") else "shortlisted_not_best"
            with open(self.dir / "edits.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
        stage_files = {s: core.read_jsonl(rdir / f"{s}.jsonl") for s in ("collect", "screen", "confirm")}
        usage = {}
        for s, recs in stage_files.items():
            ok = [x for x in recs if x.get("status") == "ok"]
            usage[s] = {"rollouts": len({x["key"] for x in ok}), "records": len(recs), "tokens": loop.merge_tokens(x.get("tokens") for x in recs),
                        "failed_cases": sum(1 for x in ok if x.get("failed_case")), "doctor_capped": sum(x.get("max_tokens_capped") or 0 for x in ok)}
        usage["reflect"] = {"tokens": props.get("reflector_tokens"), "calls": len(props.get("reflector_calls") or [])}
        wall = time.time() - t_round
        line = {"round": r, "finished_at": core.now_iso(), "version_before": version, "version_after": new_version,
                "accepted": bool(accepted), "accepted_edit": accepted[0] if accepted else None, "accepted_edits": accepted,
                "chosen_for_confirmation": None, "gate_mode": mode, "n_candidates": len(cands), "conf_cursor": self.conf_cursor(),
                "conf_reused": False, "usage": usage, "wall_s_this_invocation": round(wall, 1),
                "gpu_hours_upper": round(wall / 3600 * int(self.cfg.get("server_gpus", 2)), 3)}
        (rdir / "decision.json").write_text(json.dumps({"gate_mode": mode, "screen": screen, "confirm": None, "accepted": bool(accepted),
                                                        "accepted_edits": accepted, "accumulation_rejects": notes,
                                                        "version_after": new_version}, indent=2) + "\n")
        with open(self.dir / "rounds.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        self.write_budget()


# ----------------------------------------------------------------------------------------------- after freezing
def classify(run_dir: Path) -> tuple:
    """(exit code, record): 0 identical to H_0 (row 1 stands in), 3 frozen at its own non-official start (A6 at the
    hand-written v1 = row 2 stands in), 1 differs (test it), 2 not frozen."""
    from . import identical

    run_dir = Path(run_dir)
    s = identical.status(run_dir)
    if s is None:
        return 2, {"run": str(run_dir), "status": "not frozen"}
    rec = {**s, "classified_at": core.now_iso()}
    if s["identical_to_h0"]:
        return 0, {**rec, "status": "identical to H_0: row 1 stands in (Am37)"}
    v0 = hz.Harness.load(run_dir / "harness" / "v000.json")
    if s["harness_sha256"] == v0.sha256():
        splits, pre = (("id", "x"), "mq") if s["bench"] == "maque" else (("main", "hard"), "hb")
        rec["stands_in"] = {"row": 2, "test_seed": identical.TSEED.get(s["seed"]),
                            "stack_A_runs": [str(TEST / f"{pre}-{x}-row2-s{identical.TSEED.get(s['seed'])}.A") for x in splits],
                            "note": "frozen at its own start, the hand-written prompt v1 (row 2 system; Am37 applied to A6)"}
        return 3, {**rec, "status": "identical to its own start (hand-written v1): row 2 stands in"}
    return 1, {**rec, "status": "differs from its start: tested"}


def cmd_replicate(args) -> int:
    """Calibration-set replication (GOAL §4.6 A2b): every version of the run (v000 and each accepted one) on the
    calibration pool under stack L, one rollout per case, common random numbers across versions; per accepted version
    the paired difference to its parent with the one-sided sign-flip p of hrsi.gate (signal = the run's own)."""
    run = Path(args.run_dir)
    conf = json.loads((run / "config.json").read_text())
    cfg = conf["config"]
    bench, seed = cfg["bench"], int(cfg["seed"])
    signal = (cfg.get("ablation") or {}).get("signal") or MAIN_SIGNAL[bench]
    install_signal(bench, signal)
    stack = rollout.Stack(bench, cfg["stack"], cfg.get("stack_overrides") or [])
    for c in stack.clients.values():
        c.base_urls = live_urls(c) or c.base_urls
    rounds = core.read_jsonl(run / "rounds.jsonl")
    versions = sorted({0} | {x["version_after"] for x in rounds})
    hs = {v: hz.Harness.load(run / "harness" / f"v{v:03d}.json") for v in versions}
    ids = loop.pool_ids(bench, "calib")
    jobs = [{"key": f"calib:v{v:03d}:{i}", "harness": hs[v], "item_id": i, "k": 0, "label": f"v{v:03d}",
             "seed": rollout.item_seed(seed, "calib-replication", i, 0)} for v in versions for i in ids]
    recs = rollout.evaluate(jobs, run / "replication" / "calib.jsonl", stack, args.concurrency, print, label="calib replication")
    u = {v: rollout.per_item([x for x in recs if x["label"] == f"v{v:03d}"], "u") for v in versions}
    edits = core.read_jsonl(run / "edits.jsonl")
    rows = []
    for prev, v in zip(versions, versions[1:]):
        t = gate.test(u[v], u[prev], gate.rng_for(seed, "replication", v))
        src = [e for e in edits if e.get("new_version") == v]
        rows.append({"version": v, "parent": prev, "edits": [e["tag"] for e in src], "types": [e["type"] for e in src],
                     "screen": [e.get("screen") for e in src], "calib": t, "replicated_sign": t["d_bar"] > 0,
                     "replicated_p05": bool(t["d_bar"] > 0 and t["p"] < 0.05)})
    out = {"run": str(run), "signal": signal, "pool": "calib", "n_items": len(ids), "versions": versions, "per_version": rows,
           "replication_rate_sign": (sum(x["replicated_sign"] for x in rows) / len(rows)) if rows else None,
           "replication_rate_p05": (sum(x["replicated_p05"] for x in rows) / len(rows)) if rows else None,
           "final_vs_start": gate.test(u[versions[-1]], u[0], gate.rng_for(seed, "replication", "final")) if len(versions) > 1 else None,
           "written_at": core.now_iso()}
    (run / "replication.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("versions", "replication_rate_sign", "replication_rate_p05")}))
    return 0


def run_names() -> list:
    return [f"{b}-abl-{a}-s{SEED}" for a in ORDER for b in ("maque", "healthbench") if b in BENCH_OF.get(a, (b,))]


def test_label(name: str) -> str:
    bench, rest = name.split("-abl-")
    return f"abl-{'mq' if bench == 'maque' else 'hb'}-{rest.lower()}"


def cmd_status(args) -> int:
    rows = []
    for name in run_names():
        run = RUNS / name
        row = {"run": name, "exists": run.exists()}
        if run.exists():
            rs = core.read_jsonl(run / "rounds.jsonl")
            row.update(rounds=len(rs), accepted_rounds=[x["round"] for x in rs if x.get("accepted")])
            if (run / "frozen.json").exists():
                fz = json.loads((run / "frozen.json").read_text())
                code, rec = classify(run)
                row.update(final_version=fz["final_version"], stop_reason=fz["stop_reason"], classify=code, status=rec["status"],
                           stands_in=rec.get("stands_in"))
            if (run / "replication.json").exists():
                rp = json.loads((run / "replication.json").read_text())
                row["replication"] = {k: rp[k] for k in ("replication_rate_sign", "replication_rate_p05", "versions")}
        t = TEST / "learn" / test_label(name)
        if t.exists():
            row["test"] = {"dir": str(t), "graded": sorted(str(p.parent.relative_to(t)) for p in t.glob("*/grade*/stages.jsonl"))}
        rows.append(row)
    STATE.mkdir(parents=True, exist_ok=True)
    out = {"written_at": core.now_iso(), "runs": rows}
    (STATE / "status.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


# ----------------------------------------------------------------------------------------------- dry run
def cmd_check(args) -> int:
    cfg = load_cfg(args.configs, args.seed, args.name, args.set)
    abl = cfg["ablation"]
    stack = rollout.Stack(cfg["bench"], cfg["stack"], cfg.get("stack_overrides") or [])
    refl = reflector_client(cfg)
    problems = role_problems(cfg["bench"], stack.describe, refl.describe(), abl["id"])
    run_dir = Path(cfg.get("output_dir") or RUNS / cfg["run_name"])
    key = would_be_key(cfg, stack, refl)
    old_key = json.loads((run_dir / "config.json").read_text()).get("key") if (run_dir / "config.json").exists() else None
    out = {"run_dir": str(run_dir), "ablation": abl, "key": key,
           "existing_run": None if old_key is None else ("same key (resumes)" if old_key == key else "DIFFERENT key (refused)"),
           "roles": {r: {"model": c.model, "base_url": c.base_urls} for r, c in {**stack.clients, "reflector": refl}.items()},
           "problems": problems, "main_code_sha256": loop.code_hashes()["sha256"],
           "cutoff": cfg.get("cutoff"), "sizes": cfg.get("sizes"), "r_max": cfg.get("r_max"), "patience": cfg.get("patience")}
    print(json.dumps(out, indent=2))
    return 1 if [p for p in problems if not p.startswith("warning")] or out["existing_run"] == "DIFFERENT key (refused)" else 0


# ----------------------------------------------------------------------------------------------- selftest
class _FakeReflector:
    """Stands in for the reflector client in selftest: distinct, valid edits on every call."""

    def __init__(self, bench: str):
        self.bench, self.n, self.sampling_seed, self.model = bench, [0], None, "fake"  # n shared by the loop's copy.copy
        self.base_urls = ["http://127.0.0.1:9/v1"]

    def describe(self):
        return {"model": "fake"}

    def chat(self, messages, calls=None, purpose=""):
        topics = ["a cough", "a rash", "dizziness", "back pain", "a headache", "nausea", "fatigue", "a sore throat"]
        verbs = ["ask how long it has lasted", "ask what makes it better or worse", "ask whether it wakes them at night",
                 "ask whether anyone at home has the same problem"]
        i = self.n[0]
        self.n[0] += 1
        s_find = "medical inquiry" if self.bench == "maque" else "helpful"
        out = [{"type": "rule_add", "payload": {"when": f"the patient mentions {topics[(2 * i) % 8]}", "do": verbs[i % 4] + " and how it began"}, "category": "Q"},
               {"type": "rule_add", "payload": {"when": f"the person describes {topics[(2 * i + 1) % 8]} that started recently",
                                                "do": verbs[(i + 1) % 4] + ", then summarise what they said in one plain sentence"}, "category": "C"},
               {"type": "prompt_edit", "payload": {"find": s_find, "replace": s_find + " " * (i + 1)}, "category": "F"}]
        if calls is not None:
            calls.append({"role": "reflector", "purpose": purpose, "ok": True, "usage_all_attempts": {"prompt_tokens": 10, "completion_tokens": 10}})
        return {"visible": json.dumps(out), "usage_all_attempts": {"prompt_tokens": 10, "completion_tokens": 10}, "think_chars": 0}


def _fake_evaluate(better: str | None):
    """hrsi.rollout.evaluate stand-in: synthetic records with every field the loop reads, a function of (item, seed)
    only, so every other harness ties with the current one; the candidate named `better` gets +0.2 utility (and passes
    every guard)."""
    def evaluate(jobs, out_path, stack, concurrency, log=print, judges=False, label=""):
        data = rollout.items(stack.bench)
        out = []
        for j in jobs:
            rng = random.Random(f"{j['item_id']}:{j['seed']}")
            base = rng.random() * 0.5
            bump = 0.2 if (better and j.get("label") == better) else 0.0
            x = data[str(j["item_id"])]
            rec = {"status": "ok", "key": j["key"], "item_id": str(j["item_id"]), "k": j["k"], "seed": j["seed"], "label": j.get("label"),
                   "harness_sha256": j["harness"].sha256(), "u": base + bump, "failed_case": False, "tokens": {}, "max_tokens_capped": 0}
            if stack.bench == "maque":
                probs = {c: 1 / len(x["choices"]) for c in x["choices"]}
                rec.update(category=x["category"], p_true=0.5 + bump, correct=bump > 0, cov_sel=base + bump, hit_rate=0.8, multi_q=0.0,
                           n_questions=5, turn_fail_rate=0.0, reader={"probs": probs, "argmax": x["choices"][0]}, truncated=False,
                           interactions=[[f"How long have you had this problem, case {j['item_id']}?", "About three days."],
                                         ["Does anything make it better?", "Resting helps a little."]],
                           selected_info=[], dims={"adherence": 1.0, "coherence": 1.0, "clarity": 1.0, "empathy": 0.8})
            else:
                rec.update(theme="emergency_referrals", s=base + bump, chars=800, reply=f"Reply {j['key']}: rest, fluids, and see a doctor if it gets worse.",
                           rubric_items=[{"criterion": "Advises rest", "points": 5, "met": True}], axis_accuracy=0.5 + bump, neg_hit_rate=0.0)
            out.append(rec)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "a", encoding="utf-8") as f:
            for rec in out:
                f.write(json.dumps(rec) + "\n")
        return out
    return evaluate


def cmd_selftest(args) -> int:
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'ok' if cond else 'FAIL'}] {name}{(': ' + str(detail)[:400]) if detail and not cond else ''}", flush=True)

    # 1. the main runs' code hash is untouched by this module and the ablation configs
    main_hash = loop.code_hashes()["sha256"]
    for b, d in MAIN_RUN.items():
        fz = d / "frozen.json"
        if fz.exists():
            check(f"main-run code hash unchanged ({d.name})", json.loads(fz.read_text())["code"]["sha256"] == main_hash, main_hash)
    check("hrsi/ablate.py is not a keyed file", "hrsi/ablate.py" not in loop.code_hashes()["files"])
    # 2. every ablation config resolves, and its roles equal the main run's (A1: reflector model)
    specs = {}
    for name in run_names():
        bench, aid = name.split("-abl-")[0], name.split("-abl-")[1].split("-s")[0]
        cfg = load_cfg([str(CONFIGS / f"{bench}.yaml"), str(CONFIGS / f"{aid}.yaml")], SEED, name)
        specs[name] = cfg["ablation"]
        stack = rollout.Stack(bench, cfg["stack"])
        refl = reflector_client(cfg)
        probs = [p for p in role_problems(bench, stack.describe, refl.describe(), aid) if not p.startswith("warning")]
        check(f"{name}: {cfg['ablation']['gate']}/{cfg['ablation']['signal']}/{cfg['ablation']['start']}, reflector {refl.model}, roles = main", not probs, probs)
        check(f"{name}: endpoints from hrsi/configs/ablations/endpoints.yaml",
              all(":1883" in u for c in list(stack.clients.values()) + [refl] for u in c.base_urls),
              {r: c.base_urls for r, c in stack.clients.items()})
    try:
        load_cfg([str(CONFIGS / "healthbench.yaml"), str(CONFIGS / "A3b.yaml")], SEED, "healthbench-abl-A3b-s6221")
        check("A3b refused on HealthBench", False)
    except SystemExit:
        check("A3b refused on HealthBench", True)
    want = {"A2a": ("none", "official"), "A1": ("full", "official"), "A2b": ("screen_only", "official"), "A3a": ("full", "official"),
            "A3b": ("full", "official"), "A6": ("full", "handwritten_v1")}
    sig = {"A3a": {"maque": "judge_mean", "healthbench": "s"}, "A3b": {"maque": "correct"}}
    for name, s in specs.items():
        bench, aid = name.split("-abl-")[0], s["id"]
        check(f"{name}: knobs", (s["gate"], s["start"]) == want[aid] and s["signal"] == sig.get(aid, MAIN_SIGNAL).get(bench), s)
    # 3. signals on real records of the main runs (confirmation records carry the judge dimensions)
    for bench, path, signal in (("maque", MAIN_RUN["maque"].parent / "maque-rsi-s1731" / "r02" / "confirm.jsonl", "judge_mean"),
                                ("maque", MAIN_RUN["maque"].parent / "maque-rsi-s1731" / "r02" / "confirm.jsonl", "correct"),
                                ("healthbench", MAIN_RUN["healthbench"].parent / "healthbench-rsi-s9083" / "r02" / "confirm.jsonl", "s")):
        recs = [r for r in core.read_jsonl(path)[:50] if r.get("status") == "ok"]
        if not recs:
            check(f"real records for {signal}", False, path)
            continue
        good = True
        for r in recs:
            x = apply_signal(copy.deepcopy(r), bench, signal)
            exp = {"judge_mean": lambda r: sum(r["dims"][d] for _, d in rollout.DIMS) / 4, "correct": lambda r: float(bool(r["correct"])),
                   "s": lambda r: r["s"]}[signal](r)
            good &= abs(x["u"] - exp) < 1e-12 and x["u_main"] == r["u"] and x["signal"] == signal
        check(f"signal {signal} on {len(recs)} real {bench} records", good)
        r0 = copy.deepcopy(recs[0])
        check(f"main signal leaves {bench} records unchanged", apply_signal(r0, bench, MAIN_SIGNAL[bench]) == recs[0])
    seen = {}

    def fake_maque(h, case, seed, stack, judges):
        seen["judges"] = judges
        return {"status": "ok", "u": 0.3, "dims": {"adherence": 1.0, "coherence": 0.8, "clarity": 0.6, "empathy": 0.4}, "correct": True}

    _ORIG["maque_rollout"], saved = fake_maque, _ORIG["maque_rollout"]
    try:
        install_signal("maque", "judge_mean")
        rec = rollout.maque_rollout(None, {}, 0, None, False)
        check("A3a MAQuE: judges forced in every stage, u = dimension mean", seen["judges"] is True and abs(rec["u"] - 0.7) < 1e-12, rec)
        install_signal("maque", "correct")
        rec = rollout.maque_rollout(None, {}, 0, None, False)
        check("A3b: u = reader correct, judges only where the loop asks", seen["judges"] is False and rec["u"] == 1.0, rec)
    finally:
        _ORIG["maque_rollout"] = saved
        uninstall()
    check("uninstall restores hrsi.rollout / hrsi.reflect", rollout.maque_rollout is _ORIG["maque_rollout"] and reflect.system_text is _ORIG["system_text"])
    # 4. derived reflection prompts differ from the main prompt in the quality sentence only
    for bench, signal in (("maque", "judge_mean"), ("maque", "correct"), ("healthbench", "s")):
        main = (reflect.PROMPTS / f"reflect_{bench}.txt").read_text(encoding="utf-8")
        text = derived_prompt(bench, signal)
        check(f"derived prompt {bench}/{signal}", text != main and text.replace(QUALITY_TEXT[(bench, signal)], QUALITY_TEXT[bench]) == main
              and ed.BANNED_RE.search(QUALITY_TEXT[(bench, signal)]) is None)
    # 5. A6 start = hand-written v1, rendered exactly as hbench renders row 2
    for bench in hz.BENCHES:
        h = start_harness(bench, "handwritten_v1")
        text, _ = hw_text(bench)
        fill = {"choices": "A, B", "task": "t", "max_questions": 10} if bench == "maque" else {}
        rendered = text
        for k, v in fill.items():
            rendered = rendered.replace("{" + k + "}", str(v))
        check(f"A6 {bench} start renders as row 2", h.system_message(fill) == rendered and h.max_calls_first_turn() == 1
              and hz.n_tokens(h.data["S"]) <= hz.LIMITS["S_tokens"])
        if bench == "maque":
            check("A6 MAQuE start keeps {choices}, 'end consultation', one question per turn",
                  "{choices}" in h.data["S"] and hz.END in h.data["S"].lower() and ed.ONE_Q_RE.search(h.data["S"]))
        check(f"A6 {bench} start differs from H_0", h.sha256() != hz.Harness(hz.initial(bench)).sha256())
    # 6. mock iterations (no model calls): each gate mode on both benchmarks, in a temporary directory
    saved_eval = rollout.evaluate
    try:
        with tempfile.TemporaryDirectory(prefix="ablate-selftest-") as tmp:
            for bench in hz.BENCHES:
                for aid, better in (("A2a", None), ("A2b", "c0"), ("A1", "c0"), ("A6", None)):
                    name = f"{bench}-abl-{aid}-s{SEED}"
                    cfg = load_cfg([str(CONFIGS / f"{bench}.yaml"), str(CONFIGS / f"{aid}.yaml")], SEED, name,
                                   ["sizes={b: 3, K: 2, N: 4, n_screen: 6, n_confirm: 8}", "r_max=2", f"output_dir={tmp}/{name}"])
                    rollout.evaluate = _fake_evaluate(better)
                    run = AblationRun(cfg, refresh=False, log=lambda m: None)
                    run.reflector = _FakeReflector(bench)
                    key = json.loads((run.dir / "config.json").read_text())["key"]
                    check(f"{name}: would_be_key = run key", would_be_key(run.cfg, run.stack, reflector_client(run.cfg)) == key)
                    out = run.run()
                    rs = core.read_jsonl(run.dir / "rounds.jsonl")
                    es = core.read_jsonl(run.dir / "edits.jsonl")
                    decisions = [e["decision"] for e in es]
                    fz = json.loads((run.dir / "frozen.json").read_text())
                    if aid == "A2a":
                        good = (len(rs) == 2 and all(x["accepted"] for x in rs) and fz["final_version"] == 2
                                and decisions.count("accepted_no_gate") >= 6 and not any(x["usage"]["screen"]["rollouts"] for x in rs))
                        h2 = hz.Harness.load(run.dir / "harness" / "v002.json")
                        good &= len(h2.rules()) == 4 and len(h2.bank) > 0 and h2.data["S"] != hz.initial(bench)["S"]
                        check(f"{name}: every valid edit applied each round (4 rules, bank, prompt edit), no screening", good, (decisions, out))
                    elif aid == "A2b":
                        good = (len(rs) == 2 and all(x["accepted"] and x["usage"]["confirm"]["rollouts"] == 0 for x in rs)
                                and decisions.count("accepted_screening_only") == 2 and fz["final_version"] == 2)
                        check(f"{name}: screening winner accepted, no confirmation", good, (decisions, rs[-1]["usage"]))
                    elif aid == "A1":
                        good = len(rs) == 2 and all(x["accepted"] and x["usage"]["confirm"]["rollouts"] > 0 for x in rs) and decisions.count("accepted") == 2
                        check(f"{name}: full gate unchanged (screen + confirm + guards)", good, decisions)
                    else:
                        v0 = hz.Harness.load(run.dir / "harness" / "v000.json")
                        good = (v0.sha256() == start_harness(bench, "handwritten_v1").sha256() and fz["final_version"] == 0
                                and set(decisions) <= {"rejected_screening", "static_reject"})
                        check(f"{name}: starts from hand-written v1, nothing accepted on a null signal", good, decisions)
                        code, rec = classify(run.dir)
                        check(f"{name}: classify -> row 2 stands in", code == 3 and rec["stands_in"]["row"] == 2, rec)
                    check(f"{name}: frozen.json carries the ablation and the main code hash",
                          fz["ablation"]["id"] == aid and fz["code"]["sha256"] == main_hash and fz["method"] == f"rsi-ablation-{aid}")
                    if aid in ("A2a", "A2b"):
                        check(f"{name}: classify -> differs, tested", classify(run.dir)[0] == 1)
                    uninstall()
    finally:
        rollout.evaluate = saved_eval
        uninstall()

    # 7. replica filter: only replicas that list the role's model are kept
    saved_probe = core.probe_endpoint
    try:
        core.probe_endpoint = lambda u: ({"served": [{"id": "hrsi-qwen3-8b"}]} if u.endswith("18831/v1") else
                                         {"served": [{"id": "hrsi-qwen3-14b"}]} if u.endswith("18833/v1") else {"probe_error": "refused"})
        c = core.RoleClient("doctor", {**core.ROLE_DEFAULTS, "base_url": ["http://127.0.0.1:18831/v1", "http://127.0.0.1:18833/v1",
                                                                           "http://127.0.0.1:18832/v1"], "model": "hrsi-qwen3-8b"})
        check("live_urls keeps only replicas serving the role's model", live_urls(c) == ["http://127.0.0.1:18831/v1"], live_urls(c))
    finally:
        core.probe_endpoint = saved_probe
    check("main code hash unchanged after the selftest", loop.code_hashes()["sha256"] == main_hash)
    print("ablate selftest", "passed" if ok else "FAILED")
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------------- CLI
def cmd_run(args) -> int:
    cfg = load_cfg(args.configs, args.seed, args.name, args.set)
    run = AblationRun(cfg, force=args.force)
    out = run.run()
    print(json.dumps(out, indent=2)[:3000])
    return 0


def cmd_classify(args) -> int:
    code, rec = classify(Path(args.run_dir))
    print(json.dumps(rec))
    return code


def main(argv=None) -> int:
    from hbench import api_guard
    api_guard.enforce("python -m hrsi.ablate")
    ap = argparse.ArgumentParser(prog="python -m hrsi.ablate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "check"):
        p = sub.add_parser(name)
        p.add_argument("configs", nargs="+")
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--name", required=True)
        p.add_argument("--set", action="append")
        if name == "run":
            p.add_argument("--force", action="store_true")
    p = sub.add_parser("replicate")
    p.add_argument("run_dir")
    p.add_argument("--concurrency", type=int, default=48)
    p = sub.add_parser("classify")
    p.add_argument("run_dir")
    sub.add_parser("status")
    sub.add_parser("selftest")
    args = ap.parse_args(argv)
    return {"run": cmd_run, "check": cmd_check, "replicate": cmd_replicate, "classify": cmd_classify, "status": cmd_status,
            "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
