"""The harness-RSI iteration (GOAL §3.3, §3.6, §3.7). Everything is resumable from the run directory's files.

Run directory <RAID>/runs/hrsi/<name>/ (main runs: <bench>-rsi-s<seed>):
  config.json        resolved config, stack roles, code / prompt / pool hashes (a resume must match, or --force)
  harness/vNNN.json  accepted versions (full S, R, W, parent, applied edits, content hash); bank/vNNN.jsonl their banks
  edits.jsonl        every proposal: type, payload, category, static checks, screening and confirmation statistics,
                     guards, decision, whether the confirmation data were reused
  rounds.jsonl       one line per finished round: versions, rollouts, calls, tokens, wall time, confirmation cursor
  budget.json        cumulative rollouts / calls / tokens / wall time
  r{NN}/             collect.jsonl (T_ref x K under H_t), reflect.json (prompt hash, raw replies, parsed edits, checks),
                     screen.jsonl, confirm.jsonl, decision.json
  frozen.json        final version and hashes (written when the iteration stops)
Stopping: R_max rounds, `patience` consecutive rounds without an acceptance, or the cutoff time (the last accepted
version counts; a round in progress at the cutoff is abandoned).
"""
from __future__ import annotations

import datetime
import json
import random
import time
from pathlib import Path
from zoneinfo import ZoneInfo

from hbench import core

from . import edits as ed
from . import gate, reflect, rollout
from . import harness as hz

PKG = Path(__file__).resolve().parent
POOLS = core.RAID / "data" / "hrsi-pools-v1"
RUNS = core.RAID / "runs" / "hrsi"
ET = ZoneInfo("America/New_York")
DEFAULTS = {
    "maque": {"b": 24, "K": 4, "N": 4, "n_screen": 100, "n_confirm": 150},
    "healthbench": {"b": 32, "K": 4, "N": 4, "n_screen": 150, "n_confirm": 300},
}


LOOP_FILES = ("harness.py", "rollout.py", "edits.py", "gate.py", "reflect.py", "loop.py")
HBENCH_FILES = ("core.py", "lstack.py", "maque_runner.py")


def code_hashes() -> dict:
    """Digests of the code that decides what a run does: the hrsi loop modules, the reflection prompts, and the hbench
    modules and vendored benchmark code the rollouts call (CLI and analysis files are excluded on purpose, so that
    adding an analysis command does not block resuming a running iteration)."""
    files = [PKG / f for f in LOOP_FILES] + sorted((PKG / "prompts").glob("*"))
    hb_root = core.REPO / "hbench"
    files += [hb_root / f for f in HBENCH_FILES] + sorted(p for p in (hb_root / "vendor").rglob("*.py") if "__pycache__" not in p.parts)
    files += sorted((hb_root / "harness").glob("*.txt")) + sorted((hb_root / "prompts").glob("*"))
    digests = {str(p.relative_to(core.REPO)): core.sha256_file(p) for p in files if p.is_file()}
    return {"sha256": core.sha256_json(digests), "files": digests, "hbench_fingerprint_full": core.code_fingerprint()["sha256"]}


def pool_ids(bench: str, name: str) -> list:
    return [x.strip() for x in (POOLS / f"{bench}_{name}.ids").read_text().splitlines() if x.strip()]


class Run:
    def __init__(self, cfg: dict, force: bool = False, log=None):
        self.cfg = cfg
        self.bench = cfg["bench"]
        self.seed = int(cfg["seed"])
        self.sizes = {**DEFAULTS[self.bench], **(cfg.get("sizes") or {})}
        self.dir = Path(cfg.get("output_dir") or RUNS / cfg["run_name"])
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log = log or core.RunLog(self.dir)
        self.stack = rollout.Stack(self.bench, cfg["stack"], cfg.get("stack_overrides") or [])
        refl_cfg = core.load_config(cfg["reflector"])
        self.reflector = core.RoleClient("reflector", core.resolve_role(refl_cfg, "reflector"))
        self.conc = int((cfg.get("concurrency") or {}).get("rollouts", 48))
        self.cutoff = datetime.datetime.fromisoformat(cfg.get("cutoff", "2026-12-16T23:59:00-05:00"))
        self.check_config(force)

    # ------------------------------------------------------------------------- config and state
    def check_config(self, force: bool) -> None:
        sums = (POOLS / "SHA256SUMS").read_text()
        snap = {"config": {k: v for k, v in self.cfg.items() if not k.startswith("_")}, "sizes": self.sizes,
                "code": code_hashes(), "reflect_prompts": reflect.prompt_hashes(), "pools_sha256sums": core.sha256_bytes(sums.encode()),
                "stack_roles": self.stack.describe, "reflector": self.reflector.describe(),
                "servers": [core.probe_endpoint(u) for u in sorted({u for c in self.stack.clients.values() for u in c.base_urls})]}
        roles = {r: {k: v for k, v in d.items() if k not in ("base_url", "api_key")} for r, d in
                 {**snap["stack_roles"], "reflector": snap["reflector"]}.items()}  # replicas may be added on resume
        key = core.sha256_json({"config": snap["config"], "sizes": snap["sizes"], "code": snap["code"]["sha256"],
                                "reflect_prompts": snap["reflect_prompts"], "pools_sha256sums": snap["pools_sha256sums"],
                                "roles": roles})
        path = self.dir / "config.json"
        if path.exists():
            old = json.loads(path.read_text())
            if old.get("key") != key and not force:
                raise SystemExit(f"{self.dir}: config, code, prompts or pools changed since this run started; "
                                 "use a new run name (or --force and record an amendment)")
            with open(self.dir / "invocations.jsonl", "a") as f:
                f.write(json.dumps({"at": core.now_iso(), "key": key, "forced": old.get("key") != key}) + "\n")
            return
        path.write_text(json.dumps({"key": key, "written_at": core.now_iso(), **snap}, indent=2, ensure_ascii=False) + "\n")

    def rounds(self) -> list:
        return core.read_jsonl(self.dir / "rounds.jsonl")

    def current(self) -> tuple:
        rs = self.rounds()
        version = rs[-1]["version_after"] if rs else 0
        return version, hz.Harness.load(self.dir / "harness" / f"v{version:03d}.json")

    def edits_log(self) -> list:
        return core.read_jsonl(self.dir / "edits.jsonl")

    # ------------------------------------------------------------------------- driver
    def run(self) -> dict:
        if not (self.dir / "harness" / "v000.json").exists():
            hz.Harness(hz.initial(self.bench)).save(self.dir, 0)
        if (self.dir / "frozen.json").exists():
            self.log("already frozen")
            return json.loads((self.dir / "frozen.json").read_text())
        while True:
            rs = self.rounds()
            streak = 0
            for r in reversed(rs):
                if r["accepted"]:
                    break
                streak += 1
            if len(rs) >= int(self.cfg.get("r_max", 10)):
                return self.freeze("r_max")
            if streak >= int(self.cfg.get("patience", 3)):
                return self.freeze(f"no acceptance in {streak} consecutive rounds")
            if self.past_cutoff():
                return self.freeze("cutoff")
            r = len(rs) + 1
            if not self.round(r):
                return self.freeze("cutoff (round abandoned)")
            if self.cfg.get("max_rounds_this_invocation") and r >= int(self.cfg["max_rounds_this_invocation"]):
                self.log(f"stopping after round {r} (max_rounds_this_invocation); not frozen")
                return {"stopped_after_round": r}

    def past_cutoff(self) -> bool:
        return datetime.datetime.now(ET) > self.cutoff

    # ------------------------------------------------------------------------- one round
    def round(self, r: int) -> bool:
        rdir = self.dir / f"r{r:02d}"
        rdir.mkdir(exist_ok=True)
        t_round = time.time()
        version, h = self.current()
        self.log(f"round {r}: current harness v{version:03d} ({h.sha256()[:12]}), {len(h.rules())} rules, bank {len(h.bank)}")
        b, K = self.sizes["b"], self.sizes["K"]
        # 1. collect on T_ref
        ref = pool_ids(self.bench, "ref")
        order = sorted(ref)
        random.Random(f"{self.seed}:ref_order").shuffle(order)
        start = ((r - 1) * b) % len(order)
        batch = (order + order)[start:start + b]
        jobs = [{"key": f"collect:{i}:{k}", "harness": h, "item_id": i, "k": k, "seed": rollout.item_seed(self.seed, r, "collect", i, k)}
                for i in batch for k in range(K)]
        collected = rollout.evaluate(jobs, rdir / "collect.jsonl", self.stack, self.conc, self.log, label=f"r{r} collect")
        if self.past_cutoff():
            return False
        # 2-4. contrasts, reflection, static checks
        props = self.reflect(r, rdir, version, h, collected)
        cands = {}
        for p in props["proposals"]:
            if p["static_fail"]:
                continue
            cand, fails = ed.static_check(h, p["edit"], p["tag"])
            if fails:  # deterministic: cannot differ from the recorded check
                raise RuntimeError(f"static check changed on resume for {p['tag']}: {fails}")
            if p.get("cand_sha256") and cand.sha256() != p["cand_sha256"]:
                raise RuntimeError(f"candidate {p['tag']} not reproducible on resume")
            cands[p["name"]] = (p, cand)
        # 5. screening
        screen = {"tests": {}, "chosen": None}
        if cands and not self.past_cutoff():
            rng = random.Random(f"{self.seed}:{r}:screen")
            items = rng.sample(sorted(pool_ids(self.bench, "scr")), self.sizes["n_screen"])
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
        # 6. confirmation on a fresh batch
        conf = None
        cursor, reuse = self.conf_cursor(), False
        chosen = screen.get("chosen")
        if chosen:
            order = pool_ids(self.bench, f"conf_order_s{self.seed}")
            n_c = self.sizes["n_confirm"]
            if cursor + n_c > len(order):
                reuse = True
            items = [order[(cursor + j) % len(order)] for j in range(n_c)]
            hs = {"cur": h, chosen: cands[chosen][1]}
            jobs = [{"key": f"confirm:{name}:{i}", "harness": hh, "item_id": i, "k": 0, "label": name,
                     "seed": rollout.item_seed(self.seed, r, "confirm", i, 0)} for name, hh in hs.items() for i in items]
            judges = self.bench == "maque"
            recs = rollout.evaluate(jobs, rdir / "confirm.jsonl", self.stack, self.conc, self.log, judges=judges, label=f"r{r} confirm")
            spec = rollout.MAQUE_GUARDS if self.bench == "maque" else rollout.HB_GUARDS
            by = {name: [x for x in recs if x["label"] == name] for name in hs}
            mets = {name: {m: rollout.per_item(by[name], m) for m, _, _ in spec} for name in hs}
            conf = gate.confirm(rollout.per_item(by[chosen], "u"), rollout.per_item(by["cur"], "u"), mets[chosen], mets["cur"], spec, self.seed, r)
            conf.update(items=len(items), cursor_start=cursor, reuse=reuse, candidate=chosen)
            cursor += n_c
            self.log(f"r{r} confirm {chosen}: d={conf['test']['d_bar']:+.4f} p={conf['test']['p']:.4f} -> "
                     + ("ACCEPT" if conf["accept"] else "reject: " + "; ".join(conf["reasons"])))
            if self.past_cutoff():
                return False
        # 7. decision and ledgers
        accepted = bool(conf and conf["accept"])
        new_version = version
        if accepted:
            p, cand = cands[chosen]
            cand.data["parent"] = version
            cand.data["accepted_round"] = r
            for rule in cand.data["R"]:
                if rule.get("origin") == p["tag"]:
                    rule["stats"] = {"added_round": r, "confirm_d": round(conf["test"]["d_bar"], 4), "confirm_p": round(conf["test"]["p"], 4)}
            new_version = version + 1
            cand.save(self.dir, new_version)
        self.write_ledgers(r, rdir, props, cands, screen, conf, chosen, accepted, version, new_version, cursor, reuse, t_round)
        return True

    def conf_cursor(self) -> int:
        rs = self.rounds()
        return rs[-1]["conf_cursor"] if rs else 0

    # ------------------------------------------------------------------------- reflection
    def reflect(self, r: int, rdir: Path, version: int, h: hz.Harness, collected: list) -> dict:
        path = rdir / "reflect.json"
        if path.exists():
            return json.loads(path.read_text())
        n_total = self.sizes["N"]
        bank_round = r % 2 == 1
        n_refl = n_total - 1 if bank_round else n_total
        data = rollout.items(self.bench)
        msgs, shown = reflect.build_messages(self.bench, h, version, self.edits_log(), collected, data, n_refl)
        calls: list = []
        attempts = []
        proposals = []

        def ask(messages, attempt):
            client = __import__("copy").copy(self.reflector)
            client.sampling_seed = rollout.item_seed(self.seed, r, "reflect", attempt)
            try:
                rec = client.chat(messages, calls=calls, purpose=f"reflect:{attempt}")
                return rec["visible"], rec
            except core.CallFailed as e:
                return "", e.record

        out, rec = ask(msgs, 0)
        raw = reflect.parse_edits(out)[: n_refl]
        attempts.append({"visible": out, "n_parsed": len(raw), "usage": rec.get("usage_all_attempts"), "think_chars": rec.get("think_chars")})
        results = self.check_all(h, raw, r, 0)
        n_ok = sum(1 for x in results if not x["static_fail"])
        if n_ok < 2:
            msgs2 = msgs + [{"role": "assistant", "content": out or "[]"},
                            {"role": "user", "content": reflect.rewrite_message([(x["edit"], x["static_fail"]) for x in results], n_refl)}]
            out2, rec2 = ask(msgs2, 1)
            raw2 = reflect.parse_edits(out2)[: n_refl]
            attempts.append({"visible": out2, "n_parsed": len(raw2), "usage": rec2.get("usage_all_attempts"), "think_chars": rec2.get("think_chars")})
            results2 = self.check_all(h, raw2, r, 1)
            ok = [x for x in results if not x["static_fail"]]
            seen = {json.dumps(x["edit"]["payload"], sort_keys=True) for x in ok}
            extra = [x for x in results2 if not x["static_fail"] and json.dumps(x["edit"]["payload"], sort_keys=True) not in seen]
            results = results + results2
            keep = (ok + extra)[: n_refl]
            keep_tags = {x["tag"] for x in keep}
            for x in results:
                if not x["static_fail"] and x["tag"] not in keep_tags:
                    x["static_fail"] = ["dropped: more than N valid edits after the rewrite"]
        proposals = results
        if bank_round:
            proposals.append(self.bank_refresh(r, h, collected))
        for i, p in enumerate(proposals):
            p["name"] = f"c{i}"
        props = {"round": r, "version": version, "prompt_sha256": core.sha256_json(msgs), "reflect_prompts": reflect.prompt_hashes(),
                 "contrasts": shown, "attempts": attempts, "proposals": proposals,
                 "reflector_calls": [{k: c.get(k) for k in ("purpose", "ok", "error", "usage_all_attempts", "wall_s", "think_chars", "finish_reason")}
                                     for c in calls],
                 "reflector_tokens": rollout._tokens(calls)}  # noqa: SLF001
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(props, indent=2, ensure_ascii=False) + "\n")
        tmp.replace(path)
        self.log(f"r{r} reflection: {len(proposals)} proposals, {sum(1 for p in proposals if not p['static_fail'])} pass static checks")
        return props

    def check_all(self, h: hz.Harness, raw: list, r: int, attempt: int) -> list:
        out = []
        for i, e in enumerate(raw):
            tag = f"r{r:02d}-a{attempt}-e{i}"
            try:
                edit = ed.normalise(e)
            except ValueError as err:
                out.append({"tag": tag, "edit": {"type": None, "payload": e}, "static_fail": [f"V1: {err}"]})
                continue
            if edit["type"] == "bank_refresh":
                out.append({"tag": tag, "edit": edit, "static_fail": ["V1: bank_refresh is proposed by the system only"]})
                continue
            cand, fails = ed.static_check(h, edit, tag)
            out.append({"tag": tag, "edit": edit, "static_fail": fails, "cand_sha256": cand.sha256() if cand else None})
        return out

    def bank_refresh(self, r: int, h: hz.Harness, collected: list) -> dict:
        frac = float(self.cfg.get("bank_top_frac", 0.30))
        ranked = sorted(collected, key=lambda x: (-x["u"], x["key"]))
        top = [x for x in ranked[: max(1, round(frac * len(ranked)))] if not x.get("failed_case")]
        data = rollout.items(self.bench)
        entries = []
        for x in top:
            if self.bench == "maque":
                es = hz.maque_bank_entries(x, data[x["item_id"]]["choices"])
            else:
                e = hz.hb_bank_entry(data[x["item_id"]]["prompt"], x["reply"])
                es = [e] if e else []
            for e in es:
                e.update(u=x["u"], source={"round": r, "item": x["item_id"], "k": x["k"]})
                entries.append(e)
        kept, dropped = ed.filter_bank_entries(self.bench, entries)
        for n, e in enumerate(kept):
            e["id"] = f"r{r:02d}-{n:04d}"
        edit = {"type": "bank_refresh", "payload": {"entries": kept}, "category": None, "rationale": "system: odd-round bank refresh"}
        tag = f"r{r:02d}-bank"
        cand, fails = ed.static_check(h, edit, tag) if kept else (None, ["no entries"])
        return {"tag": tag, "edit": edit, "static_fail": fails, "cand_sha256": cand.sha256() if cand else None,
                "bank": {"rollouts": len(top), "entries": len(entries), "dropped_v4": dropped, "kept": len(kept)}}

    # ------------------------------------------------------------------------- ledgers
    def write_ledgers(self, r, rdir, props, cands, screen, conf, chosen, accepted, version, new_version, cursor, reuse, t_round):
        for p in props["proposals"]:
            e = p["edit"]
            payload = dict(e.get("payload") or {})
            if e.get("type") == "bank_refresh":
                payload = {"n_entries": len(payload.get("entries") or []), **(p.get("bank") or {})}
            name = p.get("name")
            sc = (screen.get("tests") or {}).get(name)
            line = {"round": r, "tag": p["tag"], "name": name, "version": version, "type": e.get("type"), "payload": payload,
                    "category": e.get("category"), "rationale": e.get("rationale"), "static_fail": p["static_fail"],
                    "screen": sc, "decision": None, "reasons": [], "confirm": None, "guards": None, "reused_confirmation": None}
            if p["static_fail"]:
                line["decision"] = "static_reject"
            elif name == chosen and conf:
                line.update(confirm=conf["test"], guards=conf["guards"], reasons=conf["reasons"], reused_confirmation=conf["reuse"],
                            decision="accepted" if conf["accept"] else "rejected_confirmation")
                if accepted:
                    line["new_version"] = new_version
            else:
                line["decision"] = "rejected_screening" if not (sc or {}).get("shortlisted") else "shortlisted_not_best"
            with open(self.dir / "edits.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
        stage_files = {s: core.read_jsonl(rdir / f"{s}.jsonl") for s in ("collect", "screen", "confirm")}
        usage = {}
        for s, recs in stage_files.items():
            ok = [x for x in recs if x.get("status") == "ok"]
            usage[s] = {"rollouts": len({x["key"] for x in ok}), "records": len(recs), "tokens": merge_tokens(x.get("tokens") for x in recs),
                        "failed_cases": sum(1 for x in ok if x.get("failed_case")), "doctor_capped": sum(x.get("max_tokens_capped") or 0 for x in ok)}
        usage["reflect"] = {"tokens": props.get("reflector_tokens"), "calls": len(props.get("reflector_calls") or [])}
        wall = time.time() - t_round
        line = {"round": r, "finished_at": core.now_iso(), "version_before": version, "version_after": new_version,
                "accepted": accepted, "accepted_edit": chosen if accepted else None, "chosen_for_confirmation": chosen,
                "n_candidates": len(cands), "conf_cursor": cursor, "conf_reused": reuse, "usage": usage,
                "wall_s_this_invocation": round(wall, 1), "gpu_hours_upper": round(wall / 3600 * int(self.cfg.get("server_gpus", 2)), 3)}
        (rdir / "decision.json").write_text(json.dumps({"screen": screen, "confirm": conf, "accepted": accepted,
                                                        "version_after": new_version}, indent=2) + "\n")
        with open(self.dir / "rounds.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        self.write_budget()

    def write_budget(self) -> None:
        tot = {"rounds": 0, "rollouts": {}, "tokens": {}, "reflector_calls": 0, "wall_s": 0.0, "gpu_hours_upper": 0.0}
        for r in self.rounds():
            tot["rounds"] += 1
            for s in ("collect", "screen", "confirm"):
                tot["rollouts"][s] = tot["rollouts"].get(s, 0) + r["usage"][s]["rollouts"]
                tot["tokens"] = merge_tokens([tot["tokens"], r["usage"][s]["tokens"]])
            tot["tokens"] = merge_tokens([tot["tokens"], {("reflector" if k == "reflector" else k): v
                                                          for k, v in (r["usage"]["reflect"]["tokens"] or {}).items()}])
            tot["reflector_calls"] += r["usage"]["reflect"]["calls"]
            tot["wall_s"] += r["wall_s_this_invocation"]
            tot["gpu_hours_upper"] += r["gpu_hours_upper"]
        tot["rollouts"]["total"] = sum(v for k, v in tot["rollouts"].items() if k != "total")
        cap = {"maque": 8960, "healthbench": 14780}[self.bench]
        tot["rollout_cap_per_iteration"] = cap
        tot["updated_at"] = core.now_iso()
        (self.dir / "budget.json").write_text(json.dumps(tot, indent=2) + "\n")

    def freeze(self, reason: str) -> dict:
        version, h = self.current()
        hp = self.dir / "harness" / f"v{version:03d}.json"
        bp = self.dir / "bank" / f"v{version:03d}.jsonl"
        out = {"run": str(self.dir), "bench": self.bench, "seed": self.seed, "final_version": version, "stop_reason": reason,
               "rounds_completed": len(self.rounds()), "harness_file": str(hp), "harness_file_sha256": core.sha256_file(hp),
               "bank_file": str(bp), "bank_file_sha256": core.sha256_file(bp), "content_sha256": h.sha256(),
               "code": code_hashes(), "reflect_prompts": reflect.prompt_hashes(), "frozen_at": core.now_iso()}
        (self.dir / "frozen.json").write_text(json.dumps(out, indent=2) + "\n")
        self.log(f"frozen at v{version:03d} ({reason})")
        return out


def merge_tokens(parts) -> dict:
    out: dict = {}
    for p in parts:
        for role, v in (p or {}).items():
            o = out.setdefault(role, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
            for k in o:
                o[k] += int(v.get(k) or 0)
    return out
