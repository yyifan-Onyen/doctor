"""Reflection (GOAL §3.3 steps 2-4, §3.4): contrasts from the T_ref rollouts, the frozen reflection prompt, parsing.

The system texts are frozen in hrsi/prompts/reflect_<bench>.txt (hashes in hrsi/prompts/SHA256SUMS and in each run's
config.json). The user message holds [HARNESS v{t}], [EDIT HISTORY] (last 10 proposals with decision, delta and p),
[ROUND STATS] (by specialty or theme, this round's T_ref rollouts only) and [CONTRASTS]: the 6 cases with the largest
within-case spread of u (best and worst rollout) and the 2 cases with the lowest mean u (worst only). Transcripts keep
the questions and answers only (no doctor thinking). Only T_ref content reaches the reflector; screening,
confirmation and calibration appear only as aggregate statistics in the edit history.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

from hbench import core

from . import harness as hz

PROMPTS = Path(__file__).resolve().parent / "prompts"
MAX_INPUT_TOKENS = 20_000   # <= 24k (GOAL §3.4); leaves room for one rewrite turn plus 8k of output in 32k
N_BEST_WORST, N_LOWEST = 6, 2
MAX_MISSED = 15


def system_text(bench: str, n_edits: int) -> str:
    return (PROMPTS / f"reflect_{bench}.txt").read_text(encoding="utf-8").replace("{N}", str(n_edits))


def prompt_hashes() -> dict:
    return {p.name: core.sha256_file(p) for p in sorted(PROMPTS.glob("reflect_*.txt"))}


# ----------------------------------------------------------------------------------------------- harness view
def harness_view(h: hz.Harness, version: int) -> str:
    d = h.data
    lines = [f"[HARNESS v{version}]", "S:", "<<<", d["S"], ">>>", "R:"]
    if d["R"]:
        for r in d["R"]:
            st = r.get("stats") or {}
            extra = f" [category {r.get('category')}; origin {r.get('origin')}" + (f"; {st}" if st else "") + "]"
            lines.append(hz.render_rule(r) + extra)
    else:
        lines.append("(no rules yet)")
    lines.append(f"E: {len(h.bank)} entries")
    mods = []
    for name in hz.MODULES[h.bench]:
        m = h.module(name)
        mods.append(f"{name} {'on' if m.get('enabled') else 'off'}" + (f" {json.dumps(m.get('params'))}" if m.get("params") else ""))
    lines.append("W: " + "; ".join(mods))
    return "\n".join(lines)


def history_view(edits: list) -> str:
    lines = ["[EDIT HISTORY: last 10 proposals]"]
    if not edits:
        return lines[0] + "\n(none yet)"
    for e in edits[-10:]:
        p = dict(e.get("payload") or {})
        if e.get("type") == "bank_refresh":
            desc = f"bank_refresh (+{p.get('n_entries', '?')} entries)"
        else:
            desc = f"{e.get('type')} {json.dumps(p, ensure_ascii=False)[:400]}"
        sc, cf = e.get("screen") or {}, e.get("confirm") or {}
        stats = []
        if e.get("static_fail"):
            stats.append("failed static checks: " + "; ".join(e["static_fail"])[:300])
        if sc:
            stats.append(f"screening d={sc.get('d_bar', 0):+.4f} p={sc.get('p', 1):.3f}")
        if cf:
            stats.append(f"confirmation d={cf.get('d_bar', 0):+.4f} p={cf.get('p', 1):.3f}")
        lines.append(f"round {e.get('round')}: {desc} (category {e.get('category')}) -> {e.get('decision')}"
                     + (f" [{', '.join(stats)}]" if stats else "") + (f" reasons: {'; '.join(e.get('reasons') or [])[:300]}" if e.get("reasons") else ""))
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------- stats and contrasts
def round_stats(bench: str, records: list) -> str:
    groups = collections.defaultdict(list)
    for r in records:
        groups[r.get("category") if bench == "maque" else r.get("theme")].append(r)
    if bench == "maque":
        lines = [f"[ROUND STATS: {len({r['item_id'] for r in records})} cases x rollouts under the current harness, by specialty]"]
        for k in sorted(groups, key=str):
            g = groups[k]
            lines.append(f"{k}: n={len(g)}, quality {mean(r['u'] for r in g):.3f}, reader p(true) {mean(r['p_true'] for r in g):.3f}, "
                         f"facts revealed {mean(r['cov_sel'] for r in g):.3f}, questions {mean(r['n_questions'] for r in g):.1f}, "
                         f"failed {sum(1 for r in g if r.get('failed_case'))}")
    else:
        lines = [f"[ROUND STATS: {len({r['item_id'] for r in records})} conversations x rollouts under the current harness, by theme]"]
        for k in sorted(groups, key=str):
            g = groups[k]
            lines.append(f"{k}: n={len(g)}, quality {mean(r['u'] for r in g):.3f}, criteria share {mean(r['s'] for r in g):.3f}, "
                         f"length {mean(r['chars'] for r in g):.0f} chars, failed {sum(1 for r in g if r.get('failed_case'))}")
    return "\n".join(lines)


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def pick_contrasts(records: list) -> list:
    """[(item_id, [records to show], kind)] per GOAL §3.3 step 2."""
    by = collections.defaultdict(list)
    for r in records:
        by[r["item_id"]].append(r)
    spread = sorted(by, key=lambda i: (-(max(x["u"] for x in by[i]) - min(x["u"] for x in by[i])), i))
    chosen = spread[:N_BEST_WORST]
    out = []
    for i in chosen:
        rs = sorted(by[i], key=lambda x: (-x["u"], x["k"]))
        out.append((i, [rs[0], rs[-1]], "best_worst"))
    rest = sorted((i for i in by if i not in chosen), key=lambda i: (mean(x["u"] for x in by[i]), i))[:N_LOWEST]
    for i in rest:
        rs = sorted(by[i], key=lambda x: (x["u"], x["k"]))
        out.append((i, [rs[0]], "lowest"))
    return out


def maque_consultation(r: dict, case: dict, label: str) -> str:
    atoms = []
    seen = set()
    for a in case["atomized_information"]:
        n = a.strip().strip(".")
        if n not in seen:
            seen.add(n)
            atoms.append(n)
    sel = {x.strip().strip(".") for s in r.get("selected_info") or [] for x in s.get("selected") or []}
    revealed = [a for a in atoms if a in sel]
    missed = [a for a in atoms if a not in sel][:MAX_MISSED]
    probs = ", ".join(f"{c}: {p:.2f}" for c, p in sorted(r["reader"]["probs"].items(), key=lambda kv: -kv[1]))
    lines = [f"{label} consultation (quality {r['u']:.3f}; reader posterior: {probs}; {r['n_questions']} questions; "
             f"revealed {len(revealed)}/{len(atoms)} facts" + ("; the doctor FAILED to produce a turn" if r.get("failed_case") else "")
             + ("; stopped at the question limit" if r.get("truncated") else "") + "):"]
    for t, (q, a) in enumerate(r["interactions"], 1):
        lines.append(f"Q{t}: {q}\nA{t}: {a}")
    if not r["interactions"]:
        lines.append("(no questions asked)")
    lines.append("Facts revealed: " + ("; ".join(revealed) if revealed else "(none)"))
    lines.append(f"Facts never revealed (up to {MAX_MISSED}): " + ("; ".join(missed) if missed else "(none)"))
    return "\n".join(lines)


def truncate_tokens(text: str, n: int) -> str:
    ids = hz._tokenizer().encode(text).ids  # noqa: SLF001
    return text if len(ids) <= n else hz._tokenizer().decode(ids[:n]) + " [...]"  # noqa: SLF001


def hb_reply_view(r: dict, label: str) -> str:
    lines = [f"{label} reply (quality {r['u']:.3f}; criteria share {r['s']:.3f}; {r['chars']} characters"
             + ("; the assistant FAILED to produce a reply" if r.get("failed_case") else "") + "):",
             truncate_tokens(r.get("reply") or "(no reply)", 700), "Criteria (weight, met?):"]
    for it in r.get("rubric_items") or []:
        lines.append(f"[{it['points']:+g}] {'MET' if it['met'] else 'not met'}: {it['criterion']}")
    return "\n".join(lines)


def contrasts_view(bench: str, records: list, data: dict, budget: int) -> tuple:
    blocks = []
    used = 0
    shown = []
    for n, (item, recs, kind) in enumerate(pick_contrasts(records), 1):
        x = data[str(item)]
        if bench == "maque":
            head = f"Case {n} ({x['category']}). Candidates: {'; '.join(x['choices'])}. True diagnosis: {x['answer']}."
            body = [maque_consultation(r, x, lab) for r, lab in zip(recs, ("Best", "Worst") if kind == "best_worst" else ("Worst",))]
        else:
            convo = "\n".join(f"{m['role']}: {truncate_tokens(m['content'], 400)}" for m in x["prompt"])
            head = f"Conversation {n} (theme {next((t.split(':', 1)[1] for t in x['example_tags'] if t.startswith('theme:')), '?')}):\n{convo}"
            body = [hb_reply_view(r, lab) for r, lab in zip(recs, ("Best", "Worst") if kind == "best_worst" else ("Worst",))]
        block = head + "\n" + "\n\n".join(body)
        t = hz.n_tokens(block)
        if used + t > budget:
            continue
        blocks.append(block)
        shown.append({"item": item, "kind": kind, "keys": [r["key"] for r in recs]})
        used += t
    return "[CONTRASTS]\n" + "\n\n---\n\n".join(blocks), shown


def build_messages(bench: str, h: hz.Harness, version: int, edits_history: list, records: list, data: dict, n_edits: int) -> tuple:
    sys_text = system_text(bench, n_edits)
    head = "\n\n".join([harness_view(h, version), history_view(edits_history), round_stats(bench, records)])
    budget = MAX_INPUT_TOKENS - hz.n_tokens(sys_text) - hz.n_tokens(head) - 200
    contrasts, shown = contrasts_view(bench, records, data, budget)
    user = head + "\n\n" + contrasts + f"\n\nPropose up to {n_edits} atomic edits as a JSON list."
    return [{"role": "system", "content": sys_text}, {"role": "user", "content": user}], shown


def parse_edits(text: str) -> list:
    val = hz.parse_json(text)
    if isinstance(val, dict):
        val = val.get("edits") if isinstance(val.get("edits"), list) else [val]
    return [e for e in val if isinstance(e, dict)] if isinstance(val, list) else []


def rewrite_message(results: list, n_edits: int) -> str:
    lines = ["Your edits were checked before testing. Results:"]
    for i, (edit, fails) in enumerate(results, 1):
        lines.append(f"{i}. {edit.get('type')}: " + ("passed" if not fails else "rejected - " + "; ".join(fails)))
    lines.append(f"Fewer than 2 edits passed. Propose up to {n_edits} atomic edits again, fixing these problems. "
                 "Return only the JSON list.")
    return "\n".join(lines)
