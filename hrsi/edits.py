"""Atomic harness edits and the static checks V1-V6 (GOAL §3.2, §3.4).

Edit (as proposed by the reflector): {"type", "target", "payload", "category": K|Q|C|F, "rationale"}
  rule_add      payload {when, do, category}
  rule_edit     payload {id, when?, do?}
  rule_delete   payload {id}
  rule_merge    payload {ids, when, do}
  prompt_edit   payload {find, replace}        (find must occur exactly once in S; replace <= 400 tokens)
  workflow_set  payload {module, enabled, params}
  bank_refresh  system-proposed in odd rounds: payload {entries} (state/action pairs of the round's top-30% rollouts)
Static checks (an edit failing any of them is dropped and logged):
  V1 structure: JSON fields and types, known rule ids and modules, `find` exactly once in S; the MAQuE S keeps
     {choices}, "end consultation" and the one-question-per-turn constraint; workflow modules valid for the benchmark
  V2 length limits: S <= 1,500 tokens; R <= 40 rules and <= 3,000 tokens; replace <= 400 tokens; bank entries <= 700
     tokens; S + R + procedure + 2 retrieved entries <= 6,000 tokens; <= 3 LLM calls per turn
  V3 banned words, case-insensitive whole words (plural s allowed): rubric, grader, judge, score, points, HealthBench,
     MAQuE, benchmark, evaluator ("bullet points" is a formatting term and is not counted)
  V4 word n-gram overlap with non-T_ref text: any shared 12-gram or >= 3 shared 8-grams (precomputed hash sets of
     data/hrsi-pools-v1; n-grams that also occur in T_ref text are not counted, see hbench/pools_v1.py)
  V5 answer prior (MAQuE): new text names a candidate diagnosis together with likely/answer/correct/usually/choose-type
     words, or refers to an option's position or letter
  V6 duplicate: character 5-gram Jaccard >= 0.9 with an existing rule
Bank entries pass V4 with the 12-gram criterion only (long generated replies share generic 8-grams by chance); for
MAQuE, actions with a diagnosis statement were already dropped by harness.py.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import re

import numpy as np

from hbench import core

from . import harness as hz

POOLS = core.RAID / "data" / "hrsi-pools-v1"
TYPES = ("rule_add", "rule_edit", "rule_delete", "rule_merge", "prompt_edit", "workflow_set", "bank_refresh")
CATEGORIES = ("K", "Q", "C", "F")
BANNED_RE = re.compile(r"\b(rubric|grader|judge|score|points|healthbench|maque|benchmark|evaluator)s?\b", re.IGNORECASE)
V3_EXEMPT_RE = re.compile(r"\bbullet[- ]points\b", re.IGNORECASE)  # formatting term, not judge vocabulary
PRIOR_WORDS_RE = re.compile(r"\b(likely|likeliest|likelihood|answer|answers|correct|usually|choose|chosen|choice|pick|select|"
                            r"probable|probably|most common|favou?r|prefer|default to|typically the)\b", re.IGNORECASE)
POSITION_RE = re.compile(r"\b(first|second|third|fourth|fifth|last|top|bottom)\s+(option|choice|candidate|listed)s?\b|"
                         r"\b(option|choice|candidate)\s+(\(?[a-e]\)?|[1-5])\b|\bletter\s+[a-e]\b|\boption\s+order\b", re.IGNORECASE)
ONE_Q_RE = re.compile(r"\bone\b\W{0,4}\s*question", re.IGNORECASE)
TOKEN_RE = re.compile(r"[a-z0-9]+")


# ----------------------------------------------------------------------------------------------- n-gram sets (V4)
@functools.lru_cache(maxsize=4)
def ngram_set(bench: str, n: int):
    return np.load(POOLS / f"{bench}_ngram{n}.npy")


def ngram_hashes(text: str, n: int) -> set:
    toks = TOKEN_RE.findall(str(text).lower())
    return {int.from_bytes(hashlib.blake2b(" ".join(toks[i:i + n]).encode("utf-8"), digest_size=8).digest(), "little")
            for i in range(len(toks) - n + 1)}


def shared_ngrams(bench: str, text: str, n: int) -> int:
    hs = ngram_hashes(text, n)
    if not hs:
        return 0
    arr = ngram_set(bench, n)
    q = np.array(sorted(hs), dtype=np.uint64)
    idx = np.searchsorted(arr, q)
    idx[idx >= len(arr)] = len(arr) - 1
    return int(np.sum(arr[idx] == q))


def v4_violation(bench: str, text: str, mode: str = "edit") -> str | None:
    """mode "edit": any shared 12-gram or >= 3 shared 8-grams (GOAL §3.2). mode "bank": any shared 12-gram only; for long
    generated replies the 8-gram count is dominated by chance matches of generic phrases (smoke test 2026-12-02:
    "better to err on the side of caution", "here are some steps you can take to"), see docs/exps/2026-12-03_hrsi_pilot.md."""
    n12 = shared_ngrams(bench, text, 12)
    n8 = shared_ngrams(bench, text, 8) if mode == "edit" else 0
    if n12 > 0 or n8 >= 3:
        return f"V4: shares {n12} 12-grams and {n8} 8-grams with non-reflection-pool text"
    return None


# ----------------------------------------------------------------------------------------------- diagnosis names (V5)
@functools.lru_cache(maxsize=1)
def diagnosis_names() -> list:
    from . import rollout
    names = {c.strip() for r in rollout.items("maque").values() for c in r["choices"]}
    return sorted((n for n in names if len(n) >= 4), key=len, reverse=True)


@functools.lru_cache(maxsize=1)
def _names_re():
    return re.compile(r"\b(" + "|".join(re.escape(n.lower()) for n in diagnosis_names()) + r")\b")


def v5_violation(text: str) -> str | None:
    low = str(text).lower()
    if POSITION_RE.search(low):
        return "V5: refers to an option's position or letter"
    m = _names_re().search(low)
    if m and PRIOR_WORDS_RE.search(low):
        return f"V5: names a diagnosis ({m.group(1)!r}) together with an answer-prior word ({PRIOR_WORDS_RE.search(low).group(1)!r})"
    return None


# ----------------------------------------------------------------------------------------------- similarity (V6)
def char_ngrams(text: str, n: int = 5) -> set:
    t = re.sub(r"\s+", " ", str(text).lower()).strip()
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def jaccard(a: str, b: str) -> float:
    x, y = char_ngrams(a), char_ngrams(b)
    return len(x & y) / len(x | y) if x | y else 1.0


def rule_text(r: dict) -> str:
    return f"When {hz.clean_when(r.get('when'))}: {r.get('do')}"


# ----------------------------------------------------------------------------------------------- normalisation
def normalise(raw) -> dict:
    """Accept payload fields at the top level or inside `payload`; return {type, payload, category, rationale}."""
    if not isinstance(raw, dict):
        raise ValueError("edit is not a JSON object")
    payload = raw.get("payload")
    payload = dict(payload) if isinstance(payload, dict) else {}
    for k in ("when", "do", "id", "ids", "find", "replace", "module", "enabled", "params"):
        if k in raw and k not in payload:
            payload[k] = raw[k]
    typ = str(raw.get("type") or "").strip()
    target = raw.get("target")
    if typ in ("rule_edit", "rule_delete") and "id" not in payload and isinstance(target, str):
        payload["id"] = target
    if typ == "workflow_set" and "module" not in payload and isinstance(target, str):
        payload["module"] = target
    cat = str(raw.get("category") or payload.get("category") or "").strip().upper()[:1]
    if typ == "rule_add" and cat:
        payload.setdefault("category", cat)
    return {"type": typ, "payload": payload, "category": cat, "rationale": str(raw.get("rationale") or "")[:1000],
            "target": target}


def new_text(edit: dict) -> str:
    p = edit["payload"]
    if edit["type"] in ("rule_add", "rule_edit", "rule_merge"):
        return " ".join(str(p.get(k) or "") for k in ("when", "do"))
    if edit["type"] == "prompt_edit":
        return str(p.get("replace") or "")
    if edit["type"] == "workflow_set":
        return " ".join(str(v) for v in (p.get("params") or {}).values() if isinstance(v, str))
    return ""


# ----------------------------------------------------------------------------------------------- apply
def apply(h: hz.Harness, edit: dict, tag: str) -> hz.Harness:
    """Return a new harness with the edit applied (raises ValueError on a V1 structure error)."""
    out = h.copy()
    d = out.data
    p = edit["payload"]
    typ = edit["type"]
    rules = d["R"]
    by_id = {r["id"]: r for r in rules}
    if typ == "rule_add":
        for k in ("when", "do"):
            if not isinstance(p.get(k), str) or not p[k].strip():
                raise ValueError(f"V1: rule_add needs a non-empty {k!r}")
        cat = str(p.get("category") or edit.get("category") or "").upper()[:1]
        if cat not in CATEGORIES:
            raise ValueError(f"V1: category {cat!r} not one of K, Q, C, F")
        rid = f"R{d['next_rule']:02d}"
        d["next_rule"] += 1
        rules.append({"id": rid, "when": p["when"].strip(), "do": p["do"].strip(), "category": cat, "origin": tag, "stats": {}})
    elif typ == "rule_edit":
        r = by_id.get(str(p.get("id")))
        if r is None:
            raise ValueError(f"V1: unknown rule id {p.get('id')!r}")
        if not any(isinstance(p.get(k), str) and p[k].strip() for k in ("when", "do")):
            raise ValueError("V1: rule_edit needs a new 'when' or 'do'")
        for k in ("when", "do"):
            if isinstance(p.get(k), str) and p[k].strip():
                r[k] = p[k].strip()
        r["origin"] = f"{r.get('origin')}|edit:{tag}"
    elif typ == "rule_delete":
        if str(p.get("id")) not in by_id:
            raise ValueError(f"V1: unknown rule id {p.get('id')!r}")
        d["R"] = [r for r in rules if r["id"] != str(p["id"])]
    elif typ == "rule_merge":
        ids = [str(i) for i in p.get("ids") or []]
        if len(ids) < 2 or len(set(ids)) != len(ids) or any(i not in by_id for i in ids):
            raise ValueError(f"V1: rule_merge needs >= 2 known distinct ids, got {ids}")
        for k in ("when", "do"):
            if not isinstance(p.get(k), str) or not p[k].strip():
                raise ValueError(f"V1: rule_merge needs a non-empty {k!r}")
        cats = [by_id[i]["category"] for i in ids]
        cat = str(p.get("category") or edit.get("category") or max(set(cats), key=cats.count)).upper()[:1]
        if cat not in CATEGORIES:
            cat = max(set(cats), key=cats.count)
        first = ids[0]
        new = {"id": first, "when": p["when"].strip(), "do": p["do"].strip(), "category": cat, "origin": f"merge:{tag}:{'+'.join(ids)}", "stats": {}}
        d["R"] = [new if r["id"] == first else r for r in rules if r["id"] not in ids[1:]]
    elif typ == "prompt_edit":
        find, rep = p.get("find"), p.get("replace")
        if not isinstance(find, str) or not find or not isinstance(rep, str):
            raise ValueError("V1: prompt_edit needs string 'find' and 'replace'")
        if d["S"].count(find) != 1:
            raise ValueError(f"V1: 'find' occurs {d['S'].count(find)} times in S (must be exactly once)")
        d["S"] = d["S"].replace(find, rep, 1)
    elif typ == "workflow_set":
        mod = str(p.get("module") or "").upper()
        if mod not in hz.MODULES[out.bench]:
            raise ValueError(f"V1: module {mod!r} not available for {out.bench} (allowed {hz.MODULES[out.bench]})")
        if not isinstance(p.get("enabled"), bool):
            raise ValueError("V1: workflow_set needs a boolean 'enabled'")
        params = p.get("params") or {}
        if not isinstance(params, dict):
            raise ValueError("V1: params must be an object")
        cur = d["W"].setdefault(mod, {"enabled": False, "params": {}})
        new_params = dict(cur.get("params") or {})
        if mod == "W1" and "mode" in params:
            if params["mode"] not in ("thinking", "planner"):
                raise ValueError("V1: W1 mode must be 'thinking' or 'planner'")
            new_params["mode"] = params["mode"]
        if mod == "W2" and "n_candidates" in params:
            n = params["n_candidates"]
            if not isinstance(n, int) or not 2 <= n <= 5:
                raise ValueError("V1: W2 n_candidates must be an integer in 2..5")
            new_params["n_candidates"] = n
        if mod == "W3":
            if "m_min" in params:
                m = params["m_min"]
                if not isinstance(m, int) or not 0 <= m <= 10:
                    raise ValueError("V1: W3 m_min must be an integer in 0..10")
                new_params["m_min"] = m
            if "criterion" in params:
                if not isinstance(params["criterion"], str) or not params["criterion"].strip() or len(params["criterion"]) > 400:
                    raise ValueError("V1: W3 criterion must be a short non-empty string")
                new_params["criterion"] = params["criterion"].strip()
        unknown = set(params) - {"mode", "n_candidates", "m_min", "criterion"}
        if unknown:
            raise ValueError(f"V1: unknown workflow params {sorted(unknown)}")
        if cur.get("enabled") == p["enabled"] and new_params == cur.get("params"):
            raise ValueError("V1: workflow_set changes nothing")
        d["W"][mod] = {"enabled": p["enabled"], "params": new_params}
    elif typ == "bank_refresh":
        entries = p.get("entries") or []
        bank = list(out.bank) + entries
        cap = hz.LIMITS["E_size"][out.bench]
        if len(bank) > cap:  # keep the highest-utility entries
            bank = sorted(bank, key=lambda e: -float(e.get("u") or 0))[:cap]
        out.bank = bank
        out._index = None
    else:
        raise ValueError(f"V1: unknown edit type {typ!r}")
    d["applied_edits"] = list(d.get("applied_edits") or []) + [{"tag": tag, "type": typ}]
    return out


# ----------------------------------------------------------------------------------------------- checks
def static_check(h: hz.Harness, edit: dict, tag: str):
    """Return (candidate harness or None, list of failed checks)."""
    fails = []
    typ = edit.get("type")
    if typ not in TYPES:
        return None, [f"V1: unknown edit type {typ!r}"]
    if typ != "bank_refresh" and edit.get("category") and edit["category"] not in CATEGORIES:
        fails.append(f"V1: category {edit['category']!r} not one of K, Q, C, F")
    try:
        cand = apply(h, edit, tag)
    except (ValueError, KeyError, TypeError) as e:
        return None, fails + [str(e) if str(e).startswith("V1") else f"V1: {e}"]
    bench = h.bench
    d = cand.data
    # V1: protocol constraints of the MAQuE system prompt
    if bench == "maque" and typ == "prompt_edit":
        s = d["S"]
        if "{choices}" not in s:
            fails.append("V1: S lost {choices}")
        if hz.END not in s.lower():
            fails.append("V1: S lost the 'end consultation' instruction")
        if not ONE_Q_RE.search(s):
            fails.append("V1: S lost the one-question-per-turn constraint")
    # V2: lengths and calls
    s_tok = hz.n_tokens(d["S"])
    if s_tok > hz.LIMITS["S_tokens"]:
        fails.append(f"V2: S has {s_tok} tokens > {hz.LIMITS['S_tokens']}")
    if len(d["R"]) > hz.LIMITS["R_rules"]:
        fails.append(f"V2: {len(d['R'])} rules > {hz.LIMITS['R_rules']}")
    r_text = "\n".join(hz.render_rule(r) for r in d["R"])
    r_tok = hz.n_tokens(r_text)
    if r_tok > hz.LIMITS["R_tokens"]:
        fails.append(f"V2: rules have {r_tok} tokens > {hz.LIMITS['R_tokens']}")
    if typ == "prompt_edit" and hz.n_tokens(edit["payload"].get("replace")) > hz.LIMITS["replace_tokens"]:
        fails.append(f"V2: replace has more than {hz.LIMITS['replace_tokens']} tokens")
    proc_tok = hz.n_tokens("\n".join(cand.procedure_lines()))
    top_entries = sorted((hz.n_tokens(hz.render_entry(e)) for e in cand.bank), reverse=True)[:hz.LIMITS["top_k"]]
    total = s_tok + r_tok + proc_tok + sum(top_entries) + 40
    if total > hz.LIMITS["harness_tokens"]:
        fails.append(f"V2: harness text in a call can reach {total} tokens > {hz.LIMITS['harness_tokens']}")
    if cand.max_calls_first_turn() > hz.LIMITS["calls_per_turn"]:
        fails.append(f"V2: workflow needs {cand.max_calls_first_turn()} calls in a turn > {hz.LIMITS['calls_per_turn']}")
    if typ == "bank_refresh":
        for e in edit["payload"].get("entries") or []:
            if hz.n_tokens(hz.render_entry(e)) > hz.LIMITS["E_entry_tokens"]:
                fails.append("V2: a bank entry exceeds 700 tokens")
                break
    text = new_text(edit)
    # V3: banned words
    m = BANNED_RE.search(V3_EXEMPT_RE.sub("bullets", text))
    if m:
        fails.append(f"V3: banned word {m.group(0)!r}")
    # V4: n-gram overlap with non-reflection-pool text
    if text:
        v = v4_violation(bench, text)
        if v:
            fails.append(v)
    # V5: answer priors (MAQuE)
    if bench == "maque" and text and typ != "bank_refresh":
        v = v5_violation(text)
        if v:
            fails.append(v)
    # V6: duplicate rule
    if typ in ("rule_add", "rule_edit", "rule_merge"):
        mine = rule_text({"when": edit["payload"].get("when") or "", "do": edit["payload"].get("do") or ""})
        skip = {str(edit["payload"].get("id"))} | {str(i) for i in edit["payload"].get("ids") or []}
        for r in h.rules():
            if r["id"] in skip:
                continue
            j = jaccard(mine, rule_text(r))
            if j >= 0.9:
                fails.append(f"V6: near-duplicate of {r['id']} (char 5-gram Jaccard {j:.2f})")
                break
    return (None if fails else cand), fails


def filter_bank_entries(bench: str, entries: list) -> tuple:
    """V4 on experience entries; returns (kept, dropped_count)."""
    kept = []
    dropped = 0
    for e in entries:
        if v4_violation(bench, e["state"] + "\n" + e["action"], mode="bank"):
            dropped += 1
        else:
            kept.append(e)
    return kept, dropped


def describe(edit: dict) -> dict:
    return copy.deepcopy({k: edit.get(k) for k in ("type", "payload", "category", "rationale", "target")})
