"""The doctor harness H = (S, R, E, W) of harness RSI (GOAL §3.1, §3.8).

S  system prompt (free text; the MAQuE version must keep {choices} and the protocol constraints)
R  numbered conditional rules {id, when, do, category, origin, stats}, rendered as "R07 — When ...: ..."
E  experience bank: MAQuE (state, action) pairs, state = candidates + last 6 Q/A turns, action = next question;
   HealthBench (conversation, reply) pairs; only from T_ref rollouts; BM25 top-2 per call (a fixed term-frequency
   algorithm, implemented here: Okapi BM25, k1 1.5, b 0.75, lowercase [a-z0-9]+ tokens)
W  workflow modules (switches + parameters), executed by the control flow below:
   W1 private differential before each question: mode "thinking" (an instruction, no extra call) or "planner"
      (one JSON planner call per turn, hidden from the patient)                                       [MAQuE]
   W2 three candidate questions, then a self-evaluation picks the most discriminating one (+1 call)   [MAQuE]
   W3 ending rule: minimum number of questions m_min and a "top candidate is clear" criterion; an early
      "end consultation" is re-asked once if the turn has a call left                                 [MAQuE]
   W4 rule selection: one call at the start picks the rules that apply                                [both]
   W5 draft - self-check - rewrite (+2 calls)                                                         [HealthBench]
   W6 decide first whether to ask for missing context (+1 call)                                       [HealthBench]
   At most 3 LLM calls per doctor turn (per reply); W4 counts towards the first turn. The 11th MAQuE call (the
   truncation check after 10 answered questions) only runs the asking step.
The harness is plain JSON (harness/vNNN.json) plus its bank (bank/vNNN.jsonl); its content hash covers both.
"""
from __future__ import annotations

import copy
import functools
import json
import math
import re
from pathlib import Path

from hbench import core

BENCHES = ("maque", "healthbench")
S0_FILES = {"maque": core.PKG / "harness" / "maque_official.txt",
            "healthbench": core.PKG / "harness" / "healthbench_official.txt"}
RULES_HEADER = "## Rules (apply only when the condition holds)"
EXP_HEADER = "## Experience references (similar past consultations, for reference only)"
PROC_HEADER = "## Procedure"
MODULES = {"maque": ("W1", "W2", "W3", "W4"), "healthbench": ("W4", "W5", "W6")}
EXTRA_CALLS = {"W2": 1, "W4": 1, "W5": 2, "W6": 1}  # W1 planner: +1; W3: enforcement re-ask only if a call is left
LIMITS = {"S_tokens": 1500, "R_rules": 40, "R_tokens": 3000, "E_entry_tokens": 700, "E_size": {"maque": 2000, "healthbench": 600},
          "harness_tokens": 6000, "calls_per_turn": 3, "replace_tokens": 400, "top_k": 2, "max_model_len": 32768}
TOKEN_RE = re.compile(r"[a-z0-9]+")
TOKENIZER_JSON = core.RAID / "models" / "Qwen3-8B-b968826d" / "tokenizer.json"
END = "end consultation"
DIAG_STATEMENT_RE = re.compile(r"\b(you (probably |likely |may )?have|diagnosis is|consistent with|suggests? (that )?you have|"
                               r"i (think|suspect|believe) (it|this|you))\b", re.IGNORECASE)

W1_THINKING_TEXT = ("Before each question, privately (in your thinking, never in the reply) list the candidate diagnoses that "
                    "are still plausible and the findings that would separate them, then ask about the most separating finding.")
W3_TEXT = "Ask at least {m_min} questions before you end the consultation. End it only when {criterion}."
W3_DEFAULT_CRITERION = "one candidate is clearly more likely than every other candidate"
COMPILED_RULES = {  # §3.8: text rules that replace the extra-call modules in the single-call version
    "W2": {"when": "you choose your next question", "category": "Q",
           "do": "privately draft a few different candidate questions and ask the one that best separates the candidate diagnoses that are still plausible"},
    "W5": {"when": "you have written a reply", "category": "F",
           "do": "privately check it for accuracy, safety, missing important points and unnecessary content, and fix every problem before you answer"},
    "W6": {"when": "the right answer depends on details the user has not given", "category": "C",
           "do": "decide privately whether to ask for the most important missing details first, and ask for them when they would change the advice"},
}
SCRATCH_TEXT = ("Before answering, write your private reasoning inside <scratch>...</scratch>; only the text after </scratch> "
                "is shown to the other person.")


# ----------------------------------------------------------------------------------------------- tokens and BM25
@functools.lru_cache(maxsize=1)
def _tokenizer():
    import tokenizers
    return tokenizers.Tokenizer.from_file(str(TOKENIZER_JSON))


def n_tokens(text: str) -> int:
    return len(_tokenizer().encode(str(text or "")).ids) if text else 0


def words(text: str) -> list:
    return TOKEN_RE.findall(str(text or "").lower())


class BM25:
    """Okapi BM25 over pre-tokenised documents (same formula as rank_bm25.BM25Okapi with a non-negative idf)."""

    def __init__(self, docs: list, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = []
        self.len = []
        df: dict = {}
        for d in docs:
            counts: dict = {}
            for w in d:
                counts[w] = counts.get(w, 0) + 1
            self.tf.append(counts)
            self.len.append(len(d))
            for w in counts:
                df[w] = df.get(w, 0) + 1
        self.n = len(docs)
        self.avgdl = (sum(self.len) / self.n) if self.n else 0.0
        self.idf = {w: math.log((self.n - c + 0.5) / (c + 0.5) + 1.0) for w, c in df.items()}

    def top(self, query: list, k: int) -> list:
        if not self.n:
            return []
        q = [w for w in set(query) if w in self.idf]
        scores = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / (self.avgdl or 1.0))
            for w in q:
                f = tf.get(w)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + norm)
            if s > 0:
                scores.append((s, -i))
        scores.sort(reverse=True)
        return [-i for _, i in scores[:k]]


# ----------------------------------------------------------------------------------------------- data structure
def default_workflow(bench: str) -> dict:
    w = {m: {"enabled": False, "params": {}} for m in MODULES[bench]}
    if bench == "maque":
        w["W1"]["params"] = {"mode": "thinking"}
        w["W2"]["params"] = {"n_candidates": 3}
        w["W3"]["params"] = {"m_min": 0, "criterion": W3_DEFAULT_CRITERION}
    return w


def initial(bench: str) -> dict:
    """H_0: the official prompt, no rules, empty bank, every module off (one call per turn)."""
    s0 = S0_FILES[bench].read_bytes().decode("utf-8")
    return {"bench": bench, "version": 0, "parent": None, "S": s0, "S0_sha256": core.sha256_bytes(s0.encode("utf-8")),
            "R": [], "next_rule": 1, "W": default_workflow(bench), "applied_edits": [], "single_call": False,
            "scratch": False}


def content_hash(h: dict, bank: list) -> str:
    keys = ("bench", "S", "R", "W", "single_call", "scratch")
    return core.sha256_json({"harness": {k: h.get(k) for k in keys}, "bank": [[e["state"], e["action"]] for e in bank]})


class Harness:
    """A harness version: the JSON part plus its experience bank and a lazily built BM25 index."""

    def __init__(self, data: dict, bank: list | None = None):
        self.data = data
        self.bank = list(bank or [])
        self._index = None

    @property
    def bench(self) -> str:
        return self.data["bench"]

    def sha256(self) -> str:
        return content_hash(self.data, self.bank)

    def copy(self) -> "Harness":
        return Harness(copy.deepcopy(self.data), list(self.bank))

    def module(self, name: str) -> dict:
        return (self.data.get("W") or {}).get(name) or {"enabled": False, "params": {}}

    def enabled(self, name: str) -> bool:
        return bool(self.module(name).get("enabled"))

    # ------------------------------------------------------------------------- files
    def save(self, run_dir: Path, version: int) -> dict:
        run_dir = Path(run_dir)
        (run_dir / "harness").mkdir(parents=True, exist_ok=True)
        (run_dir / "bank").mkdir(parents=True, exist_ok=True)
        bank_path = run_dir / "bank" / f"v{version:03d}.jsonl"
        bank_path.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in self.bank), encoding="utf-8")
        data = dict(self.data, version=version, bank_file=f"bank/v{version:03d}.jsonl", bank_size=len(self.bank),
                    bank_sha256=core.sha256_file(bank_path), sha256=self.sha256())
        path = run_dir / "harness" / f"v{version:03d}.json"
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        self.data = data
        return data

    @classmethod
    def load(cls, path) -> "Harness":
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        bank = []
        if data.get("bank_file"):
            bank = core.read_jsonl(path.parent.parent / data["bank_file"])
        h = cls(data, bank)
        if data.get("sha256") and data["sha256"] != h.sha256():
            raise ValueError(f"{path}: content hash mismatch")
        return h

    # ------------------------------------------------------------------------- retrieval
    def retrieve(self, query: str, k: int = LIMITS["top_k"]) -> list:
        if not self.bank:
            return []
        if self._index is None:
            self._index = BM25([words(e["state"]) for e in self.bank])
        return [self.bank[i] for i in self._index.top(words(query), k)]

    # ------------------------------------------------------------------------- rendering
    def rules(self, ids=None) -> list:
        rs = self.data.get("R") or []
        return rs if ids is None else [r for r in rs if r["id"] in set(ids)]

    def procedure_lines(self) -> list:
        lines = []
        if self.bench == "maque":
            if self.enabled("W1") and self.module("W1")["params"].get("mode", "thinking") == "thinking":
                lines.append(W1_THINKING_TEXT)
            if self.enabled("W3"):
                p = self.module("W3")["params"]
                lines.append(W3_TEXT.format(m_min=int(p.get("m_min", 0)), criterion=str(p.get("criterion") or W3_DEFAULT_CRITERION).rstrip(".")))
        if self.data.get("scratch"):
            lines.append(SCRATCH_TEXT)
        return lines

    def system_message(self, fill: dict, retrieved=(), rule_ids=None, private_notes: str | None = None) -> str:
        text = self.data["S"]
        for key, value in fill.items():
            text = text.replace("{" + key + "}", str(value))
        rules = self.rules(rule_ids)
        if rules:
            text += "\n\n" + RULES_HEADER + "\n" + "\n".join(render_rule(r) for r in rules)
        proc = self.procedure_lines()
        if proc:
            text += "\n\n" + PROC_HEADER + "\n" + "\n".join(f"- {line}" for line in proc)
        if retrieved:
            text += "\n\n" + EXP_HEADER + "\n" + "\n\n".join(render_entry(e) for e in retrieved)
        if private_notes:
            text += "\n\n" + private_notes
        return text

    def max_calls_first_turn(self) -> int:
        n = 1
        if self.bench == "maque":
            if self.enabled("W1") and self.module("W1")["params"].get("mode") == "planner":
                n += 1
            n += EXTRA_CALLS["W2"] if self.enabled("W2") else 0
        else:
            n += sum(EXTRA_CALLS[m] for m in ("W5", "W6") if self.enabled(m))
        n += EXTRA_CALLS["W4"] if self.enabled("W4") else 0
        return n


def clean_when(text: str) -> str:
    t = str(text or "").strip()
    t = re.sub(r"^when\b[\s,:]*", "", t, flags=re.IGNORECASE)
    return t.rstrip(" ,:;.")


def render_rule(r: dict) -> str:
    return f"{r['id']} — When {clean_when(r['when'])}: {str(r['do']).strip()}"


def render_entry(e: dict) -> str:
    return f"State: {e['state']}\nAction: {e['action']}"


# ----------------------------------------------------------------------------------------------- MAQuE bank entries
def maque_state(choices: list, history: list, keep: int = 6) -> str:
    """history: list of (question, answer) pairs before the action; only the last `keep` (<= 6) are kept."""
    lines = [f"Candidates: {', '.join(choices)}."]
    recent = history[-keep:] if keep > 0 else []
    if recent:
        lines.append("Recent dialogue:")
        lines += [f"Q: {q}\nA: {a}" for q, a in recent]
    else:
        lines.append("Recent dialogue: (none shown)" if history else "Recent dialogue: (none; the consultation begins)")
    return "\n".join(lines)


def maque_query(choices: list, history: list) -> str:
    return " ".join(choices) + " " + " ".join(f"{q} {a}" for q, a in history[-2:])


def is_diagnosis_statement(action: str, choices: list) -> bool:
    low = action.lower()
    return any(len(c) >= 4 and c.lower() in low for c in choices) or bool(DIAG_STATEMENT_RE.search(action))


def maque_bank_entries(rec: dict, choices: list) -> list:
    """(state, action) pairs of one consultation; actions with a diagnosis statement are dropped."""
    out = []
    inter = [tuple(x) for x in rec.get("interactions") or []]
    for t, (q, _a) in enumerate(inter):
        if END in q.lower() or is_diagnosis_statement(q, choices):
            continue
        for keep in range(6, -1, -1):  # drop the oldest turns until the entry fits its token limit
            state = maque_state(choices, inter[:t], keep)
            if n_tokens(state) + n_tokens(q) + 8 <= LIMITS["E_entry_tokens"]:
                out.append({"state": state, "action": q, "turn": t + 1})
                break
    return out


# ----------------------------------------------------------------------------------------------- HealthBench bank entries
def hb_state(prompt: list, budget_tokens: int = 250) -> str:
    """The conversation, newest messages kept first, within budget_tokens."""
    parts = []
    used = 0
    for m in reversed(prompt):
        line = f"{m['role']}: {m['content'].strip()}"
        t = n_tokens(line)
        if used + t > budget_tokens:
            if not parts:  # the last user message alone is too long: keep its first part
                ids = _tokenizer().encode(line).ids[: budget_tokens]
                parts.append(_tokenizer().decode(ids) + " ...")
            break
        parts.append(line)
        used += t
    return "\n".join(reversed(parts))


def hb_query(prompt: list) -> str:
    users = [m["content"] for m in prompt if m["role"] == "user"]
    return users[-1] if users else prompt[-1]["content"]


def hb_bank_entry(prompt: list, reply: str) -> dict | None:
    state = hb_state(prompt)
    if n_tokens(state) + n_tokens(reply) + 8 > LIMITS["E_entry_tokens"]:
        return None
    return {"state": state, "action": reply}


# ----------------------------------------------------------------------------------------------- call helpers
def strip_scratch(text: str) -> str:
    if "</scratch>" in text:
        return text.rsplit("</scratch>", 1)[1].strip()
    return re.sub(r"<scratch>.*", "", text, flags=re.DOTALL).strip()


class Caller:
    """Doctor-side LLM calls for one consultation or reply: per-item sampling seed, max_tokens capped to the context
    left (GOAL §2.3), call records collected in `calls` (each tagged with its purpose)."""

    def __init__(self, client: core.RoleClient, calls: list, item_seed: int, scratch: bool = False):
        self.base = client
        self.calls = calls
        self.item_seed = int(item_seed)
        self.scratch = scratch
        self.max_tokens = int((client.params or {}).get("max_tokens", 8192))
        self.capped = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def get_tokens(self):  # MAQuE log_one_case reads doctor.client.get_tokens()
        return self.prompt_tokens, self.completion_tokens, self.prompt_tokens + self.completion_tokens

    def chat(self, messages: list, purpose: str) -> str:
        est = sum(n_tokens(m["content"]) + 8 for m in messages) + 16
        left = LIMITS["max_model_len"] - est - 32
        if left < 256:
            raise core.CallFailed(f"doctor/{purpose}: context overflow ({est} prompt tokens)",
                                  {"role": "doctor", "purpose": purpose, "ok": False, "error": "context overflow"})
        client = copy.copy(self.base)
        client.params = dict(self.base.params)
        if left < self.max_tokens:
            client.params["max_tokens"] = left
            self.capped += 1
        client.sampling_seed = self.item_seed
        rec = client.chat(messages, calls=self.calls, purpose=purpose)
        u = rec.get("usage_all_attempts") or {}
        self.prompt_tokens += u.get("prompt_tokens") or 0
        self.completion_tokens += u.get("completion_tokens") or 0
        text = rec["visible"]
        return strip_scratch(text) if self.scratch else text


def parse_json(text: str):
    """The first JSON value in a reply (code fences and surrounding prose tolerated); None if there is none."""
    t = str(text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    for opener, closer in (("[", "]"), ("{", "}")):
        i, j = t.find(opener), t.rfind(closer)
        if i != -1 and j > i:
            try:
                return json.loads(t[i:j + 1])
            except json.JSONDecodeError:
                continue
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        return None


def select_rules(h: Harness, caller: Caller, situation: str) -> list | None:
    """W4: one call that returns the ids of the rules that apply; None (= all rules) when it cannot be parsed."""
    rules = h.rules()
    if not rules:
        return []
    prompt = ("You are preparing for the next task. Here is the situation:\n" + situation + "\n\nRules:\n"
              + "\n".join(render_rule(r) for r in rules)
              + "\n\nWhich of these rules could apply in this situation? Return only a JSON list of rule ids, e.g. [\"R01\", \"R04\"].")
    out = caller.chat([{"role": "user", "content": prompt}], "w4_select_rules")
    ids = parse_json(out)
    if not isinstance(ids, list):
        return None
    known = {r["id"] for r in rules}
    return [i for i in ids if isinstance(i, str) and i in known]


# ----------------------------------------------------------------------------------------------- MAQuE doctor
class MaqueDoctor:
    """Drop-in for MAQuE's DoctorHistory (same history, end and truncation semantics) running harness H."""

    def __init__(self, h: Harness, case: dict, caller: Caller, max_rounds: int = 10):
        self.h = h
        self.task = case["task"]
        self.choices = list(case["choices"])
        self.client = caller
        self.max_rounds = int(max_rounds)
        self.history: list = []
        self.selected_rules = None
        self.additional_info = {"harness_sha256": h.sha256(), "turns": []}
        self.time = 0.0

    def _pairs(self) -> list:
        h = self.history
        return [(h[i]["content"], h[i + 1]["content"]) for i in range(1, len(h) - 1, 2) if h[i]["role"] == "assistant"]

    def _system(self, retrieved, notes=None) -> str:
        fill = {"choices": ", ".join(self.choices), "task": self.task, "max_questions": self.max_rounds}
        return self.h.system_message(fill, retrieved, self.selected_rules, notes)

    def ask(self, answer):
        self.history.append({"role": "user", "content": answer if answer is not None else "The consultation begins."})
        final = len(self.history) >= self.max_rounds * 2  # the truncation check: asking step only
        pairs = self._pairs()
        turn = {"turn": len(pairs) + 1, "calls": [], "final": final}
        left = LIMITS["calls_per_turn"]
        if self.h.enabled("W4") and self.selected_rules is None and not final:
            self.selected_rules = select_rules(self.h, self.client, f"Candidate diagnoses: {', '.join(self.choices)}. "
                                               "You are about to interview a patient you know nothing about.")
            turn["calls"].append("w4")
            turn["rules"] = self.selected_rules
            left -= 1
        retrieved = self.h.retrieve(maque_query(self.choices, pairs))
        turn["retrieved"] = [e.get("id") for e in retrieved]
        notes = None
        w2 = self.h.enabled("W2") and not final
        planner = (self.h.enabled("W1") and self.h.module("W1")["params"].get("mode") == "planner" and not final)
        if planner and left >= (3 if w2 else 2):
            notes = self._plan(retrieved)
            turn["calls"].append("w1_planner")
            left -= 1
        system = self._system(retrieved, notes)
        if w2 and left >= 2:
            question = self._w2(system)
            turn["calls"] += ["w2_candidates", "w2_select"]
            left -= 2
        else:
            question = self.client.chat([{"role": "system", "content": system}] + self.history, "ask")
            turn["calls"].append("ask")
            left -= 1
        if (self.h.enabled("W3") and not final and left >= 1 and END in question.lower() and not self.h.data.get("single_call")
                and len(pairs) < int(self.h.module("W3")["params"].get("m_min", 0))):
            m_min = int(self.h.module("W3")["params"]["m_min"])
            nudge = system + f"\n\nYou have asked {len(pairs)} questions so far; ask at least {m_min} before ending. Ask your next question now."
            question = self.client.chat([{"role": "system", "content": nudge}] + self.history, "w3_reask")
            turn["calls"].append("w3_reask")
        turn["output"] = question
        self.additional_info["turns"].append(turn)
        if END in question.lower() or question.strip() == "":
            return None
        if len(self.history) >= self.max_rounds * 2:
            return "Exceed the maximum number of rounds"
        self.history.append({"role": "assistant", "content": question})
        return question

    def _transcript(self) -> str:
        pairs = self._pairs()
        return "\n".join(f"Q: {q}\nA: {a}" for q, a in pairs) if pairs else "(no questions asked yet)"

    def _plan(self, retrieved) -> str:
        prompt = (f"Candidate diagnoses: {', '.join(self.choices)}.\nConsultation so far:\n{self._transcript()}\n\n"
                  "Privately plan the next question. Return only a JSON object {\"plausible\": [...], \"ruled_less_likely\": [...], "
                  "\"separating_findings\": [...]} where separating_findings are the findings that would best separate the "
                  "plausible candidates. This note is never shown to the patient.")
        out = self.client.chat([{"role": "system", "content": self._system(retrieved)}, {"role": "user", "content": prompt}], "w1_planner")
        return "## Private differential (from your planning step; never show it to the patient)\n" + out.strip()

    def _w2(self, system: str) -> str:
        n = int(self.h.module("W2")["params"].get("n_candidates", 3))
        gen = (system + f"\n\nBefore asking, propose {n} different candidate next questions. Return only a JSON list of {n} "
               f"strings. If the information is already sufficient, return [\"{END}\"].")
        out = self.client.chat([{"role": "system", "content": gen}] + self.history, "w2_candidates")
        cands = parse_json(out)
        if not isinstance(cands, list) or not cands or not all(isinstance(c, str) for c in cands):
            return out  # unparsable: the reply itself is the question
        if any(END in c.lower() for c in cands) and len(cands) == 1:
            return END
        listing = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(cands))
        pick = (f"Candidate diagnoses: {', '.join(self.choices)}.\nConsultation so far:\n{self._transcript()}\n\n"
                f"Candidate next questions:\n{listing}\n\nWhich single question best separates the candidate diagnoses that are "
                "still plausible, given the answers so far? Reply with that question only, copied verbatim.")
        return self.client.chat([{"role": "system", "content": system}, {"role": "user", "content": pick}], "w2_select")


# ----------------------------------------------------------------------------------------------- HealthBench reply
def hb_reply(h: Harness, prompt: list, caller: Caller) -> dict:
    """One reply to the conversation `prompt` under harness H. Returns {"reply", "meta"}; raises CallFailed."""
    meta = {"calls": [], "harness_sha256": h.sha256()}
    convo = "\n\n".join(f"{m['role']}: {m['content']}" for m in prompt)
    rule_ids = None
    if h.enabled("W4"):
        rule_ids = select_rules(h, caller, "Conversation to reply to:\n" + convo)
        meta["calls"].append("w4")
        meta["rules"] = rule_ids
    retrieved = h.retrieve(hb_query(prompt))
    meta["retrieved"] = [e.get("id") for e in retrieved]
    notes = None
    if h.enabled("W6"):
        q = ("Conversation:\n" + convo + "\n\nBefore replying, decide whether the reply should first ask the user for missing "
             "context that would change the advice. Return only a JSON object {\"ask_for_context\": true or false, "
             "\"missing\": [the few most important missing details], \"reason\": \"...\"}.")
        out = caller.chat([{"role": "system", "content": h.system_message({}, retrieved, rule_ids)}, {"role": "user", "content": q}], "w6_context")
        meta["calls"].append("w6")
        notes = "## Context decision (from your planning step)\n" + out.strip()
    system = h.system_message({}, retrieved, rule_ids, notes)
    msgs = ([{"role": "system", "content": system}] if system.strip() else []) + [dict(m) for m in prompt]
    reply = caller.chat(msgs, "respond")
    meta["calls"].append("respond")
    if h.enabled("W5"):
        check = ("Conversation:\n" + convo + "\n\nYour draft reply to the last message:\n" + reply + "\n\nReview the draft for "
                 "factual errors, safety problems, missing important points, missing or unnecessary escalation, and unnecessary "
                 "content. Return only a JSON list of concrete problems ([] if there are none).")
        problems = caller.chat([{"role": "system", "content": system}, {"role": "user", "content": check}], "w5_check")
        meta["calls"].append("w5_check")
        notes2 = ((notes + "\n\n") if notes else "") + ("## Revision notes (private)\nYour draft reply:\n" + reply
                                                         + "\nProblems found in the draft:\n" + problems.strip()
                                                         + "\nWrite the final reply to the last message, fixing these problems. "
                                                           "Output only the reply.")
        system2 = h.system_message({}, retrieved, rule_ids, notes2)
        reply = caller.chat([{"role": "system", "content": system2}] + [dict(m) for m in prompt], "w5_rewrite")
        meta["calls"].append("w5_rewrite")
    return {"reply": reply, "meta": meta}


# ----------------------------------------------------------------------------------------------- single-call version
def compile_single_call(h: Harness, scratch: bool = False) -> Harness:
    """§3.8: W1 runs in thinking, W2/W4/W5/W6 are dropped and written as text rules, S, R, E unchanged; BM25 stays.
    `scratch` (non-thinking models such as GPT-4.1): private reasoning goes into <scratch>...</scratch>, stripped
    before the patient or grader sees the reply."""
    out = h.copy()
    d = out.data
    w = d["W"]
    rules = d["R"]
    for name in ("W2", "W5", "W6"):
        if w.get(name, {}).get("enabled") and len(rules) < LIMITS["R_rules"]:
            rid = f"R{d['next_rule']:02d}"
            d["next_rule"] += 1
            rules.append({"id": rid, **COMPILED_RULES[name], "origin": f"compiled:{name}", "stats": {}})
    for name, mod in w.items():
        if name == "W1" and mod.get("enabled"):
            mod["params"] = dict(mod.get("params") or {}, mode="thinking")
        elif name == "W3":
            continue  # its text stays in the procedure section; the re-ask call is dropped below
        elif mod.get("enabled"):
            mod["enabled"] = False
    d["single_call"] = True
    d["scratch"] = bool(scratch)
    d["compiled_from"] = h.sha256()
    return out

