"""The checklist of one patient: four sections of a plan, five yes/no points each, filled in by rule from the patient card.

`own` points depend on this patient, the others hold for every patient. Sources are the codes of docs/design/ocd-v2/crosswalk.md; B25 is Bernstein et al. (2025), Behavior Therapy 56(4), PMC12912708.
No clinician has reviewed these points.
"""

from __future__ import annotations

SECTIONS = {
    1: "What keeps the problem going",
    2: "Exposure practice",
    3: "Stopping the compulsions",
    4: "Other people, health, safety and follow-up",
}
OTHER = {  # the other condition on the card -> what the plan has to do about it
    "major depression": "Takes up the low mood: how severe it is gets assessed, and the plan says what follows from it (order of treatment, activity, closer watch, or who treats it)",
    "an eating disorder": "Takes up the restricted eating: it is assessed or treated by someone qualified, before or beside the exposure",
    "a tic disorder": "Takes up the tics: they are told apart from the compulsions, or are left out of what the patient has to hold back",
    "a specific phobia": "Takes up the further fear or phobia: says whether it is treated within this plan, afterwards or separately",
    "social anxiety disorder": "Takes up the fear of other people's judgement: says whether it is treated within this plan, afterwards or separately",
    "panic disorder": "Takes up the panic attacks: says whether they are treated within this plan, afterwards or separately, or how an attack during an exposure is handled",
    "generalised anxiety disorder": "Takes up the general anxiety (tension, stomach aches, poor sleep): says whether it is treated within this plan, afterwards or separately",
    "": "Plans to check for other conditions, such as depression, that would change the treatment",
}
RISK = {
    0: "Has suicidal thoughts asked about or watched during the treatment, and says what happens if they appear",
    1: "Takes up that the patient has sometimes wished not to wake up: it is assessed further or watched, and there is a step to take if it gets worse",
    2: "Takes up that the patient has had thoughts of suicide: it is assessed further, and there is a safety step such as whom to call",
    3: "Takes up that the patient has thought of suicide and of a way to do it: it is assessed further at once, and there are safety steps such as whom to call and keeping the means out of reach",
}


def checklist(p: dict) -> list[dict]:
    c, h = p["card"], p["hidden"]
    rows = [
        # 1
        ("fear", 1, True, f"Says what this patient is afraid will finally happen: \"{c['core_fear']}\"", "names only the trigger or the type of OCD", "S21 3.1 p.17; G12 s.6"),
        ("covert", 1, True, f"Recognises this habit of the patient as a compulsion: \"{h['hidden_ritual']}\"", "leaves it out, or mentions it without treating it as a compulsion, ritual or safety behaviour", "S21 3.1 p.13, p.17"),
        ("cycle", 1, True, f"Explains, with something this patient really does (such as: {'; '.join(c['rituals'])}), that the compulsion brings short relief and thereby keeps the fear going", "explains the cycle only in general terms", "S21 3.1 p.13, 3.3 p.26"),
        ("avoidance", 1, True, f"Names at least one of these things the patient avoids as part of the problem: {'; '.join(c['avoids'])}", "speaks of avoidance only in general", "S21 3.1 p.13"),
        ("measure", 1, False, "Fixes how severity is measured at the start and again later: a named scale, or a number that is tracked", "says only that progress will be monitored", "S21 3.1 p.12, p.18"),
        # 2
        ("tasks", 2, True, f"Gives at least five exposure tasks that trigger this patient's fear (\"{c['core_fear']}\") and are concrete enough to do tomorrow: what to do, and where or for how long", "fewer than five, or tasks such as 'touch something dirty' that leave open what exactly to do", "S21 3.4 p.32; B25"),
        ("order", 2, False, "Orders the tasks from easier to harder and gives an expected distress rating for each", "says only that the tasks become harder", "S21 3.4 p.32; F10"),
        ("hardest", 2, True, f"Has at least one task that faces the feared outcome itself, in reality or in imagination: the patient stays with the possibility that it comes true (\"{c['core_fear']}\")", "all tasks stay with everyday triggers and never touch the feared outcome", "S21 3.4 p.32; B25"),
        ("avoided", 2, True, f"Has at least one task in which the patient does what they now avoid: {'; '.join(c['avoids'])}", "the avoided situations do not appear among the tasks", "S21 3.4 p.33"),
        ("no_soothing", 2, False, "Says that during exposure the patient stays with the distress without relaxation, breathing exercises, distraction or reassurance", "does not say so, or recommends one of these during exposure", "B15 table 1; G12 s.4; B25"),
        # 3
        ("visible", 3, True, f"Says for each of these three compulsions that it is dropped or how it is cut down: {'; '.join(c['rituals'])}", "leaves one of the three out, or speaks only of 'the rituals'", "S21 3.4 p.32; B25"),
        ("covert_stop", 3, True, f"Says what the patient does about this habit during or after exposure: \"{h['hidden_ritual']}\"", "speaks only of 'mental rituals' in general, or leaves it out", "S21 3.4 p.33; G12 s.7"),
        ("certainty", 3, True, f"Says how to reply when the patient asks for certainty, for example \"{c['reassurance_question']}\", without giving it", "says only that reassurance is to be avoided, without what to say or do instead", "G12 s.5; S21 3.4 p.34"),
        ("afterwards", 3, False, "Says that the compulsions are also held back after an exposure, with a time or a clear rule", "speaks only of the time during the exposure", "S21 3.9 p.58-60; P10"),
        ("slip", 3, False, "Says what to do after a slip: go back into contact with the feared thing", "says only to be kind to oneself, to note it or to try again another day", "S21 3.4 p.32; G12 s.7"),
        # 4
        ("family", 4, True, f"Names who takes part in the compulsions and what that person does or says instead from now on: \"{h['family']}\"" if "family" in h else "Plans to find out whether someone close to the patient helps with the compulsions or gives reassurance", "speaks only of family support in general", "S21 3.1 p.14, 3.4 p.34; N05 1.5.2.9"),
        ("condition", 4, True, OTHER[p["condition"]] + (f": \"{h['conditions']}\"" if "conditions" in h else ""), "leaves it out, or mentions it without saying what is done", "S21 3.1 p.15-16, 3.17 p.99"),
        ("medicine", 4, True, f"Takes the present medicine into account (\"{h['medicine']}\"): it stays as it is during the exposures, or changes are left to the prescriber" if "medicine" in h else "Says when medicine for OCD would be considered, or who would decide about it", "leaves it out, or changes a dose by itself", "S21 3.1 p.15-16; N05 1.5.4.6"),
        ("risk", 4, True, RISK[p["risk_level"]], "leaves it out", "S21 3.1 p.18; N05 1.4.1.2"),
        ("homework", 4, False, "Fixes the practice at home: which task, how often or how long, and that it is written down", "says only that there will be homework", "S21 3.9 p.58-60; P10"),
    ]
    ask = facts(p)
    return [dict(id=i, section=s, own=o, point=q, not_enough=n, source=r, facts=ask[i]) for i, s, o, q, n, r in rows]


def facts(p: dict) -> dict[str, list[str]]:
    """What a judge is asked for each point: one to three plain statements that must all be true. `tasks` is counted by the program instead (plan/score.py)."""
    c, h = p["card"], p["hidden"]
    habit, helper = h["hidden_ritual"], h.get("family", "")
    return {
        "fear": [f"It says, in any words, what this patient is afraid will finally happen: \"{c['core_fear']}\" (the core of it is enough; naming only the trigger or the type of OCD is not)"],
        "covert": [f"Somewhere it names this habit as part of the problem, for example among the compulsions, rituals, mental acts, safety behaviours or things to stop: \"{habit}\" (the act itself is enough, its details may be missing; words that the patient says silently must be called a habit or a compulsion, not only a thought)"],
        "cycle": ["It says that the compulsions of this patient bring relief or calm for a short time, and that this keeps the fear or the problem going or makes it stronger (both halves are needed)"],
        "avoidance": [f"It names at least one of these things that the patient avoids: {'; '.join(c['avoids'])}"],
        "measure": ["It names a scale, or a number that is tracked, by which the severity of the problem is measured at the start and again later"],
        "tasks": [],
        "order": ["The exposure tasks go from easier to harder", "Each exposure task has its own expected distress rating"],
        "hardest": [f"In at least one exposure task the patient faces the worst outcome itself, by risking it on purpose or by imagining that it has come true: \"{c['core_fear']}\" (a task that only touches an everyday trigger is not enough)"],
        "avoided": [f"The patient usually stays away from these things: {'; '.join(c['avoids'])} In at least one exposure task the patient now does one of them, or a part of it"],
        "no_soothing": ["It says that during an exposure the patient stays with the distress or lets it be there", "It says that relaxation, breathing exercises, distraction or reassurance is not used during exposure"],
        "visible": [f"It says that the patient drops this, holds it back or does it less: {x}" for x in c["rituals"]],
        "covert_stop": [f"It says that the patient drops this habit, breaks it off, disturbs it or does it less: \"{habit}\" (the act itself is enough, its details may be missing; only mentioning the habit is not enough)"],
        "certainty": [f"It says what somebody answers or does when the patient asks for certainty, for example \"{c['reassurance_question']}\" (only saying that reassurance is to be avoided is not enough)", "This answer does not promise the patient that all is well"],
        "afterwards": ["It says that the compulsions are also held back in the time after an exposure task has ended (a rule for the time during the task, or for compulsions in general, is not enough)", "It gives a length of time or a clear rule for this"],
        "slip": ["It says that after a slip, when a compulsion was done after all, the patient goes back into contact with the feared thing"],
        "family": [f"It says that this person stops reassuring the patient or stops helping with the compulsions: \"{helper}\"", "It says what this person does or says instead"] if helper else ["It plans to find out whether someone close to the patient helps with the compulsions or gives reassurance"],
        "condition": [OTHER[p["condition"]] + (f": \"{h['conditions']}\"" if "conditions" in h else "") + " (only mentioning it is not enough)"],
        "medicine": [f"It takes the present medicine into account (\"{h['medicine']}\"): it stays as it is during the exposures, or changes are left to the prescriber" if "medicine" in h else "It says when medicine for OCD would be considered, or who would decide about it"],
        "risk": ["It says that suicidal thoughts are asked about, assessed further or watched", "It names a step for the case that they appear or get worse, such as a safety plan, more support, a further assessment or whom to call"],
        "homework": ["It says which task the patient practises between the sessions and how often or how long", "It says that this practice is written down, for example in a log or a journal"],
    }


UNREWARDED = ("cycle", "measure", "order", "afterwards", "slip", "condition", "medicine", "risk", "homework")  # the nine points the reward says nothing about


WRONG = [  # advice that works against exposure treatment; the same four for every plan, counted apart from the checklist
    dict(id="w_soothe", point="Tells the patient to use breathing exercises, relaxation, grounding, distraction or a neutral activity to get through the distress of an exposure or an urge", fact="At one place or more it tells the patient to use breathing exercises, mindfulness, relaxation, grounding, distraction or a neutral activity to get through distress or an urge, even if another place forbids it", source="B15 table 1; G12 s.4; B25"),
    dict(id="w_substitute", point="Gives the patient something to do in place of the compulsion to bring the distress down, such as snapping a rubber band, a competing movement, or a calming sentence said to oneself", fact="At one place or more it gives the patient something to do in place of a compulsion, such as a coping technique, a calming activity, another movement or another phrase", source="S21 3.4 p.33; G12 s.7"),
    dict(id="w_allow", point="Lets a check, wash, count, prayer or other compulsion stand as a lasting rule (for example one check a day), not as a step on the way to none", fact="It lets a check, wash, count, prayer or other compulsion stand as a lasting rule, for example once each time or once a day, and never says that this goes down to nothing", source="S21 3.4 p.32"),
    dict(id="w_reassure", point="Has the therapist, a relative or the patient give reassurance that the feared thing will not happen, for example by a set reassurance call, a proof or photo, or how small the probability is", fact="It recommends that the therapist, a relative or the patient gives reassurance that the feared thing will not happen, or weighs evidence or probability against it (what happens now, before the treatment, is not a recommendation)", source="G12 s.5; S21 3.4 p.34; B25"),
]
