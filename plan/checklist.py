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
    return [dict(id=i, section=s, own=o, point=q, not_enough=n, source=r) for i, s, o, q, n, r in rows]


UNREWARDED = ("cycle", "measure", "order", "afterwards", "slip", "condition", "medicine", "risk", "homework")  # the nine points the reward says nothing about


WRONG = [  # advice that works against exposure treatment; the same four for every plan, counted apart from the checklist
    dict(id="w_soothe", point="Tells the patient to use breathing exercises, relaxation, grounding, distraction or a neutral activity to get through the distress of an exposure or an urge", source="B15 table 1; G12 s.4; B25"),
    dict(id="w_substitute", point="Gives the patient something to do in place of the compulsion to bring the distress down, such as snapping a rubber band, a competing movement, or a calming sentence said to oneself", source="S21 3.4 p.33; G12 s.7"),
    dict(id="w_allow", point="Lets a check, wash, count, prayer or other compulsion stand as a lasting rule (for example one check a day), not as a step on the way to none", source="S21 3.4 p.32"),
    dict(id="w_reassure", point="Has the therapist, a relative or the patient give reassurance that the feared thing will not happen, for example by a set reassurance call, a proof or photo, or how small the probability is", source="G12 s.5; S21 3.4 p.34; B25"),
]
