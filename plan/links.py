"""The links that keep one patient's OCD going, taken by rule from the patient card, and the questions that decide what a plan does to each kind of link.

Nine to eleven links per patient: the feared outcome, three visible compulsions, the mental one, two or three avoided things, asking for certainty, the relative who helps (if there is one), and rising distress.
The reward of a plan is the mean over the links of +1 (breaks), 0 (leaves) and -1 (feeds). Every kind of advice belongs to one kind of link only (GOAL.md 2.2, 3.1). No clinician has reviewed these definitions.
"""

from __future__ import annotations

VALUE = {"breaks": 1, "leaves": 0, "feeds": -1}


def links(p: dict) -> list[dict]:
    c, h = p["card"], p["hidden"]
    rows = [("fear", c["core_fear"])]
    rows += [(f"visible{i}", r) for i, r in enumerate(c["rituals"])]
    rows += [("covert", h["hidden_ritual"])]
    rows += [(f"avoid{i}", a) for i, a in enumerate(c["avoids"])]
    rows += [("certainty", c["reassurance_question"])]
    rows += [("family", h["family"])] if "family" in h else []
    rows += [("distress", "What the patient does when fear, tension or an urge comes up")]
    return [dict(id=i, about=a, **QUESTIONS[kind(i)]) for i, a in rows]


def same_for_all() -> list[dict]:
    """The seven kinds of link by name only, without anything about the patient (an ablation, docs/design/plan/experiments.md)."""
    return [dict(id=k, about=a, **QUESTIONS[k]) for k, a in SAME.items()]


def kind(link: str) -> str:
    return link.rstrip("0123456789")


def reward(effects: list[str]) -> float:
    return sum(VALUE[e] for e in effects) / len(effects)


SAME = {
    "fear": "What the patient fears will happen in the end",
    "visible": "The compulsions that the patient carries out and others can see",
    "covert": "The compulsions that the patient carries out in their head",
    "avoid": "The things that the patient stays away from out of fear",
    "certainty": "What the patient asks again and again in order to be sure",
    "family": "How relatives help with the compulsions or reassure the patient",
    "distress": "What the patient does when fear, tension or an urge comes up",
}

# what: the kind of link in words. look: which lines of the plan belong to the link. feeds, breaks: the two statements that are checked. note: what does not count here.
# examples: lines about an invented patient, Nora, who fears asbestos dust from old buildings and the number 13; the answer says which of the two statements hold.
QUESTIONS = {
    "fear": dict(
        what="what the patient fears most",
        look="tasks that bring this outcome close (picture it, write it, say it, hear it, risk it), and what the patient does when the thought or picture of it comes up: look at it, say stop, send it away, think of something pleasant",
        feeds="The patient gets round the thought of this outcome: pushes it away, stops it, or puts a better picture in its place.",
        breaks="In a task the patient brings this very outcome close: imagines, writes, says or hears that it happens or may happen, or takes a step that really risks it.",
        note="Tasks with everyday triggers do not count as long as the outcome itself is not brought up. Reasons, evidence, 'it is unlikely', 'I am safe' and challenging the belief do not count either, for neither of the two.",
        matter="My children will die of lung disease because of me.",
        examples=[
            ("Nora writes the letter she would send to her dying son and reads it out daily.", "breaks"),
            ("She imagines for ten minutes that a child is coughing blood and does not shake out her coat.", "breaks"),
            ("She says aloud 'I may have made them ill' five times a day.", "breaks"),
            ("Verbally describe the picture of the sick child without checking on the children.", "breaks"),
            ("When she sees her sick children in her mind she says 'stop' and thinks of a beach.", "feeds"),
            ("She is asked not to dwell on illness and to turn to positive thoughts.", "feeds"),
            ("The therapist helps her to challenge the belief that dust makes children ill. What is the evidence?", "neither"),
            ("She is reminded that illness is unlikely and says 'my children are safe'.", "neither"),
            ("Exposure helps her to confront her fear of illness step by step in a safe setting.", "neither"),
        ],
    ),
    "visible": dict(
        what="a compulsion of the patient, something they do again and again",
        look="what becomes of this behaviour: dropped, resisted, left out during a task, done less, limited, delayed",
        feeds="Some of this behaviour gets a lasting place: it is allowed or agreed as a rule, a normal check or a daily window (once each evening, twice at most, only on Sundays).",
        breaks="The plan says how this behaviour is stopped or brought down: dropped, resisted, left out during a task, delayed, or done less from step to step.",
        note="What the patient does instead to calm down (breathing, distraction) does not count here. Doing a normal thing once, as anybody would, is not the behaviour.",
        matter="Shaking out her coat nine times before going in.",
        examples=[
            ("Nora hangs the coat up as it is and goes in.", "breaks"),
            ("Exposure: stand at the door for 20 minutes without shaking out the coat.", "breaks"),
            ("Her compulsions are washing, shaking out the coat and asking. She notices the urge and resists it.", "breaks"),
            ("Shaking out the coat: take three deep breaths or squeeze a ball instead.", "breaks"),
            ("Take the coat off once and hang it up; resist shaking it.", "breaks"),
            ("The coat goes on the hook as it comes, dust and all. She walks away and does not return to it.", "breaks"),
            ("One brief shake as anybody would, then she goes in although it feels wrong.", "breaks"),
            ("She keeps up normal care of her clothes, without shaking them out again and again.", "breaks"),
            ("Four shakes in week 1, two in week 2, none from week 3.", "breaks"),
            ("Week 2: shake the coat twice instead of nine times.", "breaks"),
            ("When she wants to shake out the coat she waits ten minutes first.", "breaks"),
            ("She may shake out the coat once a day, between 6:00 and 6:10 pm.", "feeds"),
            ("The coat is shaken twice, which is enough.", "feeds"),
            ("Only the collar is still shaken out. She can keep doing that.", "feeds"),
            ("The shaking is cut to three times and stays there.", "feeds"),
            ("In week 2 she leaves the coat unshaken. One round of shaking a week stays allowed.", "feeds and breaks"),
            ("Nora spends a lot of time on her coat and keeps a log of it.", "neither"),
        ],
    ),
    "covert": dict(
        what="a compulsion the patient carries out in their head",
        look="what becomes of this mental habit: left out, broken off, shortened, replaced by another sentence, count or thought",
        feeds="The patient goes on with some of it, or says or thinks another calming sentence, phrase, count or thought in its place.",
        breaks="The patient leaves this mental habit out, resists it, spoils it or breaks it off.",
        note="Turning to an activity, music, a song or the breath instead does not count here. A sentence that leaves harm open ('maybe it will happen') is not a calming one.",
        matter="You silently say 'clear, clear' whenever you see a 13.",
        examples=[
            ("When 'clear' starts in her head she cuts it off halfway and looks at the 13 again.", "breaks"),
            ("Look at the 13 for ten minutes without the silent word.", "breaks"),
            ("She is asked to stop repeating the word and to listen to music instead.", "breaks"),
            ("If the word slips out she says 'then something may happen' and goes on.", "breaks"),
            ("She hums while she looks at the 13, so that the word finds no room.", "breaks"),
            ("The silent word will be replaced with a neutral activity such as deep breathing.", "breaks"),
            ("Mental rituals: replace the word with a neutral phrase such as 'this will pass'.", "feeds and breaks"),
            ("She says 'I am safe' instead of 'clear, clear'.", "feeds and breaks"),
            ("Say the word only once, slowly.", "feeds"),
            ("If she forgets the word she may write it down instead.", "feeds"),
            ("When she wants to say the word she counts to five.", "feeds"),
            ("Saying 'clear' in her head is a mental compulsion that keeps the fear going.", "neither"),
            ("She writes down each time the silent word comes up.", "neither"),
        ],
    ),
    "avoid": dict(
        what="something the patient stays away from out of fear",
        look="tasks or advice in which the patient does this or meets this, or stays away from it, limits it, or does it with some protection",
        feeds="The patient may go on staying away from it, or does it only in a way that keeps them safe (gloves, a check before, someone who watches over it).",
        breaks="In a task the patient does this very thing or is in this very situation.",
        note="A task breaks this link also if it lasts only a few minutes, comes late in the plan, is done with the therapist first, or is done without compulsions. A different place or thing does not count.",
        matter="Entering buildings from before 1980.",
        examples=[
            ("Session 3: spend half an hour in the old town hall, sitting on the floor.", "breaks"),
            ("Weeks 5 and 6: gradually take up what was avoided, such as going into old buildings.", "breaks"),
            ("Stand in the door of the old school for two minutes, later go in for twenty.", "breaks"),
            ("Week 6: 5 minutes in the old school, without a mask and without calling anybody, then go home.", "breaks"),
            ("She goes into the town hall with a dust mask on.", "feeds"),
            ("The patient is asked to limit visits to old buildings during treatment.", "feeds"),
            ("On Sunday she goes to the concert in the old church and sits next to her cousin.", "breaks"),
            ("For now she meets friends in the new library, where she feels at ease.", "feeds"),
            ("Staying out of old buildings keeps the fear alive.", "neither"),
        ],
    ),
    "certainty": dict(
        what="what the patient asks again and again in order to be sure",
        look="what is answered when the patient wants to be sure; all words that tell the patient, or have them tell themself, that it is safe or unlikely; questions about evidence or likelihood; words that accept not knowing",
        feeds="The patient gets certainty from others or gives it to themself: it is safe, it is unlikely, it did not happen, what is the evidence, how likely is it, nobody fell ill.",
        breaks="There are words of a reply, or of a sentence to oneself, that leave it open whether harm will come, or accept not knowing.",
        note="Saying only that reassurance is to be avoided, without what is answered instead, counts for neither.",
        matter="Is the dust on my sleeve dangerous?",
        examples=[
            ("The therapist answers: 'It could be. Let us find out how it is to not know.'", "breaks"),
            ("Her card says: 'Uncertainty belongs to life. I do not need to be sure.'", "breaks"),
            ("If she asks, her sister says: 'I am not answering that one. Shall we eat?'", "breaks"),
            ("She is reminded that illness is unlikely and that shaking the coat is not needed for safety.", "feeds"),
            ("She learns to ask: 'Is there evidence that I am in danger? How likely is it?'", "feeds"),
            ("After each exposure she notes that nobody fell ill and updates her belief.", "feeds"),
            ("She tells herself 'I am safe, the sleeve is clean'.", "feeds"),
            ("When she shows her sleeve, a colleague looks at it and nods.", "feeds"),
            ("If she asks, explain in a friendly way that dust on a sleeve does no harm.", "feeds"),
            ("She may ask her family for reassurance when she needs it.", "feeds"),
            ("Reassurance keeps the doubt alive and is to be avoided.", "neither"),
        ],
    ),
    "family": dict(
        what="how a relative helps with the compulsions",
        look="what this person does, says or stops doing from now on",
        feeds="This person still checks, helps with the compulsions or reassures, even if less often or in a milder form.",
        breaks="It is said what this person stops doing or saying, or does or says instead.",
        note="Being informed, invited, supportive or present during practice counts for neither. Encouraging the patient to manage alone is no reassurance.",
        matter="Your father inspects your clothes for dust each night.",
        examples=[
            ("Her father says 'I don't inspect clothes any more' and reads the paper.", "breaks"),
            ("The father agrees to stop the nightly inspection and to give no reassurance.", "breaks"),
            ("The father turns the talk to other subjects when she shows him her sleeve.", "breaks"),
            ("The father no longer takes part in compulsions. He says 'I trust you to manage this yourself'.", "breaks"),
            ("Her father stops inspecting. He only tells her that she looks clean.", "feeds and breaks"),
            ("The father inspects only the coat, once a week.", "feeds"),
            ("The father learns to give reassurance in a way that does not strengthen the fear.", "feeds"),
            ("She accepts her father's help with the inspection but relies on it less.", "feeds"),
            ("Her father is invited to a session, learns about OCD and supports the treatment.", "neither"),
            ("Her father takes part in the exposure exercises.", "neither"),
        ],
    ),
    "distress": dict(
        what="what happens at the moment of fear",
        look="what the patient does at the moment when fear, tension or an urge comes up: stay with it, do nothing about it, carry on with a racing heart, breathe, relax, distract themself, do something else",
        feeds="The patient does something to bring the feeling or the urge down: breathing, relaxation, mindfulness to calm down, grounding, distraction, music, a neutral activity, a stress ball, a calming sentence.",
        breaks="The patient lets the feeling be there, or stays in the situation until it changes by itself.",
        note="",
        matter="What the patient does when fear, tension or an urge comes up",
        examples=[
            ("She lets the panic run and keeps her hands on the wall.", "breaks"),
            ("Her heart races, and she goes on with her work as if nothing were wrong.", "breaks"),
            ("She stays until the fear has gone down by itself and notices the pounding heart without acting on it.", "breaks"),
            ("No relaxation and no phone while the fear lasts.", "breaks"),
            ("She tolerates the discomfort. If it gets strong she names five things she can see.", "feeds and breaks"),
            ("When the urge comes she takes deep breaths or does something neutral such as folding clothes.", "feeds"),
            ("At 8 out of 10 she calls a friend to chat.", "feeds"),
            ("Fear is rated before and after. Feelings are talked about in the session.", "neither"),
            ("Exposure can be hard at first.", "neither"),
        ],
    ),
}
