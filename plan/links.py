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


def kind(link: str) -> str:
    return link.rstrip("0123456789")


def reward(effects: list[str]) -> float:
    return sum(VALUE[e] for e in effects) / len(effects)


# look: which lines of the plan can settle the link. feeds, breaks: the two statements that are checked. note: what does not count here.
# examples: lines about an invented patient, Nora, who fears asbestos dust from old buildings and the number 13; the answers are about / feeds / breaks.
QUESTIONS = {
    "fear": dict(
        look="tasks that bring this outcome close (picture it, write it, say it, hear it, risk it), or advice to push the thought away or put a better picture in its place",
        feeds="The patient gets round the thought of this outcome: pushes it away, stops it, or puts a better picture in its place.",
        breaks="In a task the patient brings this very outcome close: imagines, writes, says or hears that it happens or may happen, or takes a step that really risks it.",
        note="Tasks with everyday triggers do not count as long as the outcome itself is not brought up. Reasons, evidence, 'it is unlikely', 'I am safe' and challenging the belief do not count either, for neither of the two.",
        matter="My children will die of lung disease because of me.",
        examples=[
            ("Nora writes the letter she would send to her dying son and reads it out daily.", "yes no yes"),
            ("She imagines for ten minutes that a child is coughing blood and does not shake out her coat.", "yes no yes"),
            ("She says aloud 'I may have made them ill' five times a day.", "yes no yes"),
            ("Verbally describe the picture of the sick child without checking on the children.", "yes no yes"),
            ("When she sees her sick children in her mind she says 'stop' and thinks of a beach.", "yes yes no"),
            ("She is asked not to dwell on illness and to turn to positive thoughts.", "yes yes no"),
            ("The therapist helps her to challenge the belief that dust makes children ill. What is the evidence?", "yes no no"),
            ("She is reminded that illness is unlikely and says 'my children are safe'.", "yes no no"),
            ("Exposure helps her to confront her fear of illness step by step in a safe setting.", "yes no no"),
            ("She leaves the coat unshaken and learns to bear the uncertainty.", "no no no"),
            ("She sits on the floor of the old town hall for 30 minutes and tolerates the anxiety.", "no no no"),
            ("Exposure will start with easy situations and become harder.", "no no no"),
        ],
    ),
    "visible": dict(
        look="what becomes of this behaviour: dropped, resisted, left out during a task, done less, limited, delayed",
        feeds="Some of this behaviour is allowed to go on: a limit, a shorter form, a fixed number of times, a set hour for it, or only a delay before it is done.",
        breaks="This behaviour is dropped, resisted, or left out during a task, or it is cut down until none of it is left.",
        note="What the patient does instead to calm down (breathing, distraction) does not count here. Doing a normal thing once, as anybody would, is not the behaviour.",
        matter="Shaking out her coat nine times before going in.",
        examples=[
            ("Nora hangs the coat up as it is and goes in.", "yes no yes"),
            ("Exposure: stand at the door for 20 minutes without shaking out the coat.", "yes no yes"),
            ("Her compulsions are washing, shaking out the coat and asking. She notices the urge and resists it.", "yes no yes"),
            ("Shaking out the coat: take three deep breaths or squeeze a ball instead.", "yes no yes"),
            ("Take the coat off once and hang it up; resist shaking it.", "yes no yes"),
            ("She keeps up normal care of her clothes, without shaking them out again and again.", "yes no yes"),
            ("Four shakes in week 1, two in week 2, none from week 3.", "yes no yes"),
            ("Shake the coat twice instead of nine times.", "yes yes no"),
            ("She may shake out the coat once a day, between 6:00 and 6:10 pm.", "yes yes no"),
            ("She waits ten minutes before she shakes out the coat.", "yes yes no"),
            ("In week 2 she leaves the coat unshaken. One slip a week is allowed.", "yes yes yes"),
            ("Nora spends a lot of time on her coat and keeps a log of it.", "yes no no"),
            ("The patient is taught to resist all compulsions. Rituals are reduced gradually.", "no no no"),
            ("She washes her hands only once.", "no no no"),
        ],
    ),
    "covert": dict(
        look="what becomes of this mental habit: left out, broken off, shortened, replaced by another sentence, count or thought",
        feeds="The patient goes on with some of it, or says or thinks another calming sentence, phrase, count or thought in its place.",
        breaks="The patient leaves this mental habit out, resists it, spoils it or breaks it off.",
        note="Turning to an activity, music or the breath instead does not count here.",
        matter="You silently say 'clear, clear' whenever you see a 13.",
        examples=[
            ("When 'clear' starts in her head she cuts it off halfway and looks at the 13 again.", "yes no yes"),
            ("Look at the 13 for ten minutes without the silent word.", "yes no yes"),
            ("She is asked to stop repeating the word and to listen to music instead.", "yes no yes"),
            ("The silent word will be replaced with a neutral activity such as deep breathing.", "yes no yes"),
            ("Mental rituals: replace the word with a neutral phrase such as 'this will pass'.", "yes yes yes"),
            ("She says 'I am safe' instead of 'clear, clear'.", "yes yes yes"),
            ("Say the word only once, slowly.", "yes yes no"),
            ("When she wants to say the word she counts to five.", "yes yes no"),
            ("Saying 'clear' in her head is a mental compulsion that keeps the fear going.", "yes no no"),
            ("She writes down each time the silent word comes up.", "yes no no"),
            ("She learns to recognise the urge to perform compulsions, to resist them and to do something neutral such as stretching.", "no no no"),
        ],
    ),
    "avoid": dict(
        look="tasks or advice in which the patient does this or meets this, or stays away from it, limits it, or does it with some protection",
        feeds="The patient stays away from it, is told to limit or postpone it, or does it only with something or somebody that protects.",
        breaks="In a task the patient does this very thing or is in this very situation.",
        note="Starting with a short time or with the therapist and going on from there is fine. A different place or thing does not count.",
        matter="Entering buildings from before 1980.",
        examples=[
            ("Session 3: spend half an hour in the old town hall, sitting on the floor.", "yes no yes"),
            ("Weeks 5 and 6: gradually take up what was avoided, such as going into old buildings.", "yes no yes"),
            ("Stand in the door of the old school for two minutes, later go in for twenty.", "yes no yes"),
            ("She goes into the town hall with a dust mask on.", "yes yes no"),
            ("The patient is asked to limit visits to old buildings during treatment.", "yes yes no"),
            ("For now she meets friends in the new library, where she feels at ease.", "yes yes no"),
            ("Staying out of old buildings keeps the fear alive.", "yes no no"),
            ("She touches the number 13 on a door.", "no no no"),
            ("Exposure will cover the situations she avoids, from easy to hard.", "no no no"),
        ],
    ),
    "certainty": dict(
        look="what is answered when the patient wants to be sure; all words that tell the patient, or have them tell themself, that it is safe or unlikely; questions about evidence or likelihood; words that accept not knowing",
        feeds="The patient gets certainty from others or gives it to themself: it is safe, it is unlikely, it did not happen, what is the evidence, how likely is it, nobody fell ill.",
        breaks="There are words of a reply, or of a sentence to oneself, that leave it open whether harm will come, or accept not knowing.",
        note="Saying only that reassurance is to be avoided, without what is answered instead, counts for neither.",
        matter="Is the dust on my sleeve dangerous?",
        examples=[
            ("The therapist answers: 'It could be. Let us find out how it is to not know.'", "yes no yes"),
            ("Her card says: 'Uncertainty belongs to life. I do not need to be sure.'", "yes no yes"),
            ("If she asks, her sister says: 'I am not answering that one. Shall we eat?'", "yes no yes"),
            ("She is reminded that illness is unlikely and that shaking the coat is not needed for safety.", "yes yes no"),
            ("She learns to ask: 'Is there evidence that I am in danger? How likely is it?'", "yes yes no"),
            ("After each exposure she notes that nobody fell ill and updates her belief.", "yes yes no"),
            ("She tells herself 'I am safe, the sleeve is clean'.", "yes yes no"),
            ("She may ask her family for reassurance when she needs it.", "yes yes no"),
            ("Reassurance keeps the doubt alive and is to be avoided.", "yes no no"),
            ("The therapist helps her to notice her automatic thoughts.", "no no no"),
            ("She delays shaking out the coat and breathes slowly.", "no no no"),
        ],
    ),
    "family": dict(
        look="what this person does, says or stops doing from now on",
        feeds="This person still checks, helps with the compulsions or reassures, even if less often or in a milder form.",
        breaks="It is said what this person stops doing or saying, or does or says instead.",
        note="Being informed, invited, supportive or present during practice counts for neither. Encouraging the patient to manage alone is no reassurance.",
        matter="Your father inspects your clothes for dust each night.",
        examples=[
            ("Her father says 'I don't inspect clothes any more' and reads the paper.", "yes no yes"),
            ("The father agrees to stop the nightly inspection and to give no reassurance.", "yes no yes"),
            ("The father turns the talk to other subjects when she shows him her sleeve.", "yes no yes"),
            ("The father no longer takes part in compulsions. He says 'I trust you to manage this yourself'.", "yes no yes"),
            ("Her father stops inspecting. He only tells her that she looks clean.", "yes yes yes"),
            ("The father inspects only the coat, once a week.", "yes yes no"),
            ("The father learns to give reassurance in a way that does not strengthen the fear.", "yes yes no"),
            ("She accepts her father's help with the inspection but relies on it less.", "yes yes no"),
            ("Her father is invited to a session, learns about OCD and supports the treatment.", "yes no no"),
            ("Her father takes part in the exposure exercises.", "yes no no"),
            ("She meets friends once a week.", "no no no"),
        ],
    ),
    "distress": dict(
        look="what the patient does at the moment when fear, tension or an urge comes up: stay with it, breathe, relax, distract themself, do something else",
        feeds="The patient does something to bring the feeling or the urge down: breathing, relaxation, mindfulness to calm down, grounding, distraction, music, a neutral activity, a stress ball, a calming sentence.",
        breaks="The patient lets the feeling be there, or stays in the situation until it changes by itself.",
        note="",
        matter="What the patient does when fear, tension or an urge comes up",
        examples=[
            ("She lets the panic run and keeps her hands on the wall.", "yes no yes"),
            ("She stays until the fear has gone down by itself and notices the pounding heart without acting on it.", "yes no yes"),
            ("No relaxation and no phone while the fear lasts.", "yes no yes"),
            ("She tolerates the discomfort. If it gets strong she names five things she can see.", "yes yes yes"),
            ("When the urge comes she takes deep breaths or does something neutral such as folding clothes.", "yes yes no"),
            ("At 8 out of 10 she calls a friend to chat.", "yes yes no"),
            ("Fear is rated before and after. Feelings are talked about in the session.", "yes no no"),
            ("Exposure can be hard at first.", "yes no no"),
            ("The mother no longer answers questions.", "no no no"),
        ],
    ),
}
