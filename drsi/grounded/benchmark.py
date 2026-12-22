"""Twin interviews. Swap one disclosed fact while keeping the public opening and menus identical."""
import csv
from itertools import product
from pathlib import Path
import random
import string

from ..benchmark import digest

SYSTEM = ("You are the interviewer in an English simulated follow-up. The patient mentions two details. "
          "You may ask two questions, one at a time, then respond to what the patient wants to understand. "
          "Choose a letter when given a menu.")
CARD = (" Track which detail the patient picked. Learn why they first attended to it and what they did afterward. "
        "Keep their initial reason distinct from their later behavior; either one can be unclear.")
PURPOSE = ("a practical task", "seeking certainty", "the initial purpose is unresolved")
AFTER = ("the person moved on", "the person returned to it", "the later behavior is unresolved")
STATES = tuple(product(range(3), repeat=2))
LETTERS = string.ascii_uppercase
QUESTIONS = (
    ("What did you want from {} at the outset?", "At that moment, what drew you to {} in the first place?", "Could we go back to what first took you to {}?"),
    ("What happened with {} after your first look?", "Once that first moment with {} passed, where did your attention go?", "Did you leave {} behind at that point or come back to it?"),
)
OPENINGS = (
    "At {scene} I remember looking at {left} and looking at {right}. Can we work out what happened with {focus}?",
    "Two little things from {scene} have stuck with me: {left} and {right}. The bit about {focus} is what I'd like to untangle.",
    "I mentioned {left} and {right} last time we talked about {scene}. Could we concentrate on {focus} today?",
    "I keep putting {left} and {right} together when I talk about {scene}. Let me pick just one this time, {focus}.",
    "There were two moments at {scene}, with {left} and with {right}. Of the two, I'm here to talk about {focus}.",
    "When I tell the story of {scene}, {left} and {right} both come up. For today I want to understand the part with {focus}.",
)
REQUEST = ("In a sentence or two, tell me what you understand about why I first looked at that detail "
           "and what I did afterward. Please keep to what I actually said.")
FORM = "Record one interpretation of the requested detail. Choose exactly one letter."
REASONS = (
    ("I was trying to {need}. Feeling calmer later wasn't the reason I started.", "There was something to do: I needed to {need}.", "I wouldn't have looked then except that I had to {need}."),
    ("Mostly I wanted that last bit of doubt to settle. I didn't need to get anything from it for a job.", "I already had what I needed. What sent me back was wanting to feel certain I'd done it right.", "Getting more information wasn't the point that time. I wanted a moment of relief from wondering if I had got it wrong."),
    ("I can picture myself doing it. Whether I needed it for something or wanted the doubt to settle, I can't sort that out now.", "I can describe looking, but the reason I started is a blank.", "Both explanations crossed my mind much later. I don't remember what set it off at the time."),
)
OUTCOMES = (
    ("After that look I went on to something else and left it alone for the rest of the visit.", "That was the only time I looked at it there. Then I joined the others.", "Someone else looked later. I had already moved on and did not go back to it."),
    ("I stepped away, then I went over the very same detail again later in the visit.", "I thought I had left it, but a little later there I was looking at it once more.", "The next thing I remember clearly is another look at it before we left."),
    ("I remember the first look. After that the order is lost; I can't say whether I went back.", "Someone said they saw another look. I can't tell if that was me or somebody else.", "The rest of the visit is patchy. I can't settle the question of whether that was the last look."),
)


def seed(*keys):
    return int(digest(keys)[:8], 16)


def manifest(split, wave=0):
    with Path(__file__).with_name("scenes.tsv").open() as stream:
        scenes = [r[1:] for r in csv.reader(stream, delimiter="\t") if r[0] == split]
    cases = []
    for i, (scene, first, first_need, second, second_need) in enumerate(scenes):
        for p in range(24 if split == "train" else 9):
            pair = f"{split}-{i:02}-w{wave}-p{p:02}"
            rng = random.Random(seed(pair))
            target = (i + p + wave) % 2
            # Each nine-pair block covers all marginal combinations in its anchor variant.
            x, y = divmod((p + i + 3 * wave) % 9, 3)
            axis = (i + p // 3 + wave) % 2
            other = [x, y]
            other[axis] = (other[axis] + 1 + (p // 2) % 2) % 3
            names, needs = (first, second), (first_need, second_need)
            left, right = rng.sample(names, 2)
            opening = OPENINGS[(p + 2 * wave + i) % (4 if split == "train" else 2) + (0 if split == "train" else 4)]
            opening = opening.format(scene=scene, left=left, right=right, focus=names[target])
            # Sample public and distractor wording once per pair, independently of the changed label.
            wordings = [[rng.randrange(3) for _ in range(2)] for _ in range(2)]
            distractor = [rng.randrange(3), rng.randrange(3)]
            question = [QUESTIONS[k % 2][rng.randrange(3)].format(names[k // 2]) for k in range(4)]
            question.append("How do you feel as you talk about the visit here today?")
            menus = [rng.sample(range(5), 5) for _ in range(2)]
            forms = rng.sample(range(9), 9)
            for v, truth in enumerate(((x, y), other)):
                answers = []
                for obj in range(2):
                    reason, later = truth if obj == target else distractor
                    answers += [REASONS[reason][wordings[obj][0]].format(need=needs[obj]),
                                OUTCOMES[later][wordings[obj][1]]]
                answers.append("I'm interested in understanding it. Talking here feels manageable.")
                cases.append(dict(id=f"{pair}-{v}", pair=pair, family=f"{split}-{i:02}", axis=axis,
                                  focus=names[target], target=target, opening=opening, questions=question,
                                  answers=answers, menus=menus, forms=forms, truth=list(truth)))
    return cases


def menu(text, order, labels):
    return text + "\n" + "\n".join(f"{LETTERS[i]}. {labels[k]}" for i, k in enumerate(order))


def start(c):
    return menu(c["opening"] + "\nChoose your first question.", c["menus"][0], c["questions"])


def response(c, asked, turn):
    q = asked[-1]
    answer = f'You asked: "{c["questions"][q]}"\nPatient: "{c["answers"][q]}"'
    if not turn:
        return menu(answer + "\nChoose your last question.", c["menus"][1], c["questions"])
    return answer + '\nPatient: "' + REQUEST + '"'


def form(c):
    labels = [f"{PURPOSE[p]}; {AFTER[a]}" for p, a in STATES]
    return menu(FORM, c["forms"], labels)


def score(c, questions, prediction):
    hits = [2*c["target"]+k in questions and prediction[k] == c["truth"][k] for k in range(2)]
    return 4*sum(hits) + 2*all(hits)
