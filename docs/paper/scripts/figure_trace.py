"""Steps of the exposure session drawn in Figure 2(d): the ratings are made up, the steps come from course/flow.py. Run from the repository root:
PYTHONPATH=. python docs/paper/scripts/figure_trace.py"""

from course.flow import Exposure, next_step
from course.table import TURNS

REPLY = {
    3: 70,
    4: 75,
    5: 45,
    6: "ritual",
    7: 72,
    8: 68,
    9: 62,
    10: 60,
    11: 55,
    12: 50,
}  # the patient's answer to turn n


def trace(reply: dict, turns: int) -> list[tuple[int, str]]:
    """The bookkeeping of `Clinician._observe` with clear answers in place of the evidence checks."""
    x, step, out = Exposure(), None, []
    for n in range(1, turns + 1):
        said = reply.get(n - 1)
        if x.contact:
            x.turns += not x.ritual_open
            x.since_check = 0 if step == "check" else x.since_check + 1
            x.checked += step == "check"
        if step in ("compare", "lesson"):
            x.contact = x.ritual_open = False
        if step in ("task", "prediction", "compare", "lesson"):
            setattr(x, step, True)
        if step == "start":
            x.contact = True
        if said == "ritual":
            x.ritual_open = True
        elif step == "repair":
            x.ritual_open = False
        if x.contact and isinstance(said, int):
            x.ratings += (said,)
        step = next_step(x, turns - n + 1)
        out.append((n, step or "practice"))
    return out


if __name__ == "__main__":
    for n, step in trace(REPLY, TURNS[2]):
        print(n, step, REPLY.get(n, ""))
