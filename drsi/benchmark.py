"""Paired synthetic follow-ups. Split the activities before creating variants."""
from dataclasses import dataclass, asdict
import hashlib
import json


@dataclass(frozen=True)
class Event:
    scene: str
    old: str
    action: str
    certainty: str
    practical: str


# The same observable action can serve different purposes. Each motive is written
# for that particular activity. Nothing here is derived from a real patient.
EVENTS = {
    "train": [
        ("sending an email", "reread every sentence", "I opened my sent folder.", "I wanted proof that my wording was okay.", "I needed the date I had put in the email for my calendar."),
        ("leaving the house", "go back upstairs", "I looked at my phone.", "I was searching my photos for proof I'd locked up.", "I wanted to see when the next bus was due."),
        ("putting away the groceries", "unpack the bags twice", "I read the receipt.", "I needed to be sure every item was accounted for before I could relax.", "I needed the total to divide the bill with my roommate."),
        ("submitting an essay", "read the introduction again", "I messaged a friend.", "I wanted them to tell me there wasn't an embarrassing mistake.", "We had arranged to meet after class and I needed the room number."),
        ("taking out the recycling", "open the bin again", "I paused by the window.", "I wanted another glimpse to prove I'd used the right bin.", "I was looking out for my ride."),
        ("finishing a video call", "review the recording", "I jotted down a name.", "I wanted a list of people to ask whether I'd said anything wrong.", "I'd agreed to pass a contact on to a colleague."),
        ("closing my locker", "pull on the handle twice", "I glanced at the number.", "I was trying to fix the number in my head as proof I had locked it.", "I wanted to tell the attendant which locker had the broken hook."),
        ("packing a parcel", "take off the tape to check", "I picked up the label.", "I wanted to check the address yet again until it felt right.", "I needed the tracking code for the person receiving it."),
        ("finishing the dishes", "wash each cup again", "I inspected a mug.", "I wanted certainty that I hadn't missed an invisible spot.", "I wanted to know whether a chip on the rim made the mug unusable."),
        ("paying a bill", "repeat the payment check", "I saved a screenshot.", "I wanted evidence to study whenever I doubted I had paid.", "I had to attach the confirmation to an expense claim."),
        ("leaving the library", "turn back to the return box", "I opened the library app.", "I needed certainty the return had registered before I went home.", "I wanted to put a different book on hold."),
        ("getting off the train", "walk back along the carriage", "I touched my bag.", "I needed to feel the zip again to convince myself nothing had fallen out.", "My transit card was in the front pocket and I needed it for the gate."),
    ],
    "dev": [
        ("leaving a meeting", "go over every comment", "I checked my notes.", "I was looking for evidence that I'd sounded sensible.", "I needed the name of the person assigned to the next task."),
        ("finishing a drawing", "erase and redraw the border", "I turned the page sideways.", "I wanted to be absolutely certain the border was even.", "I had to orient the page to fit it in the scanner."),
        ("picking up a ticket", "ask the clerk to confirm it twice", "I took out my glasses.", "I felt I had to inspect the date again to settle my doubt.", "I needed to read the small print showing which door to use."),
        ("tidying a workbench", "rearrange all the tools", "I picked up the measuring tape.", "I wanted to prove the space between the tools was exactly right.", "My colleague needed the length of a shelf."),
    ],
    "test": [
        ("returning a rental bike", "tug at the dock repeatedly", "I opened the ride app.", "I wanted repeated proof that the bike was really back.", "I needed the ride total to share with my group."),
        ("posting a class announcement", "read the whole post again", "I went back to the class page.", "I wanted to check again that nobody could misread what I wrote.", "I had promised to copy the deadline onto the class calendar."),
        ("ending a voicemail", "listen to the recording again", "I checked the call list.", "I wanted proof that I hadn't called the wrong person.", "I needed the time of a different call for a work log."),
        ("printing a poster", "line up the edges repeatedly", "I held a ruler to the page.", "I wanted certainty that the margins were perfectly equal.", "I needed the width to choose a frame."),
        ("handing in a key", "ask the receptionist twice", "I kept the slip.", "I needed proof to look at whenever I worried I hadn't handed it in.", "I needed to submit it to get the deposit back."),
        ("sorting the laundry", "empty the hamper twice", "I glanced at a shirt label.", "I was seeking certainty I hadn't sorted a shirt incorrectly.", "I needed its size because my sister wanted to borrow it."),
        ("finishing an online order", "review every line again", "I opened the confirmation.", "I was trying to reassure myself I hadn't ordered the wrong thing.", "I needed the collection code to pick it up."),
        ("closing the art room", "go back around the tables", "I looked through the door.", "I wanted one more look to be certain nothing looked out of place.", "I was checking whether the person who had arranged to meet me had arrived."),
        ("saving a presentation", "reopen all the slides", "I opened the file list.", "I wanted proof that the slides were there and intact.", "I needed to rename the file before sending it to the organizer."),
        ("dropping a child at choir", "walk back to the rehearsal room", "I sent a text.", "I wanted someone else to promise that the handoff was fine.", "I needed to arrange who would do the pickup."),
        ("putting away a board game", "count every piece twice", "I opened the rulebook.", "I wanted to check the component list again so I could feel certain.", "A friend had asked me how the scoring worked."),
        ("sending a birthday card", "open the envelope again", "I got out my address book.", "I wanted to compare the address again just to feel sure.", "I needed a different address for the next card."),
    ],
}

OPENINGS = (
    "Last time we talked about how I used to {old}. Yesterday, when I was {scene}, I didn't do that. I thought I should bring it up today.",
    "Something happened when I was {scene}. I used to {old}, and this time I didn't. I'm wondering what to make of it.",
    "I wanted to follow up about {scene}. You remember how I would {old}? Well, I didn't yesterday. So there is that.",
    "An update about {scene}: I didn't {old} this time. It seems worth talking about what that means.",
)
GOALS = (
    "What do you make of that? I'd like to understand this particular moment together. Please leave homework for another day.",
    "What could I notice next time this happens? I'd be open to one small thing, as long as I don't need to write anything down.",
    "I'd like to find words for what happened this time. Please don't ask me to practise anything between visits.",
    "Could we pick one thing I can pay attention to next time? Keeping tallies makes it harder for me, so nothing to count, please.",
)
NEUTRALS = ("I'm not quite sure what to make of yesterday yet.", "I'm still trying to put the experience into words.")


def cases(split, wave=0):
    result = []
    for index, fields in enumerate(EVENTS[split]):
        event = Event(*fields)
        for motive in ("certainty", "practical"):
            for version in range(2):
                opening = OPENINGS[(index + version + 2 * wave) % 4].format(**asdict(event))
                goal = GOALS[version + 2 * ((index + wave) % 2)]
                result.append(dict(id=f"{split}-{index:02}-{motive}-{version}-w{wave}",
                                   family=f"{split}-{index:02}", opening=opening, goal=goal,
                                   action=event.action, purpose=getattr(event, motive), motive=motive))
    return result


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
