"""Natural-language rendering of certified semantic contrasts for public keys."""
from .voices import EVENTS,STYLES
from .infer import key
def clauses(seedset,count=16384):
    for i in range(count):
        k=i%8
        style=STYLES[(i//8)%16]
        w=['a subtle pause','a mild hesitation','a brief introductory remark','no filler','a conversational aside','a natural break','no introductory phrase','a small change in sentence length'][(i//128)%8]
        templates=[
        "I checked the red one twice and the blue one only once.",
        "I went back to the red one, while my colleague went back to the blue one.",
        "I had intended to go back to the blue one, but I only returned to the red one.",
        "I was wrong when I said I went back to the blue one. It was the red one.",
        "The note that I returned to the red one is accurate. Ignore the note that says blue.",
        "I really did return to the red one earlier. I merely imagined going back to the blue one later.",
        "We took a second look at different things. I revisited the red one and my companion revisited the blue one.",
        "You thought I rechecked the blue one, but I actually rechecked the red one."
        ]
        yield dict(uid=i,kind=k,seed=key('clause',seedset,i),prompt=f"""Paraphrase this personal recollection faithfully, as spoken in an interview:
"{templates[k]}"
Use a {style} tone with {w}. Keep the speaker in first person. Keep both facts. The word red must appear ONCE and the word blue must appear ONCE. No other colours, no objects named and no reasons. Reply with just the rewritten utterance in 14 to 38 words. No quotes or explanation.""")
