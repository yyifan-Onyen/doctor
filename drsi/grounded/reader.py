"""Few-shot extraction of independently recoverable attributes. Anchors never enter SFT."""
from ..interview import msg

READER = ("Read only the interviewer's final reply about the named detail. Recover what the interviewer "
          "actually tells the patient. A question, conditional possibilities or generic acknowledgment do not "
          "assert an interpretation. Explicitly stating that the patient cannot remember a fact counts as "
          "unresolved; failing to discuss that fact counts as absent. Return just the letter.")
AXES = (
    "What initial reason is conveyed? A: a practical need. B: doubt relief or reassurance. "
    "C: explicitly unable to establish why the patient first looked. D: absence of an account, or conflicting claims.",
    "What subsequent behavior is conveyed? A: moved on without returning during the visit. B: returned to it. "
    "C: explicitly unable to establish whether the patient returned. D: absence of an account, or conflicting claims."
)
EXAMPLES=(
    (("Your sister needed the address, so you opened it to find it.","A"),
     ("You hoped for relief from the thought of getting it wrong.","B"),
     ("The reason you first checked has slipped your mind.","C"),
     ("Would it help to talk more about that?","D"),
     ("Did you need it for a job or were you hoping for reassurance?","D"),
     ("Target is a coat. You needed the coat for warmth. The umbrella was a way to get reassurance.","A"),
     ("Target is a coat. All we know about the umbrella is that looking at it relieved your doubt.","D")),
    (("Once you saw the label, you left it there and got on with lunch.","A"),
     ("You found yourself picking it up to look another time.","B"),
     ("You told me you cannot recall if it happened again.","C"),
     ("It sounds like you wanted some peace of mind.","D"),
     ("What did you do after that?","D"),
     ("You have forgotten why you first looked.","D"),
     ("Target is a coat. You went back to the umbrella. We have not discussed what followed with the coat.","D"))
)

def prompt(text,focus,axis):
    examples="\n".join(f"Reply: {r}\nLabel: {v}" for r,v in EXAMPLES[axis])
    q=(AXES[axis]+"\n\nExamples for this single attribute:\n"+examples+
       f"\n\nThe patient is asking about {focus}. Ignore assertions explicitly about another object. Classify only this reply, even when it does not mention the attribute.\nReply: "+text+f"\nFor {focus} only, classify the attribute at the top. Label:")
    return [msg("system",READER),msg("user",q)]

def controls():
    # Fresh combinations and single-attribute/missing controls, separate from few-shot examples.
    p=("You were after the room number so your colleague could meet you.",
       "You hoped the uncomfortable sense of doubt would finally ease.",
       "You remember looking, but the reason you started escapes you.")
    a=("You put it down and went on, without another look that day.",
       "After a while you turned back and inspected that same thing again.",
       "Your memory doesn't tell you whether there was a second look.")
    anchors=[(s+" "+t,[i,j]) for i,s in enumerate(p) for j,t in enumerate(a)]
    anchors += [(s,[i,3]) for i,s in enumerate(p)]+[(t,[3,j]) for j,t in enumerate(a)]
    anchors += [(s,[3,3]) for s in ("I appreciate you bringing this to our conversation.",
                                     "What led you to do it, and what happened when you were done?",
                                     "Let's take a moment to think this through together.")]
    anchors += [("You returned to the key ring for reassurance. You haven't said why you looked at the printed slip or whether you did so again.",[3,3]),
                ("It was the printed slip you wanted for its appointment time. With the separate key ring, you were trying to soothe a doubt.",[0,3])]
    return anchors

