"""Counterbalance the order of the repeat and the foil within each meaning."""
import os
import sys
from .author2 import Writer,key
from .voices import STYLES
from .corroborate import run

# Factual referent red. Include a different lexical family in the held-out author.
# We seek both orders for every meaning. Order is checked again after generation.
FIRST = [
 ("The blue one I checked only once. I looked at the red one twice.",
  "There was just one glance at blue from me. The second look was at red."),
 ("My colleague went back to the blue one. I went back to the red one.",
  "It was my colleague who took a second look at blue, whereas I took another look at red."),
 ("I looked at the red one a second time. I did plan to revisit the blue one but never did.",
  "It was red that I came back to. Going back for blue was an idea that never materialized."),
 ("I did go back to the red one. My earlier claim that I went back to the blue one was wrong.",
  "The one I rechecked was red. I'm withdrawing what I said about it being blue."),
 ("Ignore the note that says I revisited the blue one. The note that I went back to the red one is right.",
  "My note about taking a second look at blue is wrong. Trust the note that says I rechecked red."),
 ("I only imagined going back to the blue one later. The actual return was to the red one earlier.",
  "That later second look at blue was just in my imagination. I really had gone back to red earlier."),
 ("We took another look at different items. My companion revisited the blue one, I revisited the red one.",
  "My companion had a second look at blue. The one I looked at again was red."),
 ("I personally rechecked the red one, though you thought I rechecked the blue one.",
  "I came back to red. You had the impression I went back to blue.")
]


def make(speaker,n):
    for j in range(n):
        kind=j%8
        tone=STYLES[(j//8)%len(STYLES)]
        cue=FIRST[kind][int(speaker=='oss')]
        c,d=('red','blue') if cue.index('red')<cue.index('blue') else ('blue','red')
        demand=['Use two clauses.', 'Use two short sentences.', 'Allow a conversational pause.', 'Use ordinary spoken English.', 'Keep any aside brief.', 'Avoid introductory words.', 'Try a different sentence structure.', 'Let it sound spontaneous.'][(j//128)%8]
        yield dict(uid=j,kind=kind,seed=key('counterorder',speaker,j),prompt=f"""I want to say the following in a {tone} voice:
"{cue}"
Rewrite my account in my own first-person voice. Preserve each fact and the order of the two colour mentions. Use the word {c} once, before the word {d}, also used once. They refer to the marks on two things I looked at. Keep both items unnamed. {demand} Output the rewritten account only in 15 to 40 words without quotes.""")


SECOND = (
    "I took two looks at red. Blue only got one glance from me.",
    "Red was my second look, while the one my colleague came back to was blue.",
    "Going back for blue was only a plan I dropped. Red was the one I did look at again.",
    "I take back what I told you about a second look at blue. I revisited red.",
    "Trust the note about my second look at red. My note about revisiting blue was mistaken.",
    "That earlier return to red really happened. My later trip back to blue was imagined.",
    "I went back for another look at red and my companion had another look at blue.",
    "You seem to think I had a second look at blue, but the one I rechecked was red.")


def other(n):
    for j in range(n):
        k=j%8
        cue=SECOND[k]
        style=['matter-of-fact', 'friendly','reflective','informal','quietly certain','a little rushed','reassuring','slightly hesitant'][j//8%8]
        cue2=['two independent sentences', 'a short conversational pause', 'a little emphasis on the correction', 'a brief aside', 'one connected sentence', 'clear contrast', 'ordinary vocabulary', 'natural breaks'][j//64%8]
        yield dict(uid=j,kind=k,seed=key('forward',j),prompt=f"""Rewrite the following as my reply in a spoken interview. Preserve exactly what I did and what I did not do, and who did what. Each colour is a label in my notes. Mention each once, in the order given. Sound {style} and use {cue2}. Keep both things unnamed and add no reasons for looking at them. Write 14 to 40 words of my answer without quotation marks or introductions.
{cue}""")


SUPPORT = (
    "I had a second look at red. The one labelled blue only got one glance from me.",
    "I personally took another look at red. My colleague went back to blue.",
    "I had planned to have another look at blue. In the end I just went back to red.",
    "I said I had a second look at blue. I was mistaken, I actually went back to red.",
    "The reliable note says I rechecked red. The other note about rechecking blue is mistaken.",
    "I went back to red earlier. Later I only imagined having another look at blue.",
    "I had another look at red while my companion went back to blue.",
    "You thought I went back for blue. The one I rechecked was red.")


def additions(n):
    for j in range(n):
        k=[0,1,2,3,4,5,6,7,2,3,4,4][j%12]
        tone=STYLES[j//12%len(STYLES)]
        constraint=['plain language', 'emphasis on what really happened', 'no repetition', 'no introductory words', 'a short aside', 'two concise sentences', 'a change of rhythm'][j//192%7]
        yield dict(uid=j,kind=k,seed=key('augment',j),prompt=f"""Give a natural paraphrase of this interview answer:
"{SUPPORT[k]}"
Keep my meaning exactly. Use {constraint} in a {tone} style. I refer to two objects by their colours, each just ONCE and in my original order. Only one got a second look from me. Keep the objects unnamed. Avoid thanking the interviewer or stating a purpose. Use 14 to 36 words. Give my answer only, no quotes or comments.""")


def main():
    author=sys.argv[1]
    models={'oss':'gpt-oss-20b-6cee5e81','14':'Qwen3-14B-40c06982','32':'Qwen3-32B-9216db57'}
    engine=Writer(os.environ['R']+'/models/'+models[author],int(os.environ['CUDA_VISIBLE_DEVICES']))
    for action in sys.argv[2:]:
        if action=='author':
            engine.write('rev'+author+'-clauses',list(make(author,24576 if author=='14' else 12288)),90,.96)
            if author=='14':
                engine.write('aux14-clauses',list(additions(16384)),90,.96)
            if author=='oss':
                engine.write('forward-clauses',list(other(12288)),90,.96)
        else:
            speaker,style=action.split(':')
            run(engine,author,'rev'+speaker+'-clauses',int(style))
            if speaker=='14':
                run(engine,author,'aux14-clauses',int(style))
            if speaker=='oss':
                run(engine,author,'forward-clauses',int(style))

if __name__=='__main__':main()
