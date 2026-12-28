"""Additional natural evidence clauses. Template slots carry no item names.

The optional held-out challenge has an independently generated speaking style.
Labels are by construction. Two separate reader passes are required before
any model is scored and neither pass uses the policy that will be evaluated.
"""
from .author2 import Writer,OUT,key
import os,json
STYLES=['subdued','conversational','slightly distracted','reflective','brief and literal','informal','embarrassed','hurried','tentative before becoming certain','chatty','self-correcting','dryly humorous','careful with exact wording','plainspoken','a little irritated at a misunderstanding','grateful for help untangling the events']
EVENTS=[
    'I went back for a second look at the one marked red, while the blue one only got a single look from me.',
    'Someone else revisited blue, while what I personally went back to was red. Make the roles clear.',
    'I considered checking blue again, but that never actually happened. I returned to red instead.',
    'My earlier claim that I revisited blue was a mistake. It was red that I revisited. Explicitly correct the earlier claim.',
    'I wrote down two accounts of my repeat visit. Only the one saying red is accurate. The one saying blue should be disregarded.',
    'My earlier recollection that I went back to red is reliable. I only imagined going back to blue later.',
    'A companion and I separately rechecked different items. I got red and they got blue.',
    'Contrary to what the listener thought about blue, the only repeat look I took was at red.'
]
def phrases(seedset,size):
    for i in range(size):
        scenario=i%8
        register=STYLES[(i//8)%len(STYLES)]
        order='before' if (i//128)%2 else 'after'
        yield dict(uid=i,kind=scenario,seed=key('voices',seedset,i),prompt=f"""Write a very short first-person memory in two different phrasings for a fictional interview. The speaker initially looked once at each of two objects. They refer to them by the colours red and blue, but never name the objects. Only one object got a second look from the speaker. The final fact is: {EVENTS[scenario]}
Both versions must be {register} and clear even spoken alone. Use exactly one occurrence of the word red and one of blue per version. The word red should come {order} blue in the first version and in the opposite order in the second. Use ordinary complete sentences, different syntax and different vocabulary. Do not give reasons for looking. No commentary. Respond with ONLY a JSON list of two strings, each under 50 words.""")
def main():
    g=int(os.environ['CUDA_VISIBLE_DEVICES'])
    model=os.environ['R']+('/models/gpt-oss-20b-6cee5e81' if g==4 else '/models/Qwen3-14B-40c06982')
    engine=Writer(model,g)
    engine.write('voices-'+str(g),list(phrases(g,8192)),164,.95)
    from .rephrase import clauses
    engine.write('q14-clauses',list(clauses(14)),86,.9)
    from .settings import prompts
    engine.write('q14-events',list(prompts()),125,.95)
if __name__=='__main__':main()
