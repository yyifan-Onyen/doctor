"""Supplement sparse cells before checking any interviewing policy."""
import os
import sys
from .author2 import Writer,key
from .corroborate import run
from .voices import STYLES
from .clocks import clocks, readings

FIRST=(
    ("I remember one glance at blue. Red is the one that got two looks from me.",
     "I only saw blue a single time. Red was the one that I looked at twice.",
     "I didn't look at blue again. Red was the one I checked a second time."),
    ("My colleague took another look at blue. I took a second look at red.",
     "It was my colleague who revisited blue, and as for me I revisited red.",
     "My colleague was the one who rechecked blue. My own return visit was to red."),
    ("I revisited red. That earlier story of mine about rechecking blue wasn't true.",
     "It was red I looked at again. I was mistaken before, telling you it was blue.",
     "I actually checked red again. I was mistaken when I told you about going back to blue."),
    ("I imagined a later visit back to blue. The earlier one back to red really did happen.",
     "My memory of taking another look at blue later was only a daydream. I really did revisit red earlier.",
     "I imagined taking a second look at blue later on. The second look I actually took earlier was at red."))
SECOND=(
    ("When I counted, blue had just one look from me. I gave red two looks.",
     "I gave blue only a single glance, while red got two separate looks."),
    ("Blue was what my colleague came back for. Red was what I personally came back for.",
     "My colleague made a second visit to blue. My own second look was at red."),
    ("It was red I went back for. I had it wrong when I mentioned rechecking blue.",
     "Red was the one I went back to. I take back what I said about blue."),
    ("A later second look at blue only happened in my mind. I went back to red earlier for real.",
     "I just pictured myself revisiting blue later. I know I went back to red earlier for a fact."))
OTHER=(
    ("I remember taking a second look at red, but blue got only one glance.",
     "I looked at red twice. There was just one look at blue."),
    ("I took a second look at red, and my colleague looked at blue again.",
     "The one I went back to was red. The one my colleague revisited was blue."),
    ("I made a mistake saying I had checked blue a second time. It was red.",
     "I said it was blue I revisited. I was wrong, the second look was at red."),
    ("I really checked red again earlier. The second look at blue later was just my imagination.",
     "I know I returned to red earlier. It only felt like I went back to blue later, I imagined it."))


def prompts(author,direction,count):
    arr=OTHER if direction=='primary' else (FIRST if author=='32' else SECOND)
    for k in range(count):
        group=([3,0,3,1,3,2,1,3,2,0,3,1] if author=='32' else [0,1,2,3])[k%(12 if author=='32' else 4)]
        i=key('selection',k,author,direction)
        s=arr[group][i%len(arr[group])]
        tone=STYLES[(i//16)%len(STYLES)]
        action=['Use fresh turns of phrase.', 'Include a brief natural hesitation.', 'Use contrasting clauses.', 'A brief personal aside is fine.', 'Prefer everyday speech.', 'Be concise.', 'Use a conversational rhythm.', 'Keep the two events distinct.'][i%8]
        yield dict(uid=k,kind=[0,1,3,5][group],seed=i,prompt=f"""Rephrase the two facts in this short spoken account:
"{s}"
Use a {tone} tone in the first person. The colours refer to two objects I saw, one of them twice. Keep both colour words in their original order and say each only once. Be clear about which thing I personally looked at twice. Preserve every other detail including time and any explicit correction. {action} Do not name the objects or add a motive. Give just the answer without quotes in 15 to 35 words.""")


def main():
    author=sys.argv[1]
    models={'32':'Qwen3-32B-9216db57','14':'Qwen3-14B-40c06982','oss':'gpt-oss-20b-6cee5e81'}
    g=int(os.environ['CUDA_VISIBLE_DEVICES'])
    engine=Writer(os.environ['R']+'/models/'+models[author],g)
    for arg in sys.argv[2:]:
        if arg=='write':
            engine.write('clock'+author,list(clocks(author)),91,.8)
            engine.write('reverse'+author+'-clauses',list(prompts(author,'reverse',10240)),82,.95)
            if author=='oss':engine.write('primaryoss-clauses',list(prompts('oss','primary',6144)),82,.97)
        else:
            who,style=arg.split(':')
            engine.write('judge'+author+'-clock'+who,list(readings(who,int(style))),84,0)
            run(engine,author,'reverse'+who+'-clauses',int(style))
            if who=='oss':run(engine,author,'primaryoss-clauses',int(style))


if __name__=='__main__':main()
