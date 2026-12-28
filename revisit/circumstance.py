"""Additional situation families for author- and phrase-disjoint phases."""
import os
import random
import re
import sys
from .author2 import Writer,key
from .voices import STYLES
from .review import source
from .assembly import PALETTE,SENSITIVE,normal


VIEW={
'14':[
 ('I had a backpack on','my backpack was off','wearing my backpack','without my backpack on'),
 ('I was on the phone','I had hung up','on a call','off the phone'),
 ('I had earphones in','I had taken my earphones out','wearing earphones','without earphones'),
 ('I was alone','my sister was with me','alone','with my sister'),
 ('I was walking','I was standing still','on the move','standing still'),
 ('I had the key in my hand','I had put the key away','holding the key','after putting the key away'),
 ('I was holding a drink','I had put my drink down','with a drink in my hand','after setting my drink down'),
 ('I was sitting in a chair','I had stood up','in the chair','standing up'),
 ('I was wearing gloves','my hands were bare','wearing gloves','without gloves'),
 ('I was waiting for a call','the call was over','waiting for the call','after the call ended'),
 ('I was laughing','I had stopped laughing','laughing','after I stopped laughing'),
 ('I was still in line','I had left the line','still in the queue','out of the queue'),
],
'oss':[
 ('I had my scarf on','I had taken my scarf off','wearing a scarf','without the scarf'),
 ('my friend was talking','my friend was silent','as my friend spoke','in silence'),
 ('I had my bag in hand','my bag was on the ground','holding the bag','with my bag on the ground'),
 ('my phone was ringing','my phone was silent','as the phone rang','with the phone silent'),
 ('I was holding my phone','my phone was in my pocket','holding the phone','with the phone in my pocket'),
 ('I was wearing a watch','I had taken off my watch','wearing a watch','without the watch'),
 ('I had my coat on','I had taken off my coat','wearing my coat','without my coat'),
 ('I was with my brother','my brother was not there','with my brother','without my brother'),
 ('I was humming','I was silent','while humming','in silence'),
 ('I had the camera round my neck','the camera was packed away','with the camera around my neck','after putting away the camera'),
 ('I had a folder in my hand','my hand was empty','holding the folder','empty-handed'),
 ('I was chatting with a friend','my friend had left','talking with my friend','after my friend left'),
]}
RECORD={
'14':[
 ('made a check mark','drew a question mark','checked off','gave a question mark'),
 ('made a quick drawing','wrote a sentence','drew','described in words'),
 ('put it in a file','made a paper note','filed','put on paper'),
 ('pinned up a note','put the note in my pocket','pinned up a note about','had a note about in my pocket'),
 ('used my pen','used my pencil','marked in pen','marked in pencil'),
 ('jotted it on a card','wrote on my palm','put on a card','wrote on my hand'),
 ('wrote it on a receipt','noted it on a napkin','put on the receipt','jotted on the napkin'),
 ('drew a small arrow','used a dot','marked with an arrow','marked with a dot'),
 ('marked the left page','used the right page','put on the left page','put on the right page'),
 ('drew a triangle','drew a square','marked with a triangle','marked with a square'),
 ('put it in the first column','put it in the last column','listed in the first column','entered in the last column'),
 ('put a tick beside it','crossed it out','ticked','crossed out'),
],
'oss':[
 ('drew a small heart','drew a small cross','marked with a heart','put a cross next to'),
 ('wrote myself a card','sent myself a message','noted on a card','sent myself a message about'),
 ('saved a photo','made a short video','photographed','recorded on video'),
 ('wrote in block letters','wrote in cursive','put in block letters','put in cursive'),
 ('underlined it once','underlined it twice','underlined once','underlined twice'),
 ('spoke into a recorder','made a pencil sketch','dictated a note about','made a sketch of'),
 ('sent a text','wrote an email','sent a text about','emailed about'),
 ('used a brush','used a marker','marked with a brush','marked with a marker'),
 ('wrote on the first page','wrote on the final page','listed on the first page','listed on the last page'),
 ('wrote a short description','made a diagram','described in words','made a diagram of'),
 ('marked a plus sign','used a minus sign','gave a plus sign','gave a minus sign'),
 ('wrote it on a sticky note','wrote it on my calendar','put on the sticky note','put on my calendar'),
]}


def sentences(author):
    n=48
    for kind in (10,11):
        for s,z in enumerate((VIEW if kind==10 else RECORD)[author]):
            for choice in range(2):
                for rep in range(n):
                    stamp=key('newrole',author,kind,s,choice,rep)
                    facts=z[:2][::1-2*choice]
                    if kind==10:
                        parts=[f'When I first looked at {m}, {v}.' for m,v in zip(('red','blue'),facts)]
                        target=f'I went back to the one I initially saw {z[choice+2]}.'
                    else:
                        parts=[f'For {m} I {v}.' for m,v in zip(('red','blue'),facts)]
                        target=f'I took a second look at the one I {z[choice+2]}.'
                    for order in (0,1):
                        a,b=('red','blue')[::1-2*order]
                        cues=parts[::1-2*order]
                        original=' '.join((cues+[target]) if (rep+order)%2==0 else ([target]+cues))
                        tone=STYLES[(rep+order*3)%len(STYLES)]
                        yield dict(latent=stamp,kind=kind,family=s,choice=choice,order=order,
                            source=original,seed=key('more',stamp,order),prompt=f"""Paraphrase this as brief {tone} first-person speech during an interview:
"{original}"
Keep all three facts. Use the words {a} then {b} exactly once each, with the same associations as above. Retain the wording that identifies which one I looked at again indirectly. Say nothing about why I looked or what the objects are. Answer with just my words in 20 to 44 words.""")


def supplementary(author):
    for r in source('scene'+author):
        t=r['text'].strip().strip('“”"').strip()
        if not 14<=len(t.split())<=48 or r['finish']!='stop' or SENSITIVE.search(t):continue
        if (set(normal(t).split())&PALETTE)-{'red','blue'}:continue
        if not re.fullmatch(r"[\w .,'’?!:;—\-–]+",t):continue
        if re.findall(r'\b(red|blue)\b',t.lower())!=['red','blue'][::1-2*r['order']]:continue
        if not re.search(r'\b(?:back|again|return\w*|re-?visit\w*|re-?check\w*|another look|second look)\b',t,re.I):continue
        yield dict(id=r['seed'],latent=r['latent'],choice=r['choice'],first=('red','blue')[r['order']],
                   source=r['source'],text=t,writer=author,part='scene'+author,family=r['family']+12,kind=r['kind'])


def clarify(author,style):
    for d in supplementary(author):
        t=d['text']
        rev=key('newread',d['id'],style)%2
        if rev:t=re.sub(r'\b(red|blue)\b',lambda m:'red' if m[0].lower()=='blue' else 'blue',t,flags=re.I)
        guide=('A speaker took a second look at one of two marked objects. Read the quote to identify which one.',
               'Look at the two details and the final choice. Which labelled object got a personal return visit?')[style]
        yield dict(id=d['id'],reverse=rev,seed=key('circumstance',style,d['id']),prompt=f"""{guide}
"{t}"
If the account is implausible, internally inconsistent or ambiguous, reject it. Give one short sentence of evidence. End on a separate line with RED, BLUE or REJECT.""")


if __name__=='__main__':
    m,who=sys.argv[1:]
    path={'14':'Qwen3-14B-40c06982','32':'Qwen3-32B-9216db57','oss':'gpt-oss-20b-6cee5e81'}[m]
    engine=Writer(os.environ['R']+'/models/'+path,int(os.environ['CUDA_VISIBLE_DEVICES']))
    if m==who:engine.write('scene'+who,list(sentences(who)),99,.92)
    else:engine.write('judge'+m+'-scene'+who,list(clarify(who,int(m!='32'))),91,0)
