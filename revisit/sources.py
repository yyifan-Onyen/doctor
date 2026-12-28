"""Create candidate EVENT metadata, never author policy labels."""
import sys,time,json,itertools
from .infer import OUT,decode
DOMAINS = """library bakery farm garden orchestra school university theatre cinema workshop station ferry concert festival market shop hotel restaurant airport trail gallery museum podcast studio park kitchen office warehouse archive campsite factory greenhouse cycling playground college bookstore studio cafe garage repair craft sports volunteering textile language electronics history science art swimming dance train tourism photography sailing picnic fundraising exchange exercise hike interview rehearsal pottery exhibition gardening woodworking editing bookbinding maintenance recycling construction weaving astronomy geography design computer travel delivery cleaning moving mail printing rowing skating walking holiday camping sailing drawing choir theatre""".split()
TASKS = """tour lesson inspection visit practice shift demonstration audition sale event opening cleanup rehearsal contest meeting registration trip handover fair setup presentation competition challenge walk orientation project ceremony renovation celebration booking application installation trial orientation preparation tour induction service""".split()
def topics():
    return list(dict.fromkeys(' '.join(x) for x in itertools.product(DOMAINS,TASKS)))
def requests(b):
    for i,a in enumerate(topics()):
        for j in range(2):
            yield dict(anchor=a,v=j,prompt=f"""Create three distinct everyday situations involving a {a}, or loosely inspired by it. In each the speaker initially looks at two different written or labelled things for two DIFFERENT concrete purposes. Include no names, medical content, danger or private details. Output exactly three plain tab-separated lines like:
a craft fair\tthe stall map\tfind the leather worker\tthe product tag\tget the care instructions
Each line has five short fields: context starting with a/an, first item starting with the, its plausible purpose (bare infinitive verb phrase), second item starting with the, its distinct purpose (bare infinitive). No numbering, quotes or headings. Be specific. Use fresh objects.""")
if __name__=='__main__':
    b=int(sys.argv[1])
    data=list(requests(b))
    with (OUT/f'events-{b}.jsonl').open('x') as f:
        for n in range(0,len(data),384):
            rows=data[n:n+384]
            values=decode(b,[r['prompt'] for r in rows],('event',n,b),.95,208)
            for r,o in zip(rows,values): print(json.dumps(r|o),file=f)
            f.flush()
            print(time.time(), n+len(rows))
