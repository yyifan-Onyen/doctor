"""Independent synthetic speaker and event material, with no evaluated model."""
from .author2 import Writer,key,OUT
from .rephrase import clauses
from .sources import topics
import os
def ordinary():
    for i,c in enumerate(topics()):
        yield dict(anchor=c,seed=key('practical',i),prompt=f"""Invent a realistic, mundane situation related to {c}. A person looks at two different physical labels, notices or small documents. They read each one to learn one short and specific piece of information. Use plausible objects and different goals. Make the setting distinct. Return one line with five short strings in a JSON list. They must fit these sentences: 'I was at [setting]. I looked at [object one] to [reason one]. I looked at [object two] to [reason two].' Use the article 'the' at the beginning of each object name. Start each reason with a base verb. Do not include the brackets or repeat the words 'I was at'. No exposition.""")
if __name__=='__main__':
    g=int(os.environ['CUDA_VISIBLE_DEVICES'])
    a=Writer(os.environ['R']+'/models/gpt-oss-20b-6cee5e81',g)
    a.write('oss-clauses',list(clauses(20,32768)),88,.98)
    a.write('places',list(ordinary()),128,.91)
