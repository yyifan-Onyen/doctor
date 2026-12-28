"""ACE with the authors' reflector, curator, reducer and playbook updates.

The inference shim batches independent local calls. It has no transport,
credentials or retry mechanism. We pass graded actions in place of the traces
of a tool-using solver, and one bit of environmental feedback.
"""
import random
from types import SimpleNamespace
from .infer import key
from .baselines import fmt
from .policy import GOAL


class Request(BaseException):
    """Transport a request out of the vendor's API retry handler."""


class LocalBatch:
    def __init__(self,t):
        self.trial=t
        self.response=None
        self.chat=SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self,**kwargs):
        p=fmt(kwargs['messages'])
        if self.response is None:raise Request(p)
        question,reply=self.response
        assert question==p
        self.response=None
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply['text']))],
            usage=SimpleNamespace(prompt_tokens=reply['input'],completion_tokens=reply['output']))

    def apply(self,role,method,records,cap):
        if not records:return []
        captures=[]
        for kwargs in records:
            try:method(**kwargs)
            except Request as r:captures.append(r.args[0])
        assert len(records)==len(captures)
        replies=self.trial.infer(captures.copy(),role,None,cap,0.)
        answers=[]
        for p,z,kwargs in zip(captures,replies,records,strict=True):
            self.response=(p,z)
            answers.append(method(**kwargs))
            assert self.response is None
        return answers


def clip(trial,playbook,text):
    note=playbook+'\nPrior reflection:\n'+text
    if not trial.safe(note):
        budget=1020-trial.count(playbook)
        excerpt=trial.engine.tok.decode(trial.engine.tok.encode(text,add_special_tokens=False)[:max(budget,0)])
        note=playbook+'\nPrior reflection:\n'+excerpt
        if not trial.safe(note):return playbook
    return note


def ace_run(t,rounds=24):
    from hrsi.baselines.ace_row import _ace
    A=_ace()
    client=LocalBatch(t)
    reflector=A.Reflector(client,'local','reflector')
    curator=A.Curator(client,'local','curator')
    book=A.empty_playbook
    next_id=1
    total=rounds*64
    schedule=t.order(total)
    history=[dict(note='',score=t.score(''))]
    for rnd in range(rounds):
        end=(rnd+1)*64
        idx=schedule[end-64:end]
        results=t.judge('fit',idx,book)
        badge=[z['id'] for line in book.split('\n') if (z:=A.pu.parse_playbook_line(line))]
        bullets=A.pu.extract_playbook_bullets(book,badge)
        inputs=[]
        failed=[]
        for i,replies in zip(idx,results,strict=True):
            if replies[0]['hit']:continue
            failed.append(i)
            turn=t.turns['fit'][i]
            action=replies[0]['choice']+'. '+replies[0]['text']
            inputs.append(dict(question=GOAL+'\n'+turn.dialog()+'\n'+turn.menu(),
                reasoning_trace=action,predicted_answer=action,ground_truth=None,
                environment_feedback='The selected decision was incorrect.',
                bullets_used=bullets,use_ground_truth=False,call_id=f'trial{t.seed}_{end}_{i}'))
        if not failed:break
        notes=client.apply('reflector',reflector.reflect,inputs,360)
        tags=[a for text,signals,meta in notes for a in (signals or [])]
        hints=[clip(t,book,text) for text,signals,meta in notes]
        revision=t.judge('fit',failed,hints)
        if tags:
            updated=A.pu.update_bullet_counts(book,tags)
            if t.safe(updated):book=updated
        common=dict(current_playbook=book,current_step=end,total_samples=total,
                    token_budget=1000,playbook_stats=A.pu.get_playbook_stats(book))
        # Two random groupings; assign each failed example to two groups.
        order=list(range(len(failed)))*2
        random.Random(key('ace',t.seed,rnd)).shuffle(order)
        groups=[order[j:j+8] for j in range(0,len(order),8)]
        plans=[]
        for j,batch in enumerate(groups):
            summaries='\n---\n'.join(notes[h][0] for h in batch)
            contexts='\n---\n'.join(inputs[h]['question'] for h in batch)
            plans.append(dict(**common,question_context=contexts,recent_reflection=summaries,
                       use_ground_truth=False,call_id=f'propose_{end}_{j}'))
        outputs=client.apply('proposals',curator.propose_operations,plans,560)
        operations=[dict(group_id=j,sample_numbers=[failed[k] for k in grp],operations=ops)
                    for j,(grp,(ops,meta)) in enumerate(zip(groups,outputs,strict=True)) if ops]
        selected=[]
        if operations:
            (selected,_),=client.apply('aggregate',curator.aggregate_operations,
                [dict(**common,operation_groups=operations,call_id=f'reduce_{end}')],840)
        m=0
        for k in range(len(selected or []),0,-1):
            mapped,idx_after=A.pu.apply_curator_operations(book,selected[:k],next_id)
            if t.safe(mapped):
                book,next_id,m=mapped,idx_after,k
                break
        history.append(dict(note=book,score=t.score(book),failed=len(failed),tags=len(tags),
            regenerated_correct=sum(d[0]['hit'] for d in revision),proposals=sum(len(v['operations']) for v in operations),
            added=m))
    pos=max(range(len(history)),key=lambda i:history[i]['score'])
    return dict(note=history[pos]['note'],index=pos,screen=history[pos]['score'],records=history)
