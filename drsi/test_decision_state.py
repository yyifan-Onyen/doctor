"""Parity checks for the one-action adapter on a tiny CPU transformer."""
import json
import os
from pathlib import Path
import sys

import torch
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, set_seed
from tokenizers import Tokenizer, models

from .decision_state import DecisionPolicy
from .ppo_callbacks import digest
from .ppo_blocks import execute


def fixture():
    cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                      pad_token_id=0, bos_token_id=2, eos_token_id=1, tie_word_embeddings=True)
    plain = Qwen3ForCausalLM(cfg)
    model = DecisionPolicy(cfg)
    model.load_state_dict(plain.state_dict())
    prompts = [[3, 5, 8+i]+[22]*(i%3)+[42] for i in range(8)]
    letters = [5,6,7,8]
    model.model.index(prompts, letters, 0)
    return plain, model, prompts, letters


def parity():
    """Different actions, permutations and duplicate histories, with left padding."""
    p, m, prompts, letters = fixture()
    arr = [prompts[i] for i in [6,3,2,4,4,6,4,0,1,0]]
    n = max(map(len, arr))
    inputs = torch.tensor([[0]*(n-len(z))+z+[letters[j%4]] for j,z in enumerate(arr)])
    mask = inputs.ne(0)
    pos = mask.long().cumsum(1)-mask.long()
    ref = p(inputs, attention_mask=mask, position_ids=pos, output_hidden_states=True)
    test = m(inputs, attention_mask=mask)
    with torch.no_grad():
        values = m.model(inputs, mask).last_hidden_state[:, -2]
        logits = m(inputs[:, :-1], attention_mask=mask[:, :-1]).logits[:, -1]
    torch.testing.assert_close(ref.hidden_states[-1][:, -2], values)
    torch.testing.assert_close(ref.logits[:, -2], logits)
    for model in (ref, test):
        model.logits[:, -2, letters].backward(torch.arange(40).view(10,4).float()/10.)
    worst = 0.
    for (k,a),(v,b) in zip(p.named_parameters(),m.named_parameters(),strict=True):
        assert k == v
        torch.testing.assert_close(a.grad,b.grad,atol=2.e-5,rtol=1.e-5)
        worst = max(worst,(a.grad-b.grad).abs().max().item())
    print('All gradients verified',worst)


def official(path, previous=None):
    src = Path(os.environ['DRSI_ROOT'])/'downloads'/'rev27'/'ppo-v1.9.0'
    _, model, tokens, letters = fixture()
    tk = Tokenizer(models.WordLevel(vocab={f'w{i}':i for i in range(64)},unk_token='w63'))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk,pad_token='w0',eos_token='w1',unk_token='w63')
    opts = dict(cpu=True,steps=3,trial=27,micro=2,forward=4,batch=8,lr=.002,stride=2,length=1)

    def score(i,ids):
        return int((ids[0]%2)==(i%2)),ids
    return execute(src=src,logs=path,output=path,options=opts,
                   indices=[0,0,1,1,3,3,3,4]*3,tokens=tokens,
                   judge=score, model=model,tokenizer=tok,previous=previous,allowed=letters)


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    set_seed(27)
    parity()
    set_seed(27)
    base = Path(os.environ['OUT'])/sys.argv[1]
    if sys.argv[2]=='full':
        print(official(base/'full')['policy'])
    else:
        metric = official(base/'resume',base/'full'/'checkpoint-2')
        assert metric['policy']==json.loads((base/'full'/'done.json').read_text())['policy']
        assert digest(base/'full'/'draw-002.json')==digest(base/'resume'/'draw-002.json')
        print('Bitwise replay verified for policy, scalar head and final draws')
