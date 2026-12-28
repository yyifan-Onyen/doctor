"""One-step policy interface for the unmodified TRL trainer.

An environment step consumes one logit vector per prefix. Both the scalar
critic and the KL reference read a frozen Qwen state at the decision. The
policy evaluates equal prefixes once within each forward with dropout off.
The values, targets, gradients, clipping and optimizer belong to TRL.

This interface has a single action. It cannot score multi-token completions.
The input table contains unlabelled token sequences only.
"""
import torch
from torch import nn
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM, Qwen3Model, Qwen3PreTrainedModel


class DecisionEncoder(Qwen3Model):
    @torch.no_grad()
    def index(self, prompts, alphabet, pad):
        """Index fixed features before adding any adapter."""
        assert self.config.attention_dropout == 0.
        self.actions = frozenset(alphabet)
        assert self.actions and pad not in self.actions
        assert all(p and p[-1] not in self.actions and pad not in p for p in prompts)
        self.prefixes = {tuple(p): i for i, p in enumerate(prompts)}
        assert len(self.prefixes) == len(prompts)
        self.pad = pad
        self.cached = {}
        self.lookups = 0

    @torch.no_grad()
    def frozen(self, ids, mask, first, refs):
        # bfloat16 can be sensitive to the left padding width. Retain
        # precisely the context length seen by the ungrouped evaluator.
        assert getattr(self.layers[0].self_attn.q_proj, "disable_adapters", True)
        n = ids.shape[1]-1
        keys = [(x, n) for x in refs.tolist()]
        missing = [i for i,key in enumerate(keys) if key not in self.cached]
        if missing:
            keep = first[missing]
            h = self.read(ids[keep, :n].contiguous(), mask[keep, :n].contiguous().bool())
            for i, j in enumerate(missing):
                self.cached[keys[j]] = h[i].clone()
        self.lookups += len(keys)
        return torch.stack([self.cached[key] for key in keys])

    def read(self, ids, mask):
        positions = mask.long().cumsum(-1) - mask.long()
        out = super().forward(input_ids=ids, attention_mask=mask, position_ids=positions,
                              output_hidden_states=False, use_cache=False, return_dict=True)
        return out.last_hidden_state[:, -1]

    def rows(self, ids, mask):
        # Both the generator and TRL use left padding. TRL replaces the
        # padded token by zero before calling the policy and the critic.
        assert ids.ndim == mask.ndim == 2 and ids.shape == mask.shape
        toks = ids.masked_fill(~mask.bool(), -1).tolist()
        has_reply = toks[0][-1] in self.actions
        positions = {}
        first, refs, expand = [], [], []
        for i, row in enumerate(toks):
            assert (row[-1] in self.actions) == has_reply
            end = len(row) - int(has_reply)
            j = 0
            while row[j] == -1:
                j += 1
            prefix = tuple(row[j:end])
            key = self.prefixes[prefix]  # also rejects internal padding or an unknown prefix
            if key not in positions:
                positions[key] = len(first)
                first.append(i)
                refs.append(key)
            expand.append(positions[key])
        return (has_reply, *(torch.tensor(x, dtype=torch.long, device=ids.device)
                             for x in (first, refs, expand)))

    def forward(self, input_ids, attention_mask, **kwargs):
        # This entry point is used solely by the frozen value feature extractor.
        has_reply, first, refs, expand = self.rows(input_ids, attention_mask)
        assert has_reply and not torch.is_grad_enabled()
        h = self.frozen(input_ids, attention_mask, first, refs).index_select(0, expand).unsqueeze(1)
        return BaseModelOutputWithPast(last_hidden_state=h.expand(-1, input_ids.shape[1], -1))


class DecisionPolicy(Qwen3ForCausalLM):
    def __init__(self, config):
        Qwen3PreTrainedModel.__init__(self, config)
        self.model = DecisionEncoder(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        assert inputs_embeds is None and labels is None
        assert past_key_values is None or past_key_values.get_seq_length() == 0
        reply, first, refs, back = self.model.rows(input_ids, attention_mask)
        is_ref = getattr(self.model.layers[0].self_attn.q_proj, "disable_adapters", False)
        if is_ref:
            assert reply and not torch.is_grad_enabled()
            state = self.model.frozen(input_ids, attention_mask, first, refs)
        else:
            length = input_ids.shape[1]-int(reply)
            state = self.model.read(input_ids.index_select(0, first)[:, :length].contiguous(),
                                    attention_mask.index_select(0, first)[:, :length].contiguous().bool())
        # The masked vocabulary hook is attached to lm_head in ppo_blocks.
        # Repeat after scoring. Every draw retains its own sample and reward.
        score = self.lm_head(state).index_select(0, back)
        if torch.is_grad_enabled():
            score = score.float()
        # TRL reads only [:, prefix_length - 1 : -1] for a one-token reply.
        # Generation reads the final prefix position at an empty cache.
        n = input_ids.shape[1] if reply else 1
        return CausalLMOutputWithPast(logits=score[:, None].expand(-1, n, -1))
