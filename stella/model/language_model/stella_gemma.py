# This code is adopted from https://github.com/haotian-liu/llava/
#    Copyright 2023 Haotian Liu 

#    
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.



import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss
from typing import List, Optional, Tuple, Union, Sequence

from transformers import AutoConfig, AutoModelForCausalLM, \
                        GemmaModel,GemmaForCausalLM,GemmaConfig

from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.generation.utils import GenerateOutput

from ..stella_arch import StellaMetaModel, StellaMetaForCausalLM


class StellaGemmaConfig(GemmaConfig):
    model_type = "stella_gemma"

class StellaGemmaModel(StellaMetaModel, GemmaModel):
    config_class = StellaGemmaConfig
    def __init__(self, config: GemmaConfig):
        super(StellaGemmaModel, self).__init__(config)

class StellaGemmaForCausalLM(GemmaForCausalLM, StellaMetaForCausalLM):
    config_class = StellaGemmaConfig

    def __init__(self, config):
        super(GemmaForCausalLM, self).__init__(config)
        self.model = StellaGemmaModel(config)

        self.vocab_size = config.vocab_size

        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False) #3072, 256000

        # Initialize weights and apply final processing
        self.post_init()

    def get_model(self):
        return self.model

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        proteins: Optional[str] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        
        # print('forward1',input_ids,input_ids.shape) #torch.Size([1, 22]), tensor([[    1,  -200, 29871,    13,  6028,   366, 15252,   728,   263, 13173,
        #                                                     #  975,  1493,   310,   278,   740,  9024,   304,   278, 26823,  5665, 29973,    13]], device='cuda:0')
        # print('forward2',attention_mask.shape) #torch.Size([1, 22])
        # print('forward3',position_ids.shape) #torch.Size([1, 22])
        # print('forward4',past_key_values) # None
        # print('forward5',inputs_embeds)# None
        # print('forward6',labels)# None
        # print('forward7',cache_position.shape) #torch.Size([22])
        # import pdb;pdb.set_trace()
        if inputs_embeds is None:
            # print('forward8',cache_position.shape) #torch.Size([22])
            input_ids,position_ids,attention_mask,past_key_values,inputs_embeds,labels = \
                self.prepare_inputs_labels_for_multimodal(input_ids,position_ids,attention_mask,past_key_values,labels,proteins)
        # print('forward8',cache_position.shape) #torch.Size([22])
            # print('forward9',input_ids)
            # print('forward10',position_ids.shape) #torch.Size([1, 2104])
            # print('forward11',attention_mask.shape) #torch.Size([1, 2104])
            # print('forward12',past_key_values) # None
            # print('forward13',inputs_embeds) # None
            # print('forward14',labels) # None
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position
        )
    
    @torch.no_grad()
    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        proteins: Optional[str] = None,
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        if "inputs_embeds" in kwargs:
            raise NotImplementedError("`inputs_embeds` is not supported")

        if proteins is not None:
            (
                inputs,
                position_ids,
                attention_mask,
                _,
                inputs_embeds,
                _
            ) = self.prepare_inputs_labels_for_multimodal(
                inputs,
                position_ids,
                attention_mask,
                None,
                None,
                proteins,
            )
        else:
            inputs_embeds = self.get_model().embed_tokens(inputs)
        return super().generate(
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            **kwargs
        )
    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, inputs_embeds=None, **kwargs):

        proteins = kwargs.pop("proteins", None)
        _inputs = super().prepare_inputs_for_generation(
            input_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kwargs
        )
        if proteins is not None:
            _inputs['proteins'] = proteins
        return _inputs

AutoConfig.register("stella_gemma", StellaGemmaConfig)
AutoModelForCausalLM.register(StellaGemmaConfig, StellaGemmaForCausalLM)
