# # This code is adopted from https://github.com/haotian-liu/llava/
#    Copyright 2023 Haotian Liu    
#   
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
import os
import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from .multimodal_encoder.builder import build_prot_struc_tower
from .multimodal_adapter.builder import build_prot_struc_adapter
from stella.constants import IGNORE_INDEX, PROT_TOKEN_INDEX,DEFAULT_PROT_PATCH_TOKEN, DEFAULT_PROT_START_TOKEN,DEFAULT_PROT_END_TOKEN,RESTYPES
from stella.utils import rank0_log

class StellaMetaModel:
    def __init__(self, config):
        super(StellaMetaModel, self).__init__(config)
        rank0_log(f'StellaMetaModel config:\n{config}')

        if getattr(config, "mm_prot_struc_tower", None):
            self.prot_struc_tower = build_prot_struc_tower(config, delay_load=True)
            self.mm_prot_struc_projector = build_prot_struc_adapter(config)

    def get_structure_tower(self):
        prot_struc_tower = getattr(self, 'prot_struc_tower', None)
        if type(prot_struc_tower) is list:
            prot_struc_tower = prot_struc_tower[0]
        return prot_struc_tower
    
    def initialize_prot_modules(self, model_args, fsdp=None, args=None):
        pretrain_mm_mlp_prot_struc_adapter = getattr(model_args,'pretrain_mm_mlp_prot_struc_adapter', None)

        prot_struc_tower_path = self.config.mm_prot_struc_tower = \
            getattr(model_args,'prot_struc_tower_path', getattr(model_args,'mm_prot_struc_tower', None))

        # init protein structure tower
        if prot_struc_tower_path is not None:
            if self.get_structure_tower() is None:
                p_struc_tower = build_prot_struc_tower(model_args)
                if fsdp is not None and len(fsdp) > 0:
                    self.prot_struc_tower = [p_struc_tower]
                else:
                    self.prot_struc_tower = p_struc_tower
            else:
                if fsdp is not None and len(fsdp) > 0:
                    p_struc_tower = self.prot_struc_tower[0]
                else:
                    p_struc_tower = self.prot_struc_tower
                p_struc_tower.load_model()
   
            if 'esm_if1' in prot_struc_tower_path.lower():
                self.config.mm_prot_struc_hidden_size = self.prot_struc_tower.model.encoder.embed_gvp_output.out_features #512
            
            if 'saprot' in prot_struc_tower_path.lower():
                # self.config.mm_prot_struc_hidden_size =self.prot_struc_tower.model.lm_head.decoder.out_features 
                # self.config.mm_prot_struc_hidden_size =self.prot_struc_tower.model.embed_tokens.num_embeddings #446
                self.config.mm_prot_struc_hidden_size = self.prot_struc_tower.model.embed_dim #1280
                
            if 'esm3' in prot_struc_tower_path.lower():
                self.config.mm_prot_struc_hidden_size = self.prot_struc_tower.model.encoder.sequence_embed.weight.shape[1]
                
            if 'prot2text' in prot_struc_tower_path.lower():
                self.config.mm_prot_struc_hidden_size =self.prot_struc_tower.model.encoder.fc0.out_features #768
            
            # if 'concat' in prot_struc_tower_path.lower():
            if all(keyword in prot_struc_tower_path.lower() for keyword in ['prot2text','saprot','concat']):
                self.config.mm_prot_struc_hidden_size = 768 + 1280  #Prot2Text + SaProt
                
            self.config.use_mm_proj = True
            self.config.mm_mlp_adapter_type = getattr(model_args, 'mm_mlp_adapter_type', 'linear')
            
            if getattr(self, 'mm_prot_struc_projector', None) is None:
                self.mm_prot_struc_projector = build_prot_struc_adapter(self.config)
                rank0_log(f'Projector type: {self.mm_prot_struc_projector}')
            else:
                for p in self.mm_prot_struc_projector.parameters():
                    p.requires_grad = True
            
            rank0_log('Initialized protein structure tower in training process.')

        if pretrain_mm_mlp_prot_struc_adapter is not None:
            mm_prot_struc_projector_weights = torch.load(pretrain_mm_mlp_prot_struc_adapter, map_location='cpu')
            def get_w(weights, keyword):
                return {k.split(keyword + '.')[1]: v for k, v in weights.items() if keyword in k}

            self.mm_prot_struc_projector.load_state_dict(get_w(mm_prot_struc_projector_weights, 'mm_prot_struc_projector'))

class StellaMetaForCausalLM(ABC):

    @abstractmethod
    def get_model(self):
        pass

    def get_prot_struc_tower(self):
        return self.get_model().get_structure_tower()

    def encode_prot_struc(self, prot_struc):
        prot_features = self.get_model().get_structure_tower()(prot_struc)
        self.check_dtype(prot_features, self.get_model(), 'mm_prot_struc_projector')
        prot_features = self.get_model().mm_prot_struc_projector(prot_features)
        return prot_features
 
    def check_dtype(self, prot_features, model, layer_name):
        """
        Check if the dtype of prot_features matches the dtype of the weights
        of a specified layer in the model.
        
        Args:
        - prot_features: Tensor with dtype to check.
        - model: Model instance containing the layer.
        - layer_name: Name of the layer to check.
        """
        # Get the layer from the model
        layer = getattr(model, layer_name)
        
        if isinstance(layer, torch.nn.Linear):
            # Single Linear layer
            expected_dtype = layer.weight.dtype
        elif isinstance(layer, torch.nn.Sequential):
            # Sequential container, check the first Linear layer
            if isinstance(layer[0], torch.nn.Linear):
                expected_dtype = layer[0].weight.dtype
            else:
                raise TypeError(f"First layer in Sequential container is not a Linear layer.")
        else:
            raise TypeError(f"Layer {layer_name} is not a recognized type.")
        
        # Perform dtype check
        assert prot_features.dtype == expected_dtype, \
            f"prot_features.dtype ({prot_features.dtype}) does not match {layer_name}.weight.dtype ({expected_dtype})"
 
    def prepare_inputs_labels_for_multimodal_galactica(self, input_ids, attention_mask, past_key_values, labels, proteins):
        prot_struc_tower = self.get_prot_struc_tower()

        if prot_struc_tower is None or proteins is None or input_ids.shape[1] == 1:
            if past_key_values is not None and prot_struc_tower is not None and proteins is not None and input_ids.shape[1] == 1:
                target_shape = past_key_values[-1][-1].shape[-2] + 1   # past_key_values[-1][-1].shape: torch.Size([1, 32, 24, 128])
                attention_mask = torch.cat((attention_mask, torch.ones((attention_mask.shape[0], target_shape - attention_mask.shape[1]),dtype=attention_mask.dtype,device=attention_mask.device)), dim=1)
            return input_ids, attention_mask, past_key_values, None, labels

        prot_features = []
        if proteins is not None:
            for i, item in enumerate(proteins):
                if isinstance(item, torch.Tensor): # basically for training with offline struc embeddings pt files
                    prot_struc_feature = self.encode_prot_struc(item)
                    prot_struc_feature = [prot_struc_feature.squeeze(0).to(self.device) if prot_struc_feature.shape[0]==1 else prot_struc_feature.squeeze(1).to(self.device)]
                    prot_features.extend(prot_struc_feature)
                if isinstance(item, str) and (item.endswith('.pdb') or item.endswith('.cif') or item.endswith('.pt')): # for inference with original struc file
                    prot_struc_feature = self.encode_prot_struc(item) #torch.Size([1, L, 4096]) or torch.Size([L, 1, 4096])
                    prot_struc_feature = [prot_struc_feature.squeeze(0).to(self.device) if prot_struc_feature.shape[0]==1 else prot_struc_feature.squeeze(1).to(self.device)]# [torch.Size([L, 4096])]
                    prot_features.extend(prot_struc_feature) # [torch.Size([L, 4096])]

        # Let's just add dummy tensors if they do not exist,
        # it is a headache to deal with None all the time.
        # But it is not ideal, and if you have a better idea,
        # please open an issue / submit a PR, thanks.
        _labels = labels
        # _position_ids = position_ids
        _attention_mask = attention_mask
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.bool()
        # if position_ids is None:
        #     position_ids = torch.arange(0, input_ids.shape[1], dtype=torch.long, device=input_ids.device)
        if labels is None:
            labels = torch.full_like(input_ids, IGNORE_INDEX)

        # remove the padding using attention_mask
        input_ids = [cur_input_ids[cur_attention_mask] for cur_input_ids, cur_attention_mask in zip(input_ids, attention_mask)]
        labels = [cur_labels[cur_attention_mask] for cur_labels, cur_attention_mask in zip(labels, attention_mask)]

        new_input_embeds = []
        new_labels = []
        cur_prot_idx = 0
        for batch_idx, cur_input_ids in enumerate(input_ids):
            num_prots = (cur_input_ids == PROT_TOKEN_INDEX).sum()
            if num_prots == 0:
                cur_prot_features = prot_features[cur_prot_idx]
                cur_input_embeds_1 = self.get_model().decoder.embed_tokens(cur_input_ids)
                cur_input_embeds = torch.cat([cur_input_embeds_1, cur_prot_features[0:0]], dim=0)
                new_input_embeds.append(cur_input_embeds)
                new_labels.append(labels[batch_idx])
                cur_prot_idx += 1
                continue

            # print('cur_input_ids.shape:',cur_input_ids.shape) # torch.Size([22])
            prot_token_indices = [-1] + torch.where(cur_input_ids == PROT_TOKEN_INDEX)[0].tolist() + [cur_input_ids.shape[0]] #[-1,1,22]
            cur_input_ids_no_prot = []
            cur_labels = labels[batch_idx]
            cur_labels_no_prot = []
            for i in range(len(prot_token_indices) - 1):
                cur_input_ids_no_prot.append(cur_input_ids[prot_token_indices[i]+1:prot_token_indices[i+1]])
                cur_labels_no_prot.append(cur_labels[prot_token_indices[i]+1:prot_token_indices[i+1]])
            split_sizes = [x.shape[0] for x in cur_labels_no_prot] #[1,20]
            cur_input_embeds = self.get_model().decoder.embed_tokens(torch.cat(cur_input_ids_no_prot)) #torch.Size([21, 4096])
            cur_input_embeds_no_prot = torch.split(cur_input_embeds, split_sizes, dim=0)# a tuple (torch.Size([1, 4096]),torch.Size([20, 4096]))
            cur_new_input_embeds = []
            cur_new_labels = []

            for i in range(num_prots + 1):
                cur_new_input_embeds.append(cur_input_embeds_no_prot[i]) #[torch.Size([1, 4096]),torch.Size([3, 4096],torch.Size([20, 4096])]
                cur_new_labels.append(cur_labels_no_prot[i]) #[(torch.Size([1]),(torch.Size([3]),torch.Size([20]))]
                if i < num_prots:
                    cur_prot_features = prot_features[cur_prot_idx] #torch.Size([3, 4096])
                    cur_prot_idx += 1
                    cur_new_input_embeds.append(cur_prot_features)
                    cur_new_labels.append(torch.full((cur_prot_features.shape[0],), IGNORE_INDEX, device=cur_labels.device, dtype=cur_labels.dtype))

            cur_new_input_embeds = torch.cat(cur_new_input_embeds) #torch.Size([24, 4096])
            cur_new_labels = torch.cat(cur_new_labels) #torch.Size([24])

            new_input_embeds.append(cur_new_input_embeds) #[torch.Size([24, 4096])]
            new_labels.append(cur_new_labels) #[torch.Size([24])]

        tokenizer_model_max_length = getattr(self.config, 'max_position_embeddings', None)
        if tokenizer_model_max_length is not None:
            new_input_embeds = [x[:tokenizer_model_max_length] for x in new_input_embeds]
            new_labels = [x[:tokenizer_model_max_length] for x in new_labels]

        # Combine them
        max_len = max(x.shape[0] for x in new_input_embeds)
        batch_size = len(new_input_embeds)

        new_input_embeds_padded = []
        new_labels_padded = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=new_labels[0].dtype, device=new_labels[0].device) #torch.Size([1, 24])
        attention_mask = torch.zeros((batch_size, max_len), dtype=attention_mask.dtype, device=attention_mask.device) #torch.Size([1, 24])
        # position_ids = torch.zeros((batch_size, max_len), dtype=position_ids.dtype, device=position_ids.device) #torch.Size([1, 24])

        for i, (cur_new_embed, cur_new_labels) in enumerate(zip(new_input_embeds, new_labels)):
            cur_len = cur_new_embed.shape[0]
            if getattr(self.config, 'tokenizer_padding_side', 'right') == "left":
                new_input_embeds_padded.append(torch.cat((
                    torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device),cur_new_embed), dim=0))
                if cur_len > 0:
                    new_labels_padded[i, -cur_len:] = cur_new_labels
                    attention_mask[i, -cur_len:] = True
                    # position_ids[i, -cur_len:] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)
            else:
                new_input_embeds_padded.append(torch.cat((
                    cur_new_embed,torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device)), dim=0)) #torch.Size([24, 4096])
                if cur_len > 0:
                    new_labels_padded[i, :cur_len] = cur_new_labels
                    attention_mask[i, :cur_len] = True
                    # position_ids[i, :cur_len] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)

        new_input_embeds = torch.stack(new_input_embeds_padded, dim=0) #torch.Size([1, 24, 4096])

        if _labels is None:
            new_labels = None
        else:
            new_labels = new_labels_padded

        if _attention_mask is None:
            attention_mask = None
        else:
            attention_mask = attention_mask.to(dtype=_attention_mask.dtype)

        # if _position_ids is None:
        #     position_ids = None

        if new_input_embeds.shape[1] > self.config.max_position_embeddings: #2048
            new_input_embeds = new_input_embeds[:,:self.config.max_position_embeddings,:]
            attention_mask = attention_mask[:,:self.config.max_position_embeddings]
            new_labels = new_labels[:,:self.config.max_position_embeddings]

        return None, attention_mask, past_key_values, new_input_embeds, new_labels
          
    def prepare_inputs_labels_for_multimodal(self, input_ids, position_ids, attention_mask, past_key_values, labels, proteins):
        prot_struc_tower = self.get_prot_struc_tower()

        if prot_struc_tower is None or proteins is None or input_ids.shape[1] == 1:
            if past_key_values is not None and prot_struc_tower is not None and proteins is not None and input_ids.shape[1] == 1:
                target_shape = past_key_values[-1][-1].shape[-2] + 1   # past_key_values[-1][-1].shape: torch.Size([1, 32, 24, 128])
                attention_mask = torch.cat((attention_mask, torch.ones((attention_mask.shape[0], target_shape - attention_mask.shape[1]),dtype=attention_mask.dtype,device=attention_mask.device)), dim=1)
                position_ids = torch.sum(attention_mask, dim=1).unsqueeze(-1) - 1
            return input_ids, position_ids, attention_mask, past_key_values, None, labels

        prot_features = []
        if proteins is not None:
            assert type(proteins) == list
            for i, item in enumerate(proteins):
                if isinstance(item, torch.Tensor): # basically for training with offline struc embeddings pt files
                    prot_struc_feature = self.encode_prot_struc(item)
                    prot_struc_feature = [prot_struc_feature.squeeze(0).to(self.device) if prot_struc_feature.shape[0]==1 else prot_struc_feature.squeeze(1).to(self.device)]
                    prot_features.extend(prot_struc_feature)
                elif isinstance(item, str) and (item.endswith('.pdb') or item.endswith('.cif') or item.endswith('.pt')): # for inference
                    prot_struc_feature = self.encode_prot_struc(item) #torch.Size([1, L, 4096]) or torch.Size([L, 1, 4096])
                    prot_struc_feature = [prot_struc_feature.squeeze(0).to(self.device) if prot_struc_feature.shape[0]==1 else prot_struc_feature.squeeze(1).to(self.device)]# [torch.Size([L, 4096])]
                    prot_features.extend(prot_struc_feature) # [torch.Size([L, 4096])]
                elif isinstance(item, list): # for inference with ICL data, there are multiple proteins in an input
                    prot_struc_feature = self.encode_prot_struc(item)
                    prot_struc_feature = [prot_struc_feature.squeeze(0).to(self.device) if prot_struc_feature.shape[0]==1 else prot_struc_feature.squeeze(1).to(self.device)] # prot_struc_feature[0].shape: torch.Size([4, 1021, 4096])
                    prot_features.extend(prot_struc_feature) # prot_features[0].shape: torch.Size([4, 1021, 4096])
                elif isinstance(item, dict):
                    prot_struc_feature = self.encode_prot_struc(item)
                    prot_struc_feature = [prot_struc_feature.squeeze(0).to(self.device) if prot_struc_feature.shape[0]==1 else prot_struc_feature.squeeze(1).to(self.device)] # prot_struc_feature[0].shape: torch.Size([4, 1021, 4096])
                    prot_features.extend(prot_struc_feature) # prot_features[0].shape: torch.Size([4, 1021, 4096])
                else:
                    raise ValueError(f'Unknown protein type: {type(item)}')

        # Let's just add dummy tensors if they do not exist,
        # it is a headache to deal with None all the time.
        # But it is not ideal, and if you have a better idea,
        # please open an issue / submit a PR, thanks.
        _labels = labels
        _position_ids = position_ids
        _attention_mask = attention_mask
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.bool()
        if position_ids is None:
            position_ids = torch.arange(0, input_ids.shape[1], dtype=torch.long, device=input_ids.device)
        if labels is None:
            labels = torch.full_like(input_ids, IGNORE_INDEX)

        # remove the padding using attention_mask
        input_ids = [cur_input_ids[cur_attention_mask] for cur_input_ids, cur_attention_mask in zip(input_ids, attention_mask)]
        labels = [cur_labels[cur_attention_mask] for cur_labels, cur_attention_mask in zip(labels, attention_mask)]

        new_input_embeds = []
        new_labels = []
        cur_prot_idx = 0
        for batch_idx, cur_input_ids in enumerate(input_ids):
            num_prots = (cur_input_ids == PROT_TOKEN_INDEX).sum()
            if num_prots == 0:
                cur_prot_features = prot_features[cur_prot_idx]
                if hasattr(self.get_model(),'embed_tokens'):
                    cur_input_embeds_1 = self.get_model().embed_tokens(cur_input_ids)
                if hasattr(self.get_model(),'decoder.embed_tokens'):
                    cur_input_embeds_1 = self.get_model().decoder.embed_tokens(cur_input_ids)
                if hasattr(self.get_model(),'wte'):
                    cur_input_embeds_1 = self.get_model().wte(cur_input_ids)
                cur_input_embeds = torch.cat([cur_input_embeds_1, cur_prot_features[0:0]], dim=0)
                new_input_embeds.append(cur_input_embeds)
                new_labels.append(labels[batch_idx])
                cur_prot_idx += 1
                continue

            # print('cur_input_ids.shape:',cur_input_ids.shape) # torch.Size([22])
            prot_token_indices = [-1] + torch.where(cur_input_ids == PROT_TOKEN_INDEX)[0].tolist() + [cur_input_ids.shape[0]] #[-1,1,22]; [-1, 21, 46, 66, 122, 146]
            cur_input_ids_no_prot = []
            cur_labels = labels[batch_idx]
            cur_labels_no_prot = []
            for i in range(len(prot_token_indices) - 1):
                cur_input_ids_no_prot.append(cur_input_ids[prot_token_indices[i]+1:prot_token_indices[i+1]])
                cur_labels_no_prot.append(cur_labels[prot_token_indices[i]+1:prot_token_indices[i+1]])
            split_sizes = [x.shape[0] for x in cur_labels_no_prot] #[1,20]
            if hasattr(self.get_model(),'embed_tokens'):
                cur_input_embeds = self.get_model().embed_tokens.to(cur_input_ids_no_prot[0].device)(torch.cat(cur_input_ids_no_prot)) #torch.Size([21, 4096])
            if hasattr(self.get_model(),'decoder.embed_tokens'):
                cur_input_embeds = self.get_model().decoder.embed_tokens.to(cur_input_ids_no_prot[0].device)(torch.cat(cur_input_ids_no_prot)) #torch.Size([21, 4096])
            if hasattr(self.get_model(),'wte'):
                cur_input_embeds = self.get_model().wte.to(cur_input_ids_no_prot[0].device)(torch.cat(cur_input_ids_no_prot)) #torch.Size([21, 4096])
            cur_input_embeds_no_prot = torch.split(cur_input_embeds, split_sizes, dim=0)# a tuple (torch.Size([1, 4096]),torch.Size([20, 4096]))
            cur_new_input_embeds = []
            cur_new_labels = []
            if num_prots == 1: # there is only one protein in the input
                for i in range(num_prots + 1):
                    cur_new_input_embeds.append(cur_input_embeds_no_prot[i]) #[torch.Size([1, 4096]),torch.Size([3, 4096],torch.Size([20, 4096])]
                    cur_new_labels.append(cur_labels_no_prot[i]) #[(torch.Size([1]),(torch.Size([3]),torch.Size([20]))]
                    if i < num_prots:
                        if len(prot_features[0].shape) == 2:
                            cur_prot_features = prot_features[cur_prot_idx].to(prot_features[0].device) #torch.Size([3, 4096])
                        if len(prot_features[0].shape) == 3:
                            cur_prot_features = prot_features[0][i].to(prot_features[0].device)
                        cur_prot_idx += 1
                        cur_new_input_embeds.append(cur_prot_features)
                        cur_new_labels.append(torch.full((cur_prot_features.shape[0],), IGNORE_INDEX, device=cur_labels.device, dtype=cur_labels.dtype))
            else: # there is multiple proteins in the input
                for i in range(num_prots + 1):
                    cur_new_input_embeds.append(cur_input_embeds_no_prot[i])
                    cur_new_labels.append(cur_labels_no_prot[i]) 
                    if i < num_prots:
                        # cur_prot_features = prot_features[0][i].to(prot_features[0].device)
                        cur_prot_features = prot_features[batch_idx][i].to(prot_features[batch_idx].device)
                        cur_new_input_embeds.append(cur_prot_features)
                        cur_new_labels.append(torch.full((cur_prot_features.shape[0],), IGNORE_INDEX, device=cur_labels.device, dtype=cur_labels.dtype))

            cur_new_input_embeds = torch.cat(cur_new_input_embeds) #torch.Size([24, 4096])
            cur_new_labels = torch.cat(cur_new_labels) #torch.Size([24])

            new_input_embeds.append(cur_new_input_embeds) #[torch.Size([24, 4096])]
            new_labels.append(cur_new_labels) #[torch.Size([24])]

        tokenizer_model_max_length = getattr(self.config, 'max_position_embeddings', None)
        if tokenizer_model_max_length is not None:
            new_input_embeds = [x[:tokenizer_model_max_length] for x in new_input_embeds]
            new_labels = [x[:tokenizer_model_max_length] for x in new_labels]

        # Combine them
        max_len = max(x.shape[0] for x in new_input_embeds)
        batch_size = len(new_input_embeds)

        new_input_embeds_padded = []
        new_labels_padded = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=new_labels[0].dtype, device=new_labels[0].device) #torch.Size([1, 24])
        attention_mask = torch.zeros((batch_size, max_len), dtype=attention_mask.dtype, device=attention_mask.device) #torch.Size([1, 24])
        position_ids = torch.zeros((batch_size, max_len), dtype=position_ids.dtype, device=position_ids.device) #torch.Size([1, 24])

        for i, (cur_new_embed, cur_new_labels) in enumerate(zip(new_input_embeds, new_labels)):
            cur_len = cur_new_embed.shape[0]
            if getattr(self.config, 'tokenizer_padding_side', 'right') == "left":
                print(self.config)
                new_input_embeds_padded.append(torch.cat((
                    torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device),cur_new_embed), dim=0))
                if cur_len > 0:
                    new_labels_padded[i, -cur_len:] = cur_new_labels
                    attention_mask[i, -cur_len:] = True
                    position_ids[i, -cur_len:] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)
            else:
                new_input_embeds_padded.append(torch.cat((
                    cur_new_embed,torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device)), dim=0)) #torch.Size([24, 4096])
                if cur_len > 0:
                    new_labels_padded[i, :cur_len] = cur_new_labels
                    attention_mask[i, :cur_len] = True
                    position_ids[i, :cur_len] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)

        new_input_embeds = torch.stack(new_input_embeds_padded, dim=0) #torch.Size([1, 24, 4096])

        if _labels is None:
            new_labels = None
        else:
            new_labels = new_labels_padded

        if _attention_mask is None:
            attention_mask = None
        else:
            attention_mask = attention_mask.to(dtype=_attention_mask.dtype)

        if _position_ids is None:
            position_ids = None
            
        if new_input_embeds.shape[1] > self.config.max_position_embeddings: #2048
            new_input_embeds = new_input_embeds[:,:self.config.max_position_embeddings,:]
            position_ids = position_ids[:,:self.config.max_position_embeddings]
            attention_mask = attention_mask[:,:self.config.max_position_embeddings]
            new_labels = new_labels[:,:self.config.max_position_embeddings]

        return None, position_ids, attention_mask, past_key_values, new_input_embeds, new_labels

    def initialize_prot_tokenizer(self, model_args, tokenizer):
        if model_args.mm_use_restype_tokens:
            num_new_tokens = 0

            rank0_log('ADD RESTYPE TOKENS.')
            num_new_tokens += tokenizer.add_tokens(RESTYPES, special_tokens=False)
            self.resize_token_embeddings(len(tokenizer))
            rank0_log(f'NUM_RESTYPES_TOKENS: {num_new_tokens}')

            if num_new_tokens > 0:
                self._update_embeddings(num_new_tokens)
            
            self._set_embedding_requires_grad(input=True, output=True)
            
            # if model_args.pretrain_mm_mlp_prot_struc_adapter and num_new_tokens > 0:
            #     self._load_pretrained_embeddings(model_args.pretrain_mm_mlp_prot_struc_adapter, num_new_tokens)

    def _update_embeddings(self, num_new_tokens):
        rank0_log("Update the embeddings with average values for new added Amino Acid tokens.")
        input_embeddings = self.get_input_embeddings().weight.data
        output_embeddings = self.get_output_embeddings().weight.data
        embedding_dim = input_embeddings.size(1)
        
        input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
        output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)

        input_embeddings[-num_new_tokens:] = input_embeddings_avg.expand(num_new_tokens, embedding_dim)
        output_embeddings[-num_new_tokens:] = output_embeddings_avg.expand(num_new_tokens, embedding_dim)
        
        input_embeddings[-num_new_tokens:] = input_embeddings[-num_new_tokens:].float()
        output_embeddings[-num_new_tokens:] = output_embeddings[-num_new_tokens:].float()


    def _set_embedding_requires_grad(self, input=True, output=True):
        rank0_log("Set requires_grad for input and output embeddings of new added Amino Acid tokens.")
        for p in self.get_input_embeddings().parameters():
            p.requires_grad = input
        for p in self.get_output_embeddings().parameters():
            p.requires_grad = output