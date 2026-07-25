import os
import torch
import torch.nn as nn
import random
import torch.nn.functional as F
from pathlib import Path
from transformers import EsmTokenizer, EsmForMaskedLM, AutoTokenizer
import esm2
import sys
_esm3_repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../esm"))
# Clear wrongly-cached outer 'esm' module so the inner esm/esm/ package is found
for _key in list(sys.modules.keys()):
    if _key == 'esm' or _key.startswith('esm.'):
        del sys.modules[_key]
sys.path.insert(0, _esm3_repo)
from esm.pretrained import *
from esm.tokenization import *
from esm.utils.structure.protein_chain import *
from esm.utils.constants.esm3 import VQVAE_SPECIAL_TOKENS

# Patch ESM3 data_root() to read ESM3_PATH from configs/paths.sh,
# so that the ESM3 source code remains unmodified.
# Must patch esm.pretrained.data_root because ESM3_sm_open_v0 looks up
# data_root in the pretrained module's own namespace at call time.
import esm.utils.constants.esm3 as _esm3_constants
import esm.pretrained as _esm_pretrained
_paths_sh = Path(__file__).resolve().parents[3] / "configs" / "paths.sh"
if _paths_sh.exists():
    for _line in _paths_sh.read_text().splitlines():
        _line = _line.strip()
        if _line.startswith("ESM3_PATH="):
            _esm3_path = Path(_line.split("=", 1)[1].strip('"').strip("'"))
            _esm3_constants.data_root = staticmethod(lambda: _esm3_path)
            _esm_pretrained.data_root = staticmethod(lambda: _esm3_path)
            break

from stella.model.multimodal_encoder.foldseek_util import get_struc_seq
from stella.model.multimodal_encoder.loader4saprot import load_saprot
from stella.model.multimodal_encoder.loader4prot2text import load_prot2text
from stella.utils import rank0_log

from omegaconf import OmegaConf, DictConfig

from Prot2Text.prot2text_model.Model import Prot2TextModel
from Prot2Text.prot2text_model.tokenization_prot2text import Prot2TextTokenizer 
from Prot2Text.prot2text_dataset.pdb2graph import *
import Prot2Text.prot2text_dataset.graphs
from graphein.protein.config import ProteinGraphConfig, DSSPConfig
from graphein.protein.features.nodes.amino_acid import amino_acid_one_hot, meiler_embedding, expasy_protein_scale, hydrogen_bond_acceptor, hydrogen_bond_donor
from graphein.protein.features.nodes.dssp import phi, psi, asa, rsa, secondary_structure
from graphein.protein.edges.distance import (add_peptide_bonds, add_hydrogen_bond_interactions, add_distance_threshold)


class ProtStrucTower(nn.Module):
    def __init__(self, structure_tower_name, args, delay_load=False):
        super().__init__()
        self.is_loaded = False
        self.structure_tower_name = structure_tower_name
        self.args = args
        
        if not delay_load:
            self.load_model()
        elif getattr(args,'freeze_prot', True):
            rank0_log(f"freeze_prot = {getattr(args,'freeze_prot', True)}")
            self.load_model()
               
    def load_model(self):
        if self.is_loaded:
            print('{} is already loaded, `load_model` called again, skipping.'.format(self.structure_tower_name))
            return
        if 'esm_if1' in self.structure_tower_name.lower():
            self.model, self.alphabet = esm2.pretrained.load_model_and_alphabet(self.structure_tower_name)
            self.model.to(self.device)
            self.dummy_feature_dim = self.model.encoder.embed_gvp_output.out_features
        if 'saprot' in self.structure_tower_name.lower():
            # self.model = EsmForMaskedLM.from_pretrained(self.structure_tower_name)
            self.tokenizer = EsmTokenizer.from_pretrained(os.path.dirname(self.structure_tower_name))
            self.model, alphabet = load_saprot(self.structure_tower_name)
            self.dummy_feature_dim = self.model.embed_dim #self.model.embed_tokens.num_embeddings
            # rank0_log(f'&&**&&**00: {self.model.layers[0].fc1.weight}')
        if 'prot2text' in self.structure_tower_name.lower():
            if 'PT' in self.structure_tower_name:
                self.model, self.tokenizer = load_prot2text(self.structure_tower_name)
            else:
                self.model = Prot2TextModel.from_pretrained(self.structure_tower_name)
                self.tokenizer = Prot2TextTokenizer.from_pretrained(self.structure_tower_name)
                # rank0_log(f'&&**&&**00: {self.model.encoder.fc0.weight}')
            if 'concat' in self.structure_tower_name.lower():
                self.dummy_feature_dim = 768 + 1280
            else:
                self.dummy_feature_dim = self.model.encoder.fc0.out_features
        if 'esm3' in self.structure_tower_name.lower():
            # self.esm3_seq_tokenizer = EsmSequenceTokenizer()
            # self.esm3_struc_tokenizer = StructureTokenizer(vq_vae_special_tokens=VQVAE_SPECIAL_TOKENS)
            # self.esm3_struc_encoder = ESM3_structure_encoder_v0(self.device)
            
            # self.model = ESM3_sm_open_v0("meta").to_empty(device='cuda')
            self.model = ESM3.from_pretrained(ESM3_OPEN_SMALL, device="meta").to_empty(device='cuda')
            self.dummy_feature_dim = self.model.encoder.sequence_embed.weight.shape[1]
                        
        rank0_log(f'self.structure_tower_name is: {self.structure_tower_name}')
        self.model.requires_grad_(False)
        # for name, param in self.model.named_parameters():
        #     rank0_log(f"Parameter {name} is frozen.")
        self.is_loaded = True

    def load_embedding(self, prot_struc, device):
        emb = torch.load(prot_struc,map_location=torch.device('cpu'))
        if type(emb) is dict and 'single_rep' in emb:
            emb = emb['single_rep'].to(dtype=torch.float16, device=device)
        if type(emb) is dict and 'hidden_states' in emb:
            emb = emb['hidden_states'].to(dtype=torch.float16, device=device)
        else:
            emb = emb.to(dtype=torch.float16, device=device)
        return emb
    
    def convertPDB2gpdb(self, prot_struc):
        config = {"node_metadata_functions": [amino_acid_one_hot, 
                                                expasy_protein_scale,
                                                meiler_embedding,
                                                hydrogen_bond_acceptor, 
                                                hydrogen_bond_donor],
                    "edge_construction_functions": [add_peptide_bonds,
                                                    add_hydrogen_bond_interactions,
                                                    partial(add_distance_threshold, 
                                                            long_interaction_threshold=3, 
                                                            threshold=10.),],
                    "graph_metadata_functions":[asa, phi, psi, secondary_structure, rsa],
                    "dssp_config": DSSPConfig(),
                }
        config = ProteinGraphConfig(**config)
        gpdb = PDB2Graph(root = os.path.dirname(prot_struc), output_folder = "../../../tmp", config=config, n_processors=1).create_pyg_graph(prot_struc)
        esmtokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
        seq = esmtokenizer(gpdb.sequence, add_special_tokens=True, truncation=True, max_length=1021, padding='max_length',return_tensors="pt")
        gpdb.edge_type = [np.array(gpdb.edge_type.transpose(0,1))]
        gpdb.encoder_input_ids = seq['input_ids']
        gpdb.attention_mask = seq['attention_mask']
        return gpdb
    
    def process_gpdb(self, gpdb, tokenizer):
        inputs = gpdb.to_dict()
        inputs['edge_type'] = torch.cat([torch.tensor(inputs['edge_type'][i]) for i in range(len(inputs['edge_type']))], dim=0)
        inputs['edge_type'] = torch.argmax(inputs['edge_type'], dim=1)
        for key in ['num_nodes', 'node_id', 'name', 'sequence', 'distance_matrix', 'distance', 'coordinates']:
            inputs.pop(key)
        inputs['decoder_input_ids'] = inputs['encoder_input_ids'][:,0:1].clone()
        inputs['decoder_input_ids'][:,0] = tokenizer.bos_token_id
        inputs["decoder_attention_mask"] = torch.ones(inputs['decoder_input_ids'].shape[0], 1)
        return inputs
    
    def combine_struc_seq(self, prot_struc,chains):
        '''
        Extract the a chain from the pdb file and encode it into a struc_seq
        pLDDT is used to mask low-confidence regions if "plddt_mask" is True
        '''
        process_id = random.randint(0, 1000000)
        parsed_seqs = get_struc_seq("../STELLA/stella/model/multimodal_encoder/bin/foldseek",
                                    path=prot_struc,
                                    chains=chains,
                                    process_id=process_id,
                                    plddt_mask=False)
        for chain_id in chains:
            if parsed_seqs.get(chain_id) is None:
                # random_dummy_feature = torch.randn(1, 512, self.dummy_feature_dim)
                # prot_features = random_dummy_feature.to(dtype=torch.bfloat16, device=self.device)
                rank0_log(f"No {chain_id} chain found in the provided PDB file: {prot_struc}")
            else:
                ori_seq, foldseek_seq, combined_seq = parsed_seqs.get(chain_id)
        return combined_seq
    # @torch.no_grad()
    def forward(self, prot_struc):
        if type(prot_struc) is torch.Tensor: 
            '''
            basically for training with offline protein structure embedding files
            '''
            struc_embs = prot_struc
            # rank0_log(f'struc_embs: {struc_embs}')
            prot_features = struc_embs
        elif type(prot_struc) is str:
            '''
            basically for inference with raw pdb files, afdb files or cif files or offline embedding files
            if data_args.use_raw_afdb/use_raw_pdb=True, then this branch will be used for training
            '''
            if prot_struc.endswith('.pt'):
                '''
                for inference with offline protein structure embedding files
                '''
                if any(keyword in self.structure_tower_name.lower() for keyword in ['esm_if1','esm3','saprot','concat']):
                    prot_features = self.load_embedding(prot_struc,self.device)
                # elif 'saprot' in self.structure_tower_name.lower() and 'concat' not in self.structure_tower_name.lower():
                #     prot_features = self.load_embedding(prot_struc,self.device)
                elif 'prot2text' in self.structure_tower_name.lower() and 'concat' not in self.structure_tower_name.lower():
                    if '_processed' not in prot_struc: # use final offline structure embedding if the protein encoder is frozen
                        prot_features = self.load_embedding(prot_struc,self.device)
                    elif '_processed' in prot_struc: 
                        '''
                        use offline graph pdb embedding to speed up the training process if the protein encoder is not frozen
                        '''
                        # rank0_log('Use INTERMEDIATE OFFLINE PDB GRAPH EMBEDDING to speed up the fine-tuning process of protein encoder if the protein encoder is not frozen')
                        gpdb = torch.load(prot_struc)  # gpdb is a Dict
                        inputs = self.process_gpdb(gpdb, self.tokenizer)
                        self.model.to(self.device)
                        self.model.to(torch.float32) # for inference; for train with zero2;
                        # if 'zero2' in self.args.deepspeed:
                        #     self.model.to(torch.float32) # if using ZeRO==3, comment it; if using ZeRO==2, uncomment it 
                        # if 'zero3' in self.args.deepspeed:
                        #     self.model.encoder.to(torch.float16)
                        #     self.model.esm.to(torch.float16) # if using ZeRO==3, uncomment it; if using ZeRO==2, comment it
                        inputs = {k: v.to(device=self.device, non_blocking=True) if hasattr(v, 'to') else v for k, v in inputs.items()}
                        encoder_state = dict()
                        encoder_state['hidden_statess'] = self.model(**inputs, get_graph_emb=True, output_attentions=True)    
                        prot_features = encoder_state['hidden_statess'].to(torch.bfloat16) # when training, use bf16; when inference, use bf16
                        rank0_log(f'Prot2Text after forward: {self.model.encoder.fc0.weight}')
            elif prot_struc.endswith('.pdb') or prot_struc.endswith('.cif'):
                '''
                for inference with with raw pdb files, afdb files or cif files
                '''
                if 'esm_if1' in self.structure_tower_name.lower():
                    '''
                    there is a conflict between fair-esm and esm3 pacakge
                    '''
                    structure = esm2.inverse_folding.util.load_structure(prot_struc, 'A')
                    self.coords, seq = esm2.inverse_folding.util.extract_coords_from_structure(structure)#(428,3,3)
                    prot_features = esm2.inverse_folding.util.get_encoder_output(self.model, self.alphabet, self.coords).to(dtype=torch.float16, device=self.device) #torch.Size([428, 512])
                elif 'saprot' in self.structure_tower_name.lower() and 'concat' not in self.structure_tower_name.lower():
                    combined_seq = self.combine_struc_seq(prot_struc,chains=["A"])
                    inputs = self.tokenizer(combined_seq, return_tensors="pt")
                    inputs = {k: v.to(device=self.device) for k, v in inputs.items()}
                    outputs = self.model(inputs['input_ids'],[33])
                    prot_features = outputs['representations'][33]
                    prot_features = prot_features.to(torch.bfloat16)
                    # rank0_log(f'SaProt after forward: {self.model.layers[0].fc1.weight}')
                elif 'prot2text' in self.structure_tower_name.lower() and 'concat' not in self.structure_tower_name.lower():
                    '''
                    build graph pdb embedding from raw pdb for training if the protein encoder is not frozen
                    '''
                    gpdb = self.convertPDB2gpdb(prot_struc)
                    inputs = self.process_gpdb(gpdb, self.tokenizer)
                    self.model.to(self.device)
                    # if 'zero2' in self.args.deepspeed:
                    self.model.to(torch.float32)
                    # if 'zero3' in self.args.deepspeed:
                    #     self.model.encoder.to(torch.float32)
                    #     self.model.esm.to(torch.float32)
                    inputs = {k: v.to(device=self.device, non_blocking=True) if hasattr(v, 'to') else v for k, v in inputs.items()}
                    encoder_state = dict()
                    encoder_state['hidden_statess'] = self.model(**inputs, get_graph_emb=True, output_attentions=True)
                    prot_features = encoder_state['hidden_statess'].to(torch.float16)
                elif 'esm3' in self.structure_tower_name.lower():
                    from esm.models.esm3 import ESM3
                    from esm.sdk.api import ESM3InferenceClient, ESMProtein, GenerationConfig, SamplingConfig
                    from esm.utils.constants.models import ESM3_OPEN_SMALL
                    os.environ["TOKENIZERS_PARALLELISM"] = "false"
                    #load model
                    client = ESM3.from_pretrained(ESM3_OPEN_SMALL, device="cuda")

                    def get_per_residue_emb(pdb_path,client):
                        protein = ESMProtein.from_pdb(pdb_path)
                        protein_tensor = client.encode(protein)
                        output = client.forward_and_sample(protein_tensor, SamplingConfig(return_per_residue_embeddings=True))
                        return output.per_residue_embedding
                    
                    # import pdb;pdb.set_trace()
                    struc_embs = get_per_residue_emb(prot_struc, client)
                    prot_features = struc_embs.unsqueeze(0).to(torch.float16)
                    # print("ESM3 prot_features.shape:", prot_features.shape)
                    
        elif type(prot_struc) is list: 
            '''
            for inference with ICL data
            '''
            emb_list=[]
            for prot_f in prot_struc:
                emb = self.load_embedding(prot_f,self.device)
                emb_list.append(emb)
            # stacked_prot_features = torch.stack(emb_list)

            max_size = max(tensor.size(1) for tensor in emb_list)
            padded_emb_list = [
                    F.pad(tensor, (0, 0, 0, max_size - tensor.size(1)), mode='constant', value=0) 
                    for tensor in emb_list
                ]
            stacked_prot_features = torch.stack(padded_emb_list)
            prot_features = stacked_prot_features
        return prot_features

    @property
    def dummy_feature(self):
        return torch.zeros(1, self.dummy_feature_dim, device=self.device, dtype=self.dtype)

    @property
    def device(self):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    @property
    def dtype(self):
        return self.model.dtype

