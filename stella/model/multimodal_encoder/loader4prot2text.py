import torch
from typing import Dict
from Prot2Text.prot2text_model.Model import Prot2TextModel
from Prot2Text.prot2text_model.tokenization_prot2text import Prot2TextTokenizer 
from transformers import PretrainedConfig, AutoConfig, GPT2Config

def load_prot2text(model_path):
    def upgrade_state_dict(state_dict):                    
        import re
        """Remove prefixes 'model.prot_struc_tower.model.'."""
        prefixes = ["model.prot_struc_tower.model."]
        pattern = re.compile("^" + "|".join(prefixes))
        state_dict = {pattern.sub("", name): param for name, param in state_dict.items()}
        return state_dict
    
    tokenizer = Prot2TextTokenizer.from_pretrained(model_path)
    SPECIAL_TOKEN = '<|graph_token|>'
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = 50256
    tokenizer.add_tokens([SPECIAL_TOKEN])
    SPECIAL_TOKEN = '<|stop_token|>'
    tokenizer.add_tokens([SPECIAL_TOKEN])
    tokenizer.eos_token = '<|stop_token|>'
    tokenizer.eos_token_id = 50258
    tokenizer.bos_token_id = 50257
    
    config_model = PretrainedConfig(
        _name_or_path='prot2text',
        prot2text_version="1.1",
        cross_esm_graph=True,
        esm=True,
        esm_model_name="facebook/esm2_t33_650M_UR50D",
        gpt_model_name="gpt2",
        rgcn=True,
        rgcn_input_dim = 67,
        rgcn_n_layers = 6,
        decoder_start_token_id = 50257,
        eos_token_id = 50258,
        max_new_tokens = 256,
        no_repeat_ngram_size = 3,
        # early_stopping = True,
        # length_penalty = 2.0,
        # num_beams = 1,
        pad_token_id = 50256,
        bos_token_id = 50257
        )
    esm_config = AutoConfig.from_pretrained(config_model.esm_model_name).to_dict()
    config_model.esm_config = esm_config

    gpt_config = GPT2Config.from_pretrained(config_model.gpt_model_name,
                                            _name_or_path= config_model.gpt_model_name,
                                            is_encoder_decoder=True,
                                            use_cache=False,
                                            add_cross_attention=True,
                                            bos_token_id=config_model.bos_token_id,
                                            decoder_start_token_id=config_model.decoder_start_token_id,
                                            eos_token_id=config_model.eos_token_id,
                                            max_new_tokens=config_model.max_new_tokens,
                                            pad_token_id=50256,
                                            vocab_size=50259,
                                            num_beams=1,
                                            max_length=256,
                                            min_length=1
                                        )
    # gpt_config.max_new_tokens = 256
    gpt_config.prot2text_version = config_model.prot2text_version
    config_model.gpt_config = gpt_config.to_dict()
    
    model = Prot2TextModel(config=config_model)
    print(model.state_dict()['encoder.batchnorm_final.weight'])

    weights = torch.load(model_path + '/pytorch_model.bin')
    weights = upgrade_state_dict(weights)
    load_weights(model, weights)

    return model, tokenizer


def load_weights(model, weights):
    model_dict = model.state_dict()

    unused_params = []
    missed_params = list(model_dict.keys())

    for k, v in weights.items():
        if k in model_dict.keys():
            model_dict[k] = v
            missed_params.remove(k)

        else:
            unused_params.append(k)

    if len(missed_params) > 0:
        print(f"\033[31mSome weights of {type(model).__name__} were not "
              f"initialized from the model checkpoint: {missed_params}\033[0m")

    if len(unused_params) > 0:
        print(f"\033[31mSome weights of the model checkpoint were not used: {unused_params}\033[0m")

    model.load_state_dict(model_dict, strict=False)

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path", type=str, help="path to the Prot2Text model")
    args = parser.parse_args()
    load_prot2text(args.model_path)
    