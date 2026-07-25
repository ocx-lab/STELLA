import re
import copy
import torch
# from icecream import ic
import transformers
from typing import Dict, Optional, Sequence
from stella import conversation as conversation_lib
from stella.constants import IGNORE_INDEX
from stella.utils import rank0_log
from stella.mm_utils import tokenizer_prot_token
from stella.constants import DEFAULT_PROT_START_TOKEN, DEFAULT_PROT_END_TOKEN, DEFAULT_PROT_STRUC_TOKEN
from packaging import version
import tokenizers
IS_TOKENIZER_GREATER_THAN_0_14 = version.parse(tokenizers.__version__) >= version.parse('0.14')

def _tokenize_fn(strings: Sequence[str],
                 tokenizer: transformers.PreTrainedTokenizer) -> Dict:
    """Tokenize a list of strings."""
    tokenized_list = [
        tokenizer(
            text,
            return_tensors="pt",
            padding="longest", #max_length
            max_length=tokenizer.model_max_length,
            truncation=True,
        ) for text in strings
    ]
    input_ids = labels = [
        tokenized.input_ids[0] for tokenized in tokenized_list
    ]
    input_ids_lens = labels_lens = [
        tokenized.input_ids.ne(tokenizer.pad_token_id).sum().item()
        for tokenized in tokenized_list
    ]
    return dict(
        input_ids=input_ids,
        labels=labels,
        input_ids_lens=input_ids_lens,
        labels_lens=labels_lens,
    )


def _mask_targets(target, tokenized_lens, speakers):
    # cur_idx = 0
    cur_idx = tokenized_lens[0]
    tokenized_lens = tokenized_lens[1:]
    target[:cur_idx] = IGNORE_INDEX
    for tokenized_len, speaker in zip(tokenized_lens, speakers):
        if speaker == "human":
            target[cur_idx+2:cur_idx + tokenized_len] = IGNORE_INDEX
        cur_idx += tokenized_len

def _add_speaker_and_signal(header, source, get_conversation=True):
    """Add speaker and start/end signal on each round."""
    BEGIN_SIGNAL = "### "
    END_SIGNAL = "\n"
    conversation = header
    for sentence in source:
        from_str = sentence["from"]
        if from_str.lower() == "human":
            from_str = conversation_lib.default_conversation.roles[0]
        elif from_str.lower() == "gpt":
            from_str = conversation_lib.default_conversation.roles[1]
        else:
            from_str = 'unknown'
        sentence["value"] = (BEGIN_SIGNAL + from_str + ": " +
                             sentence["value"] + END_SIGNAL)
        if get_conversation:
            conversation += sentence["value"]
    conversation += BEGIN_SIGNAL
    return conversation

def preprocess_multimodal(
    sources: Sequence[str],
    data_args
) -> Dict:
    is_multimodal = data_args.is_multimodal
    if not is_multimodal:
        return sources

    for source in sources:
        for sentence in source:
            if DEFAULT_PROT_STRUC_TOKEN in sentence['value']:
                sentence['value'] = sentence['value'].replace(DEFAULT_PROT_STRUC_TOKEN, '').strip()
                sentence['value'] = DEFAULT_PROT_STRUC_TOKEN + '\n' + sentence['value']
                sentence['value'] = sentence['value'].strip()
                if "mmtag" in conversation_lib.default_conversation.prompt_version:
                    sentence['value'] = sentence['value'].replace(DEFAULT_PROT_STRUC_TOKEN, DEFAULT_PROT_START_TOKEN + DEFAULT_PROT_STRUC_TOKEN + DEFAULT_PROT_END_TOKEN)
                replace_token = DEFAULT_PROT_STRUC_TOKEN

                sentence["value"] = sentence["value"].replace(DEFAULT_PROT_STRUC_TOKEN, replace_token)

    return sources

def preprocess_multimodal_ICL(
    sources: Sequence[str],
    data_args
) -> Dict:
    is_multimodal = data_args.is_multimodal
    if not is_multimodal:
        return sources

    for source in sources:
        for sentence in source:
            if not isinstance(sentence['value'], (str, bytes)):
                raise TypeError(f"Expected a string or bytes-like object, got {type(sentence['value'])}")
            DEFAULT_PROT_STRUC_TOKEN_LIST = re.findall(r'<structure\d+>', sentence['value'])
            for s_tok in DEFAULT_PROT_STRUC_TOKEN_LIST:
                if s_tok in sentence['value']:
                    if "mmtag" in conversation_lib.default_conversation.prompt_version:
                        sentence['value'] = sentence['value'].replace(s_tok, DEFAULT_PROT_START_TOKEN + s_tok + DEFAULT_PROT_END_TOKEN)
                    replace_token = s_tok
                    sentence["value"] = sentence["value"].replace(s_tok, replace_token)
    return sources

def preprocess_llama_2(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    has_prot: bool = False
) -> Dict:
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}
    
    # Apply prompt templates
    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    # rank0_log(tokenizer)
    
    # Tokenize conversations

    if has_prot:
        # rank0_log('conversations_llama',conversations)
        input_ids = torch.stack([tokenizer_prot_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations], dim=0)
        # rank0_log('****1 input_ids_llama:',input_ids.shape)
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    targets = input_ids.clone()

    assert conv.sep_style == conversation_lib.SeparatorStyle.LLAMA_2

    # Mask targets
    sep = "[/INST] "
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())
        # rank0_log(f'total_len: {total_len}')

        rounds = conversation.split(conv.sep2)
        cur_len = 1
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            # rank0_log(f'parts: {parts}')
            if len(parts) != 2:
                break
            parts[0] += sep

            if has_prot:
                round_len = len(tokenizer_prot_token(rou, tokenizer))
                # rank0_log(f'i-round_len: {i}-{round_len}:')
                instruction_len = len(tokenizer_prot_token(parts[0], tokenizer)) - 2
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 2

            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

            cur_len += round_len
            # rank0_log(f'cur_len: {cur_len}')
        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(
                    f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                    f" (ignored)"
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
    )

def preprocess_llama_3_my(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    has_prot: bool = False
) -> Dict:
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}
    
    # Apply prompt templates
    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    # rank0_log(tokenizer)
    
    # Tokenize conversations

    if has_prot:
        # rank0_log(f'conversations_llama-3': {conversations})
        input_ids = torch.stack([tokenizer_prot_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations], dim=0)
        # rank0_log(f'****1 input_ids_llama3:{input_ids}')
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    targets = input_ids.clone()

    assert conv.sep_style == conversation_lib.SeparatorStyle.LLAMA_3

    # Mask targets
    sep = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    # rank0_log(f'*&*&*&{targets}')
    for conversation, target in zip(conversations, targets):
        # rank0_log(f'*&*&*&1:{target},{target.shape}') #torch.Size([64])
        '''
        tensor([128000, 128006,    882, 128007,    271,   -200,   6854,    499,   3041,
                757,    264,  11944,  73764,    315,    279,    734,  38632,    287,
                279,  13128,     30, 128009, 128006,  78191, 128007,    271,     34,
                4306,  18854,    288,    279,  18488,    315,  40769,    635,    505,
                33088,   2799,  71970,    483,    220,     20,  25279,    764,  24527,
                437,  14643,    349,    320,     47,  49045,      8,   1701,  62428,
                461,   3055,  59866,    439,    459,  17130,  35558,     13, 128009,
                128001]),torch.Size([64])
        '''
        # rank0_log(f'*&*&*&{tokenizer.pad_token_id}') # 128001
        total_len = int(target.ne(tokenizer.pad_token_id).sum())
        rank0_log(f'total_len: {total_len}') #63

        # rank0_log(f'conversation: {conversation}')
        # rounds = conversation.split("<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n")
        rounds = conversation.split(conv.sep2)
        # rank0_log(f'rounds: {rounds}')
        '''split("<|eot_id|><|end_of_text|>")
        ["<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n<structure>\nIs it feasible for you to give an extensive overview of the function linked to the protein?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nThis protein is transferred from male to female's hemolymph during mating, affecting egglaying and behavior after mating.", '']
        '''
        '''split("<|eot_id|>")
        ["<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n<structure>\nIs it feasible for you to give an extensive overview of the function linked to the protein?', "<|start_header_id|>assistant<|end_header_id|>\n\nThis protein is transferred from male to female's hemolymph during mating, affecting egglaying and behavior after mating.", '']
        '''
        '''split("<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n")
        ["<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n<structure>\nIs it feasible for you to give an extensive overview of the function linked to the protein?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nThis protein is transferred from male to female's hemolymph during mating, affecting egglaying and behavior after mating.<|eot_id|>"]
        '''
        '''
        ["<|begin_of_text|><|start_header_id|>system<|end_header_id|>You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.\nIf a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information.<|eot_id|><|start_header_id|>user<|end_header_id|><structure>\nCould you provide an in-depth explanation of the function associated with the protein?<|eot_id|> <|start_header_id|>assistant<|end_header_id|>Catalyzes the formation of 4-diphosphocytidyl-2-C-methyl-D-erythritol from CTP 2-C-methyl-D-erythritol 4-phosphate (MEP). ", '']
        '''
        cur_len = 1
        target[:cur_len] = IGNORE_INDEX
        # rank0_log(f'*&*&*&2:{target},{target.shape}') #torch.Size([64])
        '''
        tensor([  -100, 128006,    882, 128007,    271,   -200,   6854,    499,   3041,
                757,    264,  11944,  73764,    315,    279,    734,  38632,    287,
                279,  13128,     30, 128009, 128006,  78191, 128007,    271,     34,
                4306,  18854,    288,    279,  18488,    315,  40769,    635,    505,
                33088,   2799,  71970,    483,    220,     20,  25279,    764,  24527,
                437,  14643,    349,    320,     47,  49045,      8,   1701,  62428,
                461,   3055,  59866,    439,    459,  17130,  35558,     13, 128009,
                128001]),torch.Size([64])
        '''
        for i, rou in enumerate(rounds):
            # rank0_log(rou)
            if rou == "":
                break

            parts = rou.split(sep)
            rank0_log(f'parts-{i}: {parts}')
            '''
            ['\n<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n<structure>\nIs it feasible for you to give an extensive overview of the function linked to the protein?', "This protein is transferred from male to female's hemolymph during mating, affecting egglaying and behavior after mating."]
            '''
            '''
            ['\n<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n<structure>\nIs it feasible for you to give an extensive overview of the function linked to the protein?', "This protein is transferred from male to female's hemolymph during mating, affecting egglaying and behavior after mating.<|eot_id|>\n"]
            '''
            if len(parts) != 3:
                break
            parts[0] += sep
            if has_prot:
                round_len = len(tokenizer_prot_token(rou, tokenizer))
                # rank0_log(f'i-round_len: {i}-{round_len}:') #62
                instruction_len = len(tokenizer_prot_token(parts[0], tokenizer)) - 2 # to remove two special tokens
                # rank0_log(f'i-instruction_len: {i}-{instruction_len}:') #24
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 2

            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX
            # rank0_log(f'*&*&*&3:{target},{target.shape}') #torch.Size([64])
            '''
            tensor([  -100,   -100,   -100,   -100,   -100,   -100,   -100,   -100,   -100,
                    -100,   -100,   -100,   -100,   -100,   -100,   -100,   -100,   -100,
                    -100,   -100,   -100,   -100,   -100,   -100,   -100,    271,     34,
                    4306,  18854,    288,    279,  18488,    315,  40769,    635,    505,
                    33088,   2799,  71970,    483,    220,     20,  25279,    764,  24527,
                    437,  14643,    349,    320,     47,  49045,      8,   1701,  62428,
                    461,   3055,  59866,    439,    459,  17130,  35558,     13, 128009,
                    128001]),torch.Size([64])
            '''
            cur_len += round_len #63
            rank0_log(f'cur_len: {cur_len}')
        target[cur_len:] = IGNORE_INDEX
        # rank0_log(f'*&*&*&4:{target},{target.shape}') #torch.Size([64])
        '''
        tensor([  -100,   -100,   -100,   -100,   -100,   -100,   -100,   -100,   -100,
                -100,   -100,   -100,   -100,   -100,   -100,   -100,   -100,   -100,
                -100,   -100,   -100,   -100,   -100,   -100,   -100,    271,     34,
                4306,  18854,    288,    279,  18488,    315,  40769,    635,    505,
                33088,   2799,  71970,    483,    220,     20,  25279,    764,  24527,
                437,  14643,    349,    320,     47,  49045,      8,   1701,  62428,
                461,   3055,  59866,    439,    459,  17130,  35558,     13, 128009,
                -100]),torch.Size([64])
        '''

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(
                    f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                    f" (ignored)"
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
    )

# Below is the format of Llava-PP
def preprocess_llama_3(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    has_prot: bool = False
) -> Dict:
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

    # Apply prompt templates
    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    # Tokenize conversations

    if has_prot:
        input_ids = torch.stack(
            [tokenizer_prot_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations], dim=0)
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    targets = input_ids.clone()
    assert conv.sep_style == conversation_lib.SeparatorStyle.MPT

    # Mask targets
    sep = conv.sep + conv.roles[1]
    for conversation, target in zip(conversations, targets):
        # if tokenizer.pad_token_id == tokenizer.eos_token_id:
            # target[target == tokenizer.eos_token_id] = -300
        total_len = int(target.ne(tokenizer.pad_token_id).sum())

        rounds = conversation.split(conv.sep)
        re_rounds = [conv.sep.join(rounds[:3])]
        for conv_idx in range(3, len(rounds), 2):
            re_rounds.append(conv.sep.join(rounds[conv_idx:conv_idx + 2]))
        cur_len = 1
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(re_rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            if len(parts) != 2:
                break
            parts[0] += sep

            if has_prot:
                round_len = len(tokenizer_prot_token(rou, tokenizer))
                instruction_len = len(tokenizer_prot_token(parts[0], tokenizer))-2
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids)-2

            # When using augmentation data to continue training from stage2 ckpt, uncomment the following
            # if i > 0:
            #     round_len -= 1
            #     instruction_len -= 1

            target[cur_len: cur_len + instruction_len] = IGNORE_INDEX

            cur_len += round_len
        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(
                    f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                    f" (ignored)"
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
    )
    
def preprocess_mistral(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    has_prot: bool = False
) -> Dict:
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}
    
    # Apply prompt templates
    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    # rank0_log(tokenizer)
    
    # Tokenize conversations

    if has_prot:
        # rank0_log(f'conversations_mistral: {conversations}')
        '''
        ['<s>[INST] <structure>\nMay I inquire about a comprehensive depiction of the function encompassing the protein? [/INST]Specifically methylates the N4 position of cytidine in position 1402 (C1402) of 16S rRNA.</s>']
        '''
        '''In-context learning(ICL)
        ['<s>[INST] Here are the examples of protein structures along with their corresponding functional annotations:\n<structure1>\nDNA-dependent RNA polymerase catalyzes the transcription of DNA into RNA using the four ribonucleoside triphosphates as substrates.\n<structure2>\nDNA-dependent RNA polymerase catalyzes the transcription of DNA into RNA using the four ribonucleoside triphosphates as substrates.\n<structure3>\nDNA-dependent RNA polymerase catalyzes the transcription of DNA into RNA using the four ribonucleoside triphosphates as substrates.\nBased on the above examples, analyse the similarities and differences between the examples. Could you share a comprehensive breakdown of the function ascribed to the protein?\n<structure4>\n [/INST]DNA-dependent RNA polymerase catalyzes the transcription of DNA into RNA using the four ribonucleoside triphosphates as substrates.</s>']
        '''

        input_ids = torch.stack([tokenizer_prot_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations], dim=0)
        # rank0_log('****1 input_ids_llama:',input_ids.shape)
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    targets = input_ids.clone()

    assert conv.sep_style == conversation_lib.SeparatorStyle.MISTRAL

    # Mask targets
    sep = "[/INST]"
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())
        # rank0_log(f'total_len: {total_len}')
        rounds = conversation.split(conv.sep2) #</s>
        # rank0_log(f'rounds: {rounds}')
        '''
        ['<s>[INST] <structure>\nCould you share a comprehensive overview of the function ascribed to the protein? [/INST]One of the proteins that surrounds the polypeptide exit tunnel on the outside of the subunit.', '']
        '''
        cur_len = 1
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            # rank0_log(f'parts: {parts}')
            '''
            ['<s>[INST] <structure>\nCould you share a comprehensive overview of the function ascribed to the protein? ', 'One of the proteins that surrounds the polypeptide exit tunnel on the outside of the subunit.']
            '''
            if len(parts) != 2:
                break
            parts[0] += sep

            if has_prot:
                round_len = len(tokenizer_prot_token(rou, tokenizer))
                # rank0_log(f'i-round_len: {i}-{round_len}:')
                instruction_len = len(tokenizer_prot_token(parts[0], tokenizer)) - 2
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 2

            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

            cur_len += round_len
            # rank0_log(f'cur_len: {cur_len}')
        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(
                    f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                    f" (ignored)"
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
    )

def preprocess_phi_3_my(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    has_prot: bool = False
) -> Dict:
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}
    
    # Apply prompt templates
    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    # rank0_log(tokenizer)
    
    # Tokenize conversations

    if has_prot:
        # rank0_log(f'conversations_phi_3: {conversations}')
        input_ids = torch.stack([tokenizer_prot_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations], dim=0)
        # rank0_log('****1 input_ids_llama:',input_ids.shape)
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    targets = input_ids.clone()

    assert conv.sep_style == conversation_lib.SeparatorStyle.PHI_3

    # Mask targets
    sep = "<|end|>\n<|assistant|>\n"
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())
        # rank0_log(f'total_len: {total_len}')
        rounds = conversation.split(conv.sep)
        re_rounds = [conv.sep.join(rounds[:3])]  # system + user_prmpt + gpt_response
        # rank0_log(re_rounds)
        '''
        ['<|system|>\nYou are a helpful AI assistant.<|end|>\n<|user|>\n<structure>\nCan you provide a comprehensive elucidation of the function assigned to the protein?<|end|>\n<|assistant|>\nCatalyzes the oxidation of medium and long-chain aliphatic aldehydes to fatty acids. Active on a variety of saturated and unsaturated aliphatic aldehydes between 6 and 24 carbons in length. Responsible for conversion of the sphingosine 1-phosphate (S1P) degradation product hexadecenal to hexadecenoic acid.']
        '''
        for conv_idx in range(3, len(rounds), 2):
            # print('new re_rounds')
            re_rounds.append(conv.sep.join(rounds[conv_idx:conv_idx+2]))    # user + gpt
        # rank0_log(f'rounds: {rounds}')
        # rank0_log(f're_rounds: {re_rounds}')
        '''
        ['<|system|>\nYou are a helpful AI assistant.<|end|>\n<|user|>\n<structure>\nMay I inquire about a comprehensive explanation outlining the function of the protein?<|end|>\n<|assistant|>\nPlays a role in L-lactate utilization.', '']
        '''
        cur_len = 1
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(re_rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            # rank0_log(f'parts: {parts}')
            '''
            ['<|system|>\nYou are a helpful AI assistant.<|end|>\n<|user|>\n<structure>\nIs it feasible for you to provide an elaborate account of the function attributed to the protein?', 'Probable histone methyltransferase required for embryonic development.']
            '''
            if len(parts) != 2:
                break
            parts[0] += sep

            if has_prot:
                round_len = len(tokenizer_prot_token(rou, tokenizer))
                # rank0_log(f'i-round_len: {i}-{round_len}:')
                instruction_len = len(tokenizer_prot_token(parts[0], tokenizer)) - 2
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 2

            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

            cur_len += round_len
            # rank0_log(f'cur_len: {cur_len}')
        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(
                    f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                    f" (ignored)"
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
    )

# Below is the format of Llava-PP
def preprocess_phi_3(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    has_prot: bool = False
) -> Dict:
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

    # Apply prompt templates
    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    # Tokenize conversations

    if has_prot:
        input_ids = torch.stack([tokenizer_prot_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations], dim=0)
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    targets = input_ids.clone()
    assert conv.sep_style == conversation_lib.SeparatorStyle.MPT

    # Mask targets
    sep = conv.sep + conv.roles[1]
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())

        rounds = conversation.split(conv.sep)
        re_rounds = [conv.sep.join(rounds[:3])]  # system + user + gpt
        for conv_idx in range(3, len(rounds), 2):
            re_rounds.append(conv.sep.join(rounds[conv_idx:conv_idx+2]))    # user + gpt
        cur_len = 0
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(re_rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            if len(parts) != 2:
                break
            parts[0] += sep

            if has_prot:
                round_len = len(tokenizer_prot_token(rou, tokenizer))
                instruction_len = len(tokenizer_prot_token(parts[0], tokenizer)) - 1
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 1

            if i == 0:
                round_len += 1
                instruction_len += 1
            else:
                round_len -= 2
                instruction_len -= 2

            if i != 0 and getattr(tokenizer, 'legacy', False) and IS_TOKENIZER_GREATER_THAN_0_14:
                round_len += 1
                instruction_len += 1

            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

            cur_len += round_len
        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(
                    f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                    f" (ignored)"
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
    )
    
def preprocess_gemma(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    has_prot: bool = False
) -> Dict:
    # print('&&& preprocess_gemma')
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}
    # Apply prompt templates
    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())
    if has_prot:
        # rank0_log('conversations_gemma',conversations)
        input_ids = torch.stack([tokenizer_prot_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations], dim=0)
        # rank0_log('****1 input_ids_gemma:',input_ids.shape)
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    targets = input_ids.clone()
    
    assert conv.sep_style == conversation_lib.SeparatorStyle.GEMMA
    # Mask targets
    sep = "<end_of_turn>\n<start_of_turn>model\n"
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())
        # rank0_log(f'total_len: {total_len}')
        # rank0_log(f'conversation: {conversation}')
        # rank0_log(f'target: {target}')
        rounds = conversation.split(conv.sep2)
        # rank0_log(f'rounds: {rounds}')
        cur_len = 1
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(rounds):
            if rou == "":
                break
            # rank0_log(f'rou: {rou}')
            parts = rou.split(sep)
            # rank0_log(f'parts: {parts}')
            if len(parts) != 2:
                break
            if i != 0:
                parts[0] = "\n<start_of_turn>user\n" + parts[0]
            parts[0] += sep
            # rank0_log(f'parts[0]: {parts[0]}')

            if has_prot:
                round_len = len(tokenizer_prot_token(rou, tokenizer))
                # rank0_log(f'i-round_len: {i}-{round_len}:')
                instruction_len = len(tokenizer_prot_token(parts[0], tokenizer)) - 2
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 2

            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

            cur_len += round_len
            # rank0_log(f'cur_len: {cur_len}')
        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(
                    f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                    f" (ignored)"
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
    )
    
def preprocess_galactica(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    has_prot: bool = False
) -> Dict:
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}
    
    # Apply prompt templates
    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    # Tokenize conversations
    if has_prot:
        # rank0_log('conversations_with_sequence:',conversations)
        input_ids = torch.stack([tokenizer_prot_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations], dim=0)
        # print('***input_ids_galactica_with_torch_stack_after_tokenizer_prot_token:', input_ids.shape) ##torch.Size([1,len])
    else:
        rank0_log('conversations_without_sequence:',conversations)
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    targets = input_ids.clone()
    
    assert conv.sep_style == conversation_lib.SeparatorStyle.GALACTICA

    # Mask targets
    sep = "[/INST] "
    # sep = conv.sep + conv.roles[1] + ": "
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())
        # rank0_log('total_len',total_len)
        
        rounds = conversation.split(conv.sep2)
        # rank0_log('rounds', rounds)
        cur_len = 1
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            # rank0_log('parts',parts)
            if len(parts) != 2:
                break
            parts[0] += sep

            if has_prot:
                round_len = len(tokenizer_prot_token(rou, tokenizer))
                # rank0_log('{}-round_len: '.format(i),round_len)
                instruction_len = len(tokenizer_prot_token(parts[0], tokenizer)) - 2
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 2

            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

            cur_len += round_len
            # rank0_log('cur_len: ',cur_len)
        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(
                    f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                    f" (ignored)"
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
        # attention_mask=input_ids.ne(tokenizer.pad_token_id), # need to fix
    )

def preprocess_v1(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    has_prot: bool = False
) -> Dict:
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

    # Apply prompt templates
    conversations = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    # Tokenize conversations

    if has_prot:
        input_ids = torch.stack([tokenizer_prot_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations], dim=0)
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    targets = input_ids.clone()

    assert conv.sep_style == conversation_lib.SeparatorStyle.TWO

    # Mask targets
    sep = conv.sep + conv.roles[1] + ": "
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())

        rounds = conversation.split(conv.sep2)
        cur_len = 1
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            if len(parts) != 2:
                break
            parts[0] += sep

            if has_prot:
                round_len = len(tokenizer_prot_token(rou, tokenizer))
                instruction_len = len(tokenizer_prot_token(parts[0], tokenizer)) - 2
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 2

            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

            cur_len += round_len
        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(
                    f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                    f" (ignored)"
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
    )

def preprocess_plain(
    sources: Sequence[str],
    tokenizer: transformers.PreTrainedTokenizer,
) -> Dict:
    # Add end signal and concatenate together
    conversations = []

    for source in sources:        
        assert len(source) == 2
        # assert DEFAULT_PROT_STRUC_TOKEN in source[0]['value']
        if DEFAULT_PROT_STRUC_TOKEN in source[0]['value']:
            source[0]['value'] = DEFAULT_PROT_STRUC_TOKEN 
        # conversation = source[0]['value'] + '\nThe function of this protein is: ' + source[1]['value'] + conversation_lib.default_conversation.sep
        conversation = source[0]['value'] + source[1]['value'] + conversation_lib.default_conversation.sep
        conversations.append(conversation)
        # rank0_log(f'***conversations:{conversations}')
    # tokenize conversations
    input_ids = [tokenizer_prot_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations]
    # print('***1',input_ids)
    targets = copy.deepcopy(input_ids)
    for target, source in zip(targets, sources):
        # print('***2',target,source)
        tokenized_len = len(tokenizer_prot_token(source[0]['value'], tokenizer))
        # print('***3',tokenized_len)
        target[:tokenized_len] = IGNORE_INDEX
        # print('***4',target)

    return dict(input_ids=input_ids, labels=targets)

def preprocess(
    sources: Sequence[str],
    tokenizer: transformers.PreTrainedTokenizer,
    has_prot: bool = False
) -> Dict:
    """
    Given a list of sources, each is a conversation list. This transform:
    1. Add signal '### ' at the beginning each sentence, with end signal '\n';
    2. Concatenate conversations together;
    3. Tokenize the concatenated conversation;
    4. Make a deepcopy as the target. Mask human words with IGNORE_INDEX.
    """
    if conversation_lib.default_conversation.sep_style == conversation_lib.SeparatorStyle.PLAIN:
        return preprocess_plain(sources, tokenizer)
    if conversation_lib.default_conversation.sep_style == conversation_lib.SeparatorStyle.MPT: # use the format of LLava-PP
        if conversation_lib.default_conversation.prompt_version == 'llama_3':
            # rank0_log('Using the format of LLava-PP for llama_3')
            return preprocess_llama_3(sources, tokenizer, has_prot=has_prot)
        if conversation_lib.default_conversation.prompt_version == 'phi_3':
            # rank0_log('Using the format of LLava-PP for phi_3')
            return preprocess_phi_3(sources, tokenizer, has_prot=has_prot)
    if conversation_lib.default_conversation.sep_style == conversation_lib.SeparatorStyle.LLAMA_2:
        return preprocess_llama_2(sources, tokenizer, has_prot=has_prot)
    if conversation_lib.default_conversation.sep_style == conversation_lib.SeparatorStyle.LLAMA_3:
        return preprocess_llama_3_my(sources, tokenizer, has_prot=has_prot)
    if conversation_lib.default_conversation.sep_style == conversation_lib.SeparatorStyle.MISTRAL:
        return preprocess_mistral(sources, tokenizer, has_prot=has_prot)
    if conversation_lib.default_conversation.sep_style == conversation_lib.SeparatorStyle.PHI_3:
        return preprocess_phi_3_my(sources, tokenizer, has_prot=has_prot)
    if conversation_lib.default_conversation.sep_style == conversation_lib.SeparatorStyle.GEMMA:
        return preprocess_gemma(sources, tokenizer, has_prot=has_prot)
    if conversation_lib.default_conversation.sep_style == conversation_lib.SeparatorStyle.GALACTICA:
        return preprocess_galactica(sources, tokenizer, has_prot=has_prot)
    if conversation_lib.default_conversation.prompt_version.startswith("v1"):
        return preprocess_v1(sources, tokenizer, has_prot=has_prot)
    
    # add end signal and concatenate together, when using "default_alpaca" conv mode
    conversations = []
    for source in sources:
        header = f"{conversation_lib.default_conversation.system}\n\n"
        conversation = _add_speaker_and_signal(header, source)
        conversations.append(conversation)
    # tokenize conversations
    def get_tokenize_len(prompts):
        return [len(tokenizer_prot_token(prompt, tokenizer)) for prompt in prompts]

    if has_prot:
        input_ids = torch.stack([tokenizer_prot_token(prompt, tokenizer, return_tensors='pt') for prompt in conversations], dim=0)
    else:
        conversations_tokenized = _tokenize_fn(conversations, tokenizer)
        input_ids = conversations_tokenized["input_ids"]

    targets = copy.deepcopy(input_ids)
    for target, source in zip(targets, sources):
        if has_prot:
            tokenized_lens = get_tokenize_len([header] + [s["value"] for s in source])
        else:
            tokenized_lens = _tokenize_fn([header] + [s["value"] for s in source], tokenizer)["input_ids_lens"]
        speakers = [sentence["from"] for sentence in source]
        _mask_targets(target, tokenized_lens, speakers)

    return dict(input_ids=input_ids, 
                labels=targets,
                # attention_mask=input_ids.ne(tokenizer.pad_token_id) # need to fix
                )