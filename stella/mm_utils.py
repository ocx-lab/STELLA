from PIL import Image
from io import BytesIO
import base64
import re
import torch
from transformers import StoppingCriteria
from stella.utils import rank0_log
from stella.constants import PROT_TOKEN_INDEX, DEFAULT_PROT_STRUC_TOKEN


def tokenizer_prot_token(prompt, tokenizer, PROT_TOKEN_INDEX=PROT_TOKEN_INDEX, return_tensors=None):
    DEFAULT_PROT_STRUC_TOKEN_LIST = re.findall(r'<structure\d+>', prompt)
    if DEFAULT_PROT_STRUC_TOKEN in prompt: # <structure> is the placeholder in the original data
        prompt_chunks = [tokenizer(chunk).input_ids for chunk in prompt.split(DEFAULT_PROT_STRUC_TOKEN)]
    elif any(keyword in prompt for keyword in DEFAULT_PROT_STRUC_TOKEN_LIST):
        # print('prompt:',prompt)
        pattern = "|".join(map(re.escape, DEFAULT_PROT_STRUC_TOKEN_LIST))
        # print('chunk:',[chunk for chunk in re.split(pattern, prompt)])
        prompt_chunks = [tokenizer(chunk, padding="longest", truncation=True).input_ids for chunk in re.split(pattern, prompt)]
        # print('prompt_chunks:',prompt_chunks)
    else:
        # print('('&&&***')',prompt)
        prompt_chunks = [tokenizer(prompt, padding="longest", truncation=True).input_ids]

    def insert_separator(X, sep):
        # print('X',X)
        # print('ele',[ele for sublist in zip(X, [sep]*len(X)) for ele in sublist])
        return [ele for sublist in zip(X, [sep]*len(X)) for ele in sublist][:-1]

    input_ids = []
    offset = 0

    if len(prompt_chunks) > 0 and len(prompt_chunks[0]) > 0 and prompt_chunks[0][0] == tokenizer.bos_token_id:
        if any(keyword in tokenizer.name_or_path.lower()  for keyword in ['gemma', 'mistral']):
            # rank0_log("Using gemma or mistral, offset is setup to 1")
            offset = 1
        if any(keyword in tokenizer.name_or_path.lower()  for keyword in ['llama-2', 'llama2', 'llama_2', 'biomedgpt']):
            offset = 1
        if any(keyword in tokenizer.name_or_path.lower()  for keyword in ['llama-3', 'llama3', 'llama_3']):
            # rank0_log("Using llama-3, offset is setup to 1")
            offset = 1
        input_ids.append(prompt_chunks[0][0])

    for x in insert_separator(prompt_chunks, [PROT_TOKEN_INDEX] * (offset + 1)):
        input_ids.extend(x[offset:])
        # print('2.',input_ids)

    if return_tensors is not None:
        if return_tensors == 'pt':
            # print('***input_ids_shape_after_tokenizer_prot_token:',torch.tensor(input_ids, dtype=torch.long).shape) #torch.Size([len])
            return torch.tensor(input_ids, dtype=torch.long)
        raise ValueError(f'Unsupported tensor type: {return_tensors}')
    # print('input_ids_length_after_tokenizer_prot_token',len(input_ids))
    return input_ids


def get_model_name_from_path(model_path):
    model_path = model_path.strip("/")
    model_paths = model_path.split("/")
    if model_paths[-1].startswith('checkpoint-'):
        return model_paths[-3], model_paths[-2] + "_" + model_paths[-1]
    else:
        return model_paths[-2], model_paths[-1]

class KeywordsStoppingCriteria(StoppingCriteria):
    def __init__(self, keywords, tokenizer, input_ids):
        self.keywords = keywords
        self.keyword_ids = []
        self.max_keyword_len = 0
        self.tokenizer = tokenizer

        # Convert keywords to input IDs and calculate the maximum keyword length
        for keyword in keywords:
            cur_keyword_ids = tokenizer(keyword).input_ids
            if len(cur_keyword_ids) > 1 and cur_keyword_ids[0] == tokenizer.bos_token_id:
                cur_keyword_ids = cur_keyword_ids[1:]
            if len(cur_keyword_ids) > self.max_keyword_len:
                self.max_keyword_len = len(cur_keyword_ids)
            self.keyword_ids.append(torch.tensor(cur_keyword_ids))

        self.start_len = input_ids.shape[1]

    def __call__(self, output_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        # Move keyword IDs to the same device as output_ids
        self.keyword_ids = [keyword_id.to(output_ids.device) for keyword_id in self.keyword_ids]

        # Calculate the offset to check the end of the sequence for keyword matches
        offset = min(output_ids.shape[1] - self.start_len, self.max_keyword_len)

        # Check each sample in the batch
        for batch_idx in range(output_ids.shape[0]):
            for keyword_id in self.keyword_ids:
                truncated_output_ids = output_ids[batch_idx, -keyword_id.shape[0]:]
                if torch.equal(truncated_output_ids, keyword_id):
                    return True

            # Decode the relevant portion of the output and check for keyword presence
            outputs = self.tokenizer.decode(output_ids[batch_idx, -offset:], skip_special_tokens=True)
            for keyword in self.keywords:
                if keyword in outputs:
                    return True

        return False
# ===========
# class KeywordsStoppingCriteria(StoppingCriteria):
#     def __init__(self, keywords, tokenizer, input_ids):
#         self.keywords = keywords
#         self.keyword_ids = []
#         self.max_keyword_len = 0
#         for keyword in keywords:
#             cur_keyword_ids = tokenizer(keyword).input_ids
#             if len(cur_keyword_ids) > 1 and cur_keyword_ids[0] == tokenizer.bos_token_id:
#                 cur_keyword_ids = cur_keyword_ids[1:]
#             if len(cur_keyword_ids) > self.max_keyword_len:
#                 self.max_keyword_len = len(cur_keyword_ids)
#             self.keyword_ids.append(torch.tensor(cur_keyword_ids))
#         self.tokenizer = tokenizer
#         self.start_len = input_ids.shape[1]

#     def call_for_batch(self, output_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
#         offset = min(output_ids.shape[1] - self.start_len, self.max_keyword_len)
#         self.keyword_ids = [keyword_id.to(output_ids.device) for keyword_id in self.keyword_ids]
#         for keyword_id in self.keyword_ids:
#             truncated_output_ids = output_ids[0, -keyword_id.shape[0]:]
#             if torch.equal(truncated_output_ids, keyword_id):
#                 return True
#         outputs = self.tokenizer.batch_decode(output_ids[:, -offset:], skip_special_tokens=True)[0]
#         for keyword in self.keywords:
#             if keyword in outputs:
#                 return True
#         return False

#     def __call__(self, output_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
#         outputs = []
#         for i in range(output_ids.shape[0]):
#             outputs.append(self.call_for_batch(output_ids[i].unsqueeze(0), scores))
#         return all(outputs)
    # ===========
    # def __init__(self, keywords, tokenizer, input_ids):
    #     self.keywords = keywords
    #     self.keyword_ids = []
    #     self.max_keyword_len = 0
    #     for keyword in keywords:
    #         cur_keyword_ids = tokenizer(keyword).input_ids
    #         if len(cur_keyword_ids) > 1 and cur_keyword_ids[0] == tokenizer.bos_token_id:
    #             cur_keyword_ids = cur_keyword_ids[1:]
    #         if len(cur_keyword_ids) > self.max_keyword_len:
    #             self.max_keyword_len = len(cur_keyword_ids)
    #         self.keyword_ids.append(torch.tensor(cur_keyword_ids))
    #     self.tokenizer = tokenizer
    #     self.start_len = input_ids.shape[1]

    # def __call__(self, input_ids, scores):
    #     generated_sequence = input_ids[0][self.start_len:].tolist()
    #     for keyword_id in self.keyword_ids:
    #         if self._is_subsequence(generated_sequence, keyword_id.tolist()):
    #             return True
    #     return False

    # def _is_subsequence(self, sequence, subsequence):
    #     len_subseq = len(subsequence)
    #     if len_subseq > len(sequence):
    #         return False
    #     for i in range(len(sequence) - len_subseq + 1):
    #         if sequence[i:i+len_subseq] == subsequence:
    #             return True
    #     return False
