import os
import re
import base64
from io import BytesIO
import dataclasses
from enum import auto, Enum
from typing import List, Tuple
from stella.constants import DEFAULT_PROT_STRUC_TOKEN

class SeparatorStyle(Enum):
    """Different separator style."""
    SINGLE = auto()
    TWO = auto()
    MPT = auto()
    PLAIN = auto()
    LLAMA_2 = auto()
    LLAMA_3 = auto()
    MISTRAL = auto()
    PHI_3 = auto()
    GEMMA = auto()
    GALACTICA = auto()
    BIOMEDLM = auto()


@dataclasses.dataclass
class Conversation:
    """A class that keeps all conversation history."""
    system: str
    roles: List[str]
    messages: List[List[str]]
    offset: int
    sep_style: SeparatorStyle = SeparatorStyle.SINGLE
    sep: str = "###"
    sep2: str = None
    prompt_version: str = "Unknown"

    skip_next: bool = False

    def get_prompt(self):
        messages = self.messages
        if len(messages) > 0 and type(messages[0][1]) is tuple:
            messages = self.messages.copy()
            init_role, init_msg = messages[0].copy()
            if DEFAULT_PROT_STRUC_TOKEN in init_msg[0]:
                init_msg = init_msg[0].replace(DEFAULT_PROT_STRUC_TOKEN, "").strip()
                if 'mmtag' in self.prompt_version:
                    messages[0] = (init_role, init_msg)
                    messages.insert(0, (self.roles[0], f"[START_PROT]{DEFAULT_PROT_STRUC_TOKEN}[END_PROT]"))
                    messages.insert(1, (self.roles[1], "Received."))
                else:
                    messages[0] = (init_role, f"{DEFAULT_PROT_STRUC_TOKEN}\n" + init_msg)
                print('messages[0]',messages[0])

            DEFAULT_PROT_STRUC_TOKEN_LIST = re.findall(r'<structure\d+>', init_msg[0])
            if any(keyword in init_msg[0] for keyword in DEFAULT_PROT_STRUC_TOKEN_LIST):
                print('Using ICL data')
                pattern = "|".join(map(re.escape, DEFAULT_PROT_STRUC_TOKEN_LIST))
                messages[0] = (init_role, init_msg[0])
                print('messages[0]-ICL',messages[0])

        if self.sep_style == SeparatorStyle.SINGLE:
            ret = self.system + self.sep
            for role, message in messages:
                if message:
                    if type(message) is tuple:
                        message, _, _ = message
                    ret += role + ": " + message + self.sep
                else:
                    ret += role + ":"
        elif self.sep_style in [SeparatorStyle.TWO, SeparatorStyle.GALACTICA, SeparatorStyle.BIOMEDLM]:
            seps = [self.sep, self.sep2]
            ret = self.system + seps[0]
            for i, (role, message) in enumerate(messages):
                if message:
                    if type(message) is tuple:
                        message, _, _ = message
                    ret += role + ": " + message + seps[i % 2]
                else:
                    ret += role + ":"
        elif self.sep_style == SeparatorStyle.MPT:
            ret = self.system + self.sep
            for role, message in messages:
                if message:
                    if type(message) is tuple:
                        message, _, _ = message
                    ret += role + message + self.sep
                else:
                    ret += role
        elif self.sep_style == SeparatorStyle.PLAIN:
            seps = [self.sep, self.sep2]
            ret = self.system
            for i, (role, message) in enumerate(messages):
                if message:
                    if type(message) is tuple:
                        message, _, _ = message
                    ret += message + seps[i % 2]
                else:
                    ret += ""
            print('$$$$$',ret)
        elif self.sep_style == SeparatorStyle.LLAMA_2:
            wrap_sys = lambda msg: f"<<SYS>>\n{msg}\n<</SYS>>\n\n"
            wrap_inst = lambda msg: f"[INST] {msg} [/INST]"
            ret = ""

            for i, (role, message) in enumerate(messages):
                if i == 0:
                    assert message, "first message should not be none"
                    assert role == self.roles[0], "first message should come from user"
                if message:
                    if type(message) is tuple:
                        message, _, _ = message
                    if i == 0: 
                        message = wrap_sys(self.system) + message
                    if i % 2 == 0:
                        message = wrap_inst(message)
                        ret += self.sep + message
                    else:
                        ret += " " + message + " " + self.sep2
                else:
                    ret += ""
            ret = ret.lstrip(self.sep)
        elif self.sep_style == SeparatorStyle.LLAMA_3:
            wrap_sys = lambda msg: f"<|start_header_id|>system<|end_header_id|>\n\n{msg}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
            wrap_inst = lambda msg: f"<|start_header_id|>user<|end_header_id|>\n\n{msg}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"

            ret = ""
            # messages: [['user', '<structure>\nIs it feasible for you to offer a comprehensive account of the function ascribed to the protein?'], ['assistant', 'Catalyzes the interconversion of 2-phosphoglycerate and 3-phosphoglycerate.']]
            for i, (role, message) in enumerate(messages):
                if i == 0:
                    assert message, "first message should not be none"
                    assert role == self.roles[0], "first message should come from user"
                if message:
                    if type(message) is tuple:
                        message, _, _ = message
                    if i == 0:
                        message = "<|begin_of_text|>" + wrap_inst(message)
                    if i % 2 == 0:
                        message = message
                        ret += message
                    else:
                        ret += message + "<|eot_id|><|end_of_text|>"
                else:
                    ret += ""
            # print("ret_llama3:",ret)
        elif self.sep_style == SeparatorStyle.MISTRAL:
            wrap_inst = lambda msg: f"[INST] {msg} [/INST]"
            ret = ""

            for i, (role, message) in enumerate(messages):
                if i == 0:
                    assert message, "first message should not be None"
                    assert role == self.roles[0], "first message should come from USER"
                if message:
                    if type(message) is tuple:
                        message, _, _ = message
                    if i % 2 == 0:
                        message = wrap_inst(message)
                        if i == 0:
                            ret += self.sep + message
                        else:
                            ret += message
                    else:
                        ret += message + self.sep2
                else:
                    ret += ""
            # print('ret_mistral:',ret)
            '''            	
            <s>[INST] <structure>
            Can you furnish the gene ontology terms associated with the protein? [/INST]peroxisome; (S)-2-hydroxy-acid oxidase activity; FMN binding; oxidative photosynthetic carbon pathway; response to other organism</s>[INST] Can you furnish a comprehensive analysis of the function encompassing the protein? [/INST]Catalyzes the oxidation of glycolate to glyoxylate, with a reduction of O2 to H2O2. Is a key enzyme in photorespiration in green plants (Probable). To a lesser extent, is also able to use L-lactate and 2-hydroxbyutanoate as substrate in vitro, but shows almost no activity with L-mandelate.</s>[INST] Please provide me with a selection of keywords that are associated with the protein. [/INST]3D-structure; Acetylation; Direct protein sequencing; Flavoprotein; FMN; Glycolate pathway; Oxidoreductase; Peroxisome; Photorespiration; Reference proteome</s>
            
             <s>[INST] <structure>  augmented data
            What is the main function of this protein? [/INST]The main function of this protein is to remove an inhibitor of calcium-triggered exocytosis during the maturation of secretory granules.</s>[INST] Can you explain the context of this protein's function? [/INST]Sure! This protein is involved in the pathway that sorts and matures secretory granules, which are responsible for storing and releasing neurotransmitters in the brain. During the maturation process, this protein helps to remove an inhibitor of calcium-triggered exocytosis, allowing the granules to release their contents more effectively.</s>[INST] What is the inhibitor that this protein removes? [/INST]The inhibitor is probably synaptotagmin-4, which is a protein that inhibits the release of neurotransmitters from secretory granules.</s>
            '''
        elif self.sep_style == SeparatorStyle.PHI_3:
            wrap_sys = lambda msg: f"<|system|>\n{msg}<|end|>\n"
            wrap_inst = lambda msg: f"<|user|>\n{msg}<|end|>\n<|assistant|>\n"
            ret = ""
            '''
            [['<|user|>', '<structure>\nCould you share a comprehensive breakdown of the function ascribed to the protein?'], ['<|assistant|>', "Nuclease that resolves Holliday junction intermediates in genetic recombination. Cleaves the cruciform structure in supercoiled DNA by nicking to strands with the same polarity at sites symmetrically opposed at the junction in the homologous arms and leaves a 5'-terminal phosphate and a 3'-terminal hydroxyl group."]]
            '''
            for i, (role, message) in enumerate(messages):
                if i == 0:
                    assert message, "first message should not be None"
                    assert role == self.roles[0], "first message should come from USER"
                if message:
                    if type(message) is tuple:
                        message, _, _ = message
                    if i % 2 == 0:
                        message = wrap_inst(message)
                        if i == 0:
                            ret += wrap_sys(self.system) + message
                        else:
                            ret += message
                    else:
                        ret += message + self.sep
                else:
                    ret += ""
            print('ret_phi',ret)
            '''
            <|system|>
            You are a helpful AI assistant.<|end|>
            <|user|>
            <structure>
            Can you furnish a detailed overview of the function linked to the protein?<|end|>
            <|assistant|>
            Upon acetylcholine binding, the AChR responds by an extensive change in conformation that affects all subunits and leads to opening of an ion-conducting channel across the plasma membrane.<|end|>
            '''
        elif self.sep_style == SeparatorStyle.GEMMA:
            wrap_sys = lambda msg: f"<start_of_turn>system\n{msg}<end_of_turn>\n"
            wrap_inst = lambda msg: f"<start_of_turn>user\n{msg}<end_of_turn>\n<start_of_turn>model\n"
            ret = ""

            for i, (role, message) in enumerate(messages):
                if i == 0:
                    assert message, "first message should not be none"
                    assert role == self.roles[0], "first message should come from user"
                if message:
                    if type(message) is tuple:
                        message, _, _ = message
                    if i % 2 == 0:
                        message = wrap_inst(message)
                        if i == 0: 
                            message = wrap_sys(self.system) + message
                            ret += self.sep + message
                        else:
                            ret += message
                    else:
                        ret += message + self.sep2
                else:
                    ret += ""
            # print('*****',ret)
            '''
            <bos><start_of_turn>system
            <end_of_turn>

            <start_of_turn>user
            <structure>
            Could you share a detailed analysis of the function attributed to the protein?<end_of_turn>
            <start_of_turn>model
            Catalyzes the oxidation of 5,10-methylenetetrahydrofolate to 5,10-methenyltetrahydrofolate and then the hydrolysis of 5,10-methenyltetrahydrofolate to 10-formyltetrahydrofolate.<eos>
            <start_of_turn>user
            May I request the gene ontology terms linked to the protein?<end_of_turn>
            <start_of_turn>model
            methenyltetrahydrofolate cyclohydrolase activity; methylenetetrahydrofolate dehydrogenase (NADP+) activity; histidine biosynthetic process; methionine biosynthetic process; purine nucleotide biosynthetic process; tetrahydrofolate interconversion<eos>
            <start_of_turn>user
            Can you provide me with some keywords that pertain to the protein?<end_of_turn>
            <start_of_turn>model
            Amino-acid biosynthesis; Histidine biosynthesis; Hydrolase; Methionine biosynthesis; Multifunctional enzyme; NADP; One-carbon metabolism; Oxidoreductase; Purine biosynthesis; Reference proteome<eos>
            '''
        else:
            raise ValueError(f"Invalid style: {self.sep_style}")

        return ret

    def append_message(self, role, message):
        self.messages.append([role, message])

    def get_pdb_files(self):
        pdb_files = []
        # print('&&&',self.messages)
        for i, (role, msg) in enumerate(self.messages[self.offset:]):
            # print('^^^^',msg)
            if i % 2 == 0:
                if type(msg) is tuple:
                    msg, pdb_file, pdb_selected_chain = msg
                    pdb_files.append(pdb_file)
        return pdb_files

    def to_gradio_chatbot(self):
        ret = []
        for i, (role, msg) in enumerate(self.messages[self.offset:]):
            if i % 2 == 0:
                if type(msg) is tuple:
                    # print(f'1: {msg}')
                    msg, pdb_file, pdb_selected_chain = msg
                    prot_id = "AFDB_ID" if "AF" in pdb_file else "PDB_ID"
                    msg = msg.replace(DEFAULT_PROT_STRUC_TOKEN, '').strip() + f' [{prot_id}: {os.path.basename(pdb_file)}]' 
                    ret.append([msg, None])
                else:
                    # print(f'2: {msg}')
                    ret.append([msg, None])
            else:
                ret[-1][-1] = msg
        return ret

    def copy(self):
        return Conversation(
            system=self.system,
            roles=self.roles,
            messages=[[x, y] for x, y in self.messages],
            offset=self.offset,
            sep_style=self.sep_style,
            sep=self.sep,
            sep2=self.sep2,
            prompt_version=self.prompt_version)

    def dict(self):
        return {
            "system": self.system,
            "roles": self.roles,
            "messages": self.messages,
            "offset": self.offset,
            "sep": self.sep,
            "sep2": self.sep2,
        }

# Alpaca default template
alpaca = Conversation(
        system="Below is an instruction that describes a task, paired with an input that provides further context. "
               "Write a response that appropriately completes the request.\n\n",
        roles=("Instruction", "Response"),
        prompt_version="alpaca",
        messages=(),
        offset=0,
        sep_style=SeparatorStyle.TWO,
        sep="\n\n",
        sep2="</s>",
    )

conv_vicuna_v0 = Conversation(
    system="A chat between a curious human and an artificial intelligence assistant. "
           "The assistant gives helpful, detailed, and polite answers to the human's questions.",
    roles=("Human", "Assistant"),
    messages=(
        ("Human", "What are the key differences between renewable and non-renewable energy sources?"),
        ("Assistant",
            "Renewable energy sources are those that can be replenished naturally in a relatively "
            "short amount of time, such as solar, wind, hydro, geothermal, and biomass. "
            "Non-renewable energy sources, on the other hand, are finite and will eventually be "
            "depleted, such as coal, oil, and natural gas. Here are some key differences between "
            "renewable and non-renewable energy sources:\n"
            "1. Availability: Renewable energy sources are virtually inexhaustible, while non-renewable "
            "energy sources are finite and will eventually run out.\n"
            "2. Environmental impact: Renewable energy sources have a much lower environmental impact "
            "than non-renewable sources, which can lead to air and water pollution, greenhouse gas emissions, "
            "and other negative effects.\n"
            "3. Cost: Renewable energy sources can be more expensive to initially set up, but they typically "
            "have lower operational costs than non-renewable sources.\n"
            "4. Reliability: Renewable energy sources are often more reliable and can be used in more remote "
            "locations than non-renewable sources.\n"
            "5. Flexibility: Renewable energy sources are often more flexible and can be adapted to different "
            "situations and needs, while non-renewable sources are more rigid and inflexible.\n"
            "6. Sustainability: Renewable energy sources are more sustainable over the long term, while "
            "non-renewable sources are not, and their depletion can lead to economic and social instability.\n")
    ),
    offset=2,
    sep_style=SeparatorStyle.SINGLE,
    sep="###",
)

conv_vicuna_v1 = Conversation(
    system="A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions.",
    roles=("USER", "ASSISTANT"),
    prompt_version="v1",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.TWO,
    sep=" ",
    sep2="</s>",
)

conv_llama_2 = Conversation(
    system="""You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe. Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature. 
    
If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information.""",
    roles=("USER", "ASSISTANT"),
    prompt_version="llama_2",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.LLAMA_2,
    sep="<s>",
    sep2="</s>",
)

conv_llama_3 = Conversation(
    system="""You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe. Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature. 

If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information.""",
    roles=("USER", "ASSISTANT"),
    prompt_version="llama_3",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.LLAMA_3,
    sep="<|begin_of_text|>",
    sep2="<|end_of_text|>",
)

conv_mistral = Conversation(
    system="",
    roles=("USER", "ASSISTANT"),
    prompt_version="mistral",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.MISTRAL,
    sep="<s>",
    sep2="</s>",
)

conv_gemma = Conversation(
    system="",
    roles=("USER", "ASSISTANT"),
    prompt_version="gemma",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.GEMMA,
    sep="<bos>",
    sep2="<eos>",
)

conv_galactica = Conversation(
    system="",
    roles=("USER", "ASSISTANT"),
    prompt_version="galactica",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.GALACTICA,
    sep="<s>",
    sep2="</s>",
)

conv_stella_llama_2 = Conversation(
    system="You are a helpful, respectful and honest assistant. "
           "Always answer as helpfully as possible, while being safe. " 
           "Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. " 
           "Please ensure that your responses are socially unbiased and positive in nature.",
    roles=("USER", "ASSISTANT"),
    prompt_version="llama_2",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.LLAMA_2,
    sep="<s>",
    sep2="</s>",
)

conv_stella_llama_3_my = Conversation(
    system="You are a helpful, respectful and honest assistant. "
           "Always answer as helpfully as possible, while being safe. " 
           "Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. " 
           "Please ensure that your responses are socially unbiased and positive in nature.",
    roles=("USER", "ASSISTANT"),
    prompt_version="llama_3",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.LLAMA_3,
    sep="<|begin_of_text|>",
    sep2="<|end_of_text|>",
)


conv_stella_llama_3 = Conversation(
    system="""<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nA chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions.""",
    roles=("<|start_header_id|>user<|end_header_id|>\n\n", "<|start_header_id|>assistant<|end_header_id|>\n\n"),
    prompt_version="llama_3",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.MPT,
    sep="<|eot_id|>",
)

conv_stella_mistral = Conversation(
    system="",
    roles=("USER", "ASSISTANT"),
    prompt_version="mistral",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.MISTRAL,
    sep="<s>",
    sep2="</s>",
)

conv_stella_phi_3_my = Conversation(
    system="""You are a helpful AI assistant.""",
    roles=("<|user|>", "<|assistant|>"),
    prompt_version="phi_3",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.PHI_3,
    sep="<|end|>",
)

conv_stella_phi_3 = Conversation(
    system="""<|system|>\nYou are a helpful AI assistant.""",
    roles=("\n<|user|>\n", "\n<|assistant|>\n"),
    prompt_version="phi_3",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.MPT,
    sep="<|end|>",
)

conv_stella_gemma = Conversation(
    system="",
    roles=("USER", "ASSISTANT"),
    prompt_version="gemma",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.GEMMA,
    sep="<bos>",
    sep2="<eos>",
)

conv_stella_galactica = Conversation(
    system="",
    roles=("USER", "ASSISTANT"),
    prompt_version="galactica",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.GALACTICA,
    sep="<s>",
    sep2="</s>",
)

conv_stella_biomedlm = Conversation(
    system="",
    roles=("USER", "ASSISTANT"),
    prompt_version="biomedlm",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.BIOMEDLM,
    sep="<|endoftext|>",
    sep2="<|endoftext|>",
)

conv_stella_plain = Conversation(
    system="",
    roles=("", ""),
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.PLAIN,
    sep="\n",
)

conv_stella_short = Conversation(
    system="You are a biologist and focused on a wide range of research topics. Then try to give a short answer for my questions without any explanation. ", # short_sysmsg4BioASQ
    roles=("", ""),
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.PLAIN,
    sep="\n",
)

conv_stella_v0 = Conversation(
    system="A chat between a curious human and an artificial intelligence assistant. "
           "The assistant gives helpful, detailed, and polite answers to the human's questions.",
    roles=("Human", "Assistant"),
    messages=(
        ("Human", "Hi!"),
        ("Assistant", "Hi there! How can I help you today?")
    ),
    offset=2,
    sep_style=SeparatorStyle.SINGLE,
    sep="###",
)

conv_stella_v0_mmtag = Conversation(
    system="A chat between a curious user and an artificial intelligence assistant. "
           "The assistant is able to understand the protein entry that the user provides, and assist the user with a variety of tasks using natural language."
           "the protein entry will be provided with the following format: [START_PROT]protein[END_PROT].",
    roles=("Human", "Assistant"),
    prompt_version="v0_mmtag",
    messages=(
    ),
    offset=0,
    sep_style=SeparatorStyle.SINGLE,
    sep="###",
)

conv_stella_v1 = Conversation(
    system="A chat between a curious human and an artificial intelligence assistant. "
           "The assistant gives helpful, detailed, and polite answers to the human's questions.",
    roles=("USER", "ASSISTANT"),
    prompt_version="v1",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.TWO,
    sep=" ",
    sep2="</s>",
)

conv_stella_v1_mmtag = Conversation(
    system="A chat between a curious user and an artificial intelligence assistant. "
           "The assistant is able to understand the protein entry that the user provides, and assist the user with a variety of tasks using natural language."
           "the protein entry will be provided with the following format: [START_PROT]protein[END_PROT].",
    roles=("USER", "ASSISTANT"),
    prompt_version="v1_mmtag",
    messages=(),
    offset=0,
    sep_style=SeparatorStyle.TWO,
    sep=" ",
    sep2="</s>",
)

default_conversation = conv_llama_2

conv_templates = {
    "alpaca": alpaca,
    "default": conv_vicuna_v0,
    "v0": conv_vicuna_v0,
    "v1": conv_vicuna_v1,
    "vicuna_v1": conv_vicuna_v1,
    
    "llama_2": conv_llama_2,
    "llama_3": conv_llama_3,
    "mistral": conv_mistral,
    "gemma": conv_gemma,
    "galactica": conv_galactica,
    
    "plain": conv_stella_plain,
    "v0_plain": conv_stella_plain,
    "galactica_plain": conv_stella_plain,
    "short": conv_stella_short,
    
    "stella_llama_2": conv_stella_llama_2,
    "stella_llama_3": conv_stella_llama_3,
    "stella_llama_3_my": conv_stella_llama_3_my,
    "stella_mistral": conv_stella_mistral,
    "stella_phi_3": conv_stella_phi_3,
    "stella_phi_3_my": conv_stella_phi_3_my,
    "stella_gemma": conv_stella_gemma,
    "stella_galactica": conv_stella_galactica,
    "stella_biomedlm": conv_stella_biomedlm,
    
    "v0_mmtag": conv_stella_v0_mmtag,
    "v1_mmtag": conv_stella_v1_mmtag,
    "stella_v0": conv_stella_v0,
    "stella_v1": conv_stella_v1,
}

if __name__ == "__main__":
    print(default_conversation.get_prompt())
