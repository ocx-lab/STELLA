import os
import re
import time
import json
import hashlib
import argparse
import datetime
import requests
import gradio as gr
from stella.conversation import (default_conversation, conv_templates,SeparatorStyle)
from stella.constants import LOGDIR, DEFAULT_PROT_STRUC_TOKEN
from stella.utils import (build_logger, server_error_msg1,server_error_msg2,violates_moderation, moderation_msg)


logger = build_logger("gradio_web_server", "gradio_web_server.log")

headers = {"User-Agent": "STELLA Client"}

no_change_btn = gr.Button()
enable_btn = gr.Button(interactive=True)
disable_btn = gr.Button(interactive=False)

priority = {
    "Llama-3.1-8B-Instruct": "1",
    "Mistral-7B-Instruct-v0.2": "2",
}

def get_conv_log_filename():
    t = datetime.datetime.now()
    name = os.path.join(LOGDIR, f"{t.year}-{t.month:02d}-{t.day:02d}-conv.json")
    return name


def get_model_list():
    ret = requests.post(args.controller + "/refresh_all_workers")
    assert ret.status_code == 200
    ret = requests.post(args.controller + "/list_models")
    models = ret.json()["models"]
    models.sort(key=lambda x: priority.get(x, x))
    logger.info(f"Models: {models}")
    return models


get_window_url_params = """
function() {
    const params = new URLSearchParams(window.location.search);
    url_params = Object.fromEntries(params);
    console.log(url_params);
    return url_params;
    }
"""


def load_demo(url_params, request: gr.Request):
    logger.info(f"load_demo. ip: {request.client.host}. params: {url_params}")

    dropdown_update = gr.Dropdown(visible=True,allow_custom_value=True)
    if "model" in url_params:
        model = url_params["model"]
        if model in models:
            dropdown_update = gr.Dropdown(value=model, visible=True)

    state = default_conversation.copy()
    return state, dropdown_update


def load_demo_refresh_model_list(request: gr.Request):
    logger.info(f"load_demo. ip: {request.client.host}")
    models = get_model_list()
    state = default_conversation.copy()
    dropdown_update = gr.Dropdown(
        choices=models,
        value=models[0] if len(models) > 0 else ""
    )
    return state, dropdown_update


def vote_last_response(state, vote_type, model_selector, request: gr.Request):
    with open(get_conv_log_filename(), "a") as fout:
        data = {
            "tstamp": round(time.time(), 4),
            "type": vote_type,
            "model": model_selector,
            "state": state.dict(),
            "ip": request.client.host,
        }
        fout.write(json.dumps(data) + "\n")


def upvote_last_response(state, model_selector, request: gr.Request):
    logger.info(f"upvote. ip: {request.client.host}")
    vote_last_response(state, "upvote", model_selector, request)
    return ("",) + (disable_btn,) * 3


def downvote_last_response(state, model_selector, request: gr.Request):
    logger.info(f"downvote. ip: {request.client.host}")
    vote_last_response(state, "downvote", model_selector, request)
    return ("",) + (disable_btn,) * 3


def flag_last_response(state, model_selector, request: gr.Request):
    logger.info(f"flag. ip: {request.client.host}")
    vote_last_response(state, "flag", model_selector, request)
    return ("",) + (disable_btn,) * 3


def regenerate(state, pdb_selected_chain, request: gr.Request):
    logger.info(f"regenerate. ip: {request.client.host}")
    state.messages[-1][-1] = None
    prev_human_msg = state.messages[-2]
    if type(prev_human_msg[1]) in (tuple, list):
        prev_human_msg[1] = (*prev_human_msg[1][:2], pdb_selected_chain)
    state.skip_next = False
    return (state, state.to_gradio_chatbot(), "", None) + (disable_btn,) * 5


def clear_history(request: gr.Request):
    logger.info(f"clear_history. ip: {request.client.host}")
    state = default_conversation.copy()
    return (state, state.to_gradio_chatbot(), "", None) + (disable_btn,) * 5


def add_text(state, text, pdb_file, pdb_selected_chain, request: gr.Request):
    logger.info(f"add_text. ip: {request.client.host}. len: {len(text)}")
    if len(text) <= 0 and pdb_file is None:
        state.skip_next = True
        return (state, state.to_gradio_chatbot(), "", None) + (no_change_btn,) * 5
    if args.moderate:
        flagged = violates_moderation(text)
        if flagged:
            state.skip_next = True
            return (state, state.to_gradio_chatbot(), moderation_msg, None) + (
                no_change_btn,) * 5
    
    ###### state = default_conversation.copy() # this will empty the web dialogue pape after each round
    if pdb_file is not None:
        if DEFAULT_PROT_STRUC_TOKEN not in text:
            text = text + '\n' + DEFAULT_PROT_STRUC_TOKEN
        text = (text, pdb_file.name, pdb_selected_chain)
        # text = (text, pdb_file, pdb_selected_chain)
    #     import subprocess
    #     streamlit_app_file = "../STELLA/stella/serve/_molstar.py"
    #     pdb_file = pdb_file.name
    #     subprocess.Popen(["streamlit", "run", streamlit_app_file, pdb_file])
                
    state.append_message(state.roles[0], text)
    state.append_message(state.roles[1], None)
    state.skip_next = False
    return (state, state.to_gradio_chatbot(), "", None) + (disable_btn,) * 5

def http_bot(state, model_selector, temperature, top_p, max_new_tokens, request: gr.Request):
    logger.info(f"http_bot. ip: {request.client.host}")
    start_tstamp = time.time()
    model_name = model_selector
    
    if state.skip_next:
        # This generate call is skipped due to invalid inputs
        yield (state, state.to_gradio_chatbot()) + (no_change_btn,) * 5
        return

    model_name_lower = model_name.lower()
    if len(state.messages) == state.offset + 2:
        # First round of conversation
        if "stella" in model_name_lower:
            if 'llama-2' in model_name_lower or 'biomedgpt' in model_name_lower:
                template_name = "stella_llama_2"
            elif any(x in model_name_lower for x in ['llama-3', 'llama_3', 'llama3']):
                template_name = "stella_llama_3"
            elif 'mistral' in model_name_lower:
                template_name = "stella_mistral"
            elif 'gemma' in model_name_lower:
                template_name = "stella_gemma"
            elif 'galactica' in model_name_lower:
                template_name = "stella_galactica"
            elif "v1" in model_name_lower:
                if 'mmtag' in model_name_lower or 'plain' in model_name_lower:
                    template_name = "v1_mmtag"
                else:
                    template_name = "stella_v1"
            else:
                if 'mmtag' in model_name_lower or 'plain' in model_name_lower:
                    template_name = "v0_mmtag"
                else:
                    template_name = "stella_v0"
        else:
            # Non-STELLA models
            if "llama-2" in model_name_lower:
                template_name = "llama_2"
            elif "llama-3" in model_name_lower:
                template_name = "llama_3"
            elif "mistral" in model_name_lower:
                template_name = "mistral"
            elif "gemma" in model_name_lower:
                template_name = "gemma"
            else:
                template_name = "vicuna_v1"
    # if len(state.messages) == state.offset + 2:
    #     # First round of conversation
    #     if "stella" in model_name.lower():
    #         if 'llama-2' in model_name.lower() or 'biomedgpt' in model_name.lower():
    #             template_name = "stella_llama_2"
    #         elif any(x in model_name.lower() for x in ['llama-3','llama_3','llama3']):
    #             print('****llama-3')
    #             template_name = "stella_llama_3"
    #         elif 'mistral' in model_name.lower():
    #             print('****mistral')
    #             template_name = "stella_mistral"
    #         elif 'gemma' in model_name.lower():
    #             template_name = "stella_gemma"
    #         elif 'galactica' in model_name.lower():
    #             template_name = "stella_galactica"
    #         elif "v1" in model_name.lower():
    #             if 'mmtag' in model_name.lower():
    #                 template_name = "v1_mmtag"
    #             elif 'plain' in model_name.lower():
    #                 template_name = "v1_mmtag"
    #             else:
    #                 template_name = "stella_v1"
    #         else:
    #             if 'mmtag' in model_name.lower():
    #                 template_name = "v0_mmtag"
    #             elif 'plain' in model_name.lower():
    #                 template_name = "v0_mmtag"
    #             else:
    #                 template_name = "stella_v0"
    #     elif "llama-2" in model_name.lower() and "stella" not in model_name.lower():
    #         template_name = "llama_2"
    #     elif "llama-3" in model_name.lower() and "stella" not in model_name.lower():
    #         template_name = "llama_3"
    #     elif "mistral" in model_name.lower() and "stella" not in model_name.lower():
    #         template_name = "mistral"
    #     elif "gemma" in model_name.lower() and "stella" not in model_name.lower():
    #         template_name = "gemma"
    #     else:
    #         template_name = "vicuna_v1"
        new_state = conv_templates[template_name].copy()
        new_state.append_message(new_state.roles[0], state.messages[-2][1])
        new_state.append_message(new_state.roles[1], None)
        state = new_state

    # Query worker address
    controller = args.controller
    ret = requests.post(controller + "/get_worker_address",json={"model": model_name})
    worker_addr = ret.json()["address"]
    logger.info(f"model_name: {model_name}, worker_addr: {worker_addr}")

    # No available worker
    if worker_addr == "":
        state.messages[-1][-1] = server_error_msg1
        yield (state, state.to_gradio_chatbot(), disable_btn, disable_btn, disable_btn, enable_btn, enable_btn)
        return  
    
    # Construct prompt
    ori_prompt = state.get_prompt()
    prompt = ori_prompt

    all_protein_hash=[]
    print('state:',state)
    pdb_files = state.get_pdb_files()
    print('pdb_files received: ', pdb_files)
    if len(pdb_files) != 0:
        all_protein_hash = [hashlib.md5(pdb_f.encode('utf-8')).hexdigest() for pdb_f in pdb_files]

    # Make requests
    if 'stella' in model_name_lower:
        if 'mistral' in model_name_lower:
            stop_str=state.sep if state.sep_style in [SeparatorStyle.SINGLE] else state.sep2
        elif any(x in model_name_lower for x in ['llama-3', 'llama_3', 'llama3']):
            stop_str=state.sep

    pload = {
        "model": model_name,
        "prompt": prompt,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "max_new_tokens": min(int(max_new_tokens), 2048),
        "stop": stop_str,
        "proteins": f'List of {len(state.get_pdb_files())} proteins: {all_protein_hash}',
    }
    logger.info(f"========= request =========\n{pload}")
    if len(pdb_files) != 0:
        print('pdb_files received!')
        pload['proteins'] = state.get_pdb_files()
    else:
        print('no protein received!')
        pload['proteins'] = None
        
    state.messages[-1][-1] = "▌"
    yield (state, state.to_gradio_chatbot()) + (disable_btn,) * 5

    try:
        # Stream output
        response = requests.post(worker_addr + "/worker_generate_stream",
            headers=headers, json=pload, stream=True, timeout=10)
        for chunk in response.iter_lines(decode_unicode=False, delimiter=b"\0"):
            if chunk:
                data = json.loads(chunk.decode())
                if data["error_code"] == 0:
                    output = data["text"][len(prompt):].strip()
                    state.messages[-1][-1] = output + "▌"
                    yield (state, state.to_gradio_chatbot()) + (disable_btn,) * 5
                else:
                    output = data["text"] + f" (error_code: {data['error_code']})"
                    state.messages[-1][-1] = output
                    yield (state, state.to_gradio_chatbot()) + (disable_btn, disable_btn, disable_btn, enable_btn, enable_btn)
                    return
                time.sleep(0.03)
    except requests.exceptions.RequestException as e:
        state.messages[-1][-1] = server_error_msg2
        yield (state, state.to_gradio_chatbot()) + (disable_btn, disable_btn, disable_btn, enable_btn, enable_btn)
        return

    state.messages[-1][-1] = state.messages[-1][-1][:-1]
    yield (state, state.to_gradio_chatbot()) + (enable_btn,) * 5

    finish_tstamp = time.time()
    logger.info(f"{output}")

    with open(get_conv_log_filename(), "a") as fout:
        # import pdb;pdb.set_trace()
        # print('state.dict():', state.dict())
        data = {
            "tstamp": round(finish_tstamp, 4),
            "type": "chat",
            "model": model_name,
            "start": round(start_tstamp, 4),
            "finish": round(start_tstamp, 4),
            "state": state.dict(),
            "proteins":all_protein_hash,
            "ip": request.client.host,
        }
        fout.write(json.dumps(data) + "\n")

title_markdown = ("""
# 🌋 STELLA: Leveraging Structural Representations to Enhance Protein Understanding with Multimodal LLMs
[[Project Page]](#) [[Paper]](#) [[Code]](#) [[Model]](#)
""")

tos_markdown = ("""
### Terms of use
By using this service, users are required to agree to the following terms:
The service is a research preview intended for non-commercial use only. It only provides limited safety measures and may generate offensive content. It must not be used for any illegal, harmful, violent, racist, or sexual purposes. The service may collect user dialogue data for future research.
Please click the "Flag" button if you get any inappropriate answer! We will collect those to keep improving our moderator.
For an optimal experience, please use desktop computers for this demo, as mobile devices may compromise its quality.
""")


learn_more_markdown = ("""
### License
The service is a research preview intended for non-commercial use only, subject to the model [License](https://github.com/facebookresearch/llama/blob/main/MODEL_CARD.md) of LLaMA, [Terms of Use](https://openai.com/policies/terms-of-use) of the data generated by OpenAI. Please contact us if you find any potential violation.
""")
block_css = """

#buttons button {
    min-width: min(120px,100%);
}

"""

def build_demo(embed_mode):
    textbox = gr.Textbox(show_label=False, placeholder="Enter text and press ENTER", container=False)
    with gr.Blocks(title="STELLA", theme=gr.themes.Default(), css=block_css) as demo:
        state = gr.State()

        if not embed_mode:
            gr.Markdown(title_markdown)

        with gr.Row():
            with gr.Column(scale=3):
                with gr.Row(elem_id="model_selector_row"):
                    model_selector = gr.Dropdown(
                        choices=models,
                        value=models[0] if len(models) > 0 else "",
                        interactive=True,
                        show_label=False,
                        container=False)

                pdbbox = gr.File(label="Protein pdb file uploader")
                pdb_selected_chain = gr.Radio(
                    ["A", "B", "C", "D"],
                    value="A",
                    label="Selection of PDB chain")

                with gr.Accordion("Parameters", open=False) as parameter_row:
                    temperature = gr.Slider(minimum=0.0, maximum=1.0, value=0.2, step=0.1, interactive=True, label="Temperature",)
                    top_p = gr.Slider(minimum=0.0, maximum=1.0, value=0.7, step=0.1, interactive=True, label="Top P",)
                    max_output_tokens = gr.Slider(minimum=0, maximum=1024, value=512, step=64, interactive=True, label="Max output tokens",)

            with gr.Column(scale=6):
                chatbot = gr.Chatbot(elem_id="chatbot", label="STELLA Chatbot", height=550)
                with gr.Row():
                    with gr.Column(scale=8):
                        textbox.render()
                    with gr.Column(scale=1, min_width=60):
                        submit_btn = gr.Button(value="Send", variant="primary")
                with gr.Row(elem_id="buttons") as button_row:
                    upvote_btn = gr.Button(value="👍  Upvote", interactive=False)
                    downvote_btn = gr.Button(value="👎  Downvote", interactive=False)
                    flag_btn = gr.Button(value="⚠️  Flag", interactive=False)
                    #stop_btn = gr.Button(value="⏹️  Stop Generation", interactive=False)
                    regenerate_btn = gr.Button(value="🔄  Regenerate", interactive=False)
                    clear_btn = gr.Button(value="🗑️  Clear", interactive=False)

        if not embed_mode:
            gr.Markdown(tos_markdown)
            gr.Markdown(learn_more_markdown)
        url_params = gr.JSON(visible=False)

        # Register listeners
        btn_list = [upvote_btn, downvote_btn, flag_btn, regenerate_btn, clear_btn]
        upvote_btn.click(upvote_last_response,
            [state, model_selector], [textbox, upvote_btn, downvote_btn, flag_btn])
        downvote_btn.click(downvote_last_response,
            [state, model_selector], [textbox, upvote_btn, downvote_btn, flag_btn])
        flag_btn.click(flag_last_response,
            [state, model_selector], [textbox, upvote_btn, downvote_btn, flag_btn])
        regenerate_btn.click(regenerate, [state, pdb_selected_chain],
            [state, chatbot, textbox, pdbbox] + btn_list).then(
            http_bot, [state, model_selector, temperature, top_p, max_output_tokens],
            [state, chatbot] + btn_list)
        clear_btn.click(clear_history, None, [state, chatbot, textbox, pdbbox] + btn_list)

        textbox.submit(add_text, [state, textbox, pdbbox, pdb_selected_chain], [state, chatbot, textbox, pdbbox] + btn_list
            ).then(http_bot, [state, model_selector, temperature, top_p, max_output_tokens],
                   [state, chatbot] + btn_list)
        submit_btn.click(add_text, [state, textbox, pdbbox, pdb_selected_chain], [state, chatbot, textbox, pdbbox] + btn_list
            ).then(http_bot, [state, model_selector, temperature, top_p, max_output_tokens],
                   [state, chatbot] + btn_list)

        if args.model_list_mode == "once":
            demo.load(load_demo, [url_params], [state, model_selector],
                _js=get_window_url_params)
        elif args.model_list_mode == "reload":
            demo.load(load_demo_refresh_model_list, None, [state, model_selector])
        else:
            raise ValueError(f"Unknown model list mode: {args.model_list_mode}")
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int)
    parser.add_argument("--controller", type=str, default="http://localhost:21001")
    parser.add_argument("--default_concurrency_limit", type=int, default=8)
    parser.add_argument("--model-list-mode", type=str, default="once", choices=["once", "reload"])
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--moderate", action="store_true")
    parser.add_argument("--embed", action="store_true")
    args = parser.parse_args()
    logger.info(f"args: {args}")

    models = get_model_list()

    logger.info(args)
    demo = build_demo(args.embed)
    demo.queue(
        default_concurrency_limit=args.default_concurrency_limit,
        api_open=False
    ).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )
