import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from builder import load_pretrained_model

parser = argparse.ArgumentParser()
parser.add_argument("model_path", type=str, help="path to the STELLA checkpoint")
parser.add_argument("model_name", type=str, help="model name for load_pretrained_model")
args = parser.parse_args()

tokenizer, model, _ = load_pretrained_model(
    args.model_path,
    None,
    args.model_name,
    None
)

new_token_ids = tokenizer.convert_tokens_to_ids(tokenizer.pad_token)
new_token_embeddings = model.get_input_embeddings().weight[new_token_ids, :]
print(new_token_embeddings)

# Save new token embeddings
torch.save(new_token_embeddings, "new_token_embeddings.pt")

# Load new token embeddings
new_token_embeddings = torch.load("new_token_embeddings.pt")
model.get_input_embeddings().weight[new_token_ids, :] = new_token_embeddings

