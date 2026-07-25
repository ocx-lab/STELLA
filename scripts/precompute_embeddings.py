#!/usr/bin/env python
"""
Precompute protein structure embeddings for the OPI-Struc dataset.

Supports three protein structure encoders:
  - ESM3:      requires esm3-sm-open-v1 weights
  - Prot2Text: requires prot2text_large weights + graphein + DSSP 3.0
  - SaProt:    requires SaProt_650M_AF2.pt weights + foldseek binary

Protein IDs can be provided via --ann_json (reads AFDB_id/PDB_id from JSON)
or --structure_ids (comma-separated IDs or a text file with one ID per line).

Usage examples:

  # From annotation JSON
  python scripts/precompute_embeddings.py \\
      --encoder esm3 \\
      --ann_json data/Function/train/ann.json \\
      --structure_dir /path/to/alphafold_pdb_files/ \\
      --output_dir data/Function/train/embs_pt/ \\
      --encoder_path /path/to/esm3-sm-open-v1

  # From comma-separated structure IDs
  python scripts/precompute_embeddings.py \\
      --encoder esm3 \\
      --structure_ids AF-P07412-F1-model_v4,AF-Q5AEI1-F1-model_v4 \\
      --structure_dir /path/to/alphafold_pdb_files/ \\
      --output_dir /path/to/embs_pt/ \\
      --encoder_path /path/to/esm3-sm-open-v1

  # From a text file (one ID per line)
  python scripts/precompute_embeddings.py \\
      --encoder esm3 \\
      --structure_ids ids.txt \\
      --structure_dir /path/to/alphafold_pdb_files/ \\
      --output_dir /path/to/embs_pt/ \\
      --encoder_path /path/to/esm3-sm-open-v1

  # Enzyme data with SaProt (--is_enzyme needed with --structure_ids)
  python scripts/precompute_embeddings.py \\
      --encoder saprot \\
      --structure_ids 2pmo.X,3tdh.A \\
      --is_enzyme \\
      --structure_dir /path/to/pdb_files/ \\
      --output_dir /path/to/embs_pt/ \\
      --encoder_path /path/to/SaProt_650M_AF2.pt \\
      --foldseek_path stella/model/multimodal_encoder/bin/foldseek

Output:
  Each protein produces one .pt file in --output_dir named {structure_id}.pt.
  The naming matches what STELLA's dataloader expects (embs_pt/ alongside ann.json).
"""

import os
import sys
import json
import argparse
import random
import re
import numpy as np
import torch
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Utility: resolve structure ID and PDB filename from an annotation entry
# ---------------------------------------------------------------------------

def get_structure_id(entry):
    """Extract the structure ID from an annotation JSON entry."""
    for key in ("AFDB_id", "PDB_id", "pdb_id"):
        if key in entry and entry[key]:
            return entry[key]
    return None


def structure_id_to_pdb_filename(structure_id, is_enzyme=False):
    """
    Map structure_id to the expected PDB filename in --structure_dir.
      - AFDB:   AF-P07412-F1-model_v4  -> AF-P07412-F1-model_v4.pdb
      - Enzyme: 2pmo.X                 -> 2pmo.pdb  (chain encoded in ID)
    """
    if is_enzyme and "." in structure_id:
        pdb_code = structure_id.split(".")[0]
        return f"{pdb_code}.pdb"
    return f"{structure_id}.pdb"


def structure_id_to_emb_filename(structure_id):
    """Map structure_id to the output .pt filename."""
    return f"{structure_id}.pt"


# ---------------------------------------------------------------------------
# FoldSeek helper (standalone, no torch.distributed dependency)
# ---------------------------------------------------------------------------

def get_struc_seq(foldseek, path, chains=None, process_id=0,
                  plddt_mask=False, plddt_threshold=70.0):
    """
    Get structural sequences from a PDB file using foldseek.
    Standalone version without torch.distributed dependency.

    Returns:
        dict: {chain_id: (seq, struc_seq, combined_seq)}
    """
    assert os.path.exists(foldseek), f"Foldseek not found: {foldseek}"
    assert os.path.exists(path), f"PDB file not found: {path}"

    tmp_save_path = f"get_struc_seq_{os.getpid()}_{process_id}.tsv"
    cmd = (f"{foldseek} structureto3didescriptor -v 0 --threads 1 "
           f"--chain-name-mode 1 {path} {tmp_save_path}")
    os.system(cmd)

    seq_dict = {}
    name = os.path.basename(path)
    with open(tmp_save_path, "r") as f:
        for line in f:
            desc, seq, struc_seq = line.split("\t")[:3]

            if plddt_mask:
                plddts = _extract_plddt(path)
                assert len(plddts) == len(struc_seq), \
                    f"Length mismatch: {len(plddts)} != {len(struc_seq)}"
                indices = np.where(plddts < plddt_threshold)[0]
                np_seq = np.array(list(struc_seq))
                np_seq[indices] = "#"
                struc_seq = "".join(np_seq)

            name_chain = desc.split(" ")[0]
            chain = name_chain.replace(name, "").split("_")[-1]
            if chains is None or chain in chains:
                if chain not in seq_dict:
                    combined_seq = "".join(
                        [a + b.lower() for a, b in zip(seq, struc_seq)]
                    )
                    seq_dict[chain] = (seq, struc_seq, combined_seq)

    os.remove(tmp_save_path)
    os.remove(tmp_save_path + ".dbtype")
    return seq_dict


def _extract_plddt(pdb_path):
    """Extract per-residue pLDDT scores from a PDB file."""
    with open(pdb_path, "r") as f:
        plddt_dict = {}
        for line in f:
            line = re.sub(" +", " ", line).strip()
            splits = line.split(" ")
            if splits[0] == "ATOM":
                if len(splits[4]) == 1:
                    pos = int(splits[5])
                else:
                    pos = int(splits[4][1:])
                plddt = float(splits[-2])
                plddt_dict.setdefault(pos, []).append(plddt)
    return np.array([np.mean(v) for v in plddt_dict.values()])


# ---------------------------------------------------------------------------
# ESM3 encoder
# ---------------------------------------------------------------------------

def load_esm3(encoder_path, device):
    """Load ESM3 model.

    Args:
        encoder_path: Path to the esm3-sm-open-v1 directory. Expected layout:
            encoder_path/data/weights/esm3_sm_open_v1.pth
    """
    esm_repo = os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "esm"
    ))
    for key in list(sys.modules.keys()):
        if key == "esm" or key.startswith("esm."):
            del sys.modules[key]
    sys.path.insert(0, esm_repo)

    # Patch data_root() to use --encoder_path instead of the hardcoded path.
    # Must patch both the constants module AND the pretrained module, because
    # pretrained.py imports data_root as a local name at import time.
    import esm.utils.constants.esm3 as esm3_constants
    import esm.pretrained as esm_pretrained
    from pathlib import Path
    _encoder_path = Path(os.path.abspath(encoder_path))
    _data_root_fn = lambda: _encoder_path
    esm3_constants.data_root = staticmethod(_data_root_fn)
    esm_pretrained.data_root = _data_root_fn

    from esm.utils.constants.models import ESM3_OPEN_SMALL
    from esm.models.esm3 import ESM3
    from esm.tokenization.tokenizer_base import EsmTokenizerBase
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    model = ESM3.from_pretrained(ESM3_OPEN_SMALL, device=device)

    # Fix: EsmTokenizerBase (Protocol) stub properties shadow the real
    # mask_token/mask_token_id from transformers, causing them to return None.
    # Remove the stubs so transformers' SpecialTokensMixin is used instead.
    for attr in ("mask_token", "mask_token_id"):
        if attr in EsmTokenizerBase.__dict__:
            delattr(EsmTokenizerBase, attr)

    model.eval()
    return model


@torch.no_grad()
def extract_esm3(model, pdb_path, device):
    """Extract per-residue embedding using ESM3.

    Returns: tensor of shape [1, L, 1536]
    """
    from esm.sdk.api import ESMProtein, SamplingConfig

    protein = ESMProtein.from_pdb(pdb_path)
    protein_tensor = model.encode(protein)
    output = model.forward_and_sample(
        protein_tensor,
        SamplingConfig(return_per_residue_embeddings=True),
    )
    emb = output.per_residue_embedding  # [L, D] or [1, L, D]
    if emb.dim() == 2:
        emb = emb.unsqueeze(0)
    return emb


# ---------------------------------------------------------------------------
# Prot2Text encoder
# ---------------------------------------------------------------------------

def load_prot2text(encoder_path, device):
    """Load Prot2Text model."""
    prot2text_repo = os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "Prot2Text"
    ))
    if prot2text_repo not in sys.path:
        sys.path.insert(0, os.path.dirname(prot2text_repo))

    from Prot2Text.prot2text_model.Model import Prot2TextModel
    from Prot2Text.prot2text_model.tokenization_prot2text import Prot2TextTokenizer

    model = Prot2TextModel.from_pretrained(encoder_path)
    tokenizer = Prot2TextTokenizer.from_pretrained(encoder_path)
    model.to(device).to(torch.float32)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def extract_prot2text(model, tokenizer, pdb_path, device):
    """Extract graph embedding using Prot2Text encoder.

    Returns: dict {'hidden_states': tensor [1, 1021, 768],
                   'attentions': tensor [1, 1021]}
    """
    from functools import partial
    from graphein.protein.config import ProteinGraphConfig, DSSPConfig
    from graphein.protein.features.nodes.amino_acid import (
        amino_acid_one_hot, meiler_embedding, expasy_protein_scale,
        hydrogen_bond_acceptor, hydrogen_bond_donor,
    )
    from graphein.protein.features.nodes.dssp import phi, psi, asa, rsa, secondary_structure
    from graphein.protein.edges.distance import (
        add_peptide_bonds, add_hydrogen_bond_interactions, add_distance_threshold,
    )
    from Prot2Text.prot2text_dataset.pdb2graph import PDB2Graph
    from transformers import AutoTokenizer

    config = ProteinGraphConfig(
        node_metadata_functions=[
            amino_acid_one_hot, expasy_protein_scale, meiler_embedding,
            hydrogen_bond_acceptor, hydrogen_bond_donor,
        ],
        edge_construction_functions=[
            add_peptide_bonds,
            add_hydrogen_bond_interactions,
            partial(add_distance_threshold, long_interaction_threshold=3, threshold=10.0),
        ],
        graph_metadata_functions=[asa, phi, psi, secondary_structure, rsa],
        dssp_config=DSSPConfig(),
    )

    gpdb = PDB2Graph(
        root=os.path.dirname(pdb_path),
        output_folder=os.path.join(os.path.dirname(pdb_path), "_tmp_graphs"),
        config=config,
        n_processors=1,
    ).create_pyg_graph(pdb_path)

    esm_tokenizer = AutoTokenizer.from_pretrained("esm2_t33_650M_UR50D")
    seq = esm_tokenizer(
        gpdb.sequence, add_special_tokens=True, truncation=True,
        max_length=1021, padding="max_length", return_tensors="pt",
    )
    gpdb.edge_type = [np.array(gpdb.edge_type.transpose(0, 1))]
    gpdb.encoder_input_ids = seq["input_ids"]
    gpdb.attention_mask = seq["attention_mask"]

    inputs = gpdb.to_dict()
    inputs["edge_type"] = torch.cat(
        [torch.tensor(inputs["edge_type"][i]) for i in range(len(inputs["edge_type"]))],
        dim=0,
    )
    inputs["edge_type"] = torch.argmax(inputs["edge_type"], dim=1)
    for key in ("num_nodes", "node_id", "name", "sequence",
                "distance_matrix", "distance", "coordinates"):
        inputs.pop(key, None)
    inputs["decoder_input_ids"] = inputs["encoder_input_ids"][:, 0:1].clone()
    inputs["decoder_input_ids"][:, 0] = tokenizer.bos_token_id
    inputs["decoder_attention_mask"] = torch.ones(
        inputs["decoder_input_ids"].shape[0], 1
    )

    attention_mask = inputs["attention_mask"].clone()
    inputs = {
        k: v.to(device=device, non_blocking=True) if hasattr(v, "to") else v
        for k, v in inputs.items()
    }

    hidden_states = model(**inputs, get_graph_emb=True, output_attentions=True)
    return {
        "hidden_states": hidden_states.cpu(),
        "attentions": attention_mask.cpu(),
    }


# ---------------------------------------------------------------------------
# SaProt encoder
# ---------------------------------------------------------------------------

def load_saprot(encoder_path, device):
    """Load SaProt model and tokenizer."""
    stella_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if stella_root not in sys.path:
        sys.path.insert(0, stella_root)

    from stella.model.multimodal_encoder.loader4saprot import load_saprot as _load
    from transformers import EsmTokenizer

    model, alphabet = _load(encoder_path)
    tokenizer = EsmTokenizer.from_pretrained(os.path.dirname(encoder_path))
    model.to(device)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def extract_saprot(model, tokenizer, pdb_path, foldseek_path, device, chains=None):
    """Extract SaProt representation for a single protein.

    Returns: tensor of shape [1, L, 1280]
    """
    if chains is None:
        chains = ["A"]

    process_id = random.randint(0, 1_000_000)
    parsed_seqs = get_struc_seq(
        foldseek_path, path=pdb_path, chains=chains,
        process_id=process_id, plddt_mask=False,
    )

    for chain_id in chains:
        if parsed_seqs.get(chain_id) is not None:
            _, _, combined_seq = parsed_seqs[chain_id]
            break
    else:
        raise ValueError(
            f"None of chains {chains} found in {pdb_path}. "
            f"Available: {list(parsed_seqs.keys())}"
        )

    inputs = tokenizer(combined_seq, return_tensors="pt")
    inputs = {k: v.to(device=device) for k, v in inputs.items()}
    outputs = model(inputs["input_ids"], [33])
    return outputs["representations"][33].cpu()  # tensor [1, L, D]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Precompute protein structure embeddings for OPI-Struc.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--encoder", required=True, choices=["esm3", "prot2text", "saprot"],
        help="Protein structure encoder to use.",
    )
    parser.add_argument(
        "--ann_json", default=None,
        help="Path to annotation JSON file (e.g., train/ann.json). "
             "Mutually exclusive with --structure_ids.",
    )
    parser.add_argument(
        "--structure_ids", default=None,
        help="Comma-separated structure IDs, or path to a text file with "
             "one ID per line (e.g., 'AF-P07412-F1-model_v4,AF-Q5AEI1-F1-model_v4' "
             "or ids.txt). Mutually exclusive with --ann_json.",
    )
    parser.add_argument(
        "--structure_dir", required=True,
        help="Directory containing PDB/CIF structure files.",
    )
    parser.add_argument(
        "--is_enzyme", action="store_true",
        help="Treat structure IDs as Enzyme PDB_id format (e.g., 2pmo.X). "
             "Only needed with --structure_ids; auto-detected with --ann_json.",
    )
    parser.add_argument(
        "--output_dir", required=True,
        help="Directory to save .pt embedding files (embs_pt/).",
    )
    parser.add_argument(
        "--encoder_path", required=True,
        help="Path to encoder checkpoint "
             "(ESM3: model dir, Prot2Text: model dir, SaProt: .pt file).",
    )
    parser.add_argument(
        "--foldseek_path", default=None,
        help="Path to foldseek binary (required for SaProt).",
    )
    parser.add_argument(
        "--device", default="cuda",
        help="Device to run on (default: cuda).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.encoder == "saprot" and args.foldseek_path is None:
        raise ValueError("--foldseek_path is required for SaProt encoder.")
    if args.ann_json is None and args.structure_ids is None:
        raise ValueError("Either --ann_json or --structure_ids is required.")
    if args.ann_json is not None and args.structure_ids is not None:
        raise ValueError("--ann_json and --structure_ids are mutually exclusive.")

    os.makedirs(args.output_dir, exist_ok=True)

    # Collect structure IDs and detect data type
    if args.ann_json is not None:
        with open(args.ann_json, "r") as f:
            annotations = json.load(f)
        print(f"Loaded {len(annotations)} entries from {args.ann_json}")
        is_enzyme = any("PDB_id" in e or "pdb_id" in e for e in annotations[:10])
        structure_ids = []
        for entry in annotations:
            sid = get_structure_id(entry)
            if sid:
                structure_ids.append(sid)
        structure_ids = list(dict.fromkeys(structure_ids))
    else:
        ids_input = args.structure_ids
        if os.path.isfile(ids_input):
            with open(ids_input, "r") as f:
                structure_ids = [line.strip() for line in f if line.strip()]
        else:
            structure_ids = [s.strip() for s in ids_input.split(",") if s.strip()]
        structure_ids = list(dict.fromkeys(structure_ids))
        is_enzyme = args.is_enzyme

    print(f"Found {len(structure_ids)} unique structures")

    # Load encoder
    print(f"Loading {args.encoder} encoder from {args.encoder_path} ...")
    if args.encoder == "esm3":
        model = load_esm3(args.encoder_path, args.device)
    elif args.encoder == "prot2text":
        model, tokenizer = load_prot2text(args.encoder_path, args.device)
    elif args.encoder == "saprot":
        model, tokenizer = load_saprot(args.encoder_path, args.device)
    print("Encoder loaded.")

    # Extract embeddings
    skipped = 0
    failed = 0
    for sid in tqdm(structure_ids, desc="Extracting embeddings"):
        out_path = os.path.join(
            args.output_dir, structure_id_to_emb_filename(sid)
        )
        if os.path.exists(out_path):
            skipped += 1
            continue

        pdb_filename = structure_id_to_pdb_filename(sid, is_enzyme=is_enzyme)
        pdb_path = os.path.join(args.structure_dir, pdb_filename)

        # Also try .cif if .pdb not found
        if not os.path.exists(pdb_path):
            cif_path = pdb_path.replace(".pdb", ".cif")
            if os.path.exists(cif_path):
                pdb_path = cif_path
            else:
                tqdm.write(f"[SKIP] Structure file not found: {pdb_path}")
                failed += 1
                continue

        try:
            if args.encoder == "esm3":
                emb = extract_esm3(model, pdb_path, args.device)
            elif args.encoder == "prot2text":
                emb = extract_prot2text(model, tokenizer, pdb_path, args.device)
            elif args.encoder == "saprot":
                chains = None
                if is_enzyme and "." in sid:
                    chains = [sid.split(".")[1]]
                emb = extract_saprot(
                    model, tokenizer, pdb_path,
                    args.foldseek_path, args.device, chains=chains,
                )

            torch.save(emb, out_path)
        except Exception as e:
            tqdm.write(f"[ERROR] {sid}: {e}")
            failed += 1

    total = len(structure_ids)
    done = total - skipped - failed
    print(f"\nDone. Processed: {done}, Skipped (existing): {skipped}, "
          f"Failed: {failed}, Total: {total}")


if __name__ == "__main__":
    main()
