# import os
# import time
# import json
# import numpy as np
# import sys
# sys.path.append(".")


# # Get structural seqs from pdb file
# def get_struc_seq(foldseek,
#                   path,
#                   chains: list = None,
#                   process_id: int = 0,
#                   plddt_path: str = None,
#                   plddt_threshold: float = 70.) -> dict:
#     """
    
#     Args:
#         foldseek: Binary executable file of foldseek
#         path: Path to pdb file
#         chains: Chains to be extracted from pdb file. If None, all chains will be extracted.
#         process_id: Process ID for temporary files. This is used for parallel processing.
#         plddt_path: Path to plddt file. If None, plddt will not be used.
#         plddt_threshold: Threshold for plddt. If plddt is lower than this value, the structure will be masked.

#     Returns:
#         seq_dict: A dict of structural seqs. The keys are chain IDs. The values are tuples of
#         (seq, struc_seq, combined_seq).
#     """
#     assert os.path.exists(foldseek), f"Foldseek not found: {foldseek}"
#     assert os.path.exists(path), f"Pdb file not found: {path}"
#     assert plddt_path is None or os.path.exists(plddt_path), f"Plddt file not found: {plddt_path}"
    
#     tmp_save_path = f"get_struc_seq_{process_id}.tsv"
#     cmd = f"{foldseek} structureto3didescriptor -v 0 --threads 1 --chain-name-mode 1 {path} {tmp_save_path}"
#     os.system(cmd)

#     seq_dict = {}
#     name = os.path.basename(path)
#     with open(tmp_save_path, "r") as r:
#         for i, line in enumerate(r):
#             print(line)
#             desc, seq, struc_seq = line.split("\t")[:3]
            
#             # Mask low plddt
#             if plddt_path is not None:
#                 with open(plddt_path, "r") as r:
#                     plddts = np.array(json.load(r)["confidenceScore"])
                    
#                     # Mask regions with plddt < threshold
#                     indices = np.where(plddts < plddt_threshold)[0]
#                     np_seq = np.array(list(struc_seq))
#                     np_seq[indices] = "#"
#                     struc_seq = "".join(np_seq)
            
#             name_chain = desc.split(" ")[0]
#             chain = name_chain.replace(name, "").split("_")[-1]

#             if chains is None or chain in chains:
#                 if chain not in seq_dict:
#                     combined_seq = "".join([a + b.lower() for a, b in zip(seq, struc_seq)])
#                     seq_dict[chain] = (seq, struc_seq, combined_seq)
        
#     os.remove(tmp_save_path)
#     os.remove(tmp_save_path + ".dbtype")
#     return seq_dict

import os
import re
import time
import json
import numpy as np
import torch.distributed as dist

# Get structural seqs from pdb file
def get_struc_seq(foldseek,
                  path,
                  chains: list = None,
                  process_id: int = 0,
                  plddt_mask: bool = False,
                  plddt_threshold: float = 70.) -> dict:
    """

    Args:
        foldseek: Binary executable file of foldseek
        path: Path to pdb file
        chains: Chains to be extracted from pdb file. If None, all chains will be extracted.
        process_id: Process ID for temporary files. This is used for parallel processing.
        plddt_mask: If True, mask regions with plddt < plddt_threshold. plddt scores are from the pdb file.
        plddt_threshold: Threshold for plddt. If plddt is lower than this value, the structure will be masked.

    Returns:
        seq_dict: A dict of structural seqs. The keys are chain IDs. The values are tuples of
        (seq, struc_seq, combined_seq).
    """
    assert os.path.exists(foldseek), f"Foldseek not found: {foldseek}"
    assert os.path.exists(path), f"Pdb file not found: {path}"
    global_rank = dist.get_rank() 
    tmp_save_path = f"get_struc_seq_{global_rank}_{process_id}.tsv"

    cmd = f"{foldseek} structureto3didescriptor -v 0 --threads 1 --chain-name-mode 1 {path} {tmp_save_path}"
    os.system(cmd)
    
    seq_dict = {}
    name = os.path.basename(path)
    with open(tmp_save_path, "r") as r:
        for i, line in enumerate(r):
            desc, seq, struc_seq = line.split("\t")[:3]
            
            # Mask low plddt
            if plddt_mask:
                plddts = extract_plddt(path)
                assert len(plddts) == len(struc_seq), f"Length mismatch: {len(plddts)} != {len(struc_seq)}"
                
                # Mask regions with plddt < threshold
                indices = np.where(plddts < plddt_threshold)[0]
                np_seq = np.array(list(struc_seq))
                np_seq[indices] = "#"
                struc_seq = "".join(np_seq)
            
            name_chain = desc.split(" ")[0]
            chain = name_chain.replace(name, "").split("_")[-1]
            if chains is None or chain in chains:
                if chain not in seq_dict:
                    combined_seq = "".join([a + b.lower() for a, b in zip(seq, struc_seq)])
                    seq_dict[chain] = (seq, struc_seq, combined_seq)
    
    os.remove(tmp_save_path)
    os.remove(tmp_save_path + ".dbtype")
    return seq_dict


def extract_plddt(pdb_path: str) -> np.ndarray:
    """
    Extract plddt scores from pdb file.
    Args:
        pdb_path: Path to pdb file.

    Returns:
        plddts: plddt scores.
    """
    with open(pdb_path, "r") as r:
        plddt_dict = {}
        for line in r:
            line = re.sub(' +', ' ', line).strip()
            splits = line.split(" ")
            
            if splits[0] == "ATOM":
                # If position < 1000
                if len(splits[4]) == 1:
                    pos = int(splits[5])
                
                # If position >= 1000, the blank will be removed, e.g. "A 999" -> "A1000"
                # So the length of splits[4] is not 1
                else:
                    pos = int(splits[4][1:])
                
                plddt = float(splits[-2])
                
                if pos not in plddt_dict:
                    plddt_dict[pos] = [plddt]
                else:
                    plddt_dict[pos].append(plddt)
    
    plddts = np.array([np.mean(v) for v in plddt_dict.values()])
    return plddts

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--foldseek", default="stella/model/multimodal_encoder/bin/foldseek", help="path to foldseek binary")
    parser.add_argument("--pdb_path", required=True, help="path to a PDB file")
    args = parser.parse_args()
    res = get_struc_seq(args.foldseek, args.pdb_path, plddt_mask=False, plddt_threshold=70.)
    print(res)