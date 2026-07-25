# from transformers.trainer_pt_utils import LabelSmoother
# IGNORE_TOKEN_ID = LabelSmoother.ignore_index #-100
CONTROLLER_HEART_BEAT_EXPIRATION = 30
WORKER_HEART_BEAT_INTERVAL = 15

LOGDIR = "./serve_log"

# Model Constants
IGNORE_INDEX = -100
PROT_TOKEN_INDEX = -200
DEFAULT_PROT_STRUC_TOKEN = "<structure>"
DEFAULT_PROT_PATCH_TOKEN = "<PATCH_PROT>"
DEFAULT_PROT_START_TOKEN = "<START_PROT>"
DEFAULT_PROT_END_TOKEN = "<END_PROT>"
PROT_PLACEHOLDER = "<PLH_PROT>"
RESTYPES = [
    "<Ala>",
    "<Cys>",
    "<Asp>",
    "<Glu>",
    "<Phe>",
    "<Gly>",
    "<His>",
    "<Ile>",
    "<Lys>",
    "<Leu>",
    "<Met>",
    "<Asn>",
    "<Pyl>",
    "<Pro>",
    "<Gln>",
    "<Arg>",
    "<Ser>",
    "<Thr>",
    "<Sec>",
    "<Val>",
    "<Trp>",
    "<Tyr>"
]

RESNAMES=[
    "Alanine",
    "Cysteine",
    "Aspartate",
    "Glutamate",
    "Phenylalanine",
    "Glycine",
    "Histidine",
    "Isoleucine",
    "Lysine",
    "Leucine",
    "Methionine",
    "Asparagine",
    "Pyrrolysine",
    "Proline",
    "Glutamine",
    "Arginine",
    "Serine",
    "Threonine",
    "Selenocysteine",
    "Valine",
    "Tryptophan",
    "Tyrosine"
]