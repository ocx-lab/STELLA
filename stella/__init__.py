import os as _os, sys as _sys

_PROJECT_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in [
    _PROJECT_ROOT,                              # stella.*, esm2.*
    _os.path.join(_PROJECT_ROOT, "esm"),        # esm.*
    _os.path.join(_PROJECT_ROOT, "Prot2Text"),  # prot2text_dataset.*, prot2text_model.*
]:
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import warnings
warnings.filterwarnings("ignore", message="Reliance on distutils from stdlib is deprecated", category=UserWarning)

from .model import StellaLlamaForCausalLM
from .model import StellaMistralForCausalLM
from .model import StellaPhiForCausalLM
from .model import StellaGemmaForCausalLM
from .model import StellaGalacticaForCausalLM
