from .prot_struc_encoder import ProtStrucTower

def build_prot_struc_tower(model_args, **kwargs):
    structure_tower_name = getattr(model_args, 'mm_prot_struc_tower', getattr(model_args, 'prot_struc_tower_path', None))
    return ProtStrucTower(structure_tower_name, args=model_args, **kwargs)
