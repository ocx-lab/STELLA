import torch
import torch.nn as nn
import re
from transformers import BertTokenizer

class IdentityMap(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, *args, **kwargs):
        return x

    @property
    def config(self):
        return {"mm_mlp_adapter_type": 'identity'}


class SimpleResBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.pre_norm = nn.LayerNorm(in_channels)

        self.proj = nn.Sequential(
            nn.Linear(in_channels, out_channels),
            nn.GELU(),
            nn.Linear(out_channels, out_channels)
        )
    def forward(self, x):
        x = self.pre_norm(x)
        print(self.pre_norm(x).shape)
        print(self.proj(x).shape)
        
        return x + self.proj(x)


# class ResidualBlock(nn.Module):
#     def __init__(self, input_features, output_features, activation=nn.GELU()):
#         super(ResidualBlock, self).__init__()
#         self.activation = activation
#         self.fc1 = nn.Linear(input_features, output_features)
#         self.fc2 = nn.Linear(output_features, output_features)

#     def forward(self, x):
#         residual = x
#         print(residual.shape)
#         out = self.fc1(x)
#         out = self.activation(out)
#         out = self.fc2(out)

#         if x.size(2) != out.size(2):
#             print(residual.shape)
#             residual = nn.Linear(x.size(2), out.size(2))(x)
#             print(residual.shape)
#         print(out.shape)
        
#         out += residual
#         out = self.activation(out)

#         return out
    
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResidualBlock,self).__init__()
        self.fc1 = nn.Linear(in_channels, out_channels)
        # self.ln1 = nn.LayerNorm(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(out_channels, out_channels)
        # self.ln2 = nn.LayerNorm(out_channels)
        
        self.shortcut = nn.Sequential()
        
    def forward(self, x):
        residual = x
        
        x = self.fc1(x)
        # x = self.ln1(x)
        x = self.relu(x)
        
        x = self.fc2(x)
        # x = self.ln2(x)
        
        shortcut = self.shortcut(residual)
        x += shortcut
        x = self.relu(x)
        
        return x

    
def build_prot_struc_adapter(config, delay_load=False, **kwargs):
    adapter_type = getattr(config, 'mm_mlp_adapter_type', 'linear')

    if adapter_type == 'linear':
        return nn.Linear(config.mm_prot_struc_hidden_size, config.hidden_size)
    
    if adapter_type == 'identity':
        return IdentityMap()

    if adapter_type == 'residual':
        modules = [nn.Linear(config.mm_prot_struc_hidden_size, config.hidden_size)]
        modules.append(ResidualBlock(config.hidden_size,config.hidden_size))
        return nn.Sequential(*modules)
    
    mlp_gelu_match = re.match(r'^mlp(\d+)x_gelu$', adapter_type)
    if mlp_gelu_match:
        mlp_depth = int(mlp_gelu_match.group(1))
        modules = [nn.Linear(config.mm_prot_struc_hidden_size, config.hidden_size)]
        for _ in range(1, mlp_depth):
            modules.append(nn.GELU())
            modules.append(nn.Linear(config.hidden_size, config.hidden_size))
        return nn.Sequential(*modules)
    
    mlp_silu_match = re.match(r'^mlp(\d+)x_silu$', adapter_type)
    if mlp_silu_match:
        mlp_depth = int(mlp_silu_match.group(1))
        modules = [nn.Linear(config.mm_prot_struc_hidden_size, config.hidden_size)]
        for _ in range(1, mlp_depth):
            modules.append(nn.SiLU())
            modules.append(nn.Linear(config.hidden_size, config.hidden_size))
        return nn.Sequential(*modules)
    
    raise ValueError(f'Unknown projector type: {adapter_type}')

