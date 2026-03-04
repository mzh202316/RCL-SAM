# --------------------------------------------------------
# References:
# https://github.com/jxhe/unify-parameter-efficient-tuning
# --------------------------------------------------------
import math
import torch
import torch.nn as nn

class SpatialDynamicGate(nn.Module):
    """
    空间自适应门控 (Spatial Gating) - 使用 1x1 卷积取代 GAP + MLP。
    输出形状为 [B, H, W, C]，实现像素级控制。
    """
    def __init__(self, channel, reduction=4):
        super(SpatialDynamicGate, self).__init__()
        
        # 使用 3x3 卷积层构建模块
        self.conv_module = nn.Sequential(
            # 1. 降维卷积 (使用 3x3，迫使网络查看更大的局部邻域)
            nn.Conv2d(channel, channel // reduction, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            
            # 2. 升维卷积 (使用 1x1 或 3x3，这里保持 1x1 降低参数量)
            nn.Conv2d(channel // reduction, channel, kernel_size=1, bias=True),
            
            # Tanh 激活函数 (t=0 时输出 0，保持稳定性)
            nn.Tanh() 
        )
        
        # --- [关键初始化] 确保 t=0 时输出为 0 ---
        # 门控的最后卷积层的权重和偏置必须初始化为 0
        nn.init.zeros_(self.conv_module[2].weight)
        nn.init.zeros_(self.conv_module[2].bias)
        # ----------------------------------------

    def forward(self, x):
        # x shape: [B, H, W, C] (输入特征)
        
        # 1. Permute to [B, C, H, W] for Conv2D
        x_perm = x.permute(0, 3, 1, 2)
        
        # 2. Compute spatial gate mask [B, C, H, W]
        gate_mask = self.conv_module(x_perm) 
        
        # 3. Permute back to [B, H, W, C] for pixel-wise multiplication
        return gate_mask.permute(0, 2, 3, 1)

class Adapter_IPF(nn.Module):
    def __init__(self,
                 embedding_dim=96,
                 mlp_dim=96,
                 config=None,
                 d_model=None,
                 bottleneck=None,
                 dropout=0.0,
                 init_option="lora",
                 adapter_scalar="1.0",
                 adapter_layernorm_option="in",
                 layer_id: int = 0): # <--- [新增] 接收 layer_id
        super().__init__()
        self.n_embd = embedding_dim
        self.mlp_dim = mlp_dim

        #_before
        self.adapter_layernorm_option = adapter_layernorm_option

        self.adapter_layer_norm_before = None
        if adapter_layernorm_option == "in" or adapter_layernorm_option == "out":
            self.adapter_layer_norm_before = nn.LayerNorm(self.n_embd)

        if adapter_scalar == "learnable_scalar":
            self.scale = nn.Parameter(torch.ones(1))
        else:
            self.scale = float(adapter_scalar)

        self.down_proj = nn.Linear(self.n_embd, self.mlp_dim)
        self.non_linear_func = nn.ReLU(inplace=True)
        self.up_proj = nn.Linear(self.mlp_dim, self.n_embd)

        self.dynamic_gate_ipf = SpatialDynamicGate(self.n_embd)
        # --- [新增] 日志记录属性 ---
        self.layer_id = layer_id
        self.log_this_step = False # 由 train.py 开启
        self.log_dict = None       # 由 train.py 传入
        # --- 结束 ---

        self.att2 = TripletAttention()
        self.bn = nn.BatchNorm2d(mlp_dim)

        self.dropout = dropout
        if init_option == "bert":
            raise NotImplementedError
        elif init_option == "lora":
            with torch.no_grad():
                nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
                nn.init.kaiming_uniform_(self.up_proj.weight, a=math.sqrt(5)) # [新增]
                nn.init.zeros_(self.down_proj.bias)
                nn.init.zeros_(self.up_proj.bias)


    def forward(self, x, deep_adapt=None, add_residual=True, residual=None):
        Fin = x
        residual = x if residual is None else residual
        if self.adapter_layernorm_option == 'in':
            x = self.adapter_layer_norm_before(x)

        down = self.down_proj(x)
        down = self.non_linear_func(down)

        down = down + deep_adapt
        
        down = down.permute(0, 3, 1, 2)
        down = self.bn(down)
        down = self.att2(down)
        down = down.permute(0, 2, 3, 1)
        down = nn.functional.dropout(down, p=self.dropout, training=self.training)
        up = self.up_proj(down)

        static_scale = self.scale                 # alpha_l
        dynamic_scale = self.dynamic_gate_ipf(Fin) # sigma(MLP(Fin))

        # --- [新增] 记录门控值 ---
        if self.log_this_step and self.log_dict is not None:
            # 我们记录门控输出的平均绝对值，看它是否在学习 (偏离0)
            # (1.0 + dynamic_scale)
            gate_mean_abs = dynamic_scale.abs().mean().item()
            self.log_dict[f'gate_ipf_l{self.layer_id}'].append(gate_mean_abs)
        # --- 结束 ---
        
        up = up * static_scale * dynamic_scale # [新] 融合后的门控

        if self.adapter_layernorm_option == 'out':
            up = self.adapter_layer_norm_before(up)

        if add_residual:
            output = up + residual
        else:
            output = up

        return output


# -----------------TA----------------------
class BasicConv(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True,
                 bn=True, bias=False):
        super(BasicConv, self).__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding,
                              dilation=dilation, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_planes, eps=1e-5, momentum=0.01, affine=True) if bn else None
        self.relu = nn.ReLU() if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x


class ZPool(nn.Module):
    def forward(self, x):
        return torch.cat((torch.max(x, 1)[0].unsqueeze(1), torch.mean(x, 1).unsqueeze(1)), dim=1)


class AttentionGate(nn.Module):
    def __init__(self):
        super(AttentionGate, self).__init__()
        kernel_size = 7
        self.compress = ZPool()
        self.conv = BasicConv(2, 1, kernel_size, stride=1, padding=(kernel_size - 1) // 2, relu=False)

    def forward(self, x):
        x_compress = self.compress(x)
        x_out = self.conv(x_compress)
        scale = torch.sigmoid_(x_out)
        return x * scale


class TripletAttention(nn.Module):
    def __init__(self, no_spatial=False):
        super(TripletAttention, self).__init__()
        self.cw = AttentionGate()
        self.hc = AttentionGate()
        self.no_spatial = no_spatial
        if not no_spatial:
            self.hw = AttentionGate()

    def forward(self, x):
        x_perm1 = x.permute(0, 2, 1, 3).contiguous()
        x_out1 = self.cw(x_perm1)
        x_out11 = x_out1.permute(0, 2, 1, 3).contiguous()
        x_perm2 = x.permute(0, 3, 2, 1).contiguous()
        x_out2 = self.hc(x_perm2)
        x_out21 = x_out2.permute(0, 3, 2, 1).contiguous()
        if not self.no_spatial:
            x_out = self.hw(x)
            x_out = 1 / 3 * (x_out + x_out11 + x_out21)
        else:
            x_out = 1 / 2 * (x_out11 + x_out21)
        return x_out