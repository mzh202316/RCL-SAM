import torch
import torch.nn as nn
import torch.nn.functional as F

# =========================================================================
# 纯 PyTorch 实现版本：彻底移除对 mmcv 和 ops 的依赖
# 解决了 ModuleNotFoundError 和 编译失败 的所有问题
# =========================================================================
class EVP_Adapter(nn.Module):
    """
    [升级版] L-EVP (Learnable Explicit Visual Prompting)
    1. 解冻高频提取器，让模型自适应学习边缘。
    2. 引入多尺度感知 (3x3 和 5x5)。
    3. 加入 SE-Block 过滤高频噪声。
    """
    def __init__(self, dim, reduction=4):
        super().__init__()
        
        # A. 可学习的高频提取器 (不再冻结)
        # 分为两路：一路看细细节(3x3)，一路看粗轮廓(5x5/Dilated)
        self.hf_conv3 = nn.Conv2d(dim // 2, dim // 2, kernel_size=3, padding=1, groups=dim // 2)
        self.hf_conv5 = nn.Conv2d(dim // 2, dim // 2, kernel_size=5, padding=2, groups=dim // 2)
        
        # B. 适配器 (MLP)
        self.adapter = nn.Sequential(
            nn.Conv2d(dim, dim // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, dim, kernel_size=1),
            nn.Tanh() # 保持 Tanh，输出 [-1, 1] 用于调节特征
        )
        
        # C. 噪声过滤器 (SE-Block) - 关键！防止注入噪声
        self.se_filter = SEBlock(dim, reduction=reduction) # 确保你已经定义了 SEBlock
        
        # D. 注入系数 (初始化为极小值，让模型从 0 开始学)
        self.scale = nn.Parameter(torch.zeros(dim, 1, 1) + 1e-4) 

    def forward(self, x):
        # 1. 提取多尺度高频信息 (Learnable)
        # 原始输入 x: (B, C, H, W)
        h1 = self.hf_conv3(x[:, :x.shape[1]//2, :, :]) # 前一半通道过 3x3
        h2 = self.hf_conv5(x[:, x.shape[1]//2:, :, :]) # 后一半通道过 5x5
        hf_prior = torch.cat([h1, h2], dim=1)
        
        # 残差连接：保留一点原始信息，防止边缘提取丢失太多语义
        hf_prior = hf_prior + x 
        
        # 2. 生成 Prompt
        hf_prompt = self.adapter(hf_prior)
        
        # 3. 过滤噪声 (很重要)
        hf_prompt = self.se_filter(hf_prompt)
        
        # 4. 注入 (使用加权乘法)
        # x * prompt 相当于对原始特征进行“空间重加权” (增强边缘，抑制背景)
        return x + self.scale * (x * hf_prompt)

class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation Block
    作用：自适应地重新校准通道特征响应，抑制对当前任务无用的通道。
    """
    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        # 这里的乘法会自动广播，给每个通道赋予不同的权重
        return x * y.expand_as(x)
    
class MultiScaleDetailInjection(nn.Module):
    """
    [Plan B] 纯 PyTorch 实现的细节注入模块
    使用标准 MultiheadAttention 替代 MSDeformAttn。
    """
    def __init__(self, dim, cnn_channels_list, num_heads=8):
        super().__init__()
        
        # 1. 通道对齐 (将不同尺度的 CNN 特征投影到相同维度)
        self.input_projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_ch, dim, kernel_size=1),
                nn.GroupNorm(32, dim), 
            )
            for in_ch in cnn_channels_list
        ])

        self.evp_adapters = nn.ModuleList([
            EVP_Adapter(dim) for _ in cnn_channels_list
        ])

        self.se_layers = nn.ModuleList([
            SEBlock(dim, reduction=16) for _ in cnn_channels_list
        ])

        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            batch_first=True
        )
        
        self.norm_v = nn.LayerNorm(dim)
        self.norm_c = nn.LayerNorm(dim) 
        self.proj_drop = nn.Dropout(0.0)

    def forward(self, vit_feat, cnn_feats_list):
        B, C, H, W = vit_feat.shape
        
        # --- 1. 准备 Query (ViT) ---
        query = vit_feat.flatten(2).transpose(1, 2) # (B, Nq, C)
        query = self.norm_v(query)
        
        # --- 2. 准备 Key/Value (多尺度 CNN) ---
        src_flatten = []
        for feat, proj, evp_layer, se_layer in zip(cnn_feats_list, self.input_projs, self.evp_adapters, self.se_layers):
            feat = proj(feat)
            feat = evp_layer(feat) 
            feat = se_layer(feat)
            src_flatten.append(feat.flatten(2).transpose(1, 2))
            
        # 拼接所有层级的特征
        value = torch.cat(src_flatten, 1) 
        key = self.norm_c(value)
        value = self.norm_c(value)
        
        # --- 3. 注意力计算 ---
        # 这里的计算是全局的，虽然显存略高于 Deformable Attention，
        # 但在 SAM 的特征尺度下 (64x64) 运行毫无压力。
        attn_output, _ = self.attn(
            query=query,
            key=key,
            value=value
        )
        
        # --- 4. 恢复形状 ---
        out = vit_feat.flatten(2).transpose(1, 2) + self.proj_drop(attn_output)
        return out.transpose(1, 2).view(B, C, H, W)


class AsymmetricFusionV2(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        
        # 定义 CNN 各层的通道数 (请确保和 image_encoder.py 输出一致)
        self.cnn_channels = [128, 256, 256]
        
        # 实例化纯 PyTorch 版本的注入模块
        self.detail_inject = MultiScaleDetailInjection(embed_dim, self.cnn_channels)
        
        # 简单的卷积融合
        self.fusion_conv = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1)

    def forward(self, vit_feat, cnn_feats_list):
        for i, (feat, expected_ch) in enumerate(zip(cnn_feats_list, self.cnn_channels)):
            assert feat.shape[1] == expected_ch, \
                f"CNN feature layer {i} channel mismatch! Expected {expected_ch}, got {feat.shape[1]}"
        vit_injected = self.detail_inject(vit_feat, cnn_feats_list)
        return self.fusion_conv(vit_injected)