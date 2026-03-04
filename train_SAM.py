
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR, CosineAnnealingWarmRestarts
import datetime
import torch.nn.functional as F
import model_utils.cfg as cfg
import numpy as np
import os
import random
from tqdm import tqdm
from glob import glob
from sklearn.model_selection import train_test_split
from collections import defaultdict
import matplotlib.pyplot as plt
# 导入新的Dataset和支持提示的SAM模型
from model_utils.dataset_split import EfficientInstanceDataset 
from SAM.build_sam import model_sam
import albumentations as A
from albumentations.pytorch import ToTensorV2
import kornia.morphology as morph  # <== 新增这一行
from SAM.modeling.adapter_ipf import Adapter_IPF
from SAM.modeling.adapter_mdt import Adapter_MDT
from SAM.modeling.sam import EdgeHead
import cv2

# --- 种子和设备设置 ---
def set_seed(seed=0):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(20)
device = torch.device('cuda:1') if torch.cuda.is_available() else torch.device('cpu')

input_channels = 3
# 定义梯度累积步数 (您的“虚拟”Batch Size)
gradient_accumulation_steps = 8

# --- 1. 数据加载与增强 (适配新数据格式) ---
print("--- 1. 定义数据增强并加载数据集 (实例模式) ---")

# 数据增强流程保持不变
augs = A.Compose([
    A.Resize(height=cfg.image_size, width=cfg.image_size),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.Normalize(mean=(0.2728952803211332,0.2880455684398951,0.27569298358569455), std=(0.15694177176540902,0.15883038998662755,0.16115290209961342)),
    ToTensorV2(),
])

# --- 自动划分训练集和验证集 (黄金标准：按原始大图ID) ---
# 请确保这里的路径正确
IMAGE_DIR = os.path.join(cfg.TRAIN_ROOT, 'images') # 原始图片文件夹
INSTANCE_MASK_DIR = "./dataset/train_512/tif_instance_masks" # 您的单实例掩码文件夹

all_instance_files = glob(os.path.join(INSTANCE_MASK_DIR, "*.png"))
if not all_instance_files:
    raise FileNotFoundError(f"在文件夹 '{INSTANCE_MASK_DIR}' 中没有找到任何单实例掩码文件。")

print("--- 正在根据【原始大图Scene ID】进行分组划分 (黄金标准) ---")

# 1. 创建一个字典，将 SceneID 映射到其实例文件列表
scene_to_files = defaultdict(list)
for f in all_instance_files:
    filename = os.path.basename(f)
    
    # 根据您的文件名 'CGDZ_1_offset_tile_...' 提取 SceneID
    # 我们假设 SceneID 是 '_offset_tile_' 之前的部分
    parts = filename.split('_offset_tile_', 1) 
    
    if len(parts) == 2:
        scene_id = parts[0] # 这将提取出 'CGDZ_1'
    else:
        # 如果文件名格式不匹配，将其归为一个 'unknown' 组
        # 您可以检查 'unknown' 组，确保所有文件都被正确解析
        scene_id = 'unknown' 
        
    scene_to_files[scene_id].append(f)

# 2. 得到所有唯一的 Scene ID
all_scene_ids = list(scene_to_files.keys())

# 3. 对 *Scene ID* 进行划分
train_scene_ids, val_scene_ids = train_test_split(
    all_scene_ids, 
    test_size=0.1875, 
    random_state=42
)

print(f"原始大图划分为: {len(train_scene_ids)} 个用于训练, {len(val_scene_ids)} 个用于验证。")
print(f"验证集Scene IDs: {val_scene_ids}") # 打印出验证集ID，以便核查

# 4. 根据划分好的 Scene ID，重建 train_files 和 val_files 列表
train_files = []
for scene_id in train_scene_ids:
    train_files.extend(scene_to_files[scene_id])

val_files = []
for scene_id in val_scene_ids:
    val_files.extend(scene_to_files[scene_id])

print(f"数据划分完成: {len(train_files)} 个训练实例, {len(val_files)} 个验证实例。")

# --- 新增步骤：为高效训练策略准备数据 ---

def get_unique_image_files(instance_files, image_dir, image_extensions=['.tif', '.tiff', '.png', '.jpg', '.jpeg']):
    """
    辅助函数：
    从实例文件列表 (e.g., ..._instance_01.png)
    推导出唯一的源图像文件列表 (e.g., ..._tile_0_2048.tif)
    """
    unique_image_prefixes = set()
    for f in instance_files:
        # 1. 获取实例前缀 (e.g., "CGDZ_1_offset_tile_0_2048")
        base_name = os.path.basename(f).rsplit('_instance_', 1)[0]
        unique_image_prefixes.add(base_name)
    
    # 2. 转换回完整的图像文件名
    unique_image_files = []
    for prefix in unique_image_prefixes:
        found = False
        for ext in image_extensions:
            # 在图像目录中查找匹配的 TIF, PNG 等
            potential_path = os.path.join(image_dir, prefix + ext)
            if os.path.exists(potential_path):
                unique_image_files.append(potential_path)
                found = True
                break
        if not found:
            print(f"警告: 找不到实例前缀 '{prefix}' 对应的源图像文件。")
            
    return unique_image_files

print("--- 正在为高效加载器准备唯一图像列表 ---")
# 假设 IMAGE_DIR 变量在上面已经定义
train_image_files = get_unique_image_files(train_files, IMAGE_DIR)
val_image_files = get_unique_image_files(val_files, IMAGE_DIR)

print(f"唯一训练图像数: {len(train_image_files)}")
print(f"唯一验证图像数: {len(val_image_files)}")

# --- 新增结束 ---

# 实例化新的Dataset
train_dataset = EfficientInstanceDataset(
    image_files=train_image_files, 
    instance_mask_dir=INSTANCE_MASK_DIR, 
    augmentations=augs, 
    input_channels=input_channels,
    num_pos_points=2,  
    num_neg_points=1
)
val_dataset = EfficientInstanceDataset(
    image_files=val_image_files, 
    instance_mask_dir=INSTANCE_MASK_DIR, 
    augmentations=augs, # 使用验证集增强
    input_channels=input_channels,
    num_pos_points=2,  
    num_neg_points=1
)

# 创建DataLoader
def efficient_collate_fn(batch):
    """
    自定义 collate_fn，用于过滤掉因数据增强而丢失所有实例的 None 样本。
    """
    sample = batch[0] # batch_size=1, 所以 batch 是 [sample]
    if sample is None:
        return None
    return sample

class DistanceHead(nn.Module):
    def __init__(self, input_dim=256):
        super().__init__()
        self.decoder = nn.Sequential(
            # Stage 1: 32 -> 64 (x2)
            nn.Conv2d(input_dim, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            
            # Stage 2: 64 -> 128 (x2)
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            
            # Stage 3: 128 -> 256 (x2)
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),

            # 🟢 [新增] Stage 4: 256 -> 512 (x2)
            # 补上这层后，总倍率达到 16倍，输出就是 512x512 了
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            
            # Output Layer
            nn.Conv2d(16, 1, kernel_size=1) 
        )

    def forward(self, x):
        return self.decoder(x)
    
class MultiTaskLoss(nn.Module):
    def __init__(self, num_tasks=4): # 4个任务: Mask, IoU, Edge, Distance
        super(MultiTaskLoss, self).__init__()
        # log_vars 对应论文中的 log(sigma^2)
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))

    def forward(self, losses):
        # losses: [loss_mask, loss_iou, loss_edge, loss_dist]
        final_loss = 0
        for i, loss in enumerate(losses):
            # 论文公式: 1/(2*sigma^2) * Loss + log(sigma)
            # 使用 exp(-log_var) 代替 1/sigma^2
            precision = torch.exp(-self.log_vars[i])
            final_loss += 0.5 * precision * loss + 0.5 * self.log_vars[i]
        return final_loss

# !! 关键：BATCH_SIZE 必须为 1 !!
# 我们将使用梯度累积来模拟大 Batch Size
train_data = DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers=8, pin_memory=True, collate_fn=efficient_collate_fn)
val_data = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=8, pin_memory=True, collate_fn=efficient_collate_fn)
print(f"数据集加载成功。")

def plot_training_curves(history, save_path=None):
    epochs = range(1, len(history['train_loss']) + 1)

    fig, axes = plt.subplots(3, 2, figsize=(12, 12))
    fig.suptitle("Training Curves", fontsize=16)

    # --- Train Loss (0, 0) ---
    axes[0, 0].plot(epochs, history['train_loss'], marker='o', markersize=3)
    axes[0, 0].set_title("Train Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].grid(True)

    # --- Val Dice (0, 1) ---
    # --- 🟢 [修改] Val Dice (0, 1) 画三条线 ---
    ax = axes[0, 1]
    if 'val_dice_step0' in history and len(history['val_dice_step0']) > 0:
        # Step 0: 浅绿色 (Light Green) - 虚线
        ax.plot(epochs, history['val_dice_step0'], label='Step 0 (Initial)', 
                color='lightgreen', linestyle='--', alpha=0.8)
        
        # Step 1: 中绿色 (Lime Green)
        ax.plot(epochs, history['val_dice_step1'], label='Step 1 (+1 Click)', 
                color='limegreen', linestyle='-')
        
        # Step 2: 深绿色 (Forest Green) - 实线带点
        ax.plot(epochs, history['val_dice_step2'], label='Step 2 (+2 Clicks)', 
                color='darkgreen', marker='.', markersize=4)

    ax.set_title("Validation Dice (Interactive)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Dice")
    ax.legend(loc='lower right')
    ax.grid(True)

    # --- Val IoU (1, 0) ---
    ax = axes[1, 0]
    if 'val_iou_step0' in history and len(history['val_iou_step0']) > 0:
        # Step 0: 浅橙色
        ax.plot(epochs, history['val_iou_step0'], label='Step 0 (Initial)', 
                color='navajowhite', linestyle='--', alpha=0.8)
        # Step 1: 橙色
        ax.plot(epochs, history['val_iou_step1'], label='Step 1 (+1 Click)', 
                color='orange', linestyle='-')
        # Step 2: 红色
        ax.plot(epochs, history['val_iou_step2'], label='Step 2 (+2 Clicks)', 
                color='red', marker='.', markersize=4)

    ax.set_title("Validation IoU (Interactive)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("IoU")
    ax.legend(loc='lower right') # 图例
    ax.grid(True)

    # --- Learning Rate (1, 1) ---
    axes[1, 1].plot(epochs, history['lr'], marker='o', color='red', markersize=3)
    axes[1, 1].set_title("Learning Rate")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("LR")
    axes[1, 1].grid(True)

    # --- [新增] Gate Intensity (2, 0) ---
    # 检查是否有数据（防止初期报错）
    if 'gate_ipf' in history and len(history['gate_ipf']) > 0:
        axes[2, 0].plot(epochs, history['gate_ipf'], label='Avg IPF Gate', color='purple', linestyle='-', marker='.')
    if 'gate_mdt' in history and len(history['gate_mdt']) > 0:
        axes[2, 0].plot(epochs, history['gate_mdt'], label='Avg MDT Gate', color='brown', linestyle='--', marker='.')
    
    axes[2, 0].set_title("Avg Gate Intensity (Global)")
    axes[2, 0].set_xlabel("Epoch")
    axes[2, 0].set_ylabel("Sigmoid Value (0-1)")
    axes[2, 0].set_ylim(0, 1.0) # Gate 值通常在 sigmoid 后是 0-1
    axes[2, 0].legend()
    axes[2, 0].grid(True)

    # --- 空白图 (2, 1) ---
    # 如果没有第六个图，可以隐藏坐标轴
    axes[2, 1].axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if save_path is not None:
        plt.savefig(save_path, dpi=200)
        plt.close()
    else:
        plt.show()


# --- 2. 模型, 损失函数, 优化器 ---
print("--- 2. 初始化模型, 损失函数和优化器 ---")

image_size = cfg.image_size
sam = model_sam(image_size=image_size, input_channels=input_channels).to(device)
edge_head = EdgeHead(input_dim=256).to(device)
dist_head = DistanceHead(input_dim=256).to(device)
mt_loss_fn = MultiTaskLoss(num_tasks=4).to(device)

def get_next_points_batch(pred_masks, gt_masks, prev_coords, prev_labels, num_points=3):
    """
    一次性采样 num_points 个修正点
    """
    N, _, H, W = pred_masks.shape
    device = pred_masks.device
    
    pred_binary = (pred_masks > 0.0).float() 
    fn_mask = (gt_masks > 0.5) & (pred_binary < 0.5) # 漏检 (需 Label 1)
    fp_mask = (gt_masks < 0.5) & (pred_binary > 0.5) # 误检 (需 Label 0)
    
    new_points_list = []  # 最终 shape 应为 (N, num_points, 2)
    new_labels_list = []  # 最终 shape 应为 (N, num_points)
    
    for i in range(N):
        # 获取当前实例的错误索引
        fn_mask_np = fn_mask[i, 0].cpu().numpy().astype(np.uint8)
        fp_mask_np = fp_mask[i, 0].cpu().numpy().astype(np.uint8)
        
        num_fn = np.sum(fn_mask_np)
        num_fp = np.sum(fp_mask_np)
        total_error_pixels = num_fn + num_fp
        
        instance_points = []
        instance_labels = []
        
        if total_error_pixels == 0:
            # 完美预测，填 padding 点
            for _ in range(num_points):
                instance_points.append([0.0, 0.0])
                instance_labels.append(0) # 默认为负点 label
        else:
            # --- 策略分配 ---
            if num_fn > 0 and num_fp > 0:
                fn_ratio = num_fn / total_error_pixels
                point_types = torch.rand(num_points) < fn_ratio 
            elif num_fn > 0:
                point_types = torch.ones(num_points, dtype=torch.bool)
            else:
                point_types = torch.zeros(num_points, dtype=torch.bool)
            
            # --- 辅助函数：找最大距离点 ---
            def get_center_point(mask_u8):
                # 距离变换：计算每个前景像素到最近背景像素的距离
                dist_map = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
                # 找到最大距离的位置 (min_val, max_val, min_loc, max_loc)
                _, _, _, max_loc = cv2.minMaxLoc(dist_map)
                # max_loc 是 (x, y)
                return max_loc[1], max_loc[0] # 返回 y, x

            # 标记是否已经采过中心点 (保证每种错误类型的第一个点是中心点)
            fn_center_picked = False
            fp_center_picked = False

            # 获取所有索引备用 (用于随机采样)
            if num_fn > 0:
                fn_indices = torch.nonzero(torch.from_numpy(fn_mask_np), as_tuple=False)
            if num_fp > 0:
                fp_indices = torch.nonzero(torch.from_numpy(fp_mask_np), as_tuple=False)

            for is_fn in point_types:
                # === 采样逻辑 ===
                y, x, label = 0, 0, 0
                
                if is_fn and num_fn > 0:
                    label = 1
                    if not fn_center_picked:
                        # >>>> 核心修改：第一个 FN 点取视觉中心 <<<<
                        y, x = get_center_point(fn_mask_np)
                        fn_center_picked = True
                    else:
                        # 后续 FN 点随机
                        idx = torch.randint(len(fn_indices), (1,)).item()
                        y, x = fn_indices[idx]
                        
                elif not is_fn and num_fp > 0:
                    label = 0
                    if not fp_center_picked:
                        # >>>> 核心修改：第一个 FP 点取视觉中心 <<<<
                        y, x = get_center_point(fp_mask_np)
                        fp_center_picked = True
                    else:
                        # 后续 FP 点随机
                        idx = torch.randint(len(fp_indices), (1,)).item()
                        y, x = fp_indices[idx]
                else:
                    # 兜底逻辑 (理论上走不到这里，除非分配了点但没像素)
                    label = 0
                    y, x = 0, 0

                # 归一化 (注意 x对应W, y对应H)
                if isinstance(y, torch.Tensor): y = y.item()
                if isinstance(x, torch.Tensor): x = x.item()
                
                norm_x = (x / (W - 1)) * 2.0 - 1.0
                norm_y = (y / (H - 1)) * 2.0 - 1.0
                instance_points.append([norm_x, norm_y])
                instance_labels.append(label)

        new_points_list.append(instance_points)
        new_labels_list.append(instance_labels)
    
    # 转 Tensor
    new_points = torch.tensor(new_points_list, device=device, dtype=torch.float)
    new_labels = torch.tensor(new_labels_list, device=device, dtype=torch.int)
    
    # 拼接
    next_coords = torch.cat([prev_coords, new_points], dim=1)
    next_labels = torch.cat([prev_labels, new_labels], dim=1)
    
    return next_coords, next_labels

print("--- 2.1. 设置【差分学习率】 ---")
base_lr = cfg.lr  # (这就是您的 5e-5) 基础训练学习率
gate_lr = base_lr * 8   # 为门控设置 5 倍的激进学习率

# 1. 分离参数组
base_params = [] # "旧"的适配器、CNN、Head等
gate_params = [] # "新"的门控参数

# 递归函数，用于遍历所有可训练参数
def get_params_groups(model_module, base_list, gate_list, module_prefix=""):
    for name, param in model_module.named_parameters():
        if not param.requires_grad: 
            continue    
        if "dynamic_gate" in name:
            gate_list.append(param)
        else:
            base_list.append(param)

# 遍历 SAM 模型 (sam)
get_params_groups(sam, base_params, gate_params, "sam")

# 3. 构建优化器参数列表
optimizer_params = [
    {"params": base_params, "lr": base_lr},
    {"params": gate_params, "lr": gate_lr},
    {"params": edge_head.parameters(), "lr": base_lr},
    {"params": dist_head.parameters(), "lr": base_lr},
        {"params": mt_loss_fn.parameters(), "lr": base_lr},
]

# 4. 初始化优化器
optimizer = AdamW(optimizer_params, eps=1e-4, weight_decay=1e-4) #

print(f"优化器设置完毕：使用差分学习率。")
print(f"  - {len(base_params)} 个基础可训练参数 (LR={base_lr})")
print(f"  - {len(gate_params)} 个门控参数 (LR={gate_lr})")
# === 修改结束 ===

# --- 新的 LR Scheduler (热恢复 + 余弦衰减) ---
WARMUP_EPOCHS = 3  # 定义热恢复的周期数 (例如 5 轮)
TOTAL_EPOCHS = cfg.EPOCH_NUMBER # 总训练周期
print(f"--- 启用学习率调度: {WARMUP_EPOCHS} 轮热恢复 + {TOTAL_EPOCHS - WARMUP_EPOCHS} 轮余弦衰减 ---")
if TOTAL_EPOCHS <= WARMUP_EPOCHS:
    print(f"警告: 总周期数 ({TOTAL_EPOCHS}) 小于或等于热恢复周期 ({WARMUP_EPOCHS})。")
    print("将仅使用线性热恢复。")
    scheduler = LinearLR(
        optimizer,
        start_factor=0.01, # 从 optimizer.lr * 0.01 开始
        end_factor=1.0,    # 增加到 optimizer.lr * 1.0
        total_iters=WARMUP_EPOCHS # 在 WARMUP_EPOCHS 轮内完成
    )
else:
    scheduler_warmup = LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=WARMUP_EPOCHS
    )
    main_epochs = TOTAL_EPOCHS - WARMUP_EPOCHS
    scheduler_cosine = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10, 
        T_mult=2,
        eta_min=1e-6       # 最小学习率
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[scheduler_warmup, scheduler_cosine],
        milestones=[WARMUP_EPOCHS]
    )

def compute_boundary_metrics(pred_mask, gt_mask, tolerance=2.0):
    """
    计算标准的 Boundary F-score (BF-score), Precision, Recall
    
    Args:
        pred_mask (np.array): 预测掩码 (H, W), bool 或 uint8 (0/1)
        gt_mask (np.array):   真实掩码 (H, W), bool 或 uint8 (0/1)
        tolerance (float):    容忍距离 (像素)，默认 2.0
        
    Returns:
        f_score, precision, recall (均为 float)
    """
    # 1. 确保输入为布尔类型
    pred_mask = pred_mask > 0.5
    gt_mask = gt_mask > 0.5
    
    # 2. 提取边界 (使用形态学梯度，针对二值图最准确)
    # 定义 3x3 结构元素
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    
    # 边界 = 膨胀 - 腐蚀 (或者 Mask - 腐蚀)
    # 这里使用 morphological_gradient 处理 uint8
    pred_boundary = cv2.morphologyEx(pred_mask.astype(np.uint8), cv2.MORPH_GRADIENT, kernel) > 0
    gt_boundary = cv2.morphologyEx(gt_mask.astype(np.uint8), cv2.MORPH_GRADIENT, kernel) > 0
    
    # 处理空边界情况
    pred_has_boundary = np.any(pred_boundary)
    gt_has_boundary = np.any(gt_boundary)
    
    if not pred_has_boundary and not gt_has_boundary:
        return 1.0, 1.0, 1.0 # 都是空的，完美匹配
    if not pred_has_boundary or not gt_has_boundary:
        return 0.0, 0.0, 0.0 # 一个空一个不空，0分

    # 3. 计算距离变换 (Distance Transform)
    # distanceTransform 计算到最近“零像素”的距离
    # 因此我们需要：边界位置为 0，非边界位置为 1
    
    # 准备 GT 的距离场 (用于计算 Precision: Pred边界点 离 GT边界 有多远)
    gt_dist_input = (~gt_boundary).astype(np.uint8) # 边界变0，背景变1
    gt_dist_map = cv2.distanceTransform(gt_dist_input, cv2.DIST_L2, 3)
    
    # 准备 Pred 的距离场 (用于计算 Recall: GT边界点 离 Pred边界 有多远)
    pred_dist_input = (~pred_boundary).astype(np.uint8)
    pred_dist_map = cv2.distanceTransform(pred_dist_input, cv2.DIST_L2, 3)
    
    # 4. 计算 Precision
    # 取出所有 Pred 边界像素在 gt_dist_map 上的距离值
    pred_boundary_dists = gt_dist_map[pred_boundary]
    # 距离小于 tolerance 的比例
    precision = np.sum(pred_boundary_dists < tolerance) / (len(pred_boundary_dists) + 1e-8)
    
    # 5. 计算 Recall
    # 取出所有 GT 边界像素在 pred_dist_map 上的距离值
    gt_boundary_dists = pred_dist_map[gt_boundary]
    recall = np.sum(gt_boundary_dists < tolerance) / (len(gt_boundary_dists) + 1e-8)
    
    # 6. 计算 F-score
    if precision + recall == 0:
        f_score = 0.0
    else:
        f_score = 2 * precision * recall / (precision + recall)
        
    return f_score, precision, recall

# --- 3. 训练与验证主函数 ---
print("--- 3. 开始训练流程 ---")
def train(model):
    # --- 新增：定义归一化统计量为张量 ---
    # (这些值来自您的 augs，请确保它们完全一致)

    best_dice = 0.0
    best_epoch = 0
    best_iou = 0.0
    best_bf = 0.0
    # --- [新增] 历史数据记录容器 ---
    history = {
        'train_loss': [],
        # 分别记录每一步的 IoU (假设推理迭代 3 次)
        'val_dice_step0': [], 'val_dice_step1': [], 'val_dice_step2': [], 
        'val_iou_step0': [], 'val_iou_step1': [], 'val_iou_step2': [], # +2 修正点
        'val_bf_step0': [], 'val_bf_step1': [], 'val_bf_step2': [],
        'lr': [],
        'gate_ipf': [],   # 每个 epoch: [layer0, layer1, ...]
        'gate_mdt': []   # 每个 epoch: [layer0, layer1, ...]
    }

    # --- [新增] 设置门控日志记录器 ---
    print("--- 正在设置门控日志挂钩 ---")
    epoch_gate_logs = defaultdict(list)

    # 递归函数：在所有适配器中设置日志记录器
    def setup_logging(model_module, log_dict):
        if isinstance(model_module, (Adapter_IPF, Adapter_MDT)):
            model_module.log_this_step = True
            model_module.log_dict = log_dict
        for child in model_module.children():
            setup_logging(child, log_dict) # 递归

    # (确保 sam 是你的主模型实例)
    setup_logging(sam, epoch_gate_logs)
    print("--- 日志挂钩设置完毕 ---")
    # --- 结束 ---

    TF_WARMUP_EPOCHS = 10
    for epoch in range(cfg.EPOCH_NUMBER):
        print(f"\n===== Epoch {epoch + 1}/{cfg.EPOCH_NUMBER} =====")
        # 前 TF_WARMUP_EPOCHS 轮，概率从 1.0 降到 0.1
        if epoch < TF_WARMUP_EPOCHS:
            use_gt_mask_prob = 1.0 - (0.9 * epoch / TF_WARMUP_EPOCHS)
        else:
            use_gt_mask_prob = 0.1
        print(f"Teacher Forcing Probability: {use_gt_mask_prob:.2f}")
        model.train()
        train_loss_total = 0
        train_bar = tqdm(train_data, colour='green')
        # !! --- 梯度累积：在循环开始前清零 --- !!
        optimizer.zero_grad()
        
        for i, sample in enumerate(train_bar):
            if sample is None: # 跳过由 collate_fn 过滤掉的空批次
                continue
            # 1. 获取数据 (来自 EfficientInstanceDataset)
            images_normalized = sample['image'].unsqueeze(0).to(device) # (1, C, H, W)
            target_masks_stack = sample['target_masks'].to(device).float() # (N, 1, H, W)
            point_coords_stack = sample['point_coords'].to(device) # (N, 3, 2)
            point_labels_stack = sample['point_labels'].to(device) # (N, 3)

            num_instances_in_image = target_masks_stack.shape[0]
            if num_instances_in_image == 0:
                continue

            # 2. --- 编码图像 (只做一次) ---
            main_embeddings = model.sam.image_encoder(images_normalized)

            # 2.4. CNN 编码器处理
            cnn_input = images_normalized[:, :3, :, :]
            cnn_features_list = model.sam.CNN_encoder(cnn_input)

            # 4. 特征融合 (得到融合了多尺度信息的特征)
            image_embeddings = model.sam.fusion_layer(
                vit_feat=main_embeddings, 
                cnn_feats_list=cnn_features_list
            )
            image_pe = model.sam.prompt_encoder.get_dense_pe()

            edge_logits = edge_head(image_embeddings) 
            
            dist_logits = dist_head(image_embeddings)

            # --- 3. 生成 Edge GT 和 Distance GT (只算一次) ---
            with torch.no_grad():
                # A. Edge GT
                edge_gt = torch.zeros_like(edge_logits)
                kernel = torch.ones(5, 5, device=device)
                
                # B. Distance GT 容器
                dist_gt = torch.zeros_like(dist_logits) 
                
                for k in range(target_masks_stack.shape[0]):
                    inst_mask = target_masks_stack[k:k+1]
                    
                    # --- Edge GT ---
                    dil = morph.dilation(inst_mask, kernel)
                    ero = morph.erosion(inst_mask, kernel)
                    inst_edge = dil - ero
                    edge_gt = torch.maximum(edge_gt, inst_edge)
                    
                    # --- 🟢 Distance GT 计算 ---
                    # 将 mask 转为 numpy (uint8)
                    mask_np = (inst_mask[0, 0].cpu().numpy() * 255).astype(np.uint8)
                    d_map = cv2.distanceTransform(mask_np, cv2.DIST_L2, 5)
                    if d_map.max() > 0:
                        d_map = d_map / d_map.max()

                    dist_gt[0, 0] = torch.maximum(dist_gt[0, 0], torch.from_numpy(d_map).to(device))

            # 4. 计算 辅助任务 Loss
            # (A) Edge Loss
            loss_edge = F.binary_cross_entropy_with_logits(
                edge_logits, 
                edge_gt, 
                pos_weight=torch.tensor([5.0], device=device)
            )
            # (B) 🟢 Distance Loss (MSE)
            loss_dist = F.mse_loss(dist_logits, dist_gt)

            # ============================================================
            # 🚀 3. 并行处理所有实例 (Parallel Processing)
            # ============================================================
            
            N = num_instances_in_image
            
            # (A) 扩展特征图以匹配实例数量 N
            # 使用 .expand() 零内存拷贝扩展，把 1 张图变成 N 张图的 Batch
            image_embeddings_batch = image_embeddings.expand(N, -1, -1, -1) 
            image_pe_batch = image_pe

            # 定义迭代次数
            num_steps = 3
            # 标记下一轮是否要 Drop Points (Step 0 绝不 Drop)
            drop_points_next = False
            prev_masks = None
            loss_mask_total = 0.0
            
            # 初始点直接使用 Dataset 提供的 (N, 3, 2)
            current_point_coords = point_coords_stack 
            current_point_labels = point_labels_stack
            
            for step in range(num_steps):
                # --- Mask Dropout 逻辑实施 ---
                if drop_points_next:
                    # 只有 Mask，没有点 (强迫模型看 Mask)
                    points_input = None 
                else:
                    # 正常输入点
                    points_input = (current_point_coords, current_point_labels)
                # Forward
                sparse_embeddings, dense_embeddings = model.sam.prompt_encoder(
                    points=points_input, 
                    boxes=None, masks=prev_masks,
                )
                low_res_masks, iou_predictions = model.sam.mask_decoder(
                    image_embeddings=image_embeddings_batch, 
                    image_pe=image_pe_batch,
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                    multimask_output=True, 
                )
                # Upsample
                upsampled_logits = F.interpolate(
                    low_res_masks, size=target_masks_stack.shape[-2:],
                    mode="bilinear", align_corners=False
                ) # (N, 3, H, W)
                
                # --- 核心：手动计算 (N, 3) Loss 进行 Oracle 选择 ---
                C = upsampled_logits.shape[1] # 3
                targets_expanded = target_masks_stack.expand(-1, C, -1, -1) # (N, 3, H, W)

                # 1. BCE per mask (mean over H,W)
                bce_raw = F.binary_cross_entropy_with_logits(
                    upsampled_logits, targets_expanded.float(), reduction='none'
                )
                bce_per_mask = bce_raw.mean(dim=(2, 3)) # (N, 3)

                # 2. Dice per mask
                probs = torch.sigmoid(upsampled_logits)
                inter = (probs * targets_expanded).sum(dim=(2, 3))
                union = probs.sum(dim=(2, 3)) + targets_expanded.sum(dim=(2, 3))
                dice_per_mask = 1.0 - (2.0 * inter + 1.0) / (union + 1.0) # (N, 3)

                # 3. Combined Loss (用于选择)
                total_loss_candidates = 1.0 * bce_per_mask + 1.0 * dice_per_mask # (N, 3)

                # 4. Oracle Selection: 找到最小 loss 的索引
                min_loss_val, min_indices = torch.min(total_loss_candidates, dim=1) # (N,)

                # ⚠️ [修改 6] Dynamic weights Formula
                w = [0.5, 1.0, 2.0][step]
                # 5. 计算当前步的最终 Loss (Batch Average)
                # 提示：可以直接用 min_loss_val.mean()，因为梯度会回传
                step_loss = min_loss_val.mean()
                
                # 累加到总 Loss
                loss_mask_total += step_loss * w
                
                # 下一步准备
                if step < num_steps - 1:
                    with torch.no_grad():
                        # 取出最优 mask 作为下一轮输入
                        H_lr, W_lr = low_res_masks.shape[2:]
                        gather_idx = min_indices.view(N, 1, 1, 1).expand(-1, 1, H_lr, W_lr)
                        best_low_res = low_res_masks.gather(1, gather_idx)

                        # 选项 B: 教师流 (Teacher - GT Mask)
                        # 将 GT 下采样到 mask_decoder 需要的尺寸 (通常是 128或256)
                        gt_downsampled = F.interpolate(target_masks_stack, size=(H_lr, W_lr), mode='nearest')
                        # 转换为 Logits (模拟网络输出: 1->10, 0->-10)
                        gt_logits = (gt_downsampled * 20.0 - 10.0).float().detach()
                        prev_masks = best_low_res.detach()
                        if random.random() < use_gt_mask_prob:
                            prev_masks = gt_logits # 强制教学
                            if step >= 1 and random.random() < 0.3:
                                drop_points_next = True
                            else:
                                drop_points_next = False
                        else:
                            prev_masks = best_low_res # 自主预测
                            drop_points_next = False
                        
                        # 取出最优 logits 生成新点
                        gather_idx_up = min_indices.view(N, 1, 1, 1).expand(-1, 1, target_masks_stack.shape[-2], target_masks_stack.shape[-1])
                        best_logits_up = upsampled_logits.gather(1, gather_idx_up)
                        
                        current_point_coords, current_point_labels = get_next_points_batch(
                            pred_masks=best_logits_up, gt_masks=target_masks_stack,
                            prev_coords=current_point_coords, prev_labels=current_point_labels,
                            num_points=3
                        )
            # 归一化 Loss，防止多 step 导致 Loss 虚高
            loss_mask_total = loss_mask_total / num_steps

            # ============================================================
            # 🏁 第三阶段：IoU Loss (只监督最后一步)
            # ============================================================
            
            # 选出对应的 IoU 预测
            selected_iou_pred = iou_predictions.gather(1, min_indices.view(-1, 1)) # (N, 1)
            # 计算真实 IoU
            with torch.no_grad():
                # 取出最后一步的最优 mask
                gather_idx_up = min_indices.view(N, 1, 1, 1).expand(-1, 1, 512, 512)
                best_logits_final = upsampled_logits.gather(1, gather_idx_up)
                
                pred_bin = (best_logits_final > 0.0).float()
                gt_bin = target_masks_stack.float()
                inter = (pred_bin * gt_bin).sum(dim=(2, 3))
                union = pred_bin.sum(dim=(2, 3)) + gt_bin.sum(dim=(2, 3)) - inter
                true_iou = ((inter + 1e-6) / (union + 1e-6)).view(-1, 1)

            loss_iou = F.mse_loss(selected_iou_pred, true_iou)

            # ============================================================
            # 📉 总 Loss
            # ============================================================
            loss = mt_loss_fn([loss_mask_total, loss_iou, loss_edge, loss_dist])
            
            loss_to_backward = loss / gradient_accumulation_steps 
            loss_to_backward.backward() 
            
            train_loss_total += loss.item()
            train_bar.set_description(f"Train Loss: {loss.item():.4f}")

            if (i + 1) % gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
        
        # --- Epoch 结束 ---
        # (安全起见，处理可能剩余的梯度)
        # 只有当总 batch 数不能被累积步数整除时，才处理剩下的梯度
        if len(train_bar) % gradient_accumulation_steps != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        # --- [关键修改] Scheduler Step 移到这里 (每个 Epoch 调用一次) ---
        current_lr = optimizer.param_groups[0]['lr'] # 记录 step 前的 LR
        scheduler.step()

        # (计算平均损失时，使用 train_bar 的长度，即图像(切片)的数量)
        avg_train_loss = train_loss_total / len(train_bar)
        print(f"Epoch {epoch+1} Avg Train Loss: {avg_train_loss:.4f}")
        print(f"Current learning rate: {optimizer.param_groups[0]['lr']:.8f}")

        # --- [修改] 处理门控日志并记录到 History ---
        print(f"--- 门控状态 (Epoch {epoch+1}) ---")
        
        # 1. 临时列表，用于计算该 Epoch 的全局平均值
        epoch_all_ipf_vals = []
        epoch_all_mdt_vals = []

        log_keys = sorted(epoch_gate_logs.keys())
        
        # 2. 遍历打印每层信息，并收集数据
        if log_keys:
            num_layers = max([int(k.split('l')[-1]) for k in log_keys]) + 1
            for i in range(num_layers):
                ipf_key = f'gate_ipf_l{i}'
                mdt_key = f'gate_mdt_l{i}'

                ipf_val_str = "N/A"
                if ipf_key in epoch_gate_logs and epoch_gate_logs[ipf_key]:
                    # 计算该层的平均值
                    layer_avg = sum(epoch_gate_logs[ipf_key]) / len(epoch_gate_logs[ipf_key])
                    ipf_val_str = f"{layer_avg:.4f}"
                    # 加入全局列表
                    epoch_all_ipf_vals.append(layer_avg)

                mdt_val_str = "N/A"
                if mdt_key in epoch_gate_logs and epoch_gate_logs[mdt_key]:
                    # 计算该层的平均值
                    layer_avg = sum(epoch_gate_logs[mdt_key]) / len(epoch_gate_logs[mdt_key])
                    mdt_val_str = f"{layer_avg:.4f}"
                    # 加入全局列表
                    epoch_all_mdt_vals.append(layer_avg)

                print(f"Layer {i:02d} | IPF: {ipf_val_str.ljust(8)} | MDT: {mdt_val_str}")

        # 3. 计算全局平均值并存入 history
        # 如果列表为空（例如第一轮可能没有数据），存入0或者上一轮的值
        global_avg_ipf = sum(epoch_all_ipf_vals)/len(epoch_all_ipf_vals) if epoch_all_ipf_vals else 0.0
        global_avg_mdt = sum(epoch_all_mdt_vals)/len(epoch_all_mdt_vals) if epoch_all_mdt_vals else 0.0
        
        history['gate_ipf'].append(global_avg_ipf)
        history['gate_mdt'].append(global_avg_mdt)
        
        print(f"Global Avg | IPF: {global_avg_ipf:.4f}   | MDT: {global_avg_mdt:.4f}")

        # (重要) 清空日志字典，为下一轮 epoch 准备
        for key in epoch_gate_logs:
            epoch_gate_logs[key].clear()
        # --- 结束 ---

       # --- 验证循环 (重构) ---
        model.eval()
        inference_steps = 3
        step_metrics = defaultdict(lambda: {'dice': 0.0, 'iou': 0.0, 'bf': 0.0, 'prec': 0.0, 'rec': 0.0})
        total_instances = 0 

        val_bar = tqdm(val_data, colour='cyan', desc='Validation')
        with torch.no_grad():
            for sample in val_bar:
                if sample is None: continue
                
                # ... (数据加载和编码部分保持不变) ...
                images_normalized = sample['image'].unsqueeze(0).to(device)
                target_masks_stack = sample['target_masks'].to(device)
                point_coords_stack = sample['point_coords'].to(device)
                point_labels_stack = sample['point_labels'].to(device)
                
                num_instances = target_masks_stack.shape[0]
                if num_instances == 0: continue
                total_instances += num_instances

                # Encoder & Fusion (保持不变)
                main_embeddings = model.sam.image_encoder(images_normalized)
                cnn_input = images_normalized[:, :3, :, :]
                cnn_features_list = model.sam.CNN_encoder(cnn_input)
                image_embeddings = model.sam.fusion_layer(vit_feat=main_embeddings, cnn_feats_list=cnn_features_list)
                image_pe = model.sam.prompt_encoder.get_dense_pe()

                # 内循环：逐实例处理
                for j in range(num_instances):
                    target_mask = target_masks_stack[j].unsqueeze(0)
                    curr_coords = point_coords_stack[j].unsqueeze(0)
                    curr_labels = point_labels_stack[j].unsqueeze(0)
                    prev_masks = None
                    final_logits = None
                    # --- 计算指标函数 (辅助) ---
                    def calculate_metrics(logits, gt):
                        pred = (torch.sigmoid(logits) > 0.5).float()
                        gt = gt.float()
                        smooth = 1e-8
                        tp = torch.sum(pred * gt)
                        fp = torch.sum(pred) - tp
                        fn = torch.sum(gt) - tp
                        dice = (2. * tp + smooth) / (2 * tp + fp + fn + smooth)
                        iou = (tp + smooth) / (tp + fp + fn + smooth)
                        return dice.item(), iou.item()

                    for step in range(inference_steps):
                        # Prompt Encoder & Mask Decoder (保持不变)
                        sparse_embeddings, dense_embeddings = model.sam.prompt_encoder(
                            points=(curr_coords, curr_labels), boxes=None, masks=prev_masks,
                        )
                        low_res_masks, iou_pred = model.sam.mask_decoder(
                            image_embeddings=image_embeddings, 
                            image_pe=image_pe,
                            sparse_prompt_embeddings=sparse_embeddings,
                            dense_prompt_embeddings=dense_embeddings,
                            multimask_output=True,
                        )
                        
                        # 验证时，我们要模拟真实推理：模型说哪个好，我们就选哪个
                        # iou_pred: (1, 3) -> 找到分数最高的索引
                        best_idx = torch.argmax(iou_pred, dim=1) # (1,)

                        # 2. 构造 gather 索引 (1, 1, 256, 256)
                        # 即使 Batch=1，养成这个习惯能防止未来扩展 Batch 时出错
                        gather_idx = best_idx.view(1, 1, 1, 1).expand(-1, 1, low_res_masks.shape[2], low_res_masks.shape[3])
                        
                        # 3. 安全取出 mask (1, 1, 256, 256)
                        best_low_res_mask = low_res_masks.gather(1, gather_idx)
                        prev_masks = best_low_res_mask # 更新 mask 提示

                        # 上采样这一个 mask
                        logits_single = F.interpolate(
                            best_low_res_mask,
                            size=target_mask.shape[-2:],
                            mode="bilinear",
                            align_corners=False
                        ) # (1, 1, H, W)
                        final_logits = logits_single # 更新最终结果
                        # (C) 生成修正点 (如果不是最后一步)
                        # 我们利用 GT 来模拟“用户点击了错误区域”

                        # (C) 🟢 [关键] 立即计算当前 Step 的指标并累加
                        d_step, i_step = calculate_metrics(logits_single, target_mask)
                        step_metrics[step]['dice'] += d_step
                        step_metrics[step]['iou'] += i_step
                        pred_np = (torch.sigmoid(logits_single) > 0.5).cpu().numpy()[0, 0]
                        gt_np = target_mask.cpu().numpy()[0, 0]
                        # 2. 调用函数
                        bf_val, prec_val, rec_val = compute_boundary_metrics(pred_np, gt_np, tolerance=2.0)
                        # 3. 累加
                        step_metrics[step]['bf'] += bf_val
                        step_metrics[step]['prec'] += prec_val 
                        step_metrics[step]['rec'] += rec_val

                        if step < inference_steps - 1:
                            curr_coords, curr_labels = get_next_points_batch(
                                pred_masks=logits_single, 
                                gt_masks=target_mask, 
                                prev_coords=curr_coords, 
                                prev_labels=curr_labels
                            )

        # --- 3. 计算平均值并存入 history ---
        if total_instances > 0:
            print("\n📊 Val Results (Interactive Steps):")
            # 临时变量，用于保存最后一步的 IoU/Dice
            final_iou = 0.0
            final_dice = 0.0
            final_bf = 0.0
            for step in range(inference_steps):
                avg_dice = step_metrics[step]['dice'] / total_instances
                avg_iou = step_metrics[step]['iou'] / total_instances
                avg_bf = step_metrics[step]['bf'] / total_instances
                avg_prec = step_metrics[step]['prec'] / total_instances 
                avg_rec = step_metrics[step]['rec'] / total_instances
                # 存入 History (用于绘图)
                history[f'val_dice_step{step}'].append(avg_dice)
                history[f'val_iou_step{step}'].append(avg_iou)
                history[f'val_bf_step{step}'].append(avg_bf)
                print(f"  Step {step}: Dice={avg_dice:.4f}, IoU={avg_iou:.4f}, BF={avg_bf:.4f} (P={avg_prec:.3f}, R={avg_rec:.3f})")
                # 记录最后一步的结果
                if step == inference_steps - 1:
                    final_iou = avg_iou
                    final_dice = avg_dice
                    final_bf = avg_bf
            

        # 保存最佳模型逻辑：使用 Step 2 (最终交互结果) 的 IoU
            if final_dice > best_dice:
                best_iou = final_iou
                best_dice = final_dice # 更新日志用的最佳 Dice
                best_bf = final_bf
                best_epoch = epoch + 1
                torch.save(model.state_dict(), './weight/best_model.pth')
                print(f"新纪录! 平均Dice达到 {best_dice:.4f}，在第 {best_epoch} 轮，模型已保存。")

        # --- [新增] 记录数据并绘图 ---
        history['train_loss'].append(avg_train_loss)
        history['lr'].append(current_lr) # 记录当前的 LR
        
        # 调用绘图函数
        try:
            plot_training_curves(history, save_path="./training_curves.png")
            print("📈 训练曲线已更新: ./training_curves.png")
        except Exception as e:
            print(f"⚠️ 绘图失败: {e}")
    
    # --- 训练结束后的总结信息 ---
    print("\n" + "="*50)
    print("🏆 训练完成总结")
    print("="*50)
    print(f"最佳模型在第 {best_epoch} 轮 (基于Dice指标):")
    print(f"  - Dice: {best_dice:.4f}")
    print(f"  - IoU: {best_iou:.4f}")
    print(f"  - Boundary F-Score: {best_bf:.4f}") 
    print(f"模型保存位置: ./weight/best_model.pth")
    print("="*50)

    # 获取当前时间
    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # 定义要写入的内容
    log_content = (
        f"[{current_time}] 训练结束\n"
        f"总Epochs: {cfg.EPOCH_NUMBER} | BatchSize(虚拟): {gradient_accumulation_steps}\n"
        f"最佳轮次 (Best Epoch): {best_epoch}\n"
        f"最佳 Dice: {best_dice:.4f}\n"
        f"最佳 IoU : {best_iou:.4f}\n"
        f"最佳 Boundary F-Score: {best_bf:.4f}\n"
        f"权重路径: ./weight/best_model.pth\n"
        f"--------------------------------------------------\n"
    )

    # 定义日志文件路径 (你可以修改为你想要的文件名)
    log_file_path = "./training_results_log.txt"

    try:
        # 使用 'a' (append) 模式打开，这样新的记录会追加在文件末尾，而不是覆盖
        with open(log_file_path, "a", encoding="utf-8") as f:
            f.write(log_content)
        print(f"✅ 详细评估结果已成功追加写入到: {log_file_path}")
    except Exception as e:
        print(f"❌ 写入结果文件失败: {e}")

if __name__ == "__main__":
    # 确保在运行此脚本前，已成功创建了.txt划分文件
    if not os.path.exists('./splits/train.txt'):
        print("错误: 找不到数据集划分文件 `./splits/train.txt`。")
        print("请先运行 `create_split_files.py` 脚本来生成划分文件。")
    else:
        train(sam)