import pandas as pd
import os
import torch as t
import numpy as np
import torchvision.transforms.functional as ff
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms
import model_utils.cfg as cfg
import random
import torchvision.transforms.functional as TF
import albumentations as A
import tifffile
import rasterio
from rasterio.transform import from_bounds
import warnings
from glob import glob
import cv2

class LabelProcessor:

    def __init__(self, file_path):

        self.colormap = self.read_color_map(file_path)

        self.cm2lbl = self.encode_label_pix(self.colormap)

    @staticmethod
    def read_color_map(file_path):
        pd_label_color = pd.read_csv(file_path, sep=',')
        colormap = []
        for i in range(len(pd_label_color.index)):
            tmp = pd_label_color.iloc[i]
            color = [tmp['r'], tmp['g'], tmp['b']]
            colormap.append(color)
        return colormap

    @staticmethod
    def encode_label_pix(colormap): 
        cm2lbl = np.zeros(256 ** 3)
        for i, cm in enumerate(colormap):
            cm2lbl[(cm[0] * 256 + cm[1]) * 256 + cm[2]] = i
        return cm2lbl

    def encode_label_img(self, img):

        data = np.array(img, dtype='int32')
        idx = (data[:, :, 0] * 256 + data[:, :, 1]) * 256 + data[:, :, 2]
        return np.array(self.cm2lbl[idx], dtype='int64')

class GroupedPointDataset(Dataset):
    """
    最终版Dataset：一行代表一个分割任务（一个实例）。
    一行内的多个点被视为一个组合提示。
    """
    def __init__(self, data_root, instance_mask_dir, points_txt_path, augmentations, input_channels=4):
        self.data_root = data_root
        self.instance_mask_dir = instance_mask_dir
        self.augmentations = augmentations
        self.image_dir = os.path.join(self.data_root, 'images')
        self.input_channels = input_channels # <== 保存通道数
        
        self.tasks = []
        with open(points_txt_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5 or (len(parts) - 2) % 3 != 0:
                    continue
                
                image_filename = parts[0]
                gt_mask_filename = parts[1]
                
                points = []
                labels = []
                for i in range(2, len(parts), 3):
                    points.append((int(parts[i]), int(parts[i+1])))
                    labels.append(int(parts[i+2]))
                
                self.tasks.append({
                    "image_filename": image_filename,
                    "gt_mask_filename": gt_mask_filename,
                    "points": points,
                    "labels": labels
                })

    def __len__(self):
        return len(self.tasks)

    def __getitem__(self, idx):
        task = self.tasks[idx]
        
        image_path = os.path.join(self.image_dir, task["image_filename"])
        # --- 核心修改：使用 rasterio 读取影像 ---
        try:
            with rasterio.open(image_path) as src:
                # 读取所有波段，形状为 (channels, height, width)
                image = src.read()
                # 转换为 (height, width, channels)，并确保是float32
                image = image.transpose(1, 2, 0).astype(np.float32)
                
                # 通道对齐处理 (与训练时保持一致)
                actual_channels = image.shape[2]
                if actual_channels > self.input_channels:
                    image = image[:, :, :self.input_channels]
                elif actual_channels < self.input_channels:
                    padding = np.zeros((image.shape[0], image.shape[1], self.input_channels - actual_channels), dtype=np.float32)
                    image = np.concatenate([image, padding], axis=2)
        except Exception as e:
            raise IOError(f"加载TIF文件失败 {image_path}: {e}")
        # --- 修改结束 ---
        
        # 加载对应的单实例真实掩码（如果存在）
        if task["gt_mask_filename"].lower() != 'none':
            mask_path = os.path.join(self.instance_mask_dir, task["gt_mask_filename"])
            gt_mask = np.array(Image.open(mask_path).convert("L")) / 255.0
        else:
            # 如果没有真实掩码，创建一个空白的作为占位符
            gt_mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.float32)

        # 应用数据增强
        augmented = self.augmentations(image=image, mask=gt_mask, keypoints=task["points"])
        
        return {
            'image': augmented['image'],
            'points': t.tensor(augmented['keypoints'], dtype=t.float),
            'labels': t.tensor(task["labels"], dtype=t.int),
            'gt_mask': augmented['mask'].unsqueeze(0), # 增加一个通道维度
            'filename': task["image_filename"]
        }

class MultiPointTestDatasetFromTxt(Dataset):
    """
    为多点实例分割评估设计的Dataset。
    - 从 .txt 文件读取图像及对应的多个点。
    - 自动查找并加载所有对应的“单实例”真实掩码，并合并为一个带唯一标签的掩码图。
    """
    def __init__(self, data_root, instance_mask_dir, points_txt_path, augmentations):
        self.data_root = data_root
        self.instance_mask_dir = instance_mask_dir
        self.augmentations = augmentations
        self.image_dir = os.path.join(self.data_root, 'images')
        
        self.image_data = []
        with open(points_txt_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                # 确保行格式正确：文件名 + 至少一对坐标
                if len(parts) >= 3 and len(parts) % 2 == 1:
                    filename = parts[0]
                    points = []
                    for i in range(1, len(parts), 2):
                        points.append((int(parts[i]), int(parts[i+1])))
                    self.image_data.append({"filename": filename, "points": points})

    def __len__(self):
        return len(self.image_data)

    def __getitem__(self, idx):
        info = self.image_data[idx]
        filename = info["filename"]
        points = info["points"]
        
        image_path = os.path.join(self.image_dir, filename)
        image = np.array(Image.open(image_path).convert("RGB"))
        
        # --- 自动查找并合并该图像对应的所有单实例真实掩码 ---
        base_name, _ = os.path.splitext(filename)
        # 使用 glob 查找所有匹配的实例掩码文件
        gt_instance_files = sorted(glob(os.path.join(self.instance_mask_dir, f"{base_name}_instance_*.png")))
        
        # 创建一个空白的标签掩码，用于存放合并后的结果
        gt_labeled_mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.int32)
        for i, mask_file in enumerate(gt_instance_files):
            instance_mask = np.array(Image.open(mask_file).convert("L"))
            # 将每个实例标记为不同的整数 (1, 2, 3...)
            gt_labeled_mask[instance_mask > 127] = i + 1
            
        # 对图像、标签掩码和所有点进行同步变换
        augmented = self.augmentations(image=image, mask=gt_labeled_mask, keypoints=points)
        image_tensor = augmented['image']
        gt_mask_tensor = augmented['mask'].long() # 标签掩码需要是 Long 类型
        transformed_points = augmented['keypoints']
        
        return {
            'image': image_tensor,
            'points': t.tensor(transformed_points, dtype=t.float),
            'gt_mask': gt_mask_tensor, # 返回合并后的、带标签的真实掩码
            'filename': filename
        }
    
    # (在 dataset_split.py 文件中)

class EfficientInstanceDataset(Dataset):
    """
    高效的训练数据集 (策略B):
    一次加载一张图 (e.g., ..._tile_0_2048.tif)，
    并返回该图上所有的N个实例、点和掩码。
    
    它复用了 InstanceMaskDataset 中的所有关键设置：
    - TIF/多通道加载逻辑
    - kernel_size=20 的硬负样本扩张
    - 2正1负的点采样
    """
    def __init__(self, image_files, instance_mask_dir, augmentations, input_channels=3, num_pos_points=3, num_neg_points=2):
        super().__init__()
        # image_files 是一个 *唯一* 的源图像路径列表 (e.g., [.../CGDZ_1_offset_tile_0_2048.tif])
        self.image_files = image_files
        self.instance_mask_dir = instance_mask_dir
        self.augmentations = augmentations
        self.input_channels = input_channels
        self.num_pos_points = num_pos_points 
        self.num_neg_points = num_neg_points
        
        # 复用 InstanceMaskDataset 中的 kernel_size=20
        self.dilation_kernel = np.ones((20, 20), np.uint8) 

    def __len__(self):
        # 长度 = 唯一源图(切片)的数量
        return len(self.image_files)

    def __getitem__(self, idx):
        # 1. 加载一张 512x512 的源图像
        image_path = self.image_files[idx]
        
        # --- (复用 InstanceMaskDataset 的 TIF/PNG 加载逻辑) ---
        try:
            if image_path.lower().endswith(('.tif', '.tiff')):
                with rasterio.open(image_path) as src:
                    image = src.read().transpose(1, 2, 0).astype(np.float32) # (H, W, C)
                    actual_channels = image.shape[2]
                    if actual_channels > self.input_channels:
                        image = image[:, :, :self.input_channels]
                    elif actual_channels < self.input_channels:
                        padding = np.zeros((image.shape[0], image.shape[1], self.input_channels - actual_channels), dtype=np.float32)
                        image = np.concatenate([image, padding], axis=2)
            else:
                image = np.array(Image.open(image_path))
                if len(image.shape) == 2:
                    image = np.stack([image] * self.input_channels, axis=2)
                elif image.shape[2] > self.input_channels:
                    image = image[:, :, :self.input_channels]
                elif image.shape[2] < self.input_channels:
                    padding = np.zeros((image.shape[0], image.shape[1], self.input_channels - image.shape[2]), dtype=image.dtype)
                    image = np.concatenate([image, padding], axis=2)
            
            image = image.astype(np.float32)
        except Exception as e:
            print(f"加载图像文件失败 {image_path}: {e}")
            return None # 无法加载，跳过此样本
        # --- (图像加载结束) ---

        # 2. 查找并加载此图像对应的 *所有* 单实例掩码
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        mask_files = sorted(glob(os.path.join(self.instance_mask_dir, f"{base_name}_instance_*.png")))
        
        if len(mask_files) == 0:
            # 这张图没有任何实例，跳过
            # print(f"警告: 图像 {base_name} 没有任何匹配的实例掩码。")
            return None

        # 加载所有掩码 (N, H, W)
        all_masks_np = []
        for f in mask_files:
            try:
                mask_pil = Image.open(f).convert("L")
                all_masks_np.append(np.array(mask_pil) / 255.0)
            except Exception as e:
                print(f"加载掩码文件失败 {f}: {e}")
                return None # 掩码损坏，跳过

        # 3. 数据增强 (关键：同时增强图像和 *所有* 掩码)
        # albumentations 支持 'masks' 传入一个列表
        augmented = self.augmentations(image=image, masks=all_masks_np)
        image_tensor = augmented['image']
        augmented_masks = augmented['masks'] # 这是一个 (N, H, W) 的列表

        # 4. 为图上的 *每个* 实例采样点并收集数据
        all_target_masks_list = []
        all_point_coords_list = []
        all_point_labels_list = []

        # (N, H, W)
        # (N, H, W)
        augmented_masks_tensor = t.stack(augmented_masks)
        # (H, W) 包含所有实例的聚合图 (用于硬负样本)
        all_instances_map = (augmented_masks_tensor.sum(dim=0) > 0.5)

        for i in range(len(augmented_masks)):
            target_mask = augmented_masks_tensor[i] # (H, W)
            
            # --- (A. 创建硬负样本区域) ---
            # (复用 InstanceMaskDataset 的逻辑)
            target_mask_uint8 = (target_mask > 0.5).numpy().astype(np.uint8)
            dilated_mask = cv2.dilate(target_mask_uint8, self.dilation_kernel, iterations=1)
            
            # 环带
            ring_area = t.from_numpy((dilated_mask > 0) & (target_mask_uint8 == 0))
            # 改进：硬负样本也包括所有 *其他* 实例
            other_instances_area = (all_instances_map) & (target_mask < 0.5)
            
            hard_negative_tensor = ring_area | other_instances_area

            # --- (B. 采样点 (2正1负)) ---
            # (复用 InstanceMaskDataset 的逻辑)
            point_coords_list = []
            point_labels_list = []
            h, w = target_mask.shape

            # 采样 2 个正向点
            foreground_indices = t.where(target_mask > 0.5)
            num_fg_points = len(foreground_indices[0])

            if num_fg_points > 0:
                for _ in range(self.num_pos_points):
                    random_fg_idx = random.randint(0, num_fg_points - 1)
                    fg_y = foreground_indices[0][random_fg_idx].item()
                    fg_x = foreground_indices[1][random_fg_idx].item()
                    point_coords_list.append([fg_x, fg_y])
                    point_labels_list.append(1)
            else:
                # 如果数据增强后实例消失了，跳过这个实例
                # (不再使用安全保障点，因为这个实例没意义了)
                continue

            # 采样 1 个负向点 (硬负样本优先)
            hard_negative_indices = t.where(hard_negative_tensor > 0.5)
            num_hard_neg_points = len(hard_negative_indices[0])
            # 获取背景备选池
            background_indices = t.where(target_mask < 0.5)
            num_global_neg_points = len(background_indices[0])
            bg_y, bg_x = -1, -1

            for _ in range(self.num_neg_points): # <== 使用 self.num_neg_points
                bg_y, bg_x = 0, 0 # 默认值

                if num_hard_neg_points > 0:
                    # 优先硬负样本
                    random_bg_idx = random.randint(0, num_hard_neg_points - 1)
                    bg_y = hard_negative_indices[0][random_bg_idx].item()
                    bg_x = hard_negative_indices[1][random_bg_idx].item()
                elif num_global_neg_points > 0:
                    # 回退全局背景
                    random_bg_idx = random.randint(0, num_global_neg_points - 1)
                    bg_y = background_indices[0][random_bg_idx].item()
                    bg_x = background_indices[1][random_bg_idx].item()
                
                point_coords_list.append([bg_x, bg_y])
                point_labels_list.append(0)
            
            # --- (C. 收集数据) ---
            all_target_masks_list.append(target_mask.unsqueeze(0)) # (1, H, W)
            all_point_coords_list.append(t.tensor(point_coords_list, dtype=t.float))
            all_point_labels_list.append(t.tensor(point_labels_list, dtype=t.int))

        # 5. 返回
        if len(all_target_masks_list) == 0:
            # 所有实例都在增强中丢失了
            return None
            
        return {
            'image': image_tensor, # (C, H, W)
            'target_masks': t.stack(all_target_masks_list), # (N, 1, H, W)
            'point_coords': t.stack(all_point_coords_list), # (N, 3, 2)
            'point_labels': t.stack(all_point_labels_list)  # (N, 3)
        }

class InstanceMaskDataset(Dataset):
    """
    读取“单实例掩码”进行训练的Dataset。
    - 它会自动根据实例掩码的文件名找到对应的原始图像。
    - 它会自动进行正负点采样。
    """
    def __init__(self, image_dir, instance_mask_files, augmentations, input_channels=3):
        self.image_dir = image_dir
        # instance_mask_files 是一个包含所有单实例掩码文件【完整路径】的列表
        self.instance_mask_files = instance_mask_files
        self.augmentations = augmentations
        self.input_channels = input_channels  # 新增参数

    def __len__(self):
        return len(self.instance_mask_files)

    def __getitem__(self, idx):
        # 1. 获取一张单实例掩码的路径
        mask_path = self.instance_mask_files[idx]
        
        # 2. 从掩码文件名解析出原始图像的文件名
        # 例如: 从 "/path/to/image_015_instance_01.png" 解析出 "image_015.png"
        mask_filename = os.path.basename(mask_path)
        # 支持多种图像格式
        base_name = mask_filename.rsplit('_instance_', 1)[0]
        image_extensions = ['.tif', '.tiff', '.png', '.jpg', '.jpeg']
        image_path = None
        
        for ext in image_extensions:
            potential_path = os.path.join(self.image_dir, base_name + ext)
            if os.path.exists(potential_path):
                image_path = potential_path
                break
        
        if image_path is None:
            raise FileNotFoundError(f"找不到对应的图像文件: {base_name}")

         # 3. 加载图像 - 关键修改！
        if image_path.lower().endswith(('.tif', '.tiff')):
            # 使用rasterio加载多波段TIFF
            try:
                with rasterio.open(image_path) as src:
                    image = src.read()  # 形状: (channels, height, width)
                    
                    # 转换为 (height, width, channels)
                    image = image.transpose(1, 2, 0).astype(np.float32)
                    
                    # 通道数处理
                    actual_channels = image.shape[2]
                    if actual_channels > self.input_channels:
                        # 取前N个波段
                        image = image[:, :, :self.input_channels]
                    elif actual_channels < self.input_channels:
                        # 如果通道数不足，用0填充
                        padding = np.zeros((image.shape[0], image.shape[1], 
                                          self.input_channels - actual_channels), 
                                         dtype=np.float32)
                        image = np.concatenate([image, padding], axis=2)
                        
            except Exception as e:
                print(f"加载TIFF文件失败 {image_path}: {e}")
                # 备用方案：尝试用PIL加载
                image = np.array(Image.open(image_path))
                if len(image.shape) == 2:  # 如果是单通道
                    image = np.stack([image] * self.input_channels, axis=2)
                elif image.shape[2] > self.input_channels:
                    image = image[:, :, :self.input_channels]
                elif image.shape[2] < self.input_channels:
                    padding = np.zeros((image.shape[0], image.shape[1], 
                                      self.input_channels - image.shape[2]), 
                                     dtype=image.dtype)
                    image = np.concatenate([image, padding], axis=2)
        else:
            # 对于非TIFF文件，使用PIL加载但避免强制转换为RGB
            image = np.array(Image.open(image_path))
            if len(image.shape) == 2:  # 单通道图像
                image = np.stack([image] * self.input_channels, axis=2)
            elif image.shape[2] > self.input_channels:
                image = image[:, :, :self.input_channels]
            elif image.shape[2] < self.input_channels:
                padding = np.zeros((image.shape[0], image.shape[1], 
                                  self.input_channels - image.shape[2]), 
                                 dtype=image.dtype)
                image = np.concatenate([image, padding], axis=2)

        # 加载掩码并直接归一化到 [0, 1] 范围
        mask = np.array(Image.open(mask_path).convert("L")) / 255.0

        # --- 新增：创建硬负样本采样区域 (在数据增强前) ---
        # A. 将掩码转为uint8的二值图 (0 和 1)
        binary_mask_uint8 = (mask > 0.5).astype(np.uint8)
        
        # B. 定义一个扩张核，例如15x15。这个值越大，环带越宽
        # 您可以调整这个核的大小，作为超参数
        kernel_size = 20 
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        
        # C. 执行扩张
        dilated_mask = cv2.dilate(binary_mask_uint8, kernel, iterations=1)
        
        # D. 环带 = 扩张后的掩码 - 原始掩码
        # hard_negative_area 值为 1 的地方就是我们的“硬负样本”采样区
        hard_negative_area = (dilated_mask > 0) & (binary_mask_uint8 == 0)
        hard_negative_area = hard_negative_area.astype(np.float32)
        # --- 新增结束 ---

        #  确保图像数据类型正确
        image = image.astype(np.float32)

        # 4. 应用数据增强
        augmented = self.augmentations(image=image, masks=[mask, hard_negative_area])
        image_tensor = augmented['image']
        mask_tensor = augmented['masks'][0]
        hard_negative_tensor = augmented['masks'][1]

        # 5. --- 核心修改点（B）：采样 2正1负 点 ---
        point_coords_list = []
        point_labels_list = []
        h, w = mask_tensor.shape

        # --- A. 采样 2 个正向点 ---
        foreground_indices = t.where(mask_tensor > 0.5)
        num_fg_points = len(foreground_indices[0])

        if num_fg_points > 0:
            # 如果有前景点，从中随机采样两次（允许重复）
            for _ in range(2):
                random_fg_idx = random.randint(0, num_fg_points - 1)
                fg_y = foreground_indices[0][random_fg_idx].item()
                fg_x = foreground_indices[1][random_fg_idx].item()
                point_coords_list.append([fg_x, fg_y])
                point_labels_list.append(1)
        else:
            # 安全保障：如果掩码为空，则使用图像中心附近的点
            fg_y_1, fg_x_1 = h // 2, w // 2
            fg_y_2, fg_x_2 = h // 2 + 1, w // 2 + 1 # 稍微偏移一下
            point_coords_list.append([fg_x_1, fg_y_1])
            point_labels_list.append(1)
            point_coords_list.append([fg_x_2, fg_x_2])
            point_labels_list.append(1)

        # 采样一个负向点 (背景, 标签为 0)
        hard_negative_indices = t.where(hard_negative_tensor > 0.5)
        num_hard_neg_points = len(hard_negative_indices[0])
        
        bg_y, bg_x = -1, -1 # 初始化

        if num_hard_neg_points > 0:
            # 成功在环带中找到点
            random_bg_idx = random.randint(0, num_hard_neg_points - 1)
            bg_y = hard_negative_indices[0][random_bg_idx].item()
            bg_x = hard_negative_indices[1][random_bg_idx].item()
        else:
            # [回退机制] 环带为空，从全局背景采样
            background_indices = t.where(mask_tensor < 0.5)
            num_global_neg_points = len(background_indices[0])
            
            if num_global_neg_points > 0:
                random_bg_idx = random.randint(0, num_global_neg_points - 1)
                bg_y = background_indices[0][random_bg_idx].item()
                bg_x = background_indices[1][random_bg_idx].item()
            else:
                # [最终安全保障] 既没有硬负样本，也没有软负样本
                bg_y, bg_x = 0, 0 

        point_coords_list.append([bg_x, bg_y])
        point_labels_list.append(0)
        
       # 现在的 shape 会是 [3, 2] 和 [3]
        point_coords = t.tensor(point_coords_list, dtype=t.float)
        point_labels = t.tensor(point_labels_list, dtype=t.int)

        return {
            'image': image_tensor,
            'mask': mask_tensor.unsqueeze(0),
            'point_coords': point_coords,
            'point_labels': point_labels,
        }

class RemoteSensingPointDataset(Dataset):
    """
    用于遥感影像点提示分割任务的自定义数据集类 (最终修正版)。
    这个版本完全依赖传入的 albumentations 管道进行所有预处理，
    并增加了将采样点坐标输出到txt文件的功能。
    """
    def __init__(self, data_root, split_file, augmentations, points_log_file='prompt_points.txt'):
        super().__init__()
        
        self.data_root = data_root
        self.augmentations = augmentations
        self.points_log_file = points_log_file
        
        # 在初始化时，如果日志文件存在，可以选择清空它，以防多次运行导致内容重复
        if os.path.exists(self.points_log_file):
            print(f"警告: 日志文件 '{self.points_log_file}' 已存在，内容将被追加。如需全新记录，请在训练前手动删除它。")

        self.image_dir = os.path.join(data_root, 'images')
        self.mask_dir = os.path.join(data_root, 'masks')

        # 从txt文件中读取属于该数据集的文件名列表
        with open(split_file, 'r') as f:
            self.filenames = [line.strip() for line in f.readlines()]
            
    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]
        image_path = os.path.join(self.image_dir, filename)
        mask_path = os.path.join(self.mask_dir, filename)

        image = np.array(Image.open(image_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"))

        if self.augmentations:
            augmented = self.augmentations(image=image, mask=mask)
            image_tensor = augmented['image']
            mask_tensor = augmented['masks']
        else:
            raise ValueError("必须为此数据集提供Albumentations数据增强管道。")

        mask_tensor = mask_tensor.float() / 255.0

        foreground_points = t.where(mask_tensor > 0)
        h, w = mask_tensor.shape
        
        point_label = 1 # 在当前逻辑下，我们总是选择前景点

        if len(foreground_points[0]) == 0:
            # 如果掩码为空，则选择图像中心作为默认点
            prompt_y, prompt_x = h // 2, w // 2
        else:
            # 从所有前景点中随机选择一个
            random_index = np.random.randint(0, len(foreground_points[0]))
            prompt_y = foreground_points[0][random_index].item()
            prompt_x = foreground_points[1][random_index].item()

        # <<< 核心新增功能 >>>
        # 将文件名、坐标和标签以追加模式写入文本文件
        # 注意: 频繁的文件I/O操作可能会轻微影响数据加载速度
        with open(self.points_log_file, 'a') as f:
            log_line = f"{filename} {prompt_x} {prompt_y} {point_label}\n"
            f.write(log_line)
        # <<< 功能新增结束 >>>

        # 创建一个形状为 (1, 2) 的张量, 代表1个点
        point_coords = t.tensor([[prompt_x, prompt_y]], dtype=t.float)
        point_labels = t.tensor([point_label], dtype=t.int)

        return {
            'image': image_tensor,
            'mask': mask_tensor.unsqueeze(0).float(),
            'point_coords': point_coords,
            'point_labels': point_labels,
            'original_size': (h, w)
        }

class PointTestDatasetFromTxt(Dataset):
    """
    为点提示分割任务设计的 *测试专用* 数据集类。
    功能：从一个 .txt 文件读取图像文件名和固定的点坐标进行测试。
    """
    def __init__(self, data_root, points_txt_path, augmentations):
        super().__init__()
        
        self.data_root = data_root
        self.augmentations = augmentations
        self.image_dir = os.path.join(self.data_root, 'images')
        self.mask_dir = os.path.join(self.data_root, 'masks')
        
        # 读取并解析 .txt 文件
        self.point_data = []
        with open(points_txt_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 3:
                    filename, x, y = parts
                    self.point_data.append({
                        "filename": filename,
                        "point": (int(x), int(y))
                    })

    def __len__(self):
        return len(self.point_data)

    def __getitem__(self, idx):
        # 获取当前样本的信息
        info = self.point_data[idx]
        filename = info["filename"]
        prompt_point = info["point"]

        # 加载图像和对应的真实掩码
        image_path = os.path.join(self.image_dir, filename)
        mask_path = os.path.join(self.mask_dir, filename)

        image = np.array(Image.open(image_path).convert("RGB"))
        # 加载掩码并直接归一化到 [0, 1] 范围
        mask = np.array(Image.open(mask_path).convert("L")) / 255.0

        # 使用 Albumentations 对图像、掩码和点坐标进行同步变换
        # 这可以确保即使图像被缩放，点坐标也会被正确地转换到新尺寸上
        augmented = self.augmentations(image=image, mask=mask, keypoints=[prompt_point])
        
        image_tensor = augmented['image']
        mask_tensor = augmented['mask']
        transformed_point = augmented['keypoints'][0]
        
        # 准备模型所需的输入格式
        # DataLoader 会自动添加 batch 维度
        point_coords = t.tensor([transformed_point], dtype=t.float)
        point_labels = t.tensor([1], dtype=t.int) # 假设总是前景点

        return {
            'image': image_tensor,
            'mask': mask_tensor.unsqueeze(0),
            'point_coords': point_coords,
            'point_labels': point_labels,
            'filename': filename
        }

class Dataset_train(Dataset):
    def __init__(self, file_path=[], crop_size=None):

        self.img_path = file_path[0]
        self.label_path = file_path[1]

        self.imgs = self.read_file(self.img_path)
        self.labels = self.read_file(self.label_path)

        self.crop_size = crop_size

    def __getitem__(self, index):
        img = self.imgs[index]
        label = self.labels[index]

        img = Image.open(img).convert('RGB')
        label = Image.open(label).convert('RGB')

        img = img.resize((cfg.image_size, cfg.image_size))
        label = label.resize((cfg.image_size, cfg.image_size))

        img, label = self.img_transform(img, label)

        sample = {'img': img, 'label': label}

        return sample

    def __len__(self):
        return len(self.imgs)

    def read_file(self, path):

        files_list = os.listdir(path)
        file_path_list = [os.path.join(path, img) for img in files_list]
        file_path_list.sort()
        return file_path_list

    def center_crop(self, data, label, crop_size):

        data = ff.center_crop(data, crop_size)
        label = ff.center_crop(label, crop_size)
        return data, label

    def img_transform(self, img, label, pattern=None):

        label = np.array(label) 
        label = Image.fromarray(label.astype('uint8'))

        transform_img = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.GaussianBlur((25, 25), sigma=(0.001, 2.0)),
                transforms.ColorJitter(
                    brightness=0.4, contrast=0.5, saturation=0.25, hue=0.01
                ),
                # transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
            ]
        )

        img = transform_img(img)
        label = label_processor.encode_label_img(label)
        label = t.from_numpy(label).unsqueeze(0)

        if random.uniform(0.0, 1.0) > 0.5:
            img = TF.hflip(img)
            label = TF.hflip(label)

        if random.uniform(0.0, 1.0) > 0.5:
            img = TF.vflip(img)
            label = TF.vflip(label)

        angle = random.uniform(-180.0, 180.0)
        h_trans = random.uniform(-256 / 8, 256 / 8)
        v_trans = random.uniform(-256 / 8, 256 / 8)
        scale = random.uniform(0.5, 1.5)
        shear = random.uniform(-22.5, 22.5)
        img = TF.affine(img, angle, (h_trans, v_trans), scale, shear)
        label = TF.affine(label, angle, (h_trans, v_trans), scale, shear)

        return img, label.squeeze()


class Dataset_val_test(Dataset):
    def __init__(self, file_path=[], crop_size=None):

        self.img_path = file_path[0]
        self.label_path = file_path[1]

        self.imgs = self.read_file(self.img_path)
        self.labels = self.read_file(self.label_path)

        self.crop_size = crop_size

    def __getitem__(self, index):
        img = self.imgs[index]
        label = self.labels[index]

        img = Image.open(img).convert('RGB')
        label = Image.open(label).convert('RGB')

        img = img.resize((cfg.image_size, cfg.image_size))
        label = label.resize((cfg.image_size, cfg.image_size))

        img, label = self.img_transform(img, label)

        sample = {'img': img, 'label': label}

        return sample

    def __len__(self):
        return len(self.imgs)

    def read_file(self, path):

        files_list = os.listdir(path)
        file_path_list = [os.path.join(path, img) for img in files_list]
        file_path_list.sort()
        return file_path_list

    def center_crop(self, data, label, crop_size):

        data = ff.center_crop(data, crop_size)
        label = ff.center_crop(label, crop_size)
        return data, label

    def img_transform(self, img, label):

        label = np.array(label) 
        label = Image.fromarray(label.astype('uint8'))
        transform_img = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]
        )
        img = transform_img(img)
        label = label_processor.encode_label_img(label)
        label = t.from_numpy(label)

        return img, label


class Dataset_predict(Dataset):
    def __init__(self, file_path=[], crop_size=None):
        self.img_path = file_path[0]

        self.imgs = self.read_file(self.img_path)

        self.crop_size = crop_size

    def __getitem__(self, index):
        img = self.imgs[index]

        img = Image.open(img).convert('RGB')

        img = img.resize((256, 256))

        img = self.img_transform(img)

        sample = {'img': img}

        return sample

    def __len__(self):
        return len(self.imgs)

    def read_file(self, path):

        files_list = os.listdir(path)
        file_path_list = [os.path.join(path, img) for img in files_list]
        file_path_list.sort()
        return file_path_list

    def center_crop(self, data, crop_size):

        data = ff.center_crop(data, crop_size)

        return data

    def img_transform(self, img):

        transform_img = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]
        )
        img = transform_img(img)

        return img


def build_all_layer_point_grids(
        n_per_side: int, n_layers: int, scale_per_layer: int
):
    """Generates point grids for all crop layers."""
    points_by_layer = []
    for i in range(n_layers + 1):
        n_points = int(n_per_side / (scale_per_layer ** i))
        points_by_layer.append(build_point_grid(n_points))
    return points_by_layer


def build_point_grid(n_per_side: int) -> np.ndarray:
    """Generates a 2D grid of points evenly spaced in [0,1]x[0,1]."""
    offset = 1 / (2 * n_per_side)
    points_one_side = np.linspace(offset, 1 - offset, n_per_side)
    points_x = np.tile(points_one_side[None, :], (n_per_side, 1))
    points_y = np.tile(points_one_side[:, None], (1, n_per_side))
    points = np.stack([points_x, points_y], axis=-1).reshape(-1, 2)
    return points


class Dataset_SAM(Dataset):
    def __init__(self, file_path=[], crop_size=None, point_num=8, image_size=512):

        self.img_path = file_path[0]
        self.label_path = file_path[1]

        self.imgs = self.read_file(self.img_path)
        self.labels = self.read_file(self.label_path)

        self.crop_size = crop_size
        self.image_size = image_size

        self.point_grids = build_all_layer_point_grids(
            point_num,
            0,
            1,
        )

    def __getitem__(self, index):
        img = self.imgs[index]
        label = self.labels[index]

        img = Image.open(img).convert('RGB')
        label = Image.open(label).convert('RGB')


        img = img.resize((self.image_size, self.image_size))
        label = label.resize((self.image_size, self.image_size))

        img, label = self.img_transform(img, label)

        original_size = (img.shape[1], img.shape[2])

        points_for_image = self.point_grids[0] * original_size
        in_points = t.as_tensor(points_for_image)
        in_labels = t.ones(in_points.shape[0], dtype=t.int)

        sample = {'image': img,
                  'label': label,
                  'point_coords': in_points,
                  'point_labels': in_labels,
                  }

        return sample

    def __len__(self):
        return len(self.imgs)

    def read_file(self, path):

        files_list = os.listdir(path)
        file_path_list = [os.path.join(path, img) for img in files_list]
        file_path_list.sort()
        return file_path_list

    def center_crop(self, data, label, crop_size):

        data = ff.center_crop(data, crop_size)
        label = ff.center_crop(label, crop_size)
        return data, label

    def img_transform(self, img, label):

        label = np.array(label) 
        label = Image.fromarray(label.astype('uint8'))
        transform_img = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]
        )
        img = transform_img(img)
        label = label_processor.encode_label_img(label)
        label = t.from_numpy(label)

        return img, label



