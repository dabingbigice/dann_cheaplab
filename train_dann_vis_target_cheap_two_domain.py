import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import datetime
import os
from functools import partial
from concurrent.futures import ThreadPoolExecutor, as_completed
import cv2
import matplotlib
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from nets.deeplabv3_plus import DeepLab
from nets.deeplabv3_training import (get_lr_scheduler, set_optimizer_lr,
                                     weights_init)
from utils.callbacks import EvalCallback, LossHistory
from utils.dataloader import DeeplabDataset, deeplab_dataset_collate
from utils.utils import (download_weights, seed_everything, show_config,
                         worker_init_fn, resize_image, preprocess_input, cvtColor)

# 可视化目标域分割结果

# 设置matplotlib后端
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scipy.signal

ration = 3
# TARGET_FILENAMES = {
#     "photo_20251115_114144_590864",
#     "photo_20251115_114150_354268",
#     "photo_20251115_114156_099701",
#     "photo_20251115_114204_099638",
#     "photo_20251115_114239_459843",
#     "photo_20251115_114251_430968",
#     "photo_20251115_114256_788783",
#     "photo_20251115_114301_648240",
#     "photo_20251115_114347_590810",
#     "photo_20251115_114354_885429",
#     "photo_20251115_114359_590002",
#     "photo_20251115_114406_052534",
#     "photo_20251115_114427_492863",
#     "photo_20251115_114432_303377",
#     "photo_20251115_114437_956730",
#     "photo_20251115_114442_520689",
#     "photo_20251115_114542_916763",
#     "photo_20251115_114546_998101",
#     "photo_20251115_114555_221134",
#     "photo_20251115_114559_430473",
#     "photo_20251115_114613_230848",
#     "photo_20251115_114617_990749",
#     "photo_20251115_114621_781525",
#     "photo_20251115_114625_684686",
#     "photo_20251115_114645_060958",
#     "photo_20251115_114648_983703",
#     "photo_20251115_114652_819990",
#     "photo_20251115_114656_373644",
#     "photo_20251115_114710_013266",
#     "photo_20251115_114713_788831",
#     "photo_20251115_114717_460443",
#     "photo_20251115_114721_859159",
#     "photo_20251115_114753_132382",
#     "photo_20251115_114756_570106",
#     "photo_20251115_114800_478868",
#     "photo_20251115_114804_780848",
#     "photo_20251115_114837_346953",
#     "photo_20251115_114840_776796",
#     "photo_20251115_114846_324303",
#     "photo_20251115_114850_206970"
#     "photo_20251118_155112_981592",
#     "photo_20251118_155201_893282",
#     "photo_20251118_155207_958495",
#     "photo_20251118_155214_421870",
#     "photo_20251118_155220_389266",
#     "photo_20251118_155301_444746",
#     "photo_20251118_155326_670478"
# }

TARGET_FILENAMES = {
    "photo_20251115_114427_492863",
    "photo_20251118_155112_981592",
    "photo_20251118_155326_670478"
}

# 新增：梯度反转层（GRL）实现
class GradientReversalLayer(torch.autograd.Function):
    """梯度反转层，在前向传播中不变，反向传播中反转梯度"""

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None


# 新增：DANN域分类器
# class DomainClassifier(torch.nn.Module):
#     def __init__(self, input_channels=128, hidden_size=1024, num_domains=2):
#         super(DomainClassifier, self).__init__()
#         # 使用全局平均池化将特征图转换为特征向量
#         self.global_pool = torch.nn.AdaptiveAvgPool2d((1, 1))
#         self.classifier = torch.nn.Sequential(
#             torch.nn.Linear(input_channels, hidden_size),
#             torch.nn.ReLU(inplace=True),
#             torch.nn.Dropout(0.5),
#             torch.nn.Linear(hidden_size, num_domains),
#         )
#
#         # 初始化权重
#         self._init_weight()
#
#     def _init_weight(self):
#         for m in self.modules():
#             if isinstance(m, torch.nn.Conv2d):
#                 torch.nn.init.kaiming_normal_(m.weight)
#             elif isinstance(m, (torch.nn.BatchNorm2d, torch.nn.GroupNorm)):
#                 torch.nn.init.constant_(m.weight, 1)
#                 torch.nn.init.constant_(m.bias, 0)
#             elif isinstance(m, torch.nn.Linear):
#                 torch.nn.init.normal_(m.weight, 0, 0.01)
#                 torch.nn.init.constant_(m.bias, 0)
#
#     def forward(self, x):
#         x = self.global_pool(x)
#         x = x.view(x.size(0), -1)
#         x = self.classifier(x)
#         return x
import torch
import torch.nn as nn
import math

import torch
import torch.nn as nn
import math


class DomainClassifier(torch.nn.Module):
    def __init__(self, input_channels=128, hidden_size=1024, num_domains=2,
                 d_model=512, nhead=8, num_layers=6, dropout=0.2):
        super(DomainClassifier, self).__init__()

        # 使用全局平均池化将特征图转换为特征向量
        self.global_pool = torch.nn.AdaptiveAvgPool2d((1, 1))

        # 将输入通道数映射到Transformer的维度
        self.input_projection = torch.nn.Linear(input_channels, d_model)

        # 添加可学习的[CLS] token（类似于BERT的做法）
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        # 位置编码
        self.pos_encoder = PositionalEncoding(d_model, dropout)

        # Transformer编码器层
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=hidden_size,
            dropout=dropout,
            batch_first=True  # 输入形状为(batch, seq, feature)
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)

        # 分类器头 - 现在只使用第一个token的输出
        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(d_model, hidden_size),
            torch.nn.ReLU(inplace=True),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_size, num_domains),
        )

        # 初始化权重
        self._init_weight()

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, torch.nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, (torch.nn.BatchNorm2d, torch.nn.GroupNorm)):
                torch.nn.init.constant_(m.weight, 1)
                torch.nn.init.constant_(m.bias, 0)
            elif isinstance(m, torch.nn.Linear):
                torch.nn.init.normal_(m.weight, 0, 0.01)
                torch.nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.MultiheadAttention):
                # 初始化注意力层的权重
                torch.nn.init.xavier_uniform_(m.in_proj_weight)
                if m.in_proj_bias is not None:
                    torch.nn.init.constant_(m.in_proj_bias, 0)

        # 特殊初始化CLS token
        torch.nn.init.normal_(self.cls_token, std=0.02)

    def forward(self, x):
        # 全局平均池化 [batch, channels, 1, 1]
        x = self.global_pool(x)

        # 展平 [batch, channels]
        x = x.view(x.size(0), -1)

        # 投影到Transformer维度 [batch, channels] -> [batch, d_model]
        x = self.input_projection(x)

        # 添加序列维度 [batch, d_model] -> [batch, 1, d_model]
        x = x.unsqueeze(1)

        # 扩展CLS token到batch大小并拼接到序列开头 [batch, 1, d_model]
        batch_size = x.size(0)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)

        # 拼接CLS token和原始特征 [batch, 2, d_model]
        x = torch.cat([cls_tokens, x], dim=1)

        # 位置编码
        x = self.pos_encoder(x)

        # Transformer编码 [batch, 2, d_model]
        x = self.transformer_encoder(x)

        # 只取第一个token（CLS token）的输出 [batch, d_model]
        cls_output = x[:, 0]

        # 分类器
        x = self.classifier(cls_output)
        return x


# 位置编码类
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 计算位置编码
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer('pe', pe)

    def forward(self, x):
        # x形状: [batch, seq_len, d_model]
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

import torch.nn.functional as F


# 修改：DANN版本的DeepLabV3+模型，添加多分类器
class DeepLabDANN(torch.nn.Module):
    def __init__(self, num_classes, backbone, downsample_factor, pretrained, lambda_domain=0.5):
        super(DeepLabDANN, self).__init__()
        # 原始DeepLabV3+模型
        self.deeplab = DeepLab(num_classes=num_classes, backbone=backbone,
                               downsample_factor=downsample_factor, pretrained=pretrained)

        # 获取backbone的输出通道数
        if backbone == 'ghostnet':
            backbone_output_channels = 96  # GhostNet最后一层的实际通道数

        # 第一个域分类器 - 在backbone后面
        self.domain_classifier_backbone = DomainClassifier(backbone_output_channels)

        # 第二个域分类器 - 在ASPP后面
        aspp_output_channels = 128  # ASPP输出特征通道数
        low_level_features_channels = 128  # ASPP输出特征通道数
        self.domain_classifier_aspp = DomainClassifier(low_level_features_channels)

        self.lambda_domain = lambda_domain  # 域对抗损失权重
        self.alpha = 0  # GRL参数，将在训练中动态调整

    def forward(self, x, alpha=None, mode='train'):
        if alpha is None:
            alpha = self.alpha

        # 获取输入图像尺寸
        H, W = x.size(2), x.size(3)

        # 获取DeepLabV3+的特征
        low_level_features_backbone, x_backbone = self.deeplab.backbone(x)

        # 继续分割解码过程
        x_aspp = self.deeplab.aspp(x_backbone)
        low_level_features = self.deeplab.shortcut_conv(low_level_features_backbone)
        x_aspp = F.interpolate(x_aspp, size=(low_level_features.size(2), low_level_features.size(3)),
                               mode='bilinear', align_corners=True)
        cls_conv_before = self.deeplab.cat_conv(torch.cat((x_aspp, low_level_features), dim=1))
        x = self.deeplab.cls_conv(cls_conv_before)
        x = F.interpolate(x, size=(H, W), mode='bilinear', align_corners=True)

        # 如果是训练模式，计算两个域分类器的损失
        if mode == 'train':
            # 应用梯度反转层到ASPP特征
            reversed_features_aspp = GradientReversalLayer.apply(x_aspp, alpha)
            domain_output_aspp = self.domain_classifier_aspp(reversed_features_aspp)

            # 应用梯度反转层到backbone特征
            reversed_features_backbone = GradientReversalLayer.apply(x_backbone, alpha)
            domain_output_backbone = self.domain_classifier_backbone(reversed_features_backbone)

            return x, domain_output_backbone, domain_output_aspp

        else:
            # 验证/测试模式：直接返回分割结果
            return x

    def set_alpha(self, alpha):
        self.alpha = alpha


def _cfgv(name, default):
    """读取训练配置项（配置项定义在 __main__ 块里，作为模块全局变量存在）。"""
    try:
        v = globals().get(name, default)
        return default if v is None else v
    except Exception:  # noqa: BLE001
        return default


def recalibrate_bn(model_train, gen_source, steps=50):
    """评估前用源域训练 batch 重新累积 BN running stats（no_grad、不改权重）。
    训练时目标域前向也会更新同一套 BN 统计，直接 eval 会失配（实测 eval 态像素准确率 0.60 vs train 态 0.99）。"""
    model_train.train()
    it = iter(gen_source)
    done = 0
    with torch.no_grad():
        for _ in range(int(steps)):
            try:
                imgs = next(it)[0]
            except StopIteration:
                break
            if torch.cuda.is_available():
                imgs = imgs.cuda()
            model_train(imgs, alpha=0.0, mode='val')
            done += 1
    return done


# 修改后的训练函数（多分类器DANN版本）
def fit_one_epoch_dann(model_train, model, loss_history, eval_callback, optimizer, epoch,
                       epoch_step, epoch_step_val, gen_source, gen_target, gen_val, UnFreeze_Epoch, Cuda,
                       dice_loss, focal_loss, cls_weights, num_classes, fp16, scaler,
                       save_period, save_dir, local_rank, lambda_domain=0.5):
    # 正确初始化所有累加变量
    total_loss = 0
    total_seg_loss = 0
    total_domain_loss_backbone = 0
    total_domain_loss_aspp = 0
    total_domain_loss = 0
    total_pl_loss = 0
    pl_batches = 0
    val_loss = 0

    # 域分类准确率累加器 - 修正：正确初始化
    total_domain_acc_backbone_source = 0.0
    total_domain_acc_backbone_target = 0.0
    total_domain_acc_aspp_source = 0.0
    total_domain_acc_aspp_target = 0.0
    total_domain_acc = 0.0

    # 分割准确率累加器
    total_seg_acc = 0.0
    val_seg_acc = 0.0

    # 类别统计 - 修正：添加class_iou初始化
    class_correct = np.zeros(num_classes, dtype=np.float32)
    class_total = np.zeros(num_classes, dtype=np.float32)
    class_iou = np.zeros(num_classes, dtype=np.float32)  # 新增初始化

    # 样本计数用于加权平均 - 新增
    total_domain_samples_backbone_source = 0
    total_domain_samples_backbone_target = 0
    total_domain_samples_aspp_source = 0
    total_domain_samples_aspp_target = 0
    total_seg_pixels = 0

    # 动态调整GRL参数（斜坡总 epoch 数默认=UnFreeze_Epoch；短训时用 alpha_ramp_epochs 放慢，
    # 否则 alpha 过早变大，图像级对抗会把目标域特征压坏——实测 alpha 0→0.165→0.32→0.55 时板栗 mIoU 90→77→70→61）
    _alpha_total = float(_cfgv('alpha_ramp_epochs', 0) or 0) or float(UnFreeze_Epoch)
    p = float(epoch) / _alpha_total
    alpha = 2. / (1. + np.exp(-10 * p)) - 1

    # 设置alpha参数
    if hasattr(model_train, 'module'):
        model_train.module.set_alpha(alpha)
    else:
        model_train.set_alpha(alpha)

    if local_rank == 0:
        print('Start Train')
        pbar = tqdm(total=epoch_step, desc=f'Epoch {epoch + 1}/{UnFreeze_Epoch}', postfix=dict, mininterval=0.3)

    model_train.train()

    # 创建数据迭代器
    source_iter = iter(gen_source)
    target_iter = iter(gen_target)

    for iteration in range(epoch_step):
        try:
            source_batch = next(source_iter)
        except StopIteration:
            source_iter = iter(gen_source)
            source_batch = next(source_iter)

        try:
            target_batch = next(target_iter)
        except StopIteration:
            target_iter = iter(gen_target)
            target_batch = next(target_iter)

        # 处理源域数据
        imgs_source, pngs_source, labels_source, names = source_batch
        domain_labels_source = torch.zeros(imgs_source.size(0), dtype=torch.long)  # 源域标签为0
        # 通过文件名判断是否为混入的目标域样本
        for i, file_name in enumerate(names):
            base_filename = file_name
            if base_filename in TARGET_FILENAMES:
                domain_labels_source[i] = 1  # 混入的目标域样本设为1
        # 处理目标域数据
        imgs_target, pngs_target, labels_target, names = target_batch
        domain_labels_target = torch.ones(imgs_target.size(0), dtype=torch.long)  # 目标域标签为1

        if Cuda:
            imgs_source = imgs_source.cuda()
            pngs_source = pngs_source.cuda()
            domain_labels_source = domain_labels_source.cuda()
            imgs_target = imgs_target.cuda()
            domain_labels_target = domain_labels_target.cuda()

        with torch.cuda.amp.autocast(enabled=fp16):
            # 前向传播
            result = model_train(imgs_source, alpha=alpha, mode='train')
            seg_output_source, domain_output_backbone_source, domain_output_aspp_source = result

            seg_output_target = None
            if _cfgv('use_target_pl', False) and epoch >= _cfgv('pl_start_epoch', 0):
                seg_output_target, domain_output_backbone_target, domain_output_aspp_target = model_train(
                    imgs_target, alpha=alpha, mode='train')
            else:
                _, domain_output_backbone_target, domain_output_aspp_target = model_train(
                    imgs_target, alpha=alpha, mode='train')

            # 计算损失
            seg_loss = compute_segmentation_loss(seg_output_source, pngs_source, weights=cls_weights,
                                                 num_classes=num_classes, dice_loss=dice_loss, focal_loss=focal_loss)

            # 域分类损失
            domain_loss_backbone_source = torch.nn.functional.cross_entropy(
                domain_output_backbone_source, domain_labels_source)
            domain_loss_backbone_target = torch.nn.functional.cross_entropy(
                domain_output_backbone_target, domain_labels_target)
            domain_loss_backbone = domain_loss_backbone_source + domain_loss_backbone_target

            domain_loss_aspp_source = torch.nn.functional.cross_entropy(
                domain_output_aspp_source, domain_labels_source)
            domain_loss_aspp_target = torch.nn.functional.cross_entropy(
                domain_output_aspp_target, domain_labels_target)
            domain_loss_aspp = domain_loss_aspp_source + domain_loss_aspp_target

            domain_loss = (domain_loss_backbone + domain_loss_aspp) / 2
            loss = seg_loss + lambda_domain * domain_loss

            # ---- 目标域伪标签自训练 ----
            # 目标域无标注：把当前模型在目标域上高置信的像素当伪标签（类别阈值 + 前景加权），
            # 置信像素过少 / 前景占比退化的批次直接跳过，避免确认偏差把模型带成“全背景”。
            pl_loss = None
            if seg_output_target is not None:
                with torch.no_grad():
                    prob_t = torch.softmax(seg_output_target.detach().float(), dim=1)
                    conf_t, pred_t = prob_t.max(dim=1)
                thr_t = torch.where(pred_t == 1,
                                    torch.full_like(conf_t, float(_cfgv('pl_thresh_fg', 0.80))),
                                    torch.full_like(conf_t, float(_cfgv('pl_thresh_bg', 0.95))))
                valid_t = conf_t >= thr_t
                valid_ratio = float(valid_t.float().mean().item())
                fg_ratio = float((pred_t == 1).float().mean().item())
                if valid_ratio >= 0.05 and 0.002 <= fg_ratio <= 0.85:
                    w_t = valid_t.float() * torch.where(pred_t == 1,
                                                        torch.full_like(conf_t, float(_cfgv('pl_fg_weight', 3.0))),
                                                        torch.ones_like(conf_t))
                    ce_t = torch.nn.functional.cross_entropy(seg_output_target, pred_t, reduction='none')
                    pl_loss = (ce_t * w_t).sum() / (w_t.sum() + 1e-6)
                    loss = loss + float(_cfgv('pl_weight', 1.0)) * pl_loss

            # 修正：正确的域分类准确率计算
            domain_pred_backbone_source = torch.argmax(domain_output_backbone_source, dim=1)
            domain_correct_backbone_source = (domain_pred_backbone_source == domain_labels_source).float().sum().item()
            domain_total_backbone_source = domain_labels_source.size(0)
            domain_acc_backbone_source = domain_correct_backbone_source / domain_total_backbone_source

            domain_pred_backbone_target = torch.argmax(domain_output_backbone_target, dim=1)
            domain_correct_backbone_target = (domain_pred_backbone_target == domain_labels_target).float().sum().item()
            domain_total_backbone_target = domain_labels_target.size(0)
            domain_acc_backbone_target = domain_correct_backbone_target / domain_total_backbone_target

            domain_pred_aspp_source = torch.argmax(domain_output_aspp_source, dim=1)
            domain_correct_aspp_source = (domain_pred_aspp_source == domain_labels_source).float().sum().item()
            domain_total_aspp_source = domain_labels_source.size(0)
            domain_acc_aspp_source = domain_correct_aspp_source / domain_total_aspp_source

            domain_pred_aspp_target = torch.argmax(domain_output_aspp_target, dim=1)
            domain_correct_aspp_target = (domain_pred_aspp_target == domain_labels_target).float().sum().item()
            domain_total_aspp_target = domain_labels_target.size(0)
            domain_acc_aspp_target = domain_correct_aspp_target / domain_total_aspp_target

            # 修正：加权平均而不是简单平均 [1,3](@ref)
            total_domain_samples = (domain_total_backbone_source + domain_total_backbone_target +
                                    domain_total_aspp_source + domain_total_aspp_target)
            domain_acc = ((domain_correct_backbone_source + domain_correct_backbone_target +
                           domain_correct_aspp_source + domain_correct_aspp_target) / total_domain_samples)

            # 分割准确率计算
            seg_pred = torch.argmax(seg_output_source, dim=1)
            seg_correct = (seg_pred == pngs_source).float()
            mask = pngs_source != 255
            seg_correct_masked = seg_correct[mask]

            if mask.any():
                seg_acc = seg_correct_masked.mean().item()
                seg_pixels = mask.sum().item()
            else:
                seg_acc = 0.0
                seg_pixels = 0

            # 类别统计
            for c in range(num_classes):
                mask_c = (pngs_source == c)
                if mask_c.any():
                    correct_c = (seg_pred[mask_c] == pngs_source[mask_c]).float().sum().item()
                    class_correct[c] += correct_c
                    class_total[c] += mask_c.sum().item()

                    # IoU计算
                    pred_c = (seg_pred == c)
                    target_c = (pngs_source == c)
                    intersection = (pred_c & target_c).float().sum().item()
                    union = (pred_c | target_c).float().sum().item()

                    if union > 0:
                        class_iou[c] += intersection / union

        # 反向传播
        optimizer.zero_grad()
        if fp16:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        # 累加损失
        total_loss += loss.item()
        total_seg_loss += seg_loss.item()
        total_domain_loss_backbone += domain_loss_backbone.item()
        total_domain_loss_aspp += domain_loss_aspp.item()
        total_domain_loss += domain_loss.item()
        if pl_loss is not None:
            total_pl_loss += float(pl_loss.item())
            pl_batches += 1

        # 修正：累加准确率和样本数（用于最终加权平均）
        total_domain_acc_backbone_source += domain_acc_backbone_source
        total_domain_acc_backbone_target += domain_acc_backbone_target
        total_domain_acc_aspp_source += domain_acc_aspp_source
        total_domain_acc_aspp_target += domain_acc_aspp_target
        total_domain_acc += domain_acc

        total_seg_acc += seg_acc
        total_seg_pixels += seg_pixels  # 用于加权平均

        # 更新样本计数
        total_domain_samples_backbone_source += domain_total_backbone_source
        total_domain_samples_backbone_target += domain_total_backbone_target
        total_domain_samples_aspp_source += domain_total_aspp_source
        total_domain_samples_aspp_target += domain_total_aspp_target

        if local_rank == 0:
            pbar.set_postfix(**{
                'total_loss': total_loss / (iteration + 1),
                'seg_loss': total_seg_loss / (iteration + 1),
                'domain_loss': total_domain_loss / (iteration + 1),
                'domain_acc': total_domain_acc / (iteration + 1),
                'seg_acc': total_seg_acc / (iteration + 1),
                'pl_loss': total_pl_loss / max(1, pl_batches),
                'alpha': alpha,
                'lr': get_lr(optimizer)
            })
            pbar.update(1)

    if local_rank == 0:
        pbar.close()
        print('Finish Train')

    # ---- 评估前 BN 重校准：训练时目标域前向也会更新同一套 BN running stats，
    #      直接 eval 会失配（实测 eval 态像素准确率 0.60 vs train 态 0.99）----
    _bn_steps = int(_cfgv('bn_recal_steps', 50))
    if _bn_steps > 0:
        try:
            _done = recalibrate_bn(model_train, gen_source, steps=_bn_steps)
            if local_rank == 0:
                print('BN recalibrated on %d source batches' % _done)
        except Exception as exc:  # noqa: BLE001
            print('BN recalibration failed:', exc)

    # 验证过程（保持不变）
    model_train.eval()
    if local_rank == 0:
        print('Start Validation')
        pbar = tqdm(total=epoch_step_val, desc=f'Epoch {epoch + 1}/{UnFreeze_Epoch}', postfix=dict, mininterval=0.3)

    for iteration, batch in enumerate(gen_val):
        if iteration >= epoch_step_val:
            break
        imgs, pngs, labels, names = batch
        with torch.no_grad():
            if Cuda:
                imgs = imgs.cuda()
                pngs = pngs.cuda()

            outputs = model_train(imgs, mode='val')
            loss = compute_segmentation_loss(outputs, pngs, weights=cls_weights,
                                             num_classes=num_classes, dice_loss=dice_loss, focal_loss=focal_loss)
            val_loss += loss.item()

            seg_pred = torch.argmax(outputs, dim=1)
            seg_acc = (seg_pred == pngs).float()
            mask = pngs != 255
            seg_acc = seg_acc[mask].mean() if mask.any() else torch.tensor(0.0).to(seg_acc.device)
            val_seg_acc += seg_acc.item()

        if local_rank == 0:
            pbar.set_postfix(**{
                'val_loss': val_loss / (iteration + 1),
                'val_seg_acc': val_seg_acc / (iteration + 1)
            })
            pbar.update(1)

    if local_rank == 0:
        pbar.close()
        print('Finish Validation')

        # 修正：最终准确率计算（使用加权平均）
        final_domain_acc_backbone_source = total_domain_acc_backbone_source / epoch_step
        final_domain_acc_backbone_target = total_domain_acc_backbone_target / epoch_step
        final_domain_acc_aspp_source = total_domain_acc_aspp_source / epoch_step
        final_domain_acc_aspp_target = total_domain_acc_aspp_target / epoch_step
        final_domain_acc = total_domain_acc / epoch_step
        final_seg_acc = total_seg_acc / epoch_step
        final_val_seg_acc = val_seg_acc / epoch_step_val

        # 记录结果
        loss_history.append_loss(epoch + 1, total_loss / epoch_step, val_loss / epoch_step_val)
        loss_history.append_acc(epoch + 1, final_seg_acc, final_val_seg_acc, final_domain_acc,
                                final_domain_acc_backbone_source, final_domain_acc_backbone_target,
                                final_domain_acc_aspp_source, final_domain_acc_aspp_target)

        print('Epoch:' + str(epoch + 1) + '/' + str(UnFreeze_Epoch))
        print('Total Loss: %.3f || Val Loss: %.3f ' % (total_loss / epoch_step, val_loss / epoch_step_val))
        print('Seg Acc: %.3f%% || Val Seg Acc: %.3f%%' % (final_seg_acc * 100, final_val_seg_acc * 100))
        print('Domain Acc: %.3f%%' % (final_domain_acc * 100))
        print('Backbone Domain Acc - Source: %.3f%%, Target: %.3f%%' %
              (final_domain_acc_backbone_source * 100, final_domain_acc_backbone_target * 100))
        print('ASPP Domain Acc - Source: %.3f%%, Target: %.3f%%' %
              (final_domain_acc_aspp_source * 100, final_domain_acc_aspp_target * 100))
        if pl_batches > 0:
            print('PL Loss: %.3f (batches %d)' % (total_pl_loss / max(1, pl_batches), pl_batches))

        # 类别性能统计
        print("\nClass-wise Performance:")
        for c in range(num_classes):
            if class_total[c] > 0:
                acc = (class_correct[c] / class_total[c]) * 100
                iou = (class_iou[c] / epoch_step) * 100  # 平均IoU
                print(f"Class {c}: Acc={acc:.2f}%, IoU={iou:.2f}%")
            else:
                print(f"Class {c}: No samples")

        # 保存模型
        if (epoch + 1) % save_period == 0 or epoch + 1 == UnFreeze_Epoch:
            torch.save(model.state_dict(), os.path.join(save_dir,
                                                        'pth/ep%03d-loss%.3f-val_loss%.3f.pth' % (
                                                            epoch + 1, total_loss / epoch_step,
                                                            val_loss / epoch_step_val)))

        if eval_callback:
            eval_callback.on_epoch_end(epoch + 1, model_train)

        # ---- 目标域（板栗）带标注子集评估：直接量化领域迁移效果 ----
        tval_dir = str(_cfgv('target_val_dir', '') or '')
        if tval_dir and os.path.isdir(tval_dir):
            try:
                t_miou, t_ious, t_fg_iou = evaluate_target(model, tval_dir, input_shape, num_classes, Cuda,
                                                           tta=bool(_cfgv('target_val_tta', True)))
                print('Target mIoU: %.2f%% | class IoU: %s | fg IoU: %.2f%%' % (
                    t_miou, ', '.join('%.2f%%' % (x * 100) for x in t_ious), t_fg_iou * 100))
                with open(os.path.join(log_dir, 'epoch_target_miou.txt'), 'a') as f:
                    f.write('%.4f\n' % t_miou)
            except Exception as exc:  # noqa: BLE001
                print('Target eval failed:', exc)

    return total_loss / epoch_step, val_loss / epoch_step_val


# 辅助函数：计算分割损失（改进版，支持dice_loss和focal_loss）
def compute_segmentation_loss(outputs, targets, weights, num_classes, dice_loss, focal_loss):
    """
    计算分割损失，支持dice_loss和focal_loss
    """
    # 确保权重在正确的设备上
    weight_tensor = torch.from_numpy(weights).float()
    if torch.cuda.is_available():
        weight_tensor = weight_tensor.cuda()

    # 基础损失：带权重的交叉熵损失
    ce_loss_fn = torch.nn.CrossEntropyLoss(weight=weight_tensor)
    ce_loss = ce_loss_fn(outputs, targets)

    total_loss = ce_loss

    # 添加Dice损失（对类别不平衡更鲁棒）
    if dice_loss:
        dice_loss_value = 0
        smooth = 1e-5
        outputs_soft = torch.softmax(outputs, dim=1)

        for c in range(num_classes):
            output_c = outputs_soft[:, c]
            target_c = (targets == c).float()

            intersection = (output_c * target_c).sum()
            union = output_c.sum() + target_c.sum()

            dice_loss_value += 1 - (2. * intersection + smooth) / (union + smooth)

        dice_loss_value /= num_classes
        total_loss += dice_loss_value

    # 添加Focal损失（关注难样本）
    if focal_loss:
        gamma = 2.0
        alpha = 0.25

        log_probs = torch.nn.functional.log_softmax(outputs, dim=1)
        probs = torch.exp(log_probs)

        # 只考虑目标类别的概率
        targets_one_hot = torch.nn.functional.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2)
        focal_weight = (1 - probs) ** gamma
        focal_weight = focal_weight * targets_one_hot

        # 应用类别权重
        weight_tensor = weight_tensor.view(1, num_classes, 1, 1)
        focal_weight = focal_weight * weight_tensor

        # 计算Focal损失
        focal_loss_value = -alpha * focal_weight * log_probs
        focal_loss_value = focal_loss_value.sum() / (targets.numel() + 1e-8)

        total_loss += focal_loss_value

    return total_loss


# 辅助函数：获取当前学习率
def get_lr(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']


# 计算类别权重函数
def calculate_class_weights(lines, VOCdevkit_path, num_classes):
    """
    计算每个类别的像素比例
    """
    class_counts = np.zeros(num_classes, dtype=np.float32)
    total_pixels = 0

    for line in tqdm(lines, desc="Calculating class weights"):
        name = line.split()[0]
        label_path = os.path.join(VOCdevkit_path, "VOC2007/SegmentationClass", name + ".png")
        label = np.array(Image.open(label_path))

        # 忽略标签为255的像素（如果有）
        mask = label != 255
        label = label[mask]

        for c in range(num_classes):
            class_counts[c] += np.sum(label == c)

        total_pixels += label.size

    class_ratios = class_counts / total_pixels
    print("\nClass Distribution:")
    for c in range(num_classes):
        print(f"Class {c}: {class_counts[c]} pixels ({class_ratios[c] * 100:.2f}%)")

    return class_ratios


# 修改LossHistory类以记录准确率
class EnhancedLossHistory(LossHistory):
    def __init__(self, log_dir, model, input_shape):
        super(EnhancedLossHistory, self).__init__(log_dir, model, input_shape)
        self.acc_details = {
            "train_seg_acc": [],
            "val_seg_acc": [],
            "domain_acc": [],
            "domain_acc_backbone_source": [],
            "domain_acc_backbone_target": [],
            "domain_acc_aspp_source": [],
            "domain_acc_aspp_target": []
        }

    def append_acc(self, epoch, train_seg_acc, val_seg_acc, domain_acc,
                   domain_acc_backbone_source, domain_acc_backbone_target,
                   domain_acc_aspp_source, domain_acc_aspp_target):
        self.acc_details["train_seg_acc"].append(train_seg_acc)
        self.acc_details["val_seg_acc"].append(val_seg_acc)
        self.acc_details["domain_acc"].append(domain_acc)
        self.acc_details["domain_acc_backbone_source"].append(domain_acc_backbone_source)
        self.acc_details["domain_acc_backbone_target"].append(domain_acc_backbone_target)
        self.acc_details["domain_acc_aspp_source"].append(domain_acc_aspp_source)
        self.acc_details["domain_acc_aspp_target"].append(domain_acc_aspp_target)

        with open(os.path.join(self.log_dir, "acc_epoch.txt"), 'a') as f:
            f.write(str(epoch))
            f.write("," + str(train_seg_acc))
            f.write("," + str(val_seg_acc))
            f.write("," + str(domain_acc))
            f.write("," + str(domain_acc_backbone_source))
            f.write("," + str(domain_acc_backbone_target))
            f.write("," + str(domain_acc_aspp_source))
            f.write("," + str(domain_acc_aspp_target))
            f.write("\n")

        self.acc_plot()

    def acc_plot(self):
        iters = range(len(self.acc_details["train_seg_acc"]))

        plt.figure()
        plt.plot(iters, self.acc_details["train_seg_acc"], 'red', linewidth=2, label='train seg acc')
        plt.plot(iters, self.acc_details["val_seg_acc"], 'coral', linewidth=2, label='val seg acc')

        try:
            if len(self.acc_details["train_seg_acc"]) < 25:
                num = 5
            else:
                num = 15

            plt.plot(iters, scipy.signal.savgol_filter(self.acc_details["train_seg_acc"], num, 3), 'green',
                     linestyle='--', linewidth=2, label='smooth train seg acc')
            plt.plot(iters, scipy.signal.savgol_filter(self.acc_details["val_seg_acc"], num, 3), '#8B4513',
                     linestyle='--', linewidth=2, label='smooth val seg acc')
        except:
            pass

        plt.grid(True)
        plt.xlabel('Epoch')
        plt.ylabel('Acc')
        plt.legend(loc="upper right")

        plt.savefig(os.path.join(self.log_dir, "epoch_acc.png"))

        plt.cla()
        plt.close("all")

        plt.figure()
        plt.plot(iters, self.acc_details["domain_acc"], 'blue', linewidth=2, label='domain acc')
        plt.plot(iters, self.acc_details["domain_acc_backbone_source"], 'green', linewidth=2,
                 label='domain acc backbone source')
        plt.plot(iters, self.acc_details["domain_acc_backbone_target"], 'red', linewidth=2,
                 label='domain acc backbone target')
        plt.plot(iters, self.acc_details["domain_acc_aspp_source"], 'cyan', linewidth=2, label='domain acc aspp source')
        plt.plot(iters, self.acc_details["domain_acc_aspp_target"], 'magenta', linewidth=2,
                 label='domain acc aspp target')

        try:
            if len(self.acc_details["domain_acc"]) < 25:
                num = 5
            else:
                num = 15

            plt.plot(iters, scipy.signal.savgol_filter(self.acc_details["domain_acc"], num, 3), 'darkblue',
                     linestyle='--', linewidth=2, label='smooth domain acc')
            plt.plot(iters, scipy.signal.savgol_filter(self.acc_details["domain_acc_backbone_source"], num, 3),
                     'lightgreen',
                     linestyle='--', linewidth=2, label='smooth domain acc backbone source')
            plt.plot(iters, scipy.signal.savgol_filter(self.acc_details["domain_acc_backbone_target"], num, 3),
                     'lightcoral',
                     linestyle='--', linewidth=2, label='smooth domain acc backbone target')
        except:
            pass

        plt.grid(True)
        plt.xlabel('Epoch')
        plt.ylabel('Domain Acc')
        plt.legend(loc="upper right")

        plt.savefig(os.path.join(self.log_dir, "epoch_domain_acc.png"))

        plt.cla()
        plt.close("all")


# 修改后的可视化工具类，支持多线程处理
class VisualizationTool:
    def __init__(self, num_classes, input_shape):
        self.num_classes = num_classes
        self.input_shape = input_shape

        # 设置颜色映射
        if num_classes == 3:
            self.colors = [(0, 0, 0), (255, 0, 0), (0, 255, 0)]  # 背景、类别1、类别2
        else:
            # 生成随机颜色
            hsv_tuples = [(x / num_classes, 1., 1.) for x in range(num_classes)]
            self.colors = list(map(lambda x: (int(x[0] * 255), int(x[1] * 255), int(x[2] * 255)),
                                   hsv_tuples))
            self.colors[0] = (0, 0, 0)  # 背景设为黑色

    def detect_image(self, model, image):
        """
        对单张图像进行预测并返回分割结果
        """
        # 调整图像尺寸
        iw, ih = image.size
        image_data, (pad_w, pad_h, scale, (new_w, new_h)) = self.resize_image_with_info(
            image, (self.input_shape[1], self.input_shape[0])
        )

        # 添加批次维度并转换为tensor
        # 注意：训练/验证/评估都用 preprocess_input（ImageNet 均值方差标准化），
        # 这里若用 /255.0 会因输入分布不一致导致可视化预测整体错位。
        image_data_np = np.transpose(preprocess_input(np.array(image_data, np.float32)), (2, 0, 1))
        image_data = np.expand_dims(image_data_np, 0)

        with torch.no_grad():
            images = torch.from_numpy(image_data)
            if torch.cuda.is_available():
                images = images.cuda()

            # 模型预测
            outputs = model(images, mode='val')
            outputs = torch.nn.functional.softmax(outputs, dim=1)
            pr = outputs.cpu().numpy()

            # 获取预测结果
            pr = pr[0]
            pr = pr.transpose(1, 2, 0)
            pr = np.argmax(pr, axis=-1)

            # 关键修改：正确处理填充区域的掩码
            if pad_h > 0 or pad_w > 0:
                # 计算有效区域（去除填充）
                valid_h = self.input_shape[0] - 2 * pad_h
                valid_w = self.input_shape[1] - 2 * pad_w
                pr = pr[pad_h:pad_h + valid_h, pad_w:pad_w + valid_w]

            # 将有效区域的预测缩放到原始图像尺寸
            pr = cv2.resize(pr.astype(np.float32), (iw, ih),
                            interpolation=cv2.INTER_NEAREST)
            pr = pr.astype(np.int64)

        # 生成分割图像
        seg_img = np.zeros((pr.shape[0], pr.shape[1], 3), dtype=np.uint8)
        for c in range(self.num_classes):
            mask = (pr == c)
            seg_img[mask] = self.colors[c]

        return Image.fromarray(seg_img)

    def resize_image_with_info(self, image, size):
        """
        改进的resize方法，返回图像和变换信息
        返回: (resized_image, (pad_left, pad_top, scale, (new_width, new_height)))
        """
        iw, ih = image.size
        w, h = size

        # 计算缩放比例（保持长宽比）
        scale = min(w / iw, h / ih)
        nw = int(iw * scale)
        nh = int(ih * scale)

        # 计算填充
        pad_w = (w - nw) // 2
        pad_h = (h - nh) // 2

        # 使用与训练时相同的插值方法
        image_resized = image.resize((nw, nh), Image.BILINEAR)

        # 使用与训练时相同的填充颜色
        fill_color = (0, 0, 0)  # 黑色填充
        new_image = Image.new('RGB', (w, h), fill_color)
        new_image.paste(image_resized, (pad_w, pad_h))

        return new_image, (pad_w, pad_h, scale, (nw, nh))

    def _process_single_image(self, model, name, image, ground_truth, save_dir, domain, idx, total):
        """
        单张图像处理函数 - 用于多线程处理
        """
        try:
            # 预测分割结果
            seg_img = self.detect_image(model, image)

            # 创建对比图像
            if domain == 'source':
                # 源领域：显示原始图像、真实标签和预测结果
                fig, axes = plt.subplots(1, 3, figsize=(15, 5))

                # 原始图像
                axes[0].imshow(np.array(image))
                axes[0].set_title(f'Original Image: {name}')
                axes[0].axis('off')

                # 真实标签
                label_array = np.array(ground_truth)
                label_vis = np.zeros((label_array.shape[0], label_array.shape[1], 3), dtype=np.uint8)
                for c in range(self.num_classes):
                    mask = (label_array == c)
                    label_vis[mask] = self.colors[c]
                axes[1].imshow(label_vis)
                axes[1].set_title('Ground Truth')
                axes[1].axis('off')

                # 预测结果
                axes[2].imshow(np.array(seg_img))
                axes[2].set_title('Prediction')
                axes[2].axis('off')
            else:
                # 目标领域：只显示原始图像和预测结果
                fig, axes = plt.subplots(1, 2, figsize=(10, 5))

                # 原始图像
                axes[0].imshow(np.array(image))
                axes[0].set_title(f'Original Image: {name}')
                axes[0].axis('off')

                # 预测结果
                axes[1].imshow(np.array(seg_img))
                axes[1].set_title('Prediction')
                axes[1].axis('off')

            # 保存对比图像
            plt.tight_layout()
            save_path = os.path.join(save_dir, f"{name}_comparison.jpg")
            plt.savefig(
                save_path,
                dpi=200,
                bbox_inches='tight',
                facecolor='white'  # 确保背景为白色
            )
            plt.close()  # 关闭图形释放内存

            # 打印进度
            if (idx + 1) % 10 == 0 or (idx + 1) == total:
                print(f"已处理 {idx + 1}/{total} 张图像")

            return True, save_path
        except Exception as e:
            print(f"处理图像 {name} 时出错: {e}")
            return False, str(e)

    def visualize_results(self, model, lines, VOCdevkit_path, save_dir, num_visual=5, domain='source'):
        """
        顺序处理版本（备用，用于调试）
        """
        os.makedirs(save_dir, exist_ok=True)
        print(f"顺序处理 {domain} 领域的可视化结果到 {save_dir}，数量: {min(num_visual, len(lines))}")

        # 随机选择num_visual个样本进行可视化
        indices = np.random.choice(len(lines), min(num_visual, len(lines)), replace=False)

        # 批量处理：一次性读取所有图像
        images = []
        names = []
        ground_truths = []  # 用于源领域的真实标签

        print("批量读取图像数据...")
        for i in indices:
            line = lines[i]
            name = line.split()[0]
            names.append(name)

            # 加载图像
            image_path = os.path.join(VOCdevkit_path, "VOC2007/JPEGImages", name + ".jpg")
            image = Image.open(image_path)
            image = image.convert('RGB')
            images.append(image)

            # 如果是源领域，加载真实标签
            if domain == 'source':
                label_path = os.path.join(VOCdevkit_path, "VOC2007/SegmentationClass", name + ".png")
                label = Image.open(label_path)
                ground_truths.append(label)

        # 批量预测分割结果
        print("批量进行分割预测...")
        seg_imgs = []
        for image in images:
            seg_img = self.detect_image(model, image)
            seg_imgs.append(seg_img)

        # 批量创建和保存对比图像
        print("批量生成可视化结果...")
        for i, (name, image, seg_img) in enumerate(zip(names, images, seg_imgs)):
            if domain == 'source':
                # 源领域：显示原始图像、真实标签和预测结果
                fig, axes = plt.subplots(1, 3, figsize=(15, 5))

                # 原始图像
                axes[0].imshow(np.array(image))
                axes[0].set_title(f'Original Image: {name}')
                axes[0].axis('off')

                # 真实标签
                label_array = np.array(ground_truths[i])
                label_vis = np.zeros((label_array.shape[0], label_array.shape[1], 3), dtype=np.uint8)
                for c in range(self.num_classes):
                    mask = (label_array == c)
                    label_vis[mask] = self.colors[c]
                axes[1].imshow(label_vis)
                axes[1].set_title('Ground Truth')
                axes[1].axis('off')

                # 预测结果
                axes[2].imshow(np.array(seg_img))
                axes[2].set_title('Prediction')
                axes[2].axis('off')
            else:
                # 目标领域：只显示原始图像和预测结果
                fig, axes = plt.subplots(1, 2, figsize=(10, 5))

                # 原始图像
                axes[0].imshow(np.array(image))
                axes[0].set_title(f'Original Image: {name}')
                axes[0].axis('off')

                # 预测结果
                axes[1].imshow(np.array(seg_img))
                axes[1].set_title('Prediction')
                axes[1].axis('off')

            # 保存对比图像
            plt.tight_layout()
            plt.savefig(
                os.path.join(save_dir, f"{name}_comparison.jpg"),
                dpi=200,
                bbox_inches='tight',
                facecolor='white'  # 确保背景为白色
            )
            plt.close()  # 关闭图形释放内存

            # 打印进度
            if (i + 1) % 10 == 0 or (i + 1) == len(indices):
                print(f"已处理 {i + 1}/{len(indices)} 张图像")

        print(f"批量可视化完成！所有结果已保存到: {save_dir}")


# 主函数
# ----------------------------------------------------------------#
#   目标域（板栗）带标注子集评估 + 多尺度/翻转 TTA
# ----------------------------------------------------------------#
def _tta_probs(model, image, input_shape, cuda, scales=(0.75, 1.0, 1.25), flip=True):
    """多尺度 + 水平翻转 TTA：返回原图尺寸的 softmax 概率图 (num_classes, H, W)。"""
    import torch.nn.functional as F
    image = cvtColor(image)
    iw, ih = image.size
    total = None
    n = 0
    for s in scales:
        w = max(32, int(round(input_shape[1] * s)))
        h = max(32, int(round(input_shape[0] * s)))
        img_r, nw, nh = resize_image(image, (w, h))
        x = np.transpose(preprocess_input(np.array(img_r, np.float32)), (2, 0, 1))[None]
        for v in ([x, x[:, :, :, ::-1]] if flip else [x]):
            t = torch.from_numpy(np.ascontiguousarray(v))
            if cuda:
                t = t.cuda()
            with torch.no_grad():
                out = model(t, mode='val')
            if isinstance(out, tuple):
                out = out[0]
            p = torch.softmax(out.float(), dim=1)[0]
            top = (h - nh) // 2
            left = (w - nw) // 2
            p = p[:, top:top + nh, left:left + nw]
            if flip and v is not x:
                p = torch.flip(p, dims=[2])
            p = F.interpolate(p[None], size=(ih, iw), mode='bilinear', align_corners=False)[0]
            total = p if total is None else total + p
            n += 1
    return (total / max(1, n)).cpu().numpy()


def evaluate_target(model, target_val_dir, input_shape, num_classes, cuda, tta=True):
    """在目标域带标注子集（VOC 格式目录 + ImageSets/Segmentation/train_labeled.txt）上计算 mIoU。"""
    list_path = os.path.join(target_val_dir, "VOC2007/ImageSets/Segmentation/train_labeled.txt")
    with open(list_path, "r") as f:
        names = [ln.split()[0] for ln in f if ln.strip()]
    inter = np.zeros(num_classes, dtype=np.float64)
    union = np.zeros(num_classes, dtype=np.float64)
    was_training = model.training
    model.eval()
    try:
        for name in names:
            image = Image.open(os.path.join(target_val_dir, "VOC2007/JPEGImages", name + ".jpg"))
            gt = np.array(Image.open(os.path.join(target_val_dir, "VOC2007/SegmentationClass", name + ".png")))
            if tta:
                prob = _tta_probs(model, image, input_shape, cuda)
            else:
                img_r, nw, nh = resize_image(cvtColor(image), (input_shape[1], input_shape[0]))
                x = np.transpose(preprocess_input(np.array(img_r, np.float32)), (2, 0, 1))[None]
                t = torch.from_numpy(np.ascontiguousarray(x))
                if cuda:
                    t = t.cuda()
                with torch.no_grad():
                    out = model(t, mode='val')
                if isinstance(out, tuple):
                    out = out[0]
                p = torch.softmax(out.float(), dim=1)[0]
                top = (input_shape[0] - nh) // 2
                left = (input_shape[1] - nw) // 2
                p = p[:, top:top + nh, left:left + nw]
                p = torch.nn.functional.interpolate(p[None], size=(gt.shape[0], gt.shape[1]),
                                                    mode='bilinear', align_corners=False)[0]
                prob = p.cpu().numpy()
            pred = prob.argmax(axis=0)
            valid = gt != 255
            for c in range(num_classes):
                pc = (pred == c) & valid
                gc = (gt == c) & valid
                inter[c] += float(np.logical_and(pc, gc).sum())
                union[c] += float(np.logical_or(pc, gc).sum())
    finally:
        if was_training:
            model.train()
    ious = inter / np.maximum(union, 1.0)
    miou = float(np.nanmean(ious)) * 100.0
    fg_iou = float(ious[1]) if num_classes > 1 else 0.0
    return miou, ious, fg_iou


if __name__ == "__main__":
    # ---------------------------------#
    #   基本配置参数
    # ---------------------------------#
    Cuda = True
    seed = 11
    distributed = False
    sync_bn = False
    fp16 = False
    num_classes = 2
    backbone = "ghostnet"
    pretrained = False
    model_path = ""  # 完整的DeepLabV3+预训练模型
    downsample_factor = 16
    input_shape = [320, 320]

    # ---------------------------------#
    #   DANN特定参数
    # ---------------------------------#
    use_dann = True  # 是否使用DANN
    lambda_domain = 0.5  # 域对抗损失权重

    # ---------------------------------#
    #   目标域自训练 / 目标域评估（v2 改进，可由云端 Notebook 覆盖）
    # ---------------------------------#
    use_target_pl = True          # 目标域伪标签自训练
    pl_start_epoch = 2            # 从第几个 epoch 开始启用（0 起）
    pl_weight = 1.0               # 伪标签损失权重
    pl_thresh_bg = 0.95           # 背景类置信度阈值
    pl_thresh_fg = 0.80           # 前景（板栗）类置信度阈值
    pl_fg_weight = 3.0            # 前景伪标签像素权重（缓解背景像素主导）
    target_val_dir = ''           # 目标域带标注验证集目录（VOC 格式），空=不评估
    target_val_tta = True         # 目标域评估启用 多尺度 + 翻转 TTA
    bn_recal_steps = 50           # 每轮评估前用多少个源域训练 batch 重校准 BN running stats（0=关闭）
    alpha_ramp_epochs = 300       # GRL alpha 斜坡的总 epoch 数（默认 300，短训不要压到 UnFreeze_Epoch）

    source_VOCdevkit_path = 'VOCdevkit_1-2仁'
    target_VOCdevkit_path = 'banli'

    # ---------------------------------#
    #   训练参数
    # ---------------------------------#
    Init_Epoch = 0
    Freeze_Epoch = 50
    Freeze_batch_size = 4
    UnFreeze_Epoch = 300  # 增加训练周期
    Unfreeze_batch_size = 4
    Freeze_Train = False
    Init_lr = 5e-4
    Min_lr = Init_lr * 0.01
    optimizer_type = "adam"
    momentum = 0.9
    weight_decay = 1e-4
    lr_decay_type = 'cos'
    save_period = 1
    save_dir = 'logs'
    eval_flag = True
    eval_period = 10
    dice_loss = False
    focal_loss = False  # 启用focal_loss
    # cls_weights = np.ones([num_classes], np.float32)
    # cls_weights = np.array([1, 2, 2], npfloat32)

    num_workers = 2

    # 设置随机种子
    seed_everything(seed)

    # ------------------------------------------------------#
    #   设置用到的显卡
    # ------------------------------------------------------#
    ngpus_per_node = torch.cuda.device_count()
    if distributed:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ["RANK"])
        device = torch.device("cuda", local_rank)
        if local_rank == 0:
            print(f"[{os.getpid()}] (rank = {rank}, local_rank = {local_rank}) training...")
            print("Gpu Device Count : ", ngpus_per_node)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        local_rank = 0
        rank = 0

    # ----------------------------------------------------#
    #   下载预训练权重
    # ----------------------------------------------------#
    if pretrained:
        if distributed:
            if local_rank == 0:
                download_weights(backbone)
            dist.barrier()
        else:
            download_weights(backbone)

    # ----------------------------------------------------#
    #   创建模型（DANN或原始版本）
    # ----------------------------------------------------#
    if True:
        model = DeepLabDANN(num_classes=num_classes, backbone=backbone,
                            downsample_factor=downsample_factor, pretrained=pretrained,
                            lambda_domain=lambda_domain)
        if local_rank == 0:
            print("Using DANN model for domain adaptation")
    else:
        model = DeepLab(num_classes=num_classes, backbone=backbone,
                        downsample_factor=downsample_factor, pretrained=pretrained)
        if local_rank == 0:
            print("Using standard DeepLabV3+ model")

    # ----------------------------------------------------#
    #   加载预训练权重
    # ----------------------------------------------------#
    if not pretrained:
        weights_init(model)

    if model_path != '':
        if local_rank == 0:
            print('Load weights {}.'.format(model_path))

        model_dict = model.state_dict()
        pretrained_dict = torch.load(model_path, map_location=device)

        # 对于DANN模型，我们需要加载完整的DeepLabV3+权重
        load_key, no_load_key, temp_dict = [], [], {}
        for k, v in pretrained_dict.items():
            # 尝试直接匹配键
            if k in model_dict.keys() and np.shape(model_dict[k]) == np.shape(v):
                temp_dict[k] = v
                load_key.append(k)
            else:
                # 尝试匹配DANN模型中的DeepLab部分
                if k.startswith('deeplab.'):
                    new_k = k[8:]  # 去掉'deeplab.'前缀
                    if new_k in model_dict.keys() and np.shape(model_dict[new_k]) == np.shape(v):
                        temp_dict[new_k] = v
                        load_key.append(new_k)
                else:
                    no_load_key.append(k)

        model_dict.update(temp_dict)
        model.load_state_dict(model_dict)

        if local_rank == 0:
            print("\nSuccessful Load Key:", str(load_key)[:500], "……\nSuccessful Load Key Num:", len(load_key))
            if no_load_key:
                print("\nFail To Load Key:", str(no_load_key)[:500], "……\nFail To Load Key num:", len(no_load_key))
            print("\n\033[1;33;44m温馨提示，head部分没有载入是正常现象，Backbone部分没有载入是错误的。\033[0m")

    # ----------------------#
    #   记录Loss
    # ----------------------#
    if local_rank == 0:
        time_str = datetime.datetime.strftime(datetime.datetime.now(), '%Y_%m_%d_%H_%M_%S')
        log_dir = os.path.join(save_dir, "loss_" + str(time_str))
        # 使用增强的LossHistory类
        loss_history = EnhancedLossHistory(log_dir, model, input_shape=input_shape)
    else:
        loss_history = None

    # ------------------------------------------------------------------#
    #   torch 1.2不支持amp，建议使用torch 1.7.1及以上正确使用fp16
    # ------------------------------------------------------------------#
    if fp16:
        from torch.cuda.amp import GradScaler as GradScaler

        scaler = GradScaler()
    else:
        scaler = None

    model_train = model.train()

    # ----------------------------#
    #   多卡同步Bn
    # ----------------------------#
    if sync_bn and ngpus_per_node > 1 and distributed:
        model_train = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model_train)
    elif sync_bn:
        print("Sync_bn is not support in one gpu or not distributed.")

    if Cuda:
        if distributed:
            model_train = model_train.cuda(local_rank)
            model_train = torch.nn.parallel.DistributedDataParallel(model_train, device_ids=[local_rank],
                                                                    find_unused_parameters=True)
        else:
            model_train = torch.nn.DataParallel(model)
            cudnn.benchmark = True
            model_train = model_train.cuda()

    # ---------------------------#
    #   读取数据集对应的txt
    # ---------------------------#
    # 源域数据集
    with open(os.path.join(source_VOCdevkit_path, "VOC2007/ImageSets/Segmentation/train.txt"), "r") as f:
        source_train_lines = f.readlines()
    with open(os.path.join(source_VOCdevkit_path, "VOC2007/ImageSets/Segmentation/val.txt"), "r") as f:
        source_val_lines = f.readlines()

    # 目标域数据集
    with open(os.path.join(target_VOCdevkit_path, "VOC2007/ImageSets/Segmentation/train.txt"), "r") as f:
        target_train_lines = f.readlines()

    num_train = len(source_train_lines)
    num_val = len(source_val_lines)

    # 计算类别权重（只使用源域数据）
    if local_rank == 0:
        print("\nCalculating class weights for source domain...")
        # source_class_ratios = calculate_class_weights(source_train_lines, source_VOCdevkit_path, num_classes)
        #
        # 使用源域的类别分布计算权重
        # 使用倒数方法计算权重
        cls_weights = [1, 1]
        #
        print("\nFinal Class Weights:")
        for c in range(num_classes):
            print(f"Class {c}: {cls_weights[c]:.4f}")
        cls_weights = np.ones([num_classes], np.float32)
    else:
        # 使用默认权重（将在后续广播）
        cls_weights = np.ones([num_classes], np.float32)

    # 广播类别权重到所有进程（分布式训练）
    if distributed:
        cls_weights = torch.from_numpy(cls_weights).float()
        dist.broadcast(cls_weights, src=0)
        cls_weights = cls_weights.numpy()

    if local_rank == 0:
        show_config(
            num_classes=num_classes, backbone=backbone, model_path=model_path, input_shape=input_shape, \
            Init_Epoch=Init_Epoch, Freeze_Epoch=Freeze_Epoch, UnFreeze_Epoch=UnFreeze_Epoch,
            Freeze_batch_size=Freeze_batch_size, Unfreeze_batch_size=Unfreeze_batch_size, Freeze_Train=Freeze_Train, \
            Init_lr=Init_lr, Min_lr=Min_lr, optimizer_type=optimizer_type, momentum=momentum,
            lr_decay_type=lr_decay_type, \
            save_period=save_period, save_dir=save_dir, num_workers=num_workers, num_train=num_train, num_val=num_val
        )
        # ---------------------------------------------------------#
        #   总训练世代指的是遍历全部数据的总次数
        #   总训练步长指的是梯度下降的总次数
        # ----------------------------------------------------------#
        wanted_step = 1.5e4 if optimizer_type == "sgd" else 0.5e4
        total_step = num_train // Unfreeze_batch_size * UnFreeze_Epoch
        if total_step <= wanted_step:
            if num_train // Unfreeze_batch_size == 0:
                raise ValueError('数据集过小，无法进行训练，请扩充数据集。')
            wanted_epoch = wanted_step // (num_train // Unfreeze_batch_size) + 1
            print("\n\033[1;33;44m[Warning] 使用%s优化器时，建议将训练总步长设置到%d以上。\033[0m" % (
                optimizer_type, wanted_step))
            print(
                "\033[1;33;44m[Warning] 本次运行的总训练数据量为%d，Unfreeze_batch_size为%d，共训练%d个Epoch，计算出总训练步长为%d。\033[0m" % (
                    num_train, Unfreeze_batch_size, UnFreeze_Epoch, total_step))
            print("\033[1;33;44m[Warning] 由于总训练步长为%d，小于建议总步长%d，建议设置总世代为%d。\033[0m" % (
                total_step, wanted_step, wanted_epoch))

    # ------------------------------------------------------#
    #   主干特征提取网络特征通用，冻结训练可以加快训练速度
    #   也可以在训练初期防止权值被破坏。
    #   Init_Epoch为起始世代
    #   Freeze_Epoch为冻结训练的世代
    #   Epoch总训练世代
    # ------------------------------------------------------#
    if True:
        UnFreeze_flag = False
        # ------------------------------------#
        #   冻结一定部分训练
        # ------------------------------------#
        if Freeze_Train:
            for param in model.backbone.parameters():
                param.requires_grad = False

        # -------------------------------------------------------------------#
        #   如果不冻结训练的话，直接设置batch_size为Unfreeze_batch_size
        # -------------------------------------------------------------------#
        batch_size = Freeze_batch_size if Freeze_Train else Unfreeze_batch_size

        # -------------------------------------------------------------------#
        #   判断当前batch_size，自适应调整学习率
        # -------------------------------------------------------------------#
        nbs = 16
        lr_limit_max = 5e-4 if optimizer_type == 'adam' else 1e-1
        lr_limit_min = 3e-4 if optimizer_type == 'adam' else 5e-4
        if backbone == "xception":
            lr_limit_max = 1e-4 if optimizer_type == 'adam' else 1e-1
            lr_limit_min = 1e-4 if optimizer_type == 'adam' else 5e-4
        Init_lr_fit = min(max(batch_size / nbs * Init_lr, lr_limit_min), lr_limit_max)
        Min_lr_fit = min(max(batch_size / nbs * Min_lr, lr_limit_min * 1e-2), lr_limit_max * 1e-2)

        # ---------------------------------------#
        #   根据optimizer_type选择优化器
        # ---------------------------------------#
        # 对于DANN模型，我们需要优化所有参数（包括域分类器）
        if use_dann:
            params_to_optimize = model_train.parameters()
        else:
            params_to_optimize = model_train.parameters()

        # optimizer = {
        #     'adam': optim.Adam(params_to_optimize, Init_lr_fit, betas=(momentum, 0.9), weight_decay=weight_decay),
        # }[optimizer_type]
        optimizer = {
            'adam': optim.AdamW(params_to_optimize, Init_lr_fit, betas=(momentum, 0.9), weight_decay=weight_decay),
        }[optimizer_type]
        # ---------------------------------------#
        #   获得学习率下降的公式
        # ---------------------------------------#
        lr_scheduler_func = get_lr_scheduler(lr_decay_type, Init_lr_fit, Min_lr_fit, UnFreeze_Epoch)

        # ---------------------------------------#
        #   判断每一个世代的长度
        # ---------------------------------------#
        epoch_step = num_train // batch_size
        epoch_step_val = num_val // batch_size

        if epoch_step == 0 or epoch_step_val == 0:
            raise ValueError("数据集过小，无法继续进行训练，请扩充数据集。")

        # 创建数据集
        source_train_dataset = DeeplabDataset(source_train_lines, input_shape, num_classes, True, source_VOCdevkit_path)
        target_train_dataset = DeeplabDataset(target_train_lines, input_shape, num_classes, True, target_VOCdevkit_path,
                                              True)
        val_dataset = DeeplabDataset(source_val_lines, input_shape, num_classes, False, source_VOCdevkit_path)

        if distributed:
            source_train_sampler = torch.utils.data.distributed.DistributedSampler(source_train_dataset, shuffle=True)
            target_train_sampler = torch.utils.data.distributed.DistributedSampler(target_train_dataset, shuffle=True)
            val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False)
            batch_size = batch_size // ngpus_per_node
            shuffle = False
        else:
            source_train_sampler = None
            target_train_sampler = None
            val_sampler = None
            shuffle = True

        # 创建数据加载器
        gen_source = DataLoader(source_train_dataset, shuffle=shuffle, batch_size=batch_size, num_workers=num_workers,
                                pin_memory=True, drop_last=True, collate_fn=deeplab_dataset_collate,
                                sampler=source_train_sampler,
                                worker_init_fn=partial(worker_init_fn, rank=rank, seed=seed))

        gen_target = DataLoader(target_train_dataset, shuffle=shuffle, batch_size=batch_size,
                                num_workers=num_workers,
                                pin_memory=True, drop_last=True, collate_fn=deeplab_dataset_collate,
                                sampler=target_train_sampler,
                                worker_init_fn=partial(worker_init_fn, rank=rank, seed=seed))

        gen_val = DataLoader(val_dataset, shuffle=shuffle, batch_size=batch_size, num_workers=num_workers,
                             pin_memory=True, drop_last=True, collate_fn=deeplab_dataset_collate,
                             sampler=val_sampler, worker_init_fn=partial(worker_init_fn, rank=rank, seed=seed))

        # ----------------------#
        #   记录eval的map曲线
        # ----------------------#
        if local_rank == 0:
            # 使用新的EvalCallback类
            eval_callback = EvalCallback(model, input_shape, num_classes, source_val_lines,
                                         source_VOCdevkit_path,
                                         log_dir, Cuda, \
                                         eval_flag=eval_flag, period=eval_period)
        else:
            eval_callback = None

        # 创建可视化工具
        visual_tool = VisualizationTool(num_classes, input_shape)

        # 创建训练集可视化目录
        train_visual_dir = os.path.join(save_dir, "train_visual")
        os.makedirs(train_visual_dir, exist_ok=True)

        # ---------------------------------------#
        #   开始模型训练
        # ---------------------------------------#
        for epoch in range(Init_Epoch, UnFreeze_Epoch):
            # ---------------------------------------#
            #   如果模型有冻结学习部分
            #   则解冻，并设置参数
            # ---------------------------------------#
            if epoch >= Freeze_Epoch and not UnFreeze_flag and Freeze_Train:
                batch_size = Unfreeze_batch_size

                # -------------------------------------------------------------------#
                #   判断当前batch_size，自适应调整学习率
                # -------------------------------------------------------------------#
                nbs = 16
                lr_limit_max = 5e-4 if optimizer_type == 'adam' else 1e-1
                lr_limit_min = 3e-4 if optimizer_type == 'adam' else 5e-4
                if backbone == "xception":
                    lr_limit_max = 1e-4 if optimizer_type == 'adam' else 1e-1
                    lr_limit_min = 1e-4 if optimizer_type == 'adam' else 5e-4
                Init_lr_fit = min(max(batch_size / nbs * Init_lr, lr_limit_min), lr_limit_max)
                Min_lr_fit = min(max(batch_size / nbs * Min_lr, lr_limit_min * 1e-2), lr_limit_max * 1e-2)
                # ---------------------------------------#
                #   获得学习率下降的公式
                # ---------------------------------------#
                lr_scheduler_func = get_lr_scheduler(lr_decay_type, Init_lr_fit, Min_lr_fit, UnFreeze_Epoch)

                for param in model.backbone.parameters():
                    param.requires_grad = True

                epoch_step = num_train // batch_size
                epoch_step_val = num_val // batch_size

                if epoch_step == 0 or epoch_step_val == 0:
                    raise ValueError("数据集过小，无法继续进行训练，请扩充数据集。")

                if distributed:
                    batch_size = batch_size // ngpus_per_node

                gen_source = DataLoader(source_train_dataset, shuffle=shuffle, batch_size=batch_size,
                                        num_workers=num_workers,
                                        pin_memory=True, drop_last=True, collate_fn=deeplab_dataset_collate,
                                        sampler=source_train_sampler,
                                        worker_init_fn=partial(worker_init_fn, rank=rank, seed=seed))

                gen_target = DataLoader(target_train_dataset, shuffle=shuffle, batch_size=batch_size,
                                        num_workers=num_workers,
                                        pin_memory=True, drop_last=True, collate_fn=deeplab_dataset_collate,
                                        sampler=target_train_sampler,
                                        worker_init_fn=partial(worker_init_fn, rank=rank, seed=seed))

                gen_val = DataLoader(val_dataset, shuffle=shuffle, batch_size=batch_size, num_workers=num_workers,
                                     pin_memory=True, drop_last=True, collate_fn=deeplab_dataset_collate,
                                     sampler=val_sampler, worker_init_fn=partial(worker_init_fn, rank=rank, seed=seed))

                UnFreeze_flag = True

            if distributed:
                if source_train_sampler is not None:
                    source_train_sampler.set_epoch(epoch)
                if target_train_sampler is not None:
                    target_train_sampler.set_epoch(epoch)

            set_optimizer_lr(optimizer, lr_scheduler_func, epoch)

            # 使用DANN训练函数或原始训练函数
            if use_dann:
                fit_one_epoch_dann(model_train, model, loss_history, eval_callback, optimizer, epoch,
                                   epoch_step, epoch_step_val, gen_source, gen_target, gen_val, UnFreeze_Epoch, Cuda,
                                   dice_loss, focal_loss, cls_weights, num_classes, fp16, scaler,
                                   save_period, save_dir, local_rank, lambda_domain=lambda_domain)
            else:
                # 这里需要您提供原始的训练函数fit_one_epoch
                # 由于原始代码中可能已经定义，这里暂时用pass代替
                print("原始训练函数需要您根据原始代码提供")
                break

            # 在每个epoch结束后保存训练集的可视化结果
            if local_rank == 0:
                epoch_train_visual_dir = os.path.join(train_visual_dir, f"epoch_{epoch + 1}")
                os.makedirs(epoch_train_visual_dir, exist_ok=True)

                # 创建源领域和目标领域的子目录
                source_visual_dir = os.path.join(epoch_train_visual_dir, "source")
                target_visual_dir = os.path.join(epoch_train_visual_dir, "target")
                os.makedirs(source_visual_dir, exist_ok=True)
                os.makedirs(target_visual_dir, exist_ok=True)

                # 可视化源领域结果
                visual_tool.visualize_results(
                    model_train,
                    source_train_lines,
                    source_VOCdevkit_path,
                    source_visual_dir,
                    40,  # 每个epoch可视化30个训练样本
                    domain='source'
                )

                # 可视化目标领域结果
                visual_tool.visualize_results(
                    model_train,
                    target_train_lines,
                    target_VOCdevkit_path,
                    target_visual_dir,
                    40,  # 每个epoch可视化30个训练样本
                    domain='target'
                )

            if distributed:
                dist.barrier()

        if local_rank == 0:
            loss_history.writer.close()
