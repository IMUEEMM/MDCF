import pdb
from torchvision.transforms.functional import normalize
import torch
import math
from pytorch_lightning.utilities.distributed import rank_zero_only
import os
from typing import Any, List
from src.general_utils.os_utils import copy_project_files
import pytorch_lightning as pl
from src.diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from src.diffusers.schedulers.scheduling_ddim import DDIMScheduler
from src.diffusers.training_utils import EMAModel
from torch.nn import functional as F
from src.general_utils.op_utils import count_params
from src.models.conditioner import make_condition
#from src.models import model_helpernew as model_helper
from src.models import model_helpernew as model_helper
from src.losses.consistency_loss import calc_identity_consistency_loss
from src.recognition.external_mappingnew import make_external_mapping
from src.recognition.label_mapping import make_label_mapping
from src.recognition.recognition_helper import disabled_train
from src.recognition.recognition_helper import RecognitionModel, make_recognition_model, same_config
from src.callbacks.image_logger import ImageLogger
from torchvision import models
import torchmetrics
from functools import partial
import torch
import math
import torch.nn.functional as F
import numpy as np

class Trainer(pl.LightningModule):
    """main class"""

    def __init__(self, datamodule=None, unet_config=None, optimizer=None, paths=None, sampler=None, ckpt_path=None,
                 *args, **kwargs):

        # this line allows to access init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt
        # ex: self.hparams.net.keywords['input_size']
        self.save_hyperparameters(logger=False)
        super(Trainer, self).__init__()
        self.model = model_helper.make_unet(unet_config)
        self.ema_model = EMAModel(self.model, inv_gamma=1.0, power=3 / 4, max_value=0.9999)
        count_params(self.model, verbose=True)
        # if 'gradient_checkpointing' in unet_config['params'] and unet_config['params']['gradient_checkpointing']:
        #     self.model.enable_gradient_checkpointing()

        vgg = models.vgg16(pretrained=True)
        self.feature_extractor = torch.nn.Sequential(*list(vgg.features[:16])).eval()  # 使用前16层
        for param in self.feature_extractor.parameters():
            param.requires_grad = False

        self.style_layers = [3, 8, 15]  # ReLU层之后
        #self.feature_extractor = torch.nn.Sequential(*list(vgg.features[:8])).eval()

        for param in self.feature_extractor.parameters():
            param.requires_grad = False  # 冻结参数

        self.valid_loss_metric = torchmetrics.MeanMetric()

        self.noise_scheduler = DDPMScheduler(num_train_timesteps=sampler['num_train_timesteps'],
                                             beta_start=sampler['beta_start'],
                                             beta_end=sampler['beta_end'],
                                             variance_type=sampler['variance_type'],
                                             tensor_format="pt")
        self.noise_scheduler_ddim = DDIMScheduler(num_train_timesteps=sampler['num_train_timesteps'],
                                                  beta_start=sampler['beta_start'],
                                                  beta_end=sampler['beta_end'],
                                                  tensor_format="pt")

        # disabled training
        self.recognition_model: RecognitionModel = make_recognition_model(self.hparams.recognition)
        if same_config(self.hparams.recognition, self.hparams.recognition_eval,
                       skip_keys=['return_spatial', 'center_path']):
            self.recognition_model_eval = self.recognition_model
        else:
            self.recognition_model_eval: RecognitionModel = make_recognition_model(self.hparams.recognition_eval)

        self.label_mapping = make_label_mapping(self.hparams.label_mapping, self.hparams.unet_config)
        self.external_mapping = make_external_mapping(self.hparams.external_mapping, self.hparams.unet_config)

        # if ckpt_path is not None:
        #     print('loading checkpoint in initalization from ', ckpt_path)
        #     ckpt = torch.load(ckpt_path, map_location='cpu')['state_dict']
        #     model_statedict = {key[6:]: val for key, val in ckpt.items() if key.startswith('model.')}
        #     self.model.load_state_dict(model_statedict)

        if self.hparams.unet_config['freeze_unet']:
            print('freeze unet')
            self.model = self.model.eval()
            self.model.train = partial(disabled_train, self=self.model)
            for param in self.model.parameters():
                param.requires_grad = False

    def gram_matrix(self, features):
        """
        更加稳健的Gram矩阵计算
        """
        # 检查特征值，强制限制范围
        features = torch.clamp(features, -5.0, 5.0)

        # 打印特征统计信息进行调试
        #print(f"Feature min: {features.min().item()}, max: {features.max().item()}, mean: {features.mean().item()}")

        # 检查特征值
        if torch.isnan(features).any() or torch.isinf(features).any():
            print("Warning: Features contain NaN or Inf values")
            return torch.zeros(features.size(0), features.size(1), features.size(1),
                               device=features.device)

        b, c, h, w = features.size()

        # 规范化特征，避免过大值
        features_normalized = features / (features.std() + 1e-6)

        # 重塑特征
        features_reshaped = features_normalized.view(b, c, h * w)

        # 计算Gram矩阵
        gram = torch.bmm(features_reshaped, features_reshaped.transpose(1, 2))

        # 安全归一化
        norm_factor = float(c * h * w)
        if norm_factor > 0:
            gram = gram / norm_factor

        # 再次检查和限制Gram矩阵
        gram = torch.clamp(gram, -100.0, 100.0)

        if torch.isnan(gram).any() or torch.isinf(gram).any():
            print("Warning: Gram matrix contains NaN or Inf values after clamping")
            return torch.zeros_like(gram)

        return gram

    def get_dynamic_weights(self):
        """Optimized dynamic weights for better identity-style balance"""
        progress = min(1.0, self.current_epoch / max(1, self.trainer.max_epochs))

        # Reduce ID contribution and increase style-related contributions
        base_weights = {
            'mse': self.hparams.losses.mse_loss_lambda * 2.0,  # Increase base MSE weight
            'id': self.hparams.losses.identity_consistency_loss_lambda * 2.0,  # Reduce ID weight
            'texture': self.hparams.losses.style_loss_lambda * 1.8,  # Significantly increase style weight
            'tv': self.hparams.losses.total_variation_loss_lambda * 0.5,  # Reduce TV weight
            'mml': self.hparams.losses.mml_loss_lambda * 2.0,  # Increase diversity
            'perceptual': getattr(self.hparams.losses, 'perceptual_loss_lambda', 0.05) * 0.7,  # Adjust perceptual
            'style_consistency': getattr(self.hparams.losses, 'style_consistency_lambda', 0.05) * 0.5
            # Strengthen style consistency
        }

        # Early training (first 2 epochs)
        if self.current_epoch < 2:
            return {
                'mse': base_weights['mse'] * 4.0,  # Strong MSE to establish basic image quality
                'id': base_weights['id'] * 6.0,  # Still significant ID preservation but reduced
                'texture': base_weights['texture'] * 2.0,  # Start introducing style early
                'tv': base_weights['tv'] * 2.0,  # Keep smoothness reasonable
                'mml': base_weights['mml'] * 1.5,  # Start introducing diversity
                'perceptual': base_weights['perceptual'] * 1.5,
                'style_consistency': base_weights['style_consistency'] * 1.0  # Begin style consistency
            }

        # Mid training (epochs 2-5)
        elif self.current_epoch < 5:
            style_factor = 2.0 + 4.0 * progress  # Progressively increase style influence
            return {
                'mse': base_weights['mse'] * (3.0 - progress),  # Gradually reduce MSE importance
                'id': base_weights['id'] * (6.0 - 2.0 * progress),  # Gradually reduce ID importance
                'texture': base_weights['texture'] * style_factor,  # Progressive style increase
                'tv': base_weights['tv'] * (2.0 + progress),
                'mml': base_weights['mml'] * (1.5 + 2.0 * progress),  # Increase diversity over time
                'perceptual': base_weights['perceptual'] * 1.5,
                'style_consistency': base_weights['style_consistency'] * (1.0 + 3.0 * progress)
                # Ramp up style consistency
            }

        # Later epochs - balance toward style while maintaining identity
        else:
            return {
                'mse': base_weights['mse'] * 2.0,
                'id': base_weights['id'] * 4.0,  # Keep reasonable ID preservation
                'texture': base_weights['texture'] * 6.0,  # Strong style emphasis
                'tv': base_weights['tv'] * 3.0,
                'mml': base_weights['mml'] * 3.5,  # High diversity emphasis
                'perceptual': base_weights['perceptual'] * 1.5,
                'style_consistency': base_weights['style_consistency'] * 4.0  # Strong style consistency
            }

    import numpy as np

    def get_target_loss_ratios(self, progress):
        """获取损失贡献的目标比例"""
        # 随着训练进行，调整各损失项的目标比例
        if progress < 0.5:  # 训练前半段
            return {
                'mse': 0.25,  # MSE占25%
                'id': 0.20,  # ID占20%
                'texture': 0.20,  # 纹理占20%
                'tv': 0.15,  # TV占15%
                'mml': 0.05,  # MML占5%
                'perceptual': 0.10,  # 感知占10%
                'style_consistency': 0.05  # 风格一致性占5%
            }
        else:  # 训练后半段，增加风格和多样性的权重
            return {
                'mse': 0.20,  # MSE降至20%
                'id': 0.15,  # ID降至15%
                'texture': 0.25,  # 纹理增至25%
                'tv': 0.10,  # TV降至10%
                'mml': 0.10,  # MML增至10%
                'perceptual': 0.10,  # 感知保持10%
                'style_consistency': 0.10  # 风格一致性增至10%
            }

    def adaptive_weight_adjustment(self, base_weights, target_ratios):
        """根据最近损失贡献自适应调整权重"""
        # 获取最近的损失值和当前权重
        recent_values = self.recent_loss_values
        current_weights = self.current_weights if hasattr(self, 'current_weights') else {
            'mse': base_weights['mse'] * 15.0,
            'id': base_weights['id'] * 15.0,
            'texture': base_weights['texture'] * 80.0,
            'tv': base_weights['tv'] * 80.0,
            'mml': base_weights['mml'] * 6.0,
            'perceptual': base_weights['perceptual'] * 1.8,
            'style_consistency': base_weights.get('style_consistency', 0.05) * 5.0
        }

        # 计算最近的损失贡献比例
        total_loss = sum(recent_values.values())
        if total_loss > 0:
            current_ratios = {k: v / total_loss for k, v in recent_values.items()}

            # 调整权重 - 如果当前比例低于目标，增加权重；反之则降低
            adjusted_weights = {}
            for k in current_weights:
                if k in current_ratios and k in target_ratios:
                    ratio = current_ratios[k] / target_ratios[k] if target_ratios[k] > 0 else 1.0
                    # 使用平滑的调整系数，避免剧烈变化
                    adjust_factor = np.clip(1.0 / ratio, 0.8, 1.2)  # 限制单次调整幅度
                    adjusted_weights[k] = current_weights[k] * adjust_factor
                else:
                    adjusted_weights[k] = current_weights[k]

            # 保存当前权重供下次使用
            self.current_weights = adjusted_weights
            return adjusted_weights

        return current_weights  # 如果无法计算，返回当前权重

    def compute_perceptual_loss(self, gen_images, target_images):
        """计算感知损失，使用VGG特征"""
        # 确保输入有效
        if torch.isnan(gen_images).any() or torch.isnan(target_images).any():
            return torch.tensor(0.0, device=gen_images.device)

        # 预处理
        gen_vgg = self.preprocess_for_vgg(gen_images)
        target_vgg = self.preprocess_for_vgg(target_images)

        # 计算中间特征层的差异
        perceptual_loss = 0.0
        feature_layers = [3, 8, 15]  # 使用VGG的多个层
        layer_weights = {3: 1.0, 8: 0.75, 15: 0.5}  # 浅层权重更高

        for idx in feature_layers:
            try:
                # 提取到当前层的特征
                layer_extractor = torch.nn.Sequential(*list(self.feature_extractor)[:idx + 1]).to(gen_images.device)
                with torch.no_grad():
                    gen_features = layer_extractor(gen_vgg)
                    target_features = layer_extractor(target_vgg)

                # 计算L1差异
                layer_loss = F.l1_loss(gen_features, target_features)

                # 添加到总感知损失
                perceptual_loss += layer_loss * layer_weights[idx]
            except Exception as e:
                print(f"Error in perceptual loss at layer {idx}: {e}")
                continue

        return perceptual_loss

    def compute_total_variation_loss(self, image):
        """
        计算 Total Variation Loss
        :param image: 输入图像 (B, C, H, W)
        :return: Total Variation Loss
        """
        tv_h = torch.pow(image[:, :, 1:, :] - image[:, :, :-1, :], 2).sum()
        tv_w = torch.pow(image[:, :, :, 1:] - image[:, :, :, :-1], 2).sum()
        return (tv_h + tv_w) / image.numel()  # 归一化

    def compute_mml_loss(self, features, margin=0.2, min_loss=1e-4, adaptive_margin=True):
        """
        Enhanced MML loss with stronger diversity promotion
        """
        # Safety checks
        if torch.isnan(features).any():
            print("Warning: Features contain NaN values")
            return torch.tensor(min_loss, device=features.device)

        # Add small noise to prevent identical features
        features = features + torch.randn_like(features) * 1e-5

        # Normalize features
        features = F.normalize(features, p=2, dim=1, eps=1e-8)

        # Compute similarity matrix
        similarity_matrix = torch.mm(features, features.t())

        # Create mask to exclude self-comparisons
        batch_size = features.size(0)
        if batch_size <= 1:
            return torch.tensor(min_loss, device=features.device)

        mask = torch.eye(batch_size, device=features.device).bool()
        similarity_matrix = similarity_matrix.masked_fill(mask, -1.0)

        # Find most similar samples
        max_similarity, _ = similarity_matrix.max(dim=1)

        # Stronger adaptive margin that increases with training progress
        if adaptive_margin and hasattr(self, 'current_epoch') and hasattr(self, 'trainer'):
            progress = min(1.0, self.current_epoch / self.trainer.max_epochs)
            # More aggressive margin increase to push for greater diversity
            adaptive_margin_value = margin + 0.3 * progress
            margin = adaptive_margin_value

        # Calculate loss with stronger penalty
        raw_loss = max_similarity - (1.0 - margin)

        # Use a more aggressive loss function for stronger gradients
        softplus_loss = F.softplus(raw_loss * 1.5)  # Multiply by 1.5 for stronger gradients

        # Log diversity statistics
        if self.global_step % 500 == 0:
            sim_min = max_similarity.min().item()
            sim_max = max_similarity.max().item()
            sim_mean = max_similarity.mean().item()
            #print( f"MML diversity stats - min: {sim_min:.4f}, max: {sim_max:.4f}, mean: {sim_mean:.4f}, margin: {margin:.4f}")

        # Add minimum loss for stable gradients
        mml_loss = softplus_loss.mean() + min_loss

        return mml_loss

    def batch_step(self, noise_pred, timesteps, noisy_images):
        batch_size = noisy_images.size(0)
        prev_samples = []
        for i in range(batch_size):
            t = timesteps[i].item()
            noise_pred_i = noise_pred[i]
            noisy_images_i = noisy_images[i]
            prev_sample = self.noise_scheduler.step(noise_pred_i, t, noisy_images_i).prev_sample
            prev_samples.append(prev_sample)
        return torch.stack(prev_samples)

    def preprocess_for_vgg(self, image):
        """
        为VGG预处理图像，增加更多的数值稳定性检查
        """
        # 打印输入图像的统计信息以进行调试
        #print(f"Image min: {image.min().item()}, max: {image.max().item()}, mean: {image.mean().item()}")

        # 检查并处理NaN和无穷大
        if torch.isnan(image).any() or torch.isinf(image).any():
            print("Warning: Input image contains NaN or Inf values")
            image = torch.where(torch.isnan(image) | torch.isinf(image), torch.zeros_like(image), image)

        # 强制范围限制
        image = torch.clamp(image, -1.0, 1.0)

        # 转换范围从[-1,1]到[0,1]
        images = (image + 1.0) / 2.0

        # 再次检查
        if torch.isnan(images).any() or torch.isinf(images).any():
            print("Warning: Normalized image contains NaN or Inf values")
            images = torch.where(torch.isnan(images) | torch.isinf(images), torch.zeros_like(images), images)

        # 最终范围检查
        images = torch.clamp(images, 0.0, 1.0)

        # 使用ImageNet归一化
        normalized = normalize(images,
                               mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        # 最终检查
        if torch.isnan(normalized).any() or torch.isinf(normalized).any():
            print("Warning: Final normalized image contains NaN or Inf values")
            normalized = torch.where(torch.isnan(normalized) | torch.isinf(normalized),
                                     torch.zeros_like(normalized), normalized)

        return normalized



    def compute_style_loss(self, gen_images, target_images):
        """
        Enhanced style loss calculation with adaptive layer weighting
        """
        # Ensure inputs are valid
        if torch.isnan(gen_images).any() or torch.isnan(target_images).any():
            return torch.tensor(0.0, device=gen_images.device)

        # Preprocess for VGG
        gen_vgg = self.preprocess_for_vgg(gen_images)
        target_vgg = self.preprocess_for_vgg(target_images)

        # Stronger emphasis on deeper layers for style transfer
        style_layers = [3, 8, 15]  # VGG16 layers

        # Adaptive layer weights based on training progress
        progress = min(1.0, self.current_epoch / max(1, self.trainer.max_epochs))

        # Early in training, focus more on shallow features (basic patterns)
        # Later in training, emphasize deeper features (complex style elements)
        if progress < 0.3:
            layer_weights = {3: 1.0, 8: 0.5, 15: 0.3}
        elif progress < 0.6:
            layer_weights = {3: 0.8, 8: 0.9, 15: 0.7}
        else:
            layer_weights = {3: 0.6, 8: 1.0, 15: 1.2}  # Deeper layers get more weight

        style_loss = 0.0
        valid_layers = 0

        for layer_idx in style_layers:
            try:
                # Extract features
                layer_extractor = torch.nn.Sequential(*list(self.feature_extractor)[:layer_idx + 1]).to(
                    gen_images.device)
                gen_features = layer_extractor(gen_vgg)
                target_features = layer_extractor(target_vgg)

                # Compute Gram matrices
                gen_gram = self.gram_matrix(gen_features)
                target_gram = self.gram_matrix(target_features)

                # Layer-specific loss with adaptive weighting
                layer_style_loss = F.mse_loss(gen_gram, target_gram) * layer_weights[layer_idx]

                style_loss += layer_style_loss
                valid_layers += 1
            except Exception as e:
                print(f"Error in style loss at layer {layer_idx}: {e}")
                continue

        return style_loss / max(valid_layers, 1)



    def compute_texture_loss(self, gen_images, target_images):
        """安全的纹理损失计算"""
        # 确保输入有效
        if torch.isnan(gen_images).any() or torch.isnan(target_images).any():
            return torch.tensor(0.0, device=gen_images.device)

        texture_loss = 0.0
        scales = [1, 2, 4]  # 多尺度

        for scale in scales:
            # 如果尺度大于1，则使用平均池化进行下采样
            if scale > 1:
                pool = torch.nn.AvgPool2d(scale)
                gen_scaled = pool(gen_images)
                target_scaled = pool(target_images)
            else:
                gen_scaled = gen_images
                target_scaled = target_images

            # 限制值域，确保数值稳定
            gen_scaled = torch.clamp(gen_scaled, 0.0, 1.0)
            target_scaled = torch.clamp(target_scaled, 0.0, 1.0)

            # 安全计算灰度图像
            gen_gray = 0.299 * gen_scaled[:, 0] + 0.587 * gen_scaled[:, 1] + 0.114 * gen_scaled[:, 2]
            target_gray = 0.299 * target_scaled[:, 0] + 0.587 * target_scaled[:, 1] + 0.114 * target_scaled[:, 2]

            # 计算水平和垂直梯度
            gen_dx = gen_gray[:, :, 1:] - gen_gray[:, :, :-1]
            gen_dy = gen_gray[:, 1:, :] - gen_gray[:, :-1, :]

            target_dx = target_gray[:, :, 1:] - target_gray[:, :, :-1]
            target_dy = target_gray[:, 1:, :] - target_gray[:, :-1, :]

            # 计算梯度差异
            dx_loss = F.mse_loss(gen_dx, target_dx)
            dy_loss = F.mse_loss(gen_dy, target_dy)

            # 使用较低的尺度权重
            scale_weight = 0.5 / scale

            # 添加到总纹理损失
            texture_loss += (dx_loss + dy_loss) * scale_weight

        return texture_loss

    def compute_color_correlation(self, images):
        """计算RGB通道间相关性，捕捉颜色风格特征"""
        # 获取各通道
        r = images[:, 0]
        g = images[:, 1]
        b = images[:, 2]

        # 计算各通道的平均值
        r_mean = r.mean(dim=[1, 2], keepdim=True)
        g_mean = g.mean(dim=[1, 2], keepdim=True)
        b_mean = b.mean(dim=[1, 2], keepdim=True)

        # 计算去均值的通道
        r_centered = r - r_mean
        g_centered = g - g_mean
        b_centered = b - b_mean

        # 计算协方差
        rg_cov = (r_centered * g_centered).mean(dim=[1, 2])
        rb_cov = (r_centered * b_centered).mean(dim=[1, 2])
        gb_cov = (g_centered * b_centered).mean(dim=[1, 2])

        # 计算方差
        r_var = (r_centered ** 2).mean(dim=[1, 2])
        g_var = (g_centered ** 2).mean(dim=[1, 2])
        b_var = (b_centered ** 2).mean(dim=[1, 2])

        # 计算相关系数
        eps = 1e-8  # 避免除零
        rg_corr = rg_cov / (torch.sqrt(r_var * g_var) + eps)
        rb_corr = rb_cov / (torch.sqrt(r_var * b_var) + eps)
        gb_corr = gb_cov / (torch.sqrt(g_var * b_var) + eps)

        # 返回相关系数向量
        corr_vector = torch.stack([rg_corr, rb_corr, gb_corr], dim=1)
        return corr_vector

    def compute_perceptual_loss(self, gen_images, target_images):
        """计算感知损失，使用VGG特征"""
        # 确保输入有效
        if torch.isnan(gen_images).any() or torch.isnan(target_images).any():
            return torch.tensor(0.0, device=gen_images.device)

        # 预处理
        gen_vgg = self.preprocess_for_vgg(gen_images)
        target_vgg = self.preprocess_for_vgg(target_images)

        # 计算中间特征层的差异
        perceptual_loss = 0.0
        feature_layers = [3, 8, 15]  # 使用VGG的多个层
        layer_weights = {3: 1.0, 8: 0.75, 15: 0.5}  # 浅层权重更高

        for idx in feature_layers:
            try:
                # 提取到当前层的特征
                layer_extractor = torch.nn.Sequential(*list(self.feature_extractor)[:idx + 1]).to(gen_images.device)
                with torch.no_grad():
                    gen_features = layer_extractor(gen_vgg)
                    target_features = layer_extractor(target_vgg)

                # 计算L1差异
                layer_loss = F.l1_loss(gen_features, target_features)

                # 添加到总感知损失
                perceptual_loss += layer_loss * layer_weights[idx]
            except Exception as e:
                print(f"Error in perceptual loss at layer {idx}: {e}")
                continue

        return perceptual_loss

    def get_parameters(self):
        if self.hparams.unet_config['freeze_unet']:
            print('freeze unet skip optim params')
            params = []
        else:
            params = list(self.model.parameters())
        if self.external_mapping is not None:
            params = params + list(self.external_mapping.parameters())
        if self.label_mapping is not None:
            params = params + list(self.label_mapping.parameters())
        return params

    

    def load_state_dict(self, state_dict: 'OrderedDict[str, Tensor]', strict: bool = True):
        result = super(Trainer, self).load_state_dict(state_dict, strict=False)
        if result.missing_keys:
            print('\n\n\n\nMissing Keys during Loading statedict')
            print(result.missing_keys)
        if result.unexpected_keys:
            print('\n\n\n\nunexpected_keys Keys during Loading statedict')
            print(result.unexpected_keys)
        return result

    @property
    def num_samples(self):
        return self.global_step * self.hparams.datamodule.keywords['total_gpu_batch_size']

    @rank_zero_only
    def on_train_start(self):
        # by default lightning executes validation step sanity checks before training starts,
        # so we need to make sure val_acc_best doesn't store accuracy from these checks
        print('copying files', self.hparams.paths.root_dir)
        if self.current_epoch == 0:
            # one time copy of project files
            os.makedirs(self.hparams.paths.output_dir, exist_ok=True)
            copy_project_files(self.hparams.paths.root_dir, self.hparams.paths.output_dir)

    @rank_zero_only
    @torch.no_grad()
    def on_train_batch_start(self, batch, batch_idx, dataloader_idx=0):
        pass

    def apply_random_color_transform(self, images):
        """
        应用随机颜色变换以增强多样性
        """
        batch_size = images.size(0)
        # 创建随机变换参数 - 每个图像独立随机
        brightness = 1.0 + torch.rand(batch_size, 1, 1, 1, device=images.device) * 0.2 - 0.1  # 亮度±10%
        contrast = 1.0 + torch.rand(batch_size, 1, 1, 1, device=images.device) * 0.2 - 0.1  # 对比度±10%

        # 应用变换
        mean = images.mean(dim=[2, 3], keepdim=True)
        transformed = (images - mean) * contrast + mean  # 对比度调整
        transformed = transformed * brightness  # 亮度调整

        # 确保值域仍在[-1, 1]范围内
        transformed = torch.clamp(transformed, -1.0, 1.0)

        return transformed

    def compute_style_consistency_loss(self, gen_images, reference_style_features=None):
        """
        计算风格一致性损失，确保生成的图像具有一致的风格特征
        """
        if reference_style_features is None:
            # 如果没有参考风格特征，使用批次内的风格互相一致性
            return self.compute_batch_style_consistency(gen_images)

        # 预处理图像
        gen_vgg = self.preprocess_for_vgg(gen_images)

        # 提取风格特征
        style_layers = [3, 8, 15]
        gen_style_features = []

        for layer_idx in style_layers:
            layer_extractor = torch.nn.Sequential(*list(self.feature_extractor)[:layer_idx + 1]).to(gen_images.device)
            with torch.no_grad():
                features = layer_extractor(gen_vgg)

            # 计算Gram矩阵
            gram = self.gram_matrix(features)
            gen_style_features.append(gram)

        # 计算与参考风格的一致性损失
        style_consistency_loss = 0.0
        for i, gram in enumerate(gen_style_features):
            style_consistency_loss += F.mse_loss(gram, reference_style_features[i])

        return style_consistency_loss / len(style_layers)

    def compute_batch_style_consistency(self, images):
        """
        计算批次内的风格一致性，促进多样性的同时保持一定的风格连贯性
        """
        # 预处理图像
        vgg_input = self.preprocess_for_vgg(images)

        # 提取风格特征
        style_layers = [3, 8, 15]
        batch_style_loss = 0.0

        for layer_idx in style_layers:
            layer_extractor = torch.nn.Sequential(*list(self.feature_extractor)[:layer_idx + 1]).to(images.device)
            with torch.no_grad():
                features = layer_extractor(vgg_input)

            # 计算每个样本的Gram矩阵
            gram_matrices = self.gram_matrix(features)

            # 计算批次内的风格相似度标准差 - 鼓励风格多样性的同时保持一定连贯性
            mean_gram = gram_matrices.mean(dim=0, keepdim=True)
            std_loss = torch.norm(gram_matrices - mean_gram) / images.size(0)

            # 添加到总损失
            batch_style_loss += std_loss

        return batch_style_loss / len(style_layers)

    def safe_limit(self, loss, max_val=10.0, name="unknown"):
        """限制损失值在安全范围内"""
        if torch.isnan(loss).any() or torch.isinf(loss).any():
            print(f"WARNING: {name} loss contains NaN or Inf, replacing with zeros")
            return torch.zeros_like(loss)

        if loss.item() > max_val:
            print(f"WARNING: {name} loss ({loss.item()}) exceeds limit, clamping to {max_val}")
            return torch.clamp(loss, 0.0, max_val)

        return loss

    def shared_step(self, batch, stage='train', optimizer_idx=0, *args, **kwargs):
        """
        共享训练、验证和测试阶段的步骤，优化以增强多样性和风格表现力
        """
        # 获取图像和准备噪声
        clean_images = batch['image']

        # 随机变换增强多样性 - 仅在训练阶段且有一定概率
        if stage == 'train' and torch.rand(1).item() < 0.3 and self.current_epoch > 2:  # 30%概率应用变换，从第3个epoch开始
            # 应用随机颜色变换以增加多样性，但保持身份信息不变
            clean_images = self.apply_random_color_transform(clean_images)

        # 生成高质量噪声
        noise = torch.randn(clean_images.shape, device=clean_images.device)

        bsz = clean_images.shape[0]

        # 根据训练阶段调整时间步采样策略
        if stage == 'train' and self.current_epoch > 5:
            # 训练后期，更倾向于采样低噪声时间步，有助于生成更高质量的细节
            weights = torch.linspace(1.0, 0.1, self.noise_scheduler.config.num_train_timesteps,
                                     device=clean_images.device)
            probs = weights / weights.sum()
            timesteps = torch.multinomial(probs, bsz, replacement=True).long()
        else:
            # 正常均匀采样
            timesteps = torch.randint(
                0, self.noise_scheduler.config.num_train_timesteps, (bsz,),
                device=clean_images.device
            ).long()

        loss_dict = {}
        total_loss = 0.0

        # 仅在主优化器步骤中执行
        if optimizer_idx == 0:
            # 添加噪声到图像
            noisy_images = self.noise_scheduler.add_noise(clean_images, noise, timesteps)

            # 获取条件编码
            encoder_hidden_states = self.get_encoder_hidden_states(batch, batch_size=None)

            # 模型前向传播
            noise_pred = self.model(noisy_images, timesteps, encoder_hidden_states=encoder_hidden_states).sample

            # 计算基础MSE损失 - 控制基本重建质量
            mse_loss = F.mse_loss(noise_pred, noise)
            loss_dict[f'{stage}/mse_loss'] = mse_loss

            # 非训练阶段提前返回
            if stage != 'train':
                total_loss = mse_loss * self.hparams.losses.mse_loss_lambda
                loss_dict[f'{stage}/total_loss'] = total_loss
                return total_loss, loss_dict

            # 处理VQ损失（如果存在）
            if encoder_hidden_states is not None and 'vqloss' in encoder_hidden_states:
                vqloss = encoder_hidden_states.pop('vqloss')
                loss_dict[f'{stage}/vq_loss'] = vqloss
            else:
                vqloss = 0.0

            # 初始化各损失项
            id_loss = torch.tensor(0.0, device=clean_images.device)
            spatial_loss = torch.tensor(0.0, device=clean_images.device)
            texture_loss = torch.tensor(0.0, device=clean_images.device)
            tv_loss = torch.tensor(0.0, device=clean_images.device)
            mml_loss = torch.tensor(0.0, device=clean_images.device)
            perceptual_loss = torch.tensor(0.0, device=clean_images.device)
            style_consistency_loss = torch.tensor(0.0, device=clean_images.device)

            # 预处理图像以供后续损失计算使用
            # 确保图像在[-1,1]范围内
            clean_norm = torch.clamp(clean_images, -1.0, 1.0)
            noisy_norm = torch.clamp(noisy_images, -1.0, 1.0)
            # 将图像转换到[0,1]范围，用于VGG特征提取
            clean_norm_01 = (clean_norm + 1.0) / 2.0
            noisy_norm_01 = (noisy_norm + 1.0) / 2.0

            # 计算ID损失和空间损失 - 确保保持身份特征
            if self.hparams.losses.identity_consistency_loss_lambda > 0 or \
                    getattr(self.hparams.losses, 'spatial_consistency_loss_lambda', 0) > 0:
                try:
                    id_loss, spatial_loss = calc_identity_consistency_loss(eps=noise_pred, timesteps=timesteps,
                                                                           noisy_images=noisy_images, batch=batch,
                                                                           pl_module=self)
                    # 安全检查ID损失
                    if id_loss is None or torch.isnan(id_loss) or torch.isinf(id_loss):
                        id_loss = torch.tensor(0.0, device=clean_images.device)
                    else:
                        # 限制ID损失值范围，避免异常值
                        id_loss = torch.clamp(id_loss, 0.0, 5.0)

                    # 安全检查空间损失
                    if spatial_loss is None or torch.isnan(spatial_loss) or torch.isinf(spatial_loss):
                        spatial_loss = torch.tensor(0.0, device=clean_images.device)
                    else:
                        # 限制空间损失值范围
                        spatial_loss = torch.clamp(spatial_loss, 0.0, 5.0)

                    loss_dict[f'{stage}/id_loss'] = id_loss
                    loss_dict[f'{stage}/spatial_loss'] = spatial_loss
                except Exception as e:
                    print(f"Error in identity consistency loss calculation: {e}")
                    id_loss = torch.tensor(0.0, device=clean_images.device)
                    spatial_loss = torch.tensor(0.0, device=clean_images.device)
                    loss_dict[f'{stage}/id_loss'] = id_loss
                    loss_dict[f'{stage}/spatial_loss'] = spatial_loss

            # 计算纹理损失 - 增强风格表现力
            if self.hparams.losses.style_loss_lambda > 0:
                try:
                    # 计算纹理损失
                    texture_loss = self.compute_texture_loss(noisy_norm_01, clean_norm_01)
                    # 安全限制纹理损失
                    texture_loss = torch.clamp(texture_loss, 0.0, 10.0)
                    loss_dict[f'{stage}/style_loss'] = texture_loss
                except Exception as e:
                    print(f"Error in texture loss calculation: {e}")
                    texture_loss = torch.tensor(0.0, device=clean_images.device)
                    loss_dict[f'{stage}/style_loss'] = texture_loss

            # 计算总变分损失 - 控制图像平滑度
            if self.hparams.losses.total_variation_loss_lambda > 0:
                try:
                    tv_loss = self.compute_total_variation_loss(noisy_images)
                    # 安全限制总变分损失
                    tv_loss = torch.clamp(tv_loss, 0.0, 10.0)
                    loss_dict[f'{stage}/tv_loss'] = tv_loss
                except Exception as e:
                    print(f"Error in total variation loss calculation: {e}")
                    tv_loss = torch.tensor(0.0, device=clean_images.device)
                    loss_dict[f'{stage}/tv_loss'] = tv_loss

            # 计算MML损失 - 促进生成多样性
            if self.hparams.losses.mml_loss_lambda > 0:
                try:
                    # 直接从噪声预测中获取特征
                    with torch.no_grad():
                        outputs = self.recognition_model(noisy_images)
                        noisy_features = outputs[0]

                    # 使用自适应边界值计算MML损失
                    progress = min(1.0, self.current_epoch / max(1, self.trainer.max_epochs))
                    adaptive_margin = 0.3 + 0.2 * progress  # 随训练进度增加边界，增强多样性

                    mml_loss = self.compute_mml_loss(noisy_features, margin=adaptive_margin)
                    # 安全限制MML损失
                    mml_loss = torch.clamp(mml_loss, 0.0, 3.0)
                    loss_dict[f'{stage}/mml_loss'] = mml_loss
                except Exception as e:
                    print(f"Error in MML loss calculation: {e}")
                    mml_loss = torch.tensor(0.0, device=clean_images.device)
                    loss_dict[f'{stage}/mml_loss'] = mml_loss

            # 计算感知损失 - 保持高级语义特征
            if hasattr(self.hparams.losses,
                       'perceptual_loss_lambda') and self.hparams.losses.perceptual_loss_lambda > 0:
                try:
                    # 计算感知损失
                    perceptual_loss = self.compute_perceptual_loss(noisy_norm_01, clean_norm_01)
                    # 安全限制感知损失
                    perceptual_loss = torch.clamp(perceptual_loss, 0.0, 5.0)
                    loss_dict[f'{stage}/perceptual_loss'] = perceptual_loss
                except Exception as e:
                    print(f"Error in perceptual loss calculation: {e}")
                    perceptual_loss = torch.tensor(0.0, device=clean_images.device)
                    loss_dict[f'{stage}/perceptual_loss'] = perceptual_loss

            # 计算风格一致性损失 - 增强风格表现力，提高多样性
            # In shared_step method, change this section:
            if hasattr(self.hparams.losses, 'style_consistency_lambda') and \
                    self.hparams.losses.style_consistency_lambda > 0 and stage == 'train':
                # Activate style consistency from the beginning, not just epoch 2
                try:
                    # Calculate style consistency loss with enhanced weighting
                    style_consistency_loss = self.compute_style_consistency_loss(noisy_norm_01)
                    # Safely limit style consistency loss
                    style_consistency_loss = torch.clamp(style_consistency_loss, 0.0, 2.0)
                    loss_dict[f'{stage}/style_consistency_loss'] = style_consistency_loss
                except Exception as e:
                    print(f"Error in style consistency loss calculation: {e}")
                    style_consistency_loss = torch.tensor(0.0, device=clean_images.device)
                    loss_dict[f'{stage}/style_consistency_loss'] = style_consistency_loss

            # 获取动态权重 - 根据训练阶段自动调整各损失的权重
            weights = self.get_dynamic_weights()

            # 应用动态权重
            mse_term = mse_loss * weights['mse']
            id_term = id_loss * weights['id']
            spatial_term = spatial_loss * getattr(self.hparams.losses, 'spatial_consistency_loss_lambda', 0.0)
            texture_term = texture_loss * weights['texture']
            tv_term = tv_loss * weights['tv']
            mml_term = mml_loss * weights['mml']
            perceptual_term = perceptual_loss * weights.get('perceptual',
                                                            getattr(self.hparams.losses, 'perceptual_loss_lambda',
                                                                    0.05))
            style_consistency_term = style_consistency_loss * weights.get('style_consistency',
                                                                          getattr(self.hparams.losses,
                                                                                  'style_consistency_lambda', 0.05))

            # 安全限制各加权损失，防止异常值
            max_weighted_loss = 20.0  # 单项加权损失的最大允许值
            mse_term = torch.clamp(mse_term, 0.0, max_weighted_loss)
            id_term = torch.clamp(id_term, 0.0, max_weighted_loss)
            texture_term = torch.clamp(texture_term, 0.0, max_weighted_loss)
            tv_term = torch.clamp(tv_term, 0.0, max_weighted_loss)
            mml_term = torch.clamp(mml_term, 0.0, max_weighted_loss)
            perceptual_term = torch.clamp(perceptual_term, 0.0, max_weighted_loss)
            style_consistency_term = torch.clamp(style_consistency_term, 0.0, max_weighted_loss)

            # 计算总损失
            total_loss = mse_term + id_term + spatial_term + texture_term + tv_term + mml_term + perceptual_term + vqloss + style_consistency_term

            # 添加总损失的安全检查
            if torch.isnan(total_loss) or torch.isinf(total_loss) or total_loss > 100.0:
                print(f"WARNING: Total loss ({total_loss.item():.4f}) is abnormal, resetting to safe value")
                # 重置为合理的基础损失，确保继续训练
                total_loss = mse_loss * 5.0 + id_loss * 5.0 + texture_loss * 3.0 + perceptual_loss * 2.0

            # 记录各损失项的贡献比例
            if self.global_step % 100 == 0:  # 每100步记录一次
                total_value = total_loss.item()
                if total_value > 0:  # 避免除零
                    loss_contrib = {
                        f'{stage}/mse_contrib': (mse_term / total_loss).item(),
                        f'{stage}/id_contrib': (id_term / total_loss).item(),
                        f'{stage}/texture_contrib': (texture_term / total_loss).item(),
                        f'{stage}/tv_contrib': (tv_term / total_loss).item(),
                        f'{stage}/mml_contrib': (mml_term / total_loss).item()
                    }

                    if perceptual_term > 0:
                        loss_contrib[f'{stage}/perceptual_contrib'] = (perceptual_term / total_loss).item()

                    if style_consistency_term > 0:
                        loss_contrib[f'{stage}/style_consistency_contrib'] = (
                                    style_consistency_term / total_loss).item()

                    # 记录到日志
                    loss_dict.update(loss_contrib)

                    # 打印当前损失分布
                    contrib_str = ", ".join([f"{k.split('/')[-1]}: {v:.3f}" for k, v in loss_contrib.items()])
                    print(f"Loss contributions: {contrib_str}")

            # 打印加权损失值
            print(
                f"Weighted losses: MSE={mse_term.item():.4f}, ID={id_term.item():.4f}, "
                f"Texture={texture_term.item():.4f}, TV={tv_term.item():.4f}, "
                f"MML={mml_term.item():.4f}, Perceptual={perceptual_term.item():.4f}, "
                f"Style_Consistency={style_consistency_term.item():.4f}"
            )

            # 记录最终的总损失
            loss_dict[f'{stage}/total_loss'] = total_loss

        return total_loss, loss_dict





    def get_encoder_hidden_states(self, batch, batch_size=None):
        encoder_hidden_states = make_condition(pl_module=self,
                                               condition_type=self.hparams.unet_config.params['condition_type'],
                                               condition_source=self.hparams.unet_config.params['condition_source'],
                                               batch=batch
                                               )
        if batch_size is not None and encoder_hidden_states is not None:
            for key, val in encoder_hidden_states.items():
                if val is not None:
                    encoder_hidden_states[key] = val[:batch_size]

        return encoder_hidden_states

    def forward(self, x, c, *args, **kwargs):
        raise ValueError('should not be here. Not Implemented')

    def training_step(self, batch, batch_idx, optimizer_idx=0):
        # import cv2
        # from src.general_utils.img_utils import tensor_to_numpy
        # cv2.imwrite('/mckim/temp/temp3.png',tensor_to_numpy(batch['image'].cpu()[10])) # this is in rgb. so wrong color saved

        loss, loss_dict = self.shared_step(batch, stage='train', optimizer_idx=optimizer_idx)
        if self.hparams.use_ema:
            if self.ema_model.averaged_model.device != self.device:
                self.ema_model.averaged_model.to(self.device)
            self.ema_model.step(self.model)
            self.log("ema_decay", self.ema_model.decay, prog_bar=True, logger=True, on_step=True, on_epoch=False)

        # self.log_dict(loss_dict, prog_bar=True, logger=True, on_step=True, on_epoch=True)
        self.log_dict(loss_dict, prog_bar=True)

        return loss

    @torch.no_grad()
    def validation_step(self, batch, batch_idx, stage='val'):
        _, loss_dict = self.shared_step(batch, stage=stage)
        self.valid_loss_metric.update(loss_dict[f'{stage}/mse_loss'])

    def validation_epoch_end(self, outputs, stage='val', *args, **kwargs):
        self.log('num_samples', self.num_samples)
        self.log('epoch', self.current_epoch)
        self.log('global_step', self.global_step)
        self.log(f'{stage}/mse_loss', self.valid_loss_metric.compute())
        self.valid_loss_metric.reset()

    def on_train_batch_end(self, *args, **kwargs):
        pass

    def test_step(self, batch: Any, batch_idx: int):
        return self.validation_step(batch, batch_idx, stage='test')

    def test_epoch_end(self, outputs: List[Any]):
        return self.validation_epoch_end(outputs, stage='test')

    @property
    def x_T_size(self):
        in_channels = self.hparams.unet_config.params.in_channels
        encoded_size = self.hparams.unet_config.params.image_size
        x_T_size = [in_channels, encoded_size, encoded_size]
        return x_T_size

        # ───────────────────────────────────────────────────────
        # Optimizer: AdamW + 5 % 线性 warm-up + 余弦退火到 0
        # ───────────────────────────────────────────────────────
        # ─────────────────────────────────────────────────────────────
        # 1) Optimizer + 5 % warm-up + 余弦退火
        # ─────────────────────────────────────────────────────────────
    def configure_optimizers(self):
        opt = self.hparams.optimizer.optimizer_model(params=self.get_parameters())

        total_steps = getattr(self.trainer, "estimated_stepping_batches", 100_000)
        warmup_steps = max(1, int(0.05 * total_steps))

        def lr_lambda(step: int):
            if step < warmup_steps:  # 线性 warm-up
                return step / warmup_steps
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * progress))  # 余弦退火

        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

        return {
            "optimizer": opt,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
                "name": "cosine_warmup",
            },
        }

    # ─────────────────────────────────────────────────────────────
    # 2) 让 Lightning 1.7 正确 step LambdaLR
    # ─────────────────────────────────────────────────────────────
    def lr_scheduler_step(self, scheduler, optimizer_idx, metric=None):
        """Lightning 1.x: (scheduler, optimizer_idx, metric)"""
        if isinstance(scheduler, torch.optim.lr_scheduler.LambdaLR):
            scheduler.step()
        else:
            super().lr_scheduler_step(scheduler, optimizer_idx, metric)

    # ─────────────────────────────────────────────────────────────
    # 3) Gradient clipping —— Lightning 1.7 调用签名
    #    (optimizer, optimizer_idx, grad_clip_val, grad_clip_algorithm)
    # ─────────────────────────────────────────────────────────────
    def configure_gradient_clipping(
            self,
            optimizer,
            optimizer_idx,
            gradient_clip_val: float,
            gradient_clip_algorithm: str = "norm",
    ):
        if gradient_clip_val is None:
            return
        if gradient_clip_algorithm == "norm":
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=float(grad_clip_val), norm_type=2)
        else:  # "value"
            torch.nn.utils.clip_grad_value_(self.parameters(), clip_value=float(grad_clip_val))

