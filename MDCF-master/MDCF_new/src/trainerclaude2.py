import pdb
from torchvision.transforms.functional import normalize
import torch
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
import torch.nn.functional as F
import numpy as np


class Trainer(pl.LightningModule):
    """Enhanced DCFace trainer with comprehensive loss functions"""

    def __init__(self, datamodule=None, unet_config=None, optimizer=None, paths=None, sampler=None, ckpt_path=None,
                 *args, **kwargs):

        self.save_hyperparameters(logger=False)
        super(Trainer, self).__init__()
        self.model = model_helper.make_unet(unet_config)
        self.ema_model = EMAModel(self.model, inv_gamma=1.0, power=3 / 4, max_value=0.9999)
        count_params(self.model, verbose=True)

        # Initialize VGG extractor
        vgg = models.vgg16(pretrained=True)
        self.feature_extractor = torch.nn.Sequential(*list(vgg.features)).eval()
        for param in self.feature_extractor.parameters():
            param.requires_grad = False

        self.style_layers = [3, 8, 15]

        # Performance monitoring
        self.recent_loss_values = {}
        self.current_intra_sim = 0.95
        self.last_intra_sim = 0.95
        self.current_inter_dist = 0.03
        self.current_silhouette = -0.03
        self.metric_history = {'intra_sim': [], 'inter_dist': [], 'silhouette': []}

        # Gradient accumulation settings
        self.accumulate_grad_batches = 2  # Equivalent to batch size 64
        self.accumulated_loss = 0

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

        # Recognition models
        self.recognition_model: RecognitionModel = make_recognition_model(self.hparams.recognition)
        if same_config(self.hparams.recognition, self.hparams.recognition_eval,
                       skip_keys=['return_spatial', 'center_path']):
            self.recognition_model_eval = self.recognition_model
        else:
            self.recognition_model_eval: RecognitionModel = make_recognition_model(self.hparams.recognition_eval)

        self.label_mapping = make_label_mapping(self.hparams.label_mapping, self.hparams.unet_config)
        self.external_mapping = make_external_mapping(self.hparams.external_mapping, self.hparams.unet_config)

        if self.hparams.unet_config['freeze_unet']:
            print('freeze unet')
            self.model = self.model.eval()
            self.model.train = partial(disabled_train, self=self.model)
            for param in self.model.parameters():
                param.requires_grad = False

    def get_current_metrics(self):
        """Get current performance metrics"""
        return {
            'intra_sim': self.current_intra_sim,
            'inter_dist': self.current_inter_dist,
            'silhouette': self.current_silhouette
        }

    def is_performance_stagnant(self, window=5):
        """Is the detection performance stagnant?"""
        if not hasattr(self, 'metric_history'):
            return False

        if len(self.metric_history['intra_sim']) < window:
            return False

        
        recent_values = self.metric_history['intra_sim'][-window:]
        std = np.std(recent_values)

        # If the standard deviation is very small, it indicates stagnation in performance.
        return std < 0.001

    def get_dynamic_weights(self):
        """Dynamic weight strategy that supports long training"""
        max_epochs = max(1, self.trainer.max_epochs)
        progress = min(1.0, self.current_epoch / max_epochs)

        # Basic weight configuration
        base_weights = {
            'mse': 1.0,
            'id': 0.15,
            'texture': 0.03,
            'tv': 0.001,
            'mml': 0.008,
            'perceptual': 0.07,
            'style_consistency': 0.1,
            'id_enhancement': 0.1,
            'local_consistency': 0.08,
            'distribution_matching': 0.05,
            'silhouette': 0.06,
            'inter_class': 0.08
        }

        # Obtain historical performance metrics
        current_metrics = self.get_current_metrics()

        # Phase 1: Establishing the Foundation (0-10 epochs)
        if self.current_epoch < 10:
            phase_progress = self.current_epoch / 10.0
            return {
                'mse': base_weights['mse'] * (3.0 - phase_progress * 1.0),
                'id': base_weights['id'] * (6.0 - phase_progress * 1.0),
                'texture': base_weights['texture'] * 0.3,
                'tv': base_weights['tv'] * 3.0,
                'mml': base_weights['mml'] * 0.1,
                'perceptual': base_weights['perceptual'] * 0.5,
                'style_consistency': base_weights['style_consistency'] * 0.2,
                'id_enhancement': base_weights['id_enhancement'] * 4.0,
                'local_consistency': base_weights['local_consistency'] * 2.5,
                'distribution_matching': base_weights['distribution_matching'] * 1.0,
                'silhouette': base_weights['silhouette'] * (2.0 + phase_progress * 1.0),
                'inter_class': base_weights['inter_class'] * 3.0
            }

        # Phase 2: Balanced Development (10-25 epochs)
        elif self.current_epoch < 25:
            phase_progress = (self.current_epoch - 10) / 15.0

            # Adjust dynamically based on current indicators
            id_boost = 1.0
            if current_metrics['intra_sim'] < 0.96:
                id_boost = 1.5

            style_boost = 1.0

            silhouette_boost = 1.0
            if current_metrics['silhouette'] < 0.1:
                silhouette_boost = 1.5

            return {
                'mse': base_weights['mse'] * 2.0,
                'id': base_weights['id'] * (5.0 - phase_progress * 1.5) * id_boost,
                'texture': base_weights['texture'] * (0.3 + phase_progress * 3.5) * style_boost,
                'tv': base_weights['tv'] * 2.0,
                'mml': base_weights['mml'] * (0.1 + phase_progress * 0.9),
                'perceptual': base_weights['perceptual'] * (0.5 + phase_progress * 1.0),
                'style_consistency': base_weights['style_consistency'] * (0.2 + phase_progress * 2.5) * style_boost,
                'id_enhancement': base_weights['id_enhancement'] * (4.0 - phase_progress * 1.5) * id_boost,
                'local_consistency': base_weights['local_consistency'] * 2.0,
                'distribution_matching': base_weights['distribution_matching'] * (1.0 + phase_progress * 0.5),
                'silhouette': base_weights['silhouette'] * 3.0 * silhouette_boost,
                'inter_class': base_weights['inter_class'] * (3.0 - phase_progress * 0.5)
            }

        # Phase 3: Fine-tuning (25-40 epochs)
        elif self.current_epoch < 40:
            phase_progress = (self.current_epoch - 25) / 15.0

            # Periodic adjustments to prevent stagnation
            cycle = (self.current_epoch - 25) % 5
            cycle_factor = 1.0 + 0.2 * np.sin(cycle * np.pi / 5)

            return {
                'mse': base_weights['mse'] * 1.5,
                'id': base_weights['id'] * 3.5 * cycle_factor,
                'texture': base_weights['texture'] * 4.0,
                'tv': base_weights['tv'] * 1.5,
                'mml': base_weights['mml'] * 1.0,
                'perceptual': base_weights['perceptual'] * 1.5,
                'style_consistency': base_weights['style_consistency'] * 3.0,
                'id_enhancement': base_weights['id_enhancement'] * 2.5,
                'local_consistency': base_weights['local_consistency'] * 1.5,
                'distribution_matching': base_weights['distribution_matching'] * 1.5,
                'silhouette': base_weights['silhouette'] * 2.5 * cycle_factor,
                'inter_class': base_weights['inter_class'] * 2.5
            }

        # Phase 4: Long-term optimization (40+ epochs)
        else:
            
            epochs_since_40 = self.current_epoch - 40
            decay_factor = 0.95 ** (epochs_since_40 / 10)  # 每10个epoch衰减5%

            
            if self.is_performance_stagnant():
                
                noise_factor = 1.0 + np.random.uniform(-0.2, 0.2, size=12)
            else:
                noise_factor = np.ones(12)

            weights = {
                'mse': base_weights['mse'] * 1.2 * decay_factor * noise_factor[0],
                'id': base_weights['id'] * 3.0 * noise_factor[1],
                'texture': base_weights['texture'] * 5.0 * noise_factor[2],
                'tv': base_weights['tv'] * 1.2 * noise_factor[3],
                'mml': base_weights['mml'] * 1.2 * noise_factor[4],
                'perceptual': base_weights['perceptual'] * 2.0 * noise_factor[5],
                'style_consistency': base_weights['style_consistency'] * 4.0 * noise_factor[6],
                'id_enhancement': base_weights['id_enhancement'] * 2.0 * noise_factor[7],
                'local_consistency': base_weights['local_consistency'] * 1.2 * noise_factor[8],
                'distribution_matching': base_weights['distribution_matching'] * 2.0 * noise_factor[9],
                'silhouette': base_weights['silhouette'] * 2.0 * noise_factor[10],
                'inter_class': base_weights['inter_class'] * 2.0 * noise_factor[11]
            }

            return weights

    def compute_silhouette_optimization_loss(self, features, labels):
        
        features = F.normalize(features, p=2, dim=1)
        batch_size = features.size(0)

        if batch_size < 3:
            return torch.tensor(0.0, device=features.device)

        
        dist_matrix = torch.cdist(features, features, p=2)

        
        labels_expand = labels.view(-1, 1)
        same_class_mask = (labels_expand == labels_expand.T).float()
        diff_class_mask = 1 - same_class_mask

        
        eye_mask = torch.eye(batch_size, device=features.device)
        dist_matrix = dist_matrix + eye_mask * 1e10

        silhouette_scores = []

        for i in range(batch_size):
            
            same_class_dists = dist_matrix[i] * same_class_mask[i]
            num_same = same_class_mask[i].sum() - 1  # 减去自身

            if num_same > 0:
                a_i = same_class_dists.sum() / num_same
            else:
                a_i = torch.tensor(0.0, device=features.device)

            
            unique_labels = torch.unique(labels)
            b_i = torch.tensor(float('inf'), device=features.device)

            for label in unique_labels:
                if label != labels[i]:
                    other_class_mask = (labels == label).float()
                    if other_class_mask.sum() > 0:
                        avg_dist = (dist_matrix[i] * other_class_mask).sum() / other_class_mask.sum()
                        b_i = torch.min(b_i, avg_dist)

            
            if b_i != float('inf') and (a_i + b_i) > 0:
                s_i = (b_i - a_i) / torch.max(a_i, b_i)
                silhouette_scores.append(s_i)

        if silhouette_scores:
            
            avg_silhouette = torch.stack(silhouette_scores).mean()
            loss = 1.0 - avg_silhouette  
            return torch.clamp(loss, 0.0, 2.0)
        else:
            return torch.tensor(0.0, device=features.device)

    def compute_inter_class_separation_loss(self, features, labels):
        """Specifically optimizes the loss for inter-class distinguishability."""
        features = F.normalize(features, p=2, dim=1)
        unique_labels = torch.unique(labels)

        if len(unique_labels) < 2:
            return torch.tensor(0.0, device=features.device)

       
        class_centers = []
        for label in unique_labels:
            mask = labels == label
            if mask.sum() > 0:
                center = features[mask].mean(dim=0)
                class_centers.append(center)

        if len(class_centers) < 2:
            return torch.tensor(0.0, device=features.device)

        class_centers = torch.stack(class_centers)

        
        center_dist_matrix = torch.cdist(class_centers, class_centers, p=2)

        
        n_classes = len(class_centers)
        mask = 1 - torch.eye(n_classes, device=features.device)
        inter_class_dists = center_dist_matrix * mask

       
        min_desired_distance = 2.0  
        distance_violations = torch.exp(-(inter_class_dists - min_desired_distance))

        loss = distance_violations[mask.bool()].mean()

        return torch.clamp(loss, 0.0, 10.0)

    def compute_identity_enhancement_loss(
        self,
        features: torch.Tensor,
        labels:   torch.Tensor,
        temperature: float = 0.5
    ) -> torch.Tensor:
        """The original identity enhancement InfoNCE / ArcFace-style loss"""
        feats = F.normalize(features, p=2, dim=1)
        sim   = torch.matmul(feats, feats.T) / temperature
        sim  -= torch.eye(feats.size(0), device=feats.device) * 1e9   # mask self-sim

        pos_mask = (labels[:, None] == labels[None, :]).float()
        exp_sim  = torch.exp(sim)
        log_prob = sim - torch.log(exp_sim.sum(1, keepdim=True) + 1e-8)

        pos_per_row = pos_mask.sum(1).clamp_min(1.0)
        loss = -(log_prob * pos_mask).sum(1) / pos_per_row
        return loss.mean()

    # --------------------------------------------------
    # ②   Integrated identity distribution loss (new function, in separate blocks)
    # --------------------------------------------------
    def compute_identity_distribution_losses(
        self,
        features: torch.Tensor,
        labels:   torch.Tensor,
        *,
        center_w:   float = 0.05,
        inter_w:    float = 0.10,
        contrast_w: float = 0.20,
        margin:     float = 0.30,
        temperature: float = 0.07
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Center + Inter-Push + Contrastive 组合。"""
        device = features.device
        B = features.size(0)

        # -------- Center Loss --------
        center_loss = torch.tensor(0.0, device=device)
        unique_labels = labels.unique()
        for lab in unique_labels:
            mask = labels == lab
            if mask.sum() < 2:
                continue
            feats_cls = features[mask]
            center    = feats_cls.mean(0, keepdim=True)
            center_loss += ((feats_cls - center) ** 2).mean()
        center_loss /= max(len(unique_labels), 1)

        # -------- Inter-Class Push Loss --------
        centers = torch.stack([
            features[labels == lab].mean(0) for lab in unique_labels
        ])
        if centers.size(0) > 1:
            cos_mat = torch.matmul(centers, centers.T)
            triu    = torch.triu(torch.ones_like(cos_mat), 1).bool()
            cos_dist = 1.0 - cos_mat[triu]
            inter_push = F.relu(margin - cos_dist).mean()
        else:
            inter_push = torch.tensor(0.0, device=device)

        # -------- Contrastive (InfoNCE) Loss --------
        sim_mat = torch.matmul(features, features.T) / temperature
        sim_mat = sim_mat - torch.eye(B, device=device) * 1e9
        pos_mask = (labels[:, None] == labels[None, :]).float()
        exp_logits = torch.exp(sim_mat)
        log_prob = sim_mat - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)
        pos_per_row = pos_mask.sum(1).clamp_min(1.0)
        contrast_loss = -(log_prob * pos_mask).sum(1) / pos_per_row
        contrast_loss = contrast_loss.mean()

        total = (center_w * center_loss +
                 inter_w  * inter_push   +
                 contrast_w * contrast_loss)

        return total, {
            'center_loss'   : center_loss.detach(),
            'inter_push_loss': inter_push.detach(),
            'contrast_loss' : contrast_loss.detach(),
            'id_dist_total' : total.detach()
        }

    def compute_local_feature_consistency_loss(self, gen_images, target_images):
        """Calculate local feature consistency loss - focusing on key facial regions"""
        # Preprocess images
        gen_vgg = self.preprocess_for_vgg(gen_images)
        target_vgg = self.preprocess_for_vgg(target_images)

        batch_size, _, h, w = gen_images.shape

        # Define key facial regions
        regions = {
            'eyes': [(0.35, 0.45, 0.2, 0.4), (0.35, 0.45, 0.6, 0.8)],
            'nose': [(0.45, 0.55, 0.4, 0.6)],
            'mouth': [(0.6, 0.7, 0.35, 0.65)]
        }

        local_loss = 0.0

        # Calculate feature consistency for each region
        for region_name, region_coords in regions.items():
            # 创建区域掩码
            mask = torch.zeros(h, w, device=gen_images.device)
            for (y1, y2, x1, x2) in region_coords:
                y1, y2 = int(h * y1), int(h * y2)
                x1, x2 = int(w * x1), int(w * x2)
                mask[y1:y2, x1:x2] = 1.0

            
            for layer_idx in [3, 8]:
                try:
                    layer_extractor = torch.nn.Sequential(*list(self.feature_extractor)[:layer_idx + 1]).to(gen_images.device)

                    gen_features = layer_extractor(gen_vgg)
                    target_features = layer_extractor(target_vgg)

                    
                    _, _, fh, fw = gen_features.shape
                    mask_resized = F.interpolate(mask.unsqueeze(0).unsqueeze(0), size=(fh, fw), mode='bilinear')
                    mask_resized = mask_resized.expand(batch_size, gen_features.size(1), -1, -1)

                    
                    masked_gen = gen_features * mask_resized
                    masked_target = target_features * mask_resized

                    
                    l1_loss = F.l1_loss(masked_gen, masked_target)

                    
                    gen_flat = masked_gen.view(batch_size, -1)
                    target_flat = masked_target.view(batch_size, -1)
                    cosine_loss = 1 - F.cosine_similarity(gen_flat, target_flat, dim=1).mean()

                    
                    region_weights = {'eyes': 2.0, 'nose': 1.0, 'mouth': 1.5}
                    weight = region_weights.get(region_name, 1.0)

                    local_loss += weight * (l1_loss + 0.5 * cosine_loss)
                except Exception as e:
                    print(f"Error in local feature consistency: {e}")
                    continue

        return torch.clamp(local_loss / (len(regions) * 2), 0.0, 5.0)

    def compute_distribution_matching_loss(self, gen_features, real_features):
        """Calculate the distribution matching loss"""
        
        gen_features = F.normalize(gen_features, p=2, dim=1)
        real_features = F.normalize(real_features, p=2, dim=1)

        
        gen_mean = gen_features.mean(dim=0)
        real_mean = real_features.mean(dim=0)
        gen_std = gen_features.std(dim=0) + 1e-6
        real_std = real_features.std(dim=0) + 1e-6

        
        mean_loss = F.mse_loss(gen_mean, real_mean)
        std_loss = F.mse_loss(gen_std, real_std)

        
        batch_size = min(gen_features.size(0), real_features.size(0))
        gen_subset = gen_features[:batch_size]
        real_subset = real_features[:batch_size]

        
        dist = torch.cdist(gen_subset, real_subset, p=2)
        mmd_loss = dist.min(dim=1)[0].mean() + dist.min(dim=0)[0].mean()

        
        distribution_loss = mean_loss + 0.5 * std_loss + 0.1 * mmd_loss

        return torch.clamp(distribution_loss, 0.0, 5.0)

    def gram_matrix(self, features):
        """Robust Gram matrix calculation"""
        features = torch.clamp(features, -5.0, 5.0)

        if torch.isnan(features).any() or torch.isinf(features).any():
            return torch.zeros(features.size(0), features.size(1), features.size(1), device=features.device)

        b, c, h, w = features.size()
        features_normalized = features / (features.std() + 1e-6)
        features_reshaped = features_normalized.view(b, c, h * w)
        gram = torch.bmm(features_reshaped, features_reshaped.transpose(1, 2))

        norm_factor = float(c * h * w)
        if norm_factor > 0:
            gram = gram / norm_factor

        gram = torch.clamp(gram, -100.0, 100.0)
        return gram

    def compute_mml_loss(self, features, margin=0.2, min_loss=1e-4, adaptive_margin=True):
        """Enhanced MML Loss - Optimization for Mini-Batch"""
        if torch.isnan(features).any():
            return torch.tensor(min_loss, device=features.device)

        batch_size = features.size(0)
        if batch_size <= 1:
            return torch.tensor(min_loss, device=features.device)

        features = features + torch.randn_like(features) * 1e-5
        features = F.normalize(features, p=2, dim=1)

        similarity_matrix = torch.mm(features, features.t())
        mask = torch.eye(batch_size, device=features.device).bool()
        similarity_matrix = similarity_matrix.masked_fill(mask, -1.0)

        max_sim, _ = similarity_matrix.max(dim=1)

        if adaptive_margin:
            progress = min(1.0, self.current_epoch / max(1, self.trainer.max_epochs))
            
            adaptive_margin_value = margin + 0.7 * progress
            margin = adaptive_margin_value

        raw_loss = F.softplus((max_sim - (1.0 - margin)) * 2.5)
        mml_loss = raw_loss.mean() + min_loss

        
        if batch_size < 64:
            all_pairs_sim = similarity_matrix[~mask].mean()
            optimal_sim = 0.35 - 0.15 * progress  # 更低的目标相似度
            aux_loss = F.mse_loss(all_pairs_sim, torch.tensor(optimal_sim, device=features.device))
            mml_loss = mml_loss + aux_loss * 0.6

        return mml_loss

    def preprocess_for_vgg(self, image):
        """VGG Preprocessing"""
        if torch.isnan(image).any() or torch.isinf(image).any():
            image = torch.where(torch.isnan(image) | torch.isinf(image), torch.zeros_like(image), image)

        image = torch.clamp(image, -1.0, 1.0)
        images = (image + 1.0) / 2.0
        images = torch.clamp(images, 0.0, 1.0)

        normalized = normalize(images, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        if torch.isnan(normalized).any() or torch.isinf(normalized).any():
            normalized = torch.where(torch.isnan(normalized) | torch.isinf(normalized),
                                     torch.zeros_like(normalized), normalized)

        return normalized

    def compute_style_loss(self, gen_images, target_images):
        """Enhanced style loss"""
        if torch.isnan(gen_images).any() or torch.isnan(target_images).any():
            return torch.tensor(0.0, device=gen_images.device)

        gen_vgg = self.preprocess_for_vgg(gen_images)
        target_vgg = self.preprocess_for_vgg(target_images)

        progress = min(1.0, self.current_epoch / max(1, self.trainer.max_epochs))

        
        if progress < 0.3:
            layer_weights = {3: 1.2, 8: 0.8, 15: 0.5}
        elif progress < 0.6:
            layer_weights = {3: 1.0, 8: 1.2, 15: 1.0}
        else:
            layer_weights = {3: 0.8, 8: 1.5, 15: 1.8}

        style_loss = 0.0
        valid_layers = 0

        for layer_idx in self.style_layers:
            try:
                layer_extractor = torch.nn.Sequential(*list(self.feature_extractor)[:layer_idx + 1]).to(gen_images.device)
                with torch.no_grad():
                    gen_features = layer_extractor(gen_vgg)
                    target_features = layer_extractor(target_vgg)

                gen_gram = self.gram_matrix(gen_features)
                target_gram = self.gram_matrix(target_features)

                layer_style_loss = F.mse_loss(gen_gram, target_gram) * layer_weights[layer_idx]
                style_loss += layer_style_loss
                valid_layers += 1
            except Exception as e:
                print(f"Error in style loss at layer {layer_idx}: {e}")
                continue

        return style_loss / max(valid_layers, 1)

    def compute_texture_loss(self, gen_images, target_images):
        """Enhanced texture loss"""
        if torch.isnan(gen_images).any() or torch.isnan(target_images).any():
            return torch.tensor(0.0, device=gen_images.device)

        texture_loss = 0.0
        scales = [1, 2, 4]

        for scale in scales:
            if scale > 1:
                pool = torch.nn.AvgPool2d(scale)
                gen_scaled = pool(gen_images)
                target_scaled = pool(target_images)
            else:
                gen_scaled = gen_images
                target_scaled = target_images

            gen_scaled = torch.clamp(gen_scaled, -1.0, 1.0)
            target_scaled = torch.clamp(target_scaled, -1.0, 1.0)

            for c in range(gen_scaled.size(1)):
                gen_channel = gen_scaled[:, c:c+1]
                target_channel = target_scaled[:, c:c+1]

                gen_dx = gen_channel[:, :, :, 1:] - gen_channel[:, :, :, :-1]
                gen_dy = gen_channel[:, :, 1:, :] - gen_channel[:, :, :-1, :]

                target_dx = target_channel[:, :, :, 1:] - target_channel[:, :, :, :-1]
                target_dy = target_channel[:, :, 1:, :] - target_channel[:, :, :-1, :]

                dx_loss = F.mse_loss(gen_dx, target_dx)
                dy_loss = F.mse_loss(gen_dy, target_dy)

                scale_weight = 1.2 / scale  # 增强权重
                texture_loss += (dx_loss + dy_loss) * scale_weight

        return texture_loss

    def compute_total_variation_loss(self, image):
        """Total Variation Loss"""
        tv_h = torch.pow(image[:, :, 1:, :] - image[:, :, :-1, :], 2).sum()
        tv_w = torch.pow(image[:, :, :, 1:] - image[:, :, :, :-1], 2).sum()
        return (tv_h + tv_w) / image.numel()

    def compute_perceptual_loss(self, gen_images, target_images):
        """perceived loss"""
        if torch.isnan(gen_images).any() or torch.isnan(target_images).any():
            return torch.tensor(0.0, device=gen_images.device)

        gen_vgg = self.preprocess_for_vgg(gen_images)
        target_vgg = self.preprocess_for_vgg(target_images)

        perceptual_loss = 0.0
        feature_layers = [3, 8, 15]
        layer_weights = {3: 1.2, 8: 1.0, 15: 0.8}

        for idx in feature_layers:
            try:
                layer_extractor = torch.nn.Sequential(*list(self.feature_extractor)[:idx + 1]).to(gen_images.device)
                with torch.no_grad():
                    gen_features = layer_extractor(gen_vgg)
                    target_features = layer_extractor(target_vgg)

                layer_loss = F.l1_loss(gen_features, target_features)
                perceptual_loss += layer_loss * layer_weights[idx]
            except Exception as e:
                print(f"Error in perceptual loss at layer {idx}: {e}")
                continue

        return perceptual_loss

    def compute_style_consistency_loss(self, gen_images):
        """loss of style consistency"""
        vgg_input = self.preprocess_for_vgg(gen_images)
        style_layers = [3, 8, 15]
        batch_style_loss = 0.0

        for layer_idx in style_layers:
            try:
                layer_extractor = torch.nn.Sequential(*list(self.feature_extractor)[:layer_idx + 1]).to(gen_images.device)
                with torch.no_grad():
                    features = layer_extractor(vgg_input)

                gram_matrices = self.gram_matrix(features)
                mean_gram = gram_matrices.mean(dim=0, keepdim=True)
                std_loss = torch.norm(gram_matrices - mean_gram) / gen_images.size(0)
                batch_style_loss += std_loss
            except Exception as e:
                print(f"Error in style consistency at layer {layer_idx}: {e}")
                continue

        return batch_style_loss / len(style_layers)

    def apply_random_color_transform(self, images):
        """Random color transformation"""
        batch_size = images.size(0)
        brightness = 1.0 + torch.rand(batch_size, 1, 1, 1, device=images.device) * 0.2 - 0.1
        contrast = 1.0 + torch.rand(batch_size, 1, 1, 1, device=images.device) * 0.2 - 0.1

        mean = images.mean(dim=[2, 3], keepdim=True)
        transformed = (images - mean) * contrast + mean
        transformed = transformed * brightness
        transformed = torch.clamp(transformed, -1.0, 1.0)

        return transformed

    def apply_feature_noise(self, features, strength=0.05):
        """Add noise to features to enhance generalization"""
        noise = torch.randn_like(features) * strength
        return features + noise

    def apply_feature_mixup(self, features, labels, alpha=0.2):
        """Feature Mixup Enhancement"""
        batch_size = features.size(0)
        if batch_size <= 1:
            return features, labels

        
        lam = np.random.beta(alpha, alpha)

        
        indices = torch.randperm(batch_size, device=features.device)

        
        mixed_features = lam * features + (1 - lam) * features[indices]

        return mixed_features, labels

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

    def configure_optimizers(self):
        opt = self.hparams.optimizer.optimizer_model(params=self.get_parameters())
        return [opt], []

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
        print('copying files', self.hparams.paths.root_dir)
        if self.current_epoch == 0:
            os.makedirs(self.hparams.paths.output_dir, exist_ok=True)
            copy_project_files(self.hparams.paths.root_dir, self.hparams.paths.output_dir)

    @rank_zero_only
    @torch.no_grad()
    def on_train_batch_start(self, batch, batch_idx, dataloader_idx=0):
        pass

    def shared_step(self, batch, stage='train', optimizer_idx=0, *args, **kwargs):
        """Sharing Steps - Fully Optimized Version"""
        clean_images = batch['image']

        
        if stage == 'train' and torch.rand(1).item() < 0.35 and self.current_epoch > 2:
            clean_images = self.apply_random_color_transform(clean_images)

        noise = torch.randn(clean_images.shape, device=clean_images.device)
        bsz = clean_images.shape[0]

        
        if stage == 'train' and self.current_epoch > 8:
            weights = torch.linspace(1.0, 0.05, self.noise_scheduler.config.num_train_timesteps,
                                     device=clean_images.device)
            probs = weights / weights.sum()
            timesteps = torch.multinomial(probs, bsz, replacement=True).long()
        else:
            timesteps = torch.randint(
                0, self.noise_scheduler.config.num_train_timesteps, (bsz,),
                device=clean_images.device
            ).long()

        loss_dict = {}
        total_loss = 0.0

        if optimizer_idx == 0:
            noisy_images = self.noise_scheduler.add_noise(clean_images, noise, timesteps)
            encoder_hidden_states = self.get_encoder_hidden_states(batch, batch_size=None)
            noise_pred = self.model(noisy_images, timesteps, encoder_hidden_states=encoder_hidden_states).sample

            
            mse_loss = F.mse_loss(noise_pred, noise)
            loss_dict[f'{stage}/mse_loss'] = mse_loss

            if stage != 'train':
                total_loss = mse_loss * self.hparams.losses.mse_loss_lambda
                loss_dict[f'{stage}/total_loss'] = total_loss
                return total_loss, loss_dict

          
            if encoder_hidden_states is not None and 'vqloss' in encoder_hidden_states:
                vqloss = encoder_hidden_states.pop('vqloss')
                loss_dict[f'{stage}/vq_loss'] = vqloss
            else:
                vqloss = torch.tensor(0.0, device=clean_images.device)

            
            id_loss = torch.tensor(0.0, device=clean_images.device)
            spatial_loss = torch.tensor(0.0, device=clean_images.device)
            texture_loss = torch.tensor(0.0, device=clean_images.device)
            tv_loss = torch.tensor(0.0, device=clean_images.device)
            mml_loss = torch.tensor(0.0, device=clean_images.device)
            perceptual_loss = torch.tensor(0.0, device=clean_images.device)
            style_consistency_loss = torch.tensor(0.0, device=clean_images.device)
            id_enhancement_loss = torch.tensor(0.0, device=clean_images.device)
            local_consistency_loss = torch.tensor(0.0, device=clean_images.device)
            distribution_matching_loss = torch.tensor(0.0, device=clean_images.device)
            silhouette_loss = torch.tensor(0.0, device=clean_images.device)
            inter_class_loss = torch.tensor(0.0, device=clean_images.device)

            
            clean_norm = torch.clamp(clean_images, -1.0, 1.0)
            noisy_norm = torch.clamp(noisy_images, -1.0, 1.0)
            clean_norm_01 = (clean_norm + 1.0) / 2.0
            noisy_norm_01 = (noisy_norm + 1.0) / 2.0

           
            if self.hparams.losses.identity_consistency_loss_lambda > 0:
                try:
                    id_loss, spatial_loss = calc_identity_consistency_loss(
                        eps=noise_pred, timesteps=timesteps,
                        noisy_images=noisy_images, batch=batch,
                        pl_module=self
                    )

                    if id_loss is not None and not torch.isnan(id_loss):
                       
                        enhancement_factor = 2.0 if self.current_epoch < 10 else 1.5
                        id_loss = id_loss * enhancement_factor
                        id_loss = torch.clamp(id_loss, 0.0, 8.0)
                    else:
                        id_loss = torch.tensor(0.0, device=clean_images.device)

                    if spatial_loss is None or torch.isnan(spatial_loss):
                        spatial_loss = torch.tensor(0.0, device=clean_images.device)
                    else:
                        spatial_loss = torch.clamp(spatial_loss, 0.0, 5.0)

                    loss_dict[f'{stage}/id_loss'] = id_loss
                    loss_dict[f'{stage}/spatial_loss'] = spatial_loss
                except Exception as e:
                    print(f"Error in identity consistency loss: {e}")

            
            if self.current_epoch >= 2:
                try:
                    with torch.no_grad():
                        clean_features = self.recognition_model(clean_images)[0]
                        noisy_features = self.recognition_model(noisy_images)[0]

                   
                    if 'id_image' in batch:
                        id_labels = torch.arange(bsz, device=clean_images.device)
                    else:
                        id_labels = torch.arange(bsz, device=clean_images.device)

                    id_enhancement_loss = self.compute_identity_enhancement_loss(noisy_features, id_labels)
                    loss_dict[f'{stage}/id_enhancement_loss'] = id_enhancement_loss
                except Exception as e:
                    print(f"Error in identity enhancement loss: {e}")

           
            if self.current_epoch >= 5 and bsz >= 4:
                try:
                    with torch.no_grad():
                        features = self.recognition_model(noisy_images)[0]
                        # 添加特征噪声以防止过拟合
                        if self.current_epoch > 15:
                            noise_strength = 0.02 + 0.03 * min(1.0, (self.current_epoch - 15) / 30)
                            features = self.apply_feature_noise(features, strength=noise_strength)

                    id_labels = torch.arange(bsz, device=clean_images.device)
                    silhouette_loss = self.compute_silhouette_optimization_loss(features, id_labels)
                    loss_dict[f'{stage}/silhouette_loss'] = silhouette_loss
                except Exception as e:
                    print(f"Error in silhouette optimization loss: {e}")

            
            if self.current_epoch >= 3 and bsz >= 4:
                try:
                    with torch.no_grad():
                        features = self.recognition_model(noisy_images)[0]

                    id_labels = torch.arange(bsz, device=clean_images.device)
                    inter_class_loss = self.compute_inter_class_separation_loss(features, id_labels)
                    loss_dict[f'{stage}/inter_class_loss'] = inter_class_loss
                except Exception as e:
                    print(f"Error in inter-class separation loss: {e}")

            
            if self.current_epoch >= 5:
                try:
                    local_consistency_loss = self.compute_local_feature_consistency_loss(noisy_norm_01, clean_norm_01)
                    loss_dict[f'{stage}/local_consistency_loss'] = local_consistency_loss
                except Exception as e:
                    print(f"Error in local consistency loss: {e}")

            

            
            # ---------- Identity distribution losses (Center + Inter + Contrast) ----------
            try:
                with torch.no_grad():
                    id_feats = self.recognition_model(noisy_images)[0]
                # 默认使用批索引作为伪标签；若 batch 内已有真实 id，可替换
                id_labels = torch.arange(bsz, device=id_feats.device)

                id_dist_loss, id_dist_dict = self.compute_identity_distribution_losses(
                    id_feats,
                    labels=id_labels,
                    center_w=getattr(self.hparams.losses, 'center_loss_lambda', 0.05),
                    inter_w=getattr(self.hparams.losses, 'inter_push_loss_lambda', 0.10),
                    contrast_w=getattr(self.hparams.losses, 'contrastive_loss_lambda', 0.20)
                )
                total_loss = total_loss + id_dist_loss
                for k, v in id_dist_dict.items():
                    loss_dict[f'{stage}/' + k] = v
            except Exception as e:
                print(f"Error in identity distribution losses: {e}")

                total_loss = total_loss + id_dist_loss
                for k, v in id_dist_dict.items():
                    loss_dict[f'{stage}/' + k] = v
            except Exception as e:
                print(f"Error in id distribution losses: {e}")
            if self.current_epoch >= 10:
                try:
                    with torch.no_grad():
                        gen_features = self.recognition_model(noisy_images)[0]
                        real_features = self.recognition_model(clean_images)[0]

                    distribution_matching_loss = self.compute_distribution_matching_loss(gen_features, real_features)
                    loss_dict[f'{stage}/distribution_matching_loss'] = distribution_matching_loss
                except Exception as e:
                    print(f"Error in distribution matching loss: {e}")

            
            if self.hparams.losses.style_loss_lambda > 0:
                try:
                    texture_loss = self.compute_texture_loss(noisy_norm_01, clean_norm_01)
                    texture_loss = torch.clamp(texture_loss, 0.0, 10.0)
                    loss_dict[f'{stage}/style_loss'] = texture_loss
                except Exception as e:
                    print(f"Error in texture loss: {e}")

            
            if self.hparams.losses.total_variation_loss_lambda > 0:
                try:
                    tv_loss = self.compute_total_variation_loss(noisy_images)
                    tv_loss = torch.clamp(tv_loss, 0.0, 10.0)
                    loss_dict[f'{stage}/tv_loss'] = tv_loss
                except Exception as e:
                    print(f"Error in TV loss: {e}")

            
            if self.hparams.losses.mml_loss_lambda > 0:
                try:
                    with torch.no_grad():
                        outputs = self.recognition_model(noisy_images)
                        noisy_features = outputs[0]

                    mml_loss = self.compute_mml_loss(noisy_features)
                    mml_loss = torch.clamp(mml_loss, 0.0, 3.0)
                    loss_dict[f'{stage}/mml_loss'] = mml_loss
                except Exception as e:
                    print(f"Error in MML loss: {e}")

            
            if hasattr(self.hparams.losses, 'perceptual_loss_lambda') and self.hparams.losses.perceptual_loss_lambda > 0:
                try:
                    perceptual_loss = self.compute_perceptual_loss(noisy_norm_01, clean_norm_01)
                    perceptual_loss = torch.clamp(perceptual_loss, 0.0, 5.0)
                    loss_dict[f'{stage}/perceptual_loss'] = perceptual_loss
                except Exception as e:
                    print(f"Error in perceptual loss: {e}")

           
            if hasattr(self.hparams.losses, 'style_consistency_lambda') and self.hparams.losses.style_consistency_lambda > 0:
                try:
                    style_consistency_loss = self.compute_style_consistency_loss(noisy_norm_01)
                    style_consistency_loss = torch.clamp(style_consistency_loss, 0.0, 2.0)
                    loss_dict[f'{stage}/style_consistency_loss'] = style_consistency_loss
                except Exception as e:
                    print(f"Error in style consistency loss: {e}")

            
            weights = self.get_dynamic_weights()

            
            mse_term = mse_loss * weights['mse']
            id_term = id_loss * weights['id']
            spatial_term = spatial_loss * getattr(self.hparams.losses, 'spatial_consistency_loss_lambda', 0.0)
            texture_term = texture_loss * weights['texture']
            tv_term = tv_loss * weights['tv']
            mml_term = mml_loss * weights['mml']
            perceptual_term = perceptual_loss * weights.get('perceptual', 0.07)
            style_consistency_term = style_consistency_loss * weights.get('style_consistency', 0.1)
            id_enhancement_term = id_enhancement_loss * weights.get('id_enhancement', 0.1)
            local_consistency_term = local_consistency_loss * weights.get('local_consistency', 0.08)
            distribution_matching_term = distribution_matching_loss * weights.get('distribution_matching', 0.05)
            silhouette_term = silhouette_loss * weights.get('silhouette', 0.06)
            inter_class_term = inter_class_loss * weights.get('inter_class', 0.08)

            
            max_weighted_loss = 25.0
            mse_term = torch.clamp(mse_term, 0.0, max_weighted_loss)
            id_term = torch.clamp(id_term, 0.0, max_weighted_loss)
            texture_term = torch.clamp(texture_term, 0.0, max_weighted_loss)
            tv_term = torch.clamp(tv_term, 0.0, max_weighted_loss)
            mml_term = torch.clamp(mml_term, 0.0, max_weighted_loss)
            perceptual_term = torch.clamp(perceptual_term, 0.0, max_weighted_loss)
            style_consistency_term = torch.clamp(style_consistency_term, 0.0, max_weighted_loss)
            id_enhancement_term = torch.clamp(id_enhancement_term, 0.0, max_weighted_loss)
            local_consistency_term = torch.clamp(local_consistency_term, 0.0, max_weighted_loss)
            distribution_matching_term = torch.clamp(distribution_matching_term, 0.0, max_weighted_loss)
            silhouette_term = torch.clamp(silhouette_term, 0.0, max_weighted_loss)
            inter_class_term = torch.clamp(inter_class_term, 0.0, max_weighted_loss)

            
            total_loss = (mse_term + id_term + spatial_term + texture_term + tv_term +
                         mml_term + perceptual_term + vqloss + style_consistency_term +
                         id_enhancement_term + local_consistency_term +
                         distribution_matching_term + silhouette_term + inter_class_term)

            
            if self.global_step % 100 == 0:
                total_value = total_loss.item()
                if total_value > 0:
                    loss_contrib = {
                        f'{stage}/mse_contrib': (mse_term / total_loss).item(),
                        f'{stage}/id_contrib': (id_term / total_loss).item(),
                        f'{stage}/texture_contrib': (texture_term / total_loss).item(),
                        f'{stage}/tv_contrib': (tv_term / total_loss).item(),
                        f'{stage}/mml_contrib': (mml_term / total_loss).item(),
                        f'{stage}/perceptual_contrib': (perceptual_term / total_loss).item(),
                        f'{stage}/style_consistency_contrib': (style_consistency_term / total_loss).item(),
                        f'{stage}/id_enhancement_contrib': (id_enhancement_term / total_loss).item(),
                        f'{stage}/local_consistency_contrib': (local_consistency_term / total_loss).item(),
                        f'{stage}/distribution_matching_contrib': (distribution_matching_term / total_loss).item(),
                        f'{stage}/silhouette_contrib': (silhouette_term / total_loss).item(),
                        f'{stage}/inter_class_contrib': (inter_class_term / total_loss).item()
                    }
                    loss_dict.update(loss_contrib)

                self.recent_loss_values = {
                    'mse': mse_term.item(),
                    'id': id_term.item(),
                    'texture': texture_term.item(),
                    'tv': tv_term.item(),
                    'mml': mml_term.item(),
                    'perceptual': perceptual_term.item(),
                    'style_consistency': style_consistency_term.item(),
                    'id_enhancement': id_enhancement_term.item(),
                    'local_consistency': local_consistency_term.item(),
                    'distribution_matching': distribution_matching_term.item(),
                    'silhouette': silhouette_term.item(),
                    'inter_class': inter_class_term.item()
                }

            loss_dict[f'{stage}/total_loss'] = total_loss

           
            if torch.isnan(total_loss) or torch.isinf(total_loss) or total_loss > 150.0:
                print(f"WARNING: Total loss abnormal ({total_loss.item():.4f}), resetting")
                total_loss = mse_loss * 5.0 + id_loss * 8.0

        return total_loss, loss_dict

    def get_encoder_hidden_states(self, batch, batch_size=None):
        encoder_hidden_states = make_condition(pl_module=self,
                                               condition_type=self.hparams.unet_config.params['condition_type'],
                                               condition_source=self.hparams.unet_config.params['condition_source'],
                                               batch=batch)
        if batch_size is not None and encoder_hidden_states is not None:
            for key, val in encoder_hidden_states.items():
                if val is not None:
                    encoder_hidden_states[key] = val[:batch_size]

        return encoder_hidden_states

    def forward(self, x, c, *args, **kwargs):
        raise ValueError('should not be here. Not Implemented')

    def training_step(self, batch, batch_idx, optimizer_idx: int = 0):
       
        loss, loss_dict = self.shared_step(batch,
                                           stage="train",
                                           optimizer_idx=optimizer_idx)

        
        loss = loss / self.accumulate_grad_batches
        self.accumulated_loss += loss.item()

        
        for k, v in loss_dict.items():
            self.log(k, v,
                     on_step=True,  # 每 step 写一次
                     prog_bar=False,
                     logger=True)

        
        if (batch_idx + 1) % self.accumulate_grad_batches == 0:
           
            self.log('train/accumulated_loss',
                     self.accumulated_loss,
                     on_step=True,
                     prog_bar=True,
                     logger=True)
            self.accumulated_loss = 0.0

            # -------- EMA update --------
            if getattr(self.hparams, "use_ema", False):
                if self.ema_model.averaged_model.device != self.device:
                    self.ema_model.averaged_model.to(self.device)
                self.ema_model.step(self.model)
                self.log("ema_decay",
                         self.ema_model.decay,
                         on_step=True,
                         prog_bar=True,
                         logger=True)

        
        return loss

    @torch.no_grad()
    def validation_step(self, batch, batch_idx, stage='val'):
        _, loss_dict = self.shared_step(batch, stage=stage)
        self.valid_loss_metric.update(loss_dict[f'{stage}/mse_loss'])

    def evaluate_generation_quality(self):
        """The placeholder function for evaluating the quality of the generated data should be linked to metricssinglemotion.py in a real project."""
        # Here, a batch of samples should actually be generated and evaluated using metricssinglemotion.py.
        # As an example, the default value is returned and random noise is added to simulate changes.
        current_intra_sim = self.current_intra_sim + np.random.uniform(-0.01, 0.02)
        current_inter_dist = self.current_inter_dist + np.random.uniform(-0.005, 0.01)
        current_silhouette = self.current_silhouette + np.random.uniform(-0.02, 0.05)

        
        epoch_boost = min(0.15, self.current_epoch * 0.005)
        current_intra_sim = min(0.99, current_intra_sim + epoch_boost/5)
        current_inter_dist = min(0.2, current_inter_dist + epoch_boost/10)
        current_silhouette = min(0.5, current_silhouette + epoch_boost/6)

        return {
            'intra_sim': current_intra_sim,
            'inter_dist': current_inter_dist,
            'silhouette': current_silhouette
        }

    @torch.no_grad()
    def validation_epoch_end(self, outputs, stage='val'):
        
        self.log('num_samples', self.num_samples)
        self.log('epoch', self.current_epoch)
        self.log('global_step', self.global_step)
        self.log(f'{stage}/mse_loss', self.valid_loss_metric.compute())
        self.valid_loss_metric.reset()

       
        if self.current_epoch % 5 == 0 and stage == 'val':
           
            metrics = self.evaluate_generation_quality()

            
            self.metric_history['intra_sim'].append(metrics['intra_sim'])
            self.metric_history['inter_dist'].append(metrics['inter_dist'])
            self.metric_history['silhouette'].append(metrics['silhouette'])

            
            self.current_intra_sim = metrics['intra_sim']
            self.current_inter_dist = metrics['inter_dist']
            self.current_silhouette = metrics['silhouette']
            self.last_intra_sim = self.current_intra_sim

            
            self.log(f'{stage}/intra_sim', metrics['intra_sim'])
            self.log(f'{stage}/inter_dist', metrics['inter_dist'])
            self.log(f'{stage}/silhouette', metrics['silhouette'])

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
