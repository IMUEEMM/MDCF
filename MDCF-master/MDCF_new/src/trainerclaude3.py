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

        # 初始化VGG特征提取器
        vgg = models.vgg16(pretrained=True)
        self.feature_extractor = torch.nn.Sequential(*list(vgg.features)).eval()
        for param in self.feature_extractor.parameters():
            param.requires_grad = False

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
        clean_images = batch['image']
        noise = torch.randn(clean_images.shape, device=clean_images.device)
        bsz = clean_images.shape[0]

        # Sample a random timestep for each image
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, (bsz,), device=clean_images.device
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

            # VQ损失
            if encoder_hidden_states is not None and 'vqloss' in encoder_hidden_states:
                vqloss = encoder_hidden_states.pop('vqloss')
                loss_dict[f'{stage}/vq_loss'] = vqloss
            else:
                vqloss = torch.tensor(0.0, device=clean_images.device)

            # 身份一致性损失
            loss_id = identity_consistency_loss(noisy_images, clean_images, self.recognition_model)
            loss_dict[f'{stage}/id_loss'] = loss_id

            # 风格多样性损失
            loss_style = style_diversity_loss(noisy_images, clean_images, self.feature_extractor)
            loss_dict[f'{stage}/style_loss'] = loss_style

            # 图像质量损失
            loss_perceptual = perceptual_loss(noisy_images, clean_images, self.feature_extractor)
            loss_dict[f'{stage}/perceptual_loss'] = loss_perceptual

            # 类间区分损失
            labels = batch['label']  # 假设batch中包含标签
            loss_separation = class_separation_loss(noisy_images, labels, self.recognition_model)
            loss_dict[f'{stage}/separation_loss'] = loss_separation

            # 综合损失
            lambda_id = 1.0
            lambda_style = 0.5
            lambda_perceptual = 0.1
            lambda_separation = 0.05

            total_loss = (mse_loss * self.hparams.losses.mse_loss_lambda +
                          vqloss +
                          lambda_id * loss_id +
                          lambda_style * loss_style +
                          lambda_perceptual * loss_perceptual +
                          lambda_separation * loss_separation)

            loss_dict[f'{stage}/total_loss'] = total_loss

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

    def training_step(self, batch, batch_idx, optimizer_idx=0):
        loss, loss_dict = self.shared_step(batch, stage='train', optimizer_idx=optimizer_idx)
        self.log_dict(loss_dict, prog_bar=True)
        return loss

    @torch.no_grad()
    def validation_step(self, batch, batch_idx, stage='val'):
        _, loss_dict = self.shared_step(batch, stage=stage)
        self.valid_loss_metric.update(loss_dict[f'{stage}/mse_loss'])

    def validation_epoch_end(self, outputs, stage='val'):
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

# 身份一致性损失
def identity_consistency_loss(generated_image, id_condition_image, recognition_model):
    gen_features = recognition_model(generated_image)
    id_features = recognition_model(id_condition_image)
    cos_sim = F.cosine_similarity(gen_features, id_features)
    loss = 1 - cos_sim.mean()
    return loss

# 风格多样性损失
def gram_matrix(features):
    b, c, h, w = features.size()
    features = features.view(b, c, h * w)
    gram = torch.bmm(features, features.transpose(1, 2))
    return gram / (c * h * w)

def style_diversity_loss(generated_image, style_condition_image, feature_extractor):
    gen_features = feature_extractor(generated_image)
    style_features = feature_extractor(style_condition_image)
    gen_gram = gram_matrix(gen_features)
    style_gram = gram_matrix(style_features)
    loss = F.mse_loss(gen_gram, style_gram)
    return loss

# 图像质量损失
def perceptual_loss(generated_image, target_image, feature_extractor):
    gen_features = feature_extractor(generated_image)
    target_features = feature_extractor(target_image)
    loss = F.mse_loss(gen_features, target_features)
    return loss

# 类间区分损失
def class_separation_loss(generated_images, labels, recognition_model):
    features = recognition_model(generated_images)
    unique_labels = torch.unique(labels)
    if len(unique_labels) < 2:
        return torch.tensor(0.0, device=features.device)
    
    centers = []
    for label in unique_labels:
        mask = labels == label
        center = features[mask].mean(dim=0)
        centers.append(center)
    centers = torch.stack(centers)
    
    dist_matrix = torch.cdist(centers, centers)
    mask = 1 - torch.eye(len(centers), device=features.device)
    inter_class_dists = dist_matrix * mask
    loss = -inter_class_dists.mean()
    return torch.clamp(loss, -10.0, 0.0)