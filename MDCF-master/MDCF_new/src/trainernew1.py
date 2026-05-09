import pdb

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
from src.models import model_helpernew
from src.losses.consistency_loss import calc_identity_consistency_loss
from src.recognition.external_mapping import make_external_mapping
from src.recognition.label_mapping import make_label_mapping
from src.recognition.recognition_helper import disabled_train
from src.recognition.recognition_helper import RecognitionModel, make_recognition_model, same_config
from src.callbacks.image_logger import ImageLogger
from torchvision import models
import torchmetrics
from functools import partial
import torch
import torch.nn.functional as F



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
       # self.feature_extractor = torch.nn.Sequential(*list(vgg.features[:16])).eval()  # 使用前16层
        self.feature_extractor = torch.nn.Sequential(*list(vgg.features[:16])).eval()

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

        if ckpt_path is not None:
            print('loading checkpoint in initalization from ', ckpt_path)
            ckpt = torch.load(ckpt_path, map_location='cpu')['state_dict']
            model_statedict = {key[6:]: val for key, val in ckpt.items() if key.startswith('model.')}
            self.model.load_state_dict(model_statedict)

        if self.hparams.unet_config['freeze_unet']:
            print('freeze unet')
            self.model = self.model.eval()
            self.model.train = partial(disabled_train, self=self.model)
            for param in self.model.parameters():
                param.requires_grad = False

    def gram_matrix(self, features):
        """
        计算 Gram 矩阵
        :param features: VGG 特征提取后的特征，形状为 (B, C, H, W)
        :return: Gram 矩阵，形状为 (B, C, C)
        """
        b, c, h, w = features.size()
        features = features.view(b, c, h * w)
        gram = torch.bmm(features, features.transpose(1, 2))  # 计算 Gram 矩阵
        return gram / (c * h * w + 1e-6)  # 添加小的正则化项，防止除以 0



    def compute_total_variation_loss(self, image):
        """
        计算 Total Variation Loss
        :param image: 输入图像 (B, C, H, W)
        :return: Total Variation Loss
        """
        tv_h = torch.pow(image[:, :, 1:, :] - image[:, :, :-1, :], 2).sum()
        tv_w = torch.pow(image[:, :, :, 1:] - image[:, :, :, :-1], 2).sum()
        return (tv_h + tv_w) / image.numel()  # 归一化

    def compute_mml_loss(self, features, margin=0.1):
        features = F.normalize(features, p=2, dim=1)  # 确保归一化
        similarity_matrix = torch.mm(features, features.t())  # 余弦相似度
        dist_matrix = 1 - similarity_matrix  # 余弦距离
        dist_matrix = dist_matrix + torch.eye(features.size(0), device=features.device) * 2  # 忽略自身
        min_dist = dist_matrix.min(dim=1)[0]
        print(f"Min cosine distance: {min_dist.min().item()}, Max cosine distance: {min_dist.max().item()}")
        mml_loss = F.relu(margin - min_dist).mean()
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

    def shared_step(self, batch, stage='train', optimizer_idx=0, *args, **kwargs):
        clean_images = batch['image']
        noise = torch.randn(clean_images.shape).to(clean_images.device)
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
            total_loss = total_loss + mse_loss * self.hparams.losses.mse_loss_lambda
            loss_dict[f'{stage}/mse_loss'] = mse_loss
            if stage != 'train':
                loss_dict[f'{stage}/total_loss'] = total_loss
                return total_loss, loss_dict

            if encoder_hidden_states is not None and 'vqloss' in encoder_hidden_states:
                vqloss = encoder_hidden_states.pop('vqloss')
                loss_dict[f'{stage}/vq_loss'] = vqloss
                total_loss = total_loss + vqloss

            # extra identity_consistency_loss_lambda
            # identity_consistency_loss_lambda: 0.0
            # pdb.set_trace()
            if self.hparams.losses.identity_consistency_loss_lambda > 0 or \
                    self.hparams.losses.spatial_consistency_loss_lambda > 0:  # yes
                id_loss, spatial_loss = calc_identity_consistency_loss(eps=noise_pred, timesteps=timesteps,
                                                                       noisy_images=noisy_images, batch=batch,
                                                                       pl_module=self)

                total_loss = total_loss + id_loss * self.hparams.losses.identity_consistency_loss_lambda
                if spatial_loss is not None:
                    total_loss = total_loss + spatial_loss * self.hparams.losses.spatial_consistency_loss_lambda
                    loss_dict[f'{stage}/spatial_loss'] = spatial_loss
                loss_dict[f'{stage}/id_loss'] = id_loss

            # ==============================
                # 计算风格损失 (Style Loss)

            from torchvision.transforms.functional import normalize

            def preprocess_image(image):
                """
                使用 ImageNet 的均值和标准差对图像进行归一化
                """
                return normalize(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])



            if self.hparams.losses.style_loss_lambda > 0:
                # 打印原始范围
               # print(f"Original Clean images: min={clean_images.min().item()}, max={clean_images.max().item()}")

                # 将输入范围从 [-1, 1] 调整到 [0, 1]
                clean_images1 = (clean_images + 1.0) / 2.0
               # print(f"Rescaled Clean images (0-1): min={clean_images1.min().item()}, max={clean_images.max().item()}")

                # 添加噪声并限制范围
                noise = torch.randn(clean_images1.shape).to(clean_images.device) * 0.1  # 降低噪声强度
                noisy_images1 = self.noise_scheduler.add_noise(clean_images, noise, timesteps)
                noisy_images1 = torch.clamp(noisy_images1, min=0.0, max=1.0)
               # print(f"Noisy images (0-1): min={noisy_images1.min().item()}, max={noisy_images.max().item()}")

                # 归一化到 ImageNet 分布
                clean_images1 = preprocess_image(clean_images1)
                noisy_images1 = preprocess_image(noisy_images1)
                # print(
                #     f"Clean images (ImageNet normalized): min={clean_images1.min().item()}, max={clean_images1.max().item()}")
                # print(
                #     f"Noisy images (ImageNet normalized): min={noisy_images1.min().item()}, max={noisy_images1.max().item()}")

                # 提取特征
                gen_features = self.feature_extractor(noisy_images1)
                target_features = self.feature_extractor(clean_images)



                # 计算 Gram 矩阵
                gen_gram = self.gram_matrix(gen_features)
                target_gram = self.gram_matrix(target_features)

                # 裁剪 Gram 矩阵范围
                gen_gram = torch.clamp(gen_gram, min=-10.0, max=10.0)
                target_gram = torch.clamp(target_gram, min=-10.0, max=10.0)

                # 打印 Gram 矩阵范围
                #print(f"Generated Gram matrix: min={gen_gram.min().item()}, max={gen_gram.max().item()}")
                #print(f"Target Gram matrix: min={target_gram.min().item()}, max={target_gram.max().item()}")

                # 计算 Style Loss
                style_loss = F.mse_loss(gen_gram, target_gram)
                total_loss = total_loss + style_loss * self.hparams.losses.style_loss_lambda
                loss_dict[f'{stage}/style_loss'] = style_loss

            # ==============================
            # 新增总变分损失 (Total Variation Loss)
            # ==============================
            if self.hparams.losses.total_variation_loss_lambda > 0:
                tv_loss = self.compute_total_variation_loss(noisy_images)
                total_loss = total_loss + tv_loss * self.hparams.losses.total_variation_loss_lambda
                loss_dict[f'{stage}/tv_loss'] = tv_loss

            if self.hparams.losses.mml_loss_lambda > 0 and stage == 'train':
                pred_images = self.batch_step(noise_pred, timesteps, noisy_images)
                outputs = self.recognition_model(pred_images)  # 获取模型输出
                pred_features = outputs[0]  # 提取特征张量（假设是第一个元素）
                mml_loss = self.compute_mml_loss(pred_features, margin=0.5)
                total_loss = total_loss + mml_loss * self.hparams.losses.mml_loss_lambda
                loss_dict[f'{stage}/mml_loss'] = mml_loss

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
