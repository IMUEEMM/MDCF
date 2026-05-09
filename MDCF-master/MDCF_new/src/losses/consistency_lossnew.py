import pdb

import numpy as np

from src.general_utils.img_utils import temp_plot, prepare_text_img
import torch
from torch import nn



# losses/perceptual_loss.py
import torch
import torch.nn as nn
import torchvision.models as models
import lpips

class LPIPS(nn.Module):
    def __init__(self, net='alex'):
        super().__init__()
        self.loss_fn = lpips.LPIPS(net=net)

    def forward(self, x, y):
        return self.loss_fn(x, y).mean()

class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = models.vgg16(pretrained=True)
        blocks = []
        blocks.append(vgg.features[:4].eval())
        blocks.append(vgg.features[4:9].eval())
        blocks.append(vgg.features[9:16].eval())
        blocks.append(vgg.features[16:23].eval())
        for bl in blocks:
            for p in bl.parameters():
                p.requires_grad = False
        self.blocks = nn.ModuleList(blocks)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, input, target):
        if input.shape[1] != 3:
            input = input.repeat(1, 3, 1, 1)
            target = target.repeat(1, 3, 1, 1)
        input = (input - self.mean) / self.std
        target = (target - self.mean) / self.std
        loss = 0.0
        x = input
        y = target
        for block in self.blocks:
            x = block(x)
            y = block(y)
            loss += torch.nn.functional.l1_loss(x, y)
        return loss




def calculate_x0_from_eps(eps, noisy_images, timesteps, scheduler, clip=True):
    # "predicted x_0" of formula (15) from https://arxiv.org/pdf/2006.11239.pdf
    alpha_prod_t = scheduler.alphas_cumprod[timesteps.cpu()].clone()
    alpha_prod_t = alpha_prod_t.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).to(eps.device)
    beta_prod_t = 1 - alpha_prod_t
    x0_pred = (noisy_images - beta_prod_t ** (0.5) * eps) / alpha_prod_t ** (0.5)
    if clip:
        x0_pred = torch.clip(x0_pred, -1, 1)# 限制在 [-1, 1] 范围。
    return x0_pred
#
def calc_time_depenent_loss(f1, f2, timesteps, version='simple_mean', max_timesteps=1000, metric='cossim', return_avg=True):
    if metric == 'cossim':
        losses = (1 - (f1 * f2).sum(-1))#计算余弦相似度。
    elif metric == 'l1':
        losses = mean_flat(torch.abs(f1 - f2))#的绝对差。
    else:
        raise ValueError('')
    if version == 'simple_mean':#如果 version 是 simple_mean，则不做额外加权，保留损失本身。
        losses = losses
    elif 'polynomial' in version:#按多项式顺序为损失加权，order 控制权重递增 创建从 0 到 1 的权重张量，并根据 order 生成多项式。
        order = float(version.split('_')[1])
        weights = np.linspace(0, 1, max_timesteps+1)**order
        weights_tensor = torch.tensor(weights, dtype=losses.dtype, device=losses.device)
        losses = (losses * weights_tensor[timesteps])
    elif 'revpoly' in version:#则使用从 1 到 0 的反向多项式权重。
        order = float(version.split('_')[1])
        weights = np.linspace(1, 0, max_timesteps+1)**order
        weights_tensor = torch.tensor(weights, dtype=losses.dtype, device=losses.device)
        losses = (losses * weights_tensor[timesteps])

    elif 'hindge' in version:#则基于余弦相似度设定一个门限使用时间步对应的阈值来限定损失，确保小于阈值时才会累积损失。
        # when T = 0 : original -> add threshold
        # when T = 1000 : random noise -> as close as possible
        # hindge_0.3 : cossine similarity has to be at least 0.3 to avoid loss when T = 0
        #                                           at least 1.0 to avoid loss when T = 1000
        assert metric == 'cossim'
        threshold = 1 - float(version.split('_')[1])
        assert threshold > 0.0
        threshold_tensor = np.linspace(1, 0, max_timesteps + 1)
        threshold_tensor = torch.tensor(threshold_tensor, dtype=losses.dtype, device=losses.device)
        threshold_tensor = threshold_tensor * threshold
        losses = torch.max(losses, threshold_tensor[timesteps])
        losses = losses

    elif 'polyhindg' in version:#若 version 包含 polyhindg，则使用多项式权重和 hinge 门限组合
        assert metric == 'cossim'
        order = float(version.split('_')[1])
        threshold = 1 - float(version.split('_')[2])
        assert threshold > 0.0
        threshold_tensor = np.linspace(1, 0, max_timesteps + 1) * threshold
        threshold_tensor = torch.tensor(threshold_tensor, dtype=losses.dtype, device=losses.device)
        threshold_tensor = threshold_tensor
        losses = torch.max(losses, threshold_tensor[timesteps])
        weights = np.linspace(0, 1, max_timesteps+1)**order
        weights_tensor = torch.tensor(weights, dtype=losses.dtype, device=losses.device)
        losses = losses * weights_tensor[timesteps]
        losses = losses
    else:
        raise ValueError('')

    if return_avg:
        return losses.mean()
    else:
        return losses

def calc_identity_consistency_loss(eps, timesteps, noisy_images, batch, pl_module, ):

    scheduler = pl_module.noise_scheduler
    recognition_model = pl_module.recognition_model
    x0_pred = calculate_x0_from_eps(eps, noisy_images, timesteps, scheduler)

    # # visual
    # for i in range(len(x0_pred)):
    #     text = prepare_text_img(f't={timesteps[i]}', width=112, height=30) / 255.
    #     text = torch.tensor(text.transpose(2,0,1)).to(clean_images.device)
    #     vis = torch.cat([text, clean_images[i], noisy_images[i], x0_pred[i]], dim=1)
    #     vis = vis.flip(0)
    #     temp_plot(vis, path='/mckim/temp/temp_{}.png'.format(timesteps[i]))

    x0_pred_feature, spatial = recognition_model(x0_pred)
    x0_pred_norm = torch.norm(x0_pred_feature, 2, -1, keepdim=True)
    x0_pred_feature = x0_pred_feature / x0_pred_norm

    #根据不同的损失来源计算 cossim_loss

    #使用类别中心点计算
    #look here
    #pdb.set_trace()
    if recognition_model.center is not None and pl_module.hparams.losses.identity_consistency_loss_source == 'center':
        center = recognition_model.center(batch['class_label'])
        cossim_loss = calc_time_depenent_loss(x0_pred_feature, center,
                                       timesteps=timesteps,
                                       version=pl_module.hparams.losses.identity_consistency_loss_version,
                                       max_timesteps=pl_module.hparams.sampler.num_train_timesteps,

                                       )
    #使用原始图像特征计算
    elif pl_module.hparams.losses.identity_consistency_loss_source == 'image':
        orig_feature, _ = recognition_model(batch['image'])
        orig_feature_norm = torch.norm(orig_feature, 2, -1, keepdim=True)
        orig_feature = orig_feature / orig_feature_norm
        #
        cossim_loss = calc_time_depenent_loss(x0_pred_feature, orig_feature,
                                              timesteps=timesteps,
                                              version=pl_module.hparams.losses.identity_consistency_loss_version,
                                              max_timesteps=pl_module.hparams.sampler.num_train_timesteps,
                                              )
    #混合损失来源计算
    elif pl_module.hparams.losses.identity_consistency_loss_source == 'mix':###here
        #当损失来源为 mix，即中心和图像特征的混合时，分别计算与中心和原始图像特征的损失。

        #计算与中心特征的损失
        if pl_module.hparams.losses.identity_consistency_loss_center_source == 'center':
            center = recognition_model.center(batch['class_label'])
            cossim_loss_center = calc_time_depenent_loss(x0_pred_feature, center,
                                                  timesteps=timesteps,
                                                  version=pl_module.hparams.losses.identity_consistency_loss_version,
                                                  max_timesteps=pl_module.hparams.sampler.num_train_timesteps,
                                                  return_avg=False,
                                                  )
        #计算与图像特征的损失
        elif pl_module.hparams.losses.identity_consistency_loss_center_source == 'id_image':#here
            id_feature, _ = recognition_model(batch['id_image'])
            id_feature_norm = torch.norm(id_feature, 2, -1, keepdim=True)
            id_feature = id_feature / id_feature_norm
            cossim_loss_center = calc_time_depenent_loss(x0_pred_feature, id_feature,
                                                        timesteps=timesteps,
                                                        version=pl_module.hparams.losses.identity_consistency_loss_version,
                                                        max_timesteps=pl_module.hparams.sampler.num_train_timesteps,
                                                        return_avg=False,
                                                        )




        else:
            raise ValueError(f'{pl_module.hparams.losses.identity_consistency_loss_center_source} '
                             f'pl_module.hparams.losses.identity_consistency_loss_center_source not right')

        orig_feature, _ = recognition_model(batch['image'])
        orig_feature_norm = torch.norm(orig_feature, 2, -1, keepdim=True)
        orig_feature = orig_feature / orig_feature_norm
        cossim_loss_image = calc_time_depenent_loss(x0_pred_feature, orig_feature,
                                       timesteps=timesteps,
                                       version=pl_module.hparams.losses.identity_consistency_loss_version,
                                       max_timesteps=pl_module.hparams.sampler.num_train_timesteps,
                                       return_avg=False,
                                       )
        #混合损失加权计算
        order = float(pl_module.hparams.losses.identity_consistency_mix_loss_version.split('_')[1])

        if pl_module.hparams.losses.identity_consistency_loss_weight_start_bias > 0:
            weight_start = pl_module.hparams.losses.identity_consistency_loss_weight_start_bias
            assert weight_start < 1.0
        else:
            weight_start = 0.0

        weights = np.linspace(weight_start, 1, pl_module.hparams.sampler.num_train_timesteps+1)**order
        weights_tensor = torch.tensor(weights, dtype=cossim_loss_center.dtype, device=cossim_loss_center.device)
        mix_weights = weights_tensor[timesteps]

        cossim_loss = cossim_loss_center * mix_weights + cossim_loss_image * (1-mix_weights)
       #时间步裁剪 根据 time_cut_ratio，对损失的时间步进行裁剪，保证前 time_cut_index 的时间步不计入损失。
        if pl_module.hparams.losses.identity_consistency_loss_time_cut > 0:
            time_cut_ratio = pl_module.hparams.losses.identity_consistency_loss_time_cut
            time_cut_index = int(len(weights_tensor) * time_cut_ratio)
            cut_weight = torch.ones_like(weights_tensor)
            cut_weight[:time_cut_index] = 0
            cossim_loss = cossim_loss * cut_weight[timesteps]

        cossim_loss = cossim_loss.mean()

    elif pl_module.hparams.losses.identity_consistency_loss_source == 'id_image':
        orig_feature, _ = recognition_model(batch['id_image'])
        orig_feature_norm = torch.norm(orig_feature, 2, -1, keepdim=True)
        orig_feature = orig_feature / orig_feature_norm
        cossim_loss = calc_time_depenent_loss(x0_pred_feature, orig_feature,
                                              timesteps=timesteps,
                                              version=pl_module.hparams.losses.identity_consistency_loss_version,
                                              max_timesteps=pl_module.hparams.sampler.num_train_timesteps,
                                              )
    #计算空间一致性损失
    #如果启用了空间一致性损失，则计算 spatial（空间特征）的均值和方差与原始图像的差异损失。
     #使用 calc_time_depenent_loss 分别计算均值和方差的差异损失，并取平均值作为空间一致性损失 spatial_loss。
    if pl_module.hparams.losses.spatial_consistency_loss_lambda > 0.0:
        pred_mean, pred_var = extract_mean_var(spatial)
        orig_feature, orig_spatial = recognition_model(batch['image'])
        orig_mean, orig_var = extract_mean_var(orig_spatial)
        spat_mean_loss = calc_time_depenent_loss(pred_mean, orig_mean, timesteps=timesteps,
                                                 version=pl_module.hparams.losses.spatial_consistency_loss_version,
                                                 max_timesteps=pl_module.hparams.sampler.num_train_timesteps,
                                                 metric='l1')
        spat_var_loss = calc_time_depenent_loss(pred_var, orig_var, timesteps=timesteps,
                                                version=pl_module.hparams.losses.spatial_consistency_loss_version,
                                                max_timesteps=pl_module.hparams.sampler.num_train_timesteps,
                                                metric='l1')
        spatial_loss = (spat_mean_loss + spat_var_loss)/2
    else:
        spatial_loss = None

    return cossim_loss, spatial_loss


def extract_mean_var(spatial):
    spatial_feature = spatial[0]
    B, C, _, side = spatial_feature.shape
    patch_side = side // 2
    global_mean = nn.AvgPool2d(side, side)(spatial_feature).view(B, C, -1)
    global_var = global_mean - nn.AvgPool2d(side, side)(spatial_feature**2).view(B, C, -1)
    patch_mean = nn.AvgPool2d(patch_side, patch_side)(spatial_feature).view(B, C, -1)
    patch_var = patch_mean - nn.AvgPool2d(patch_side, patch_side)(spatial_feature**2).view(B, C, -1)
    mean_stat = torch.cat([global_mean, patch_mean], dim=2)
    var_stat = torch.cat([global_var, patch_var], dim=2)
    return mean_stat, var_stat


def mean_flat(tensor):
    if len(tensor.shape) == 1:
        return tensor
    return tensor.mean(dim=list(range(1, len(tensor.shape))))
