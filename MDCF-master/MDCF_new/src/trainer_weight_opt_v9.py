# ───────────────────────────  src/trainer_weight_opt_v8.py  ───────────────────────────
import os
from functools import partial
from typing import Any, List
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.utilities.distributed import rank_zero_only
import torchmetrics
from torchvision import models                                    # ← 新增

from src.diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from src.diffusers.schedulers.scheduling_ddim import DDIMScheduler
from src.diffusers.training_utils import EMAModel
from src.general_utils.os_utils import copy_project_files
from src.general_utils.op_utils import count_params
from src.models import model_helpernew as  model_helper                             # baseline import
from src.models.conditioner import make_condition
from src.recognition.external_mappingnew import make_external_mapping
from src.recognition.label_mapping import make_label_mapping
from src.recognition.recognition_helper import (
    RecognitionModel,
    make_recognition_model,
    same_config,
    disabled_train,
)

from src.losses.consistency_loss import calc_identity_consistency_loss


class Trainer(pl.LightningModule):
    """
    Diffusion-based face generator  -- with inline perceptual / feature-matching losses.
    """

    # ──────────────────────────────────────────────────────────────────────
    #  Init
    # ──────────────────────────────────────────────────────────────────────
    def __init__(
        self,
        datamodule=None,
        unet_config=None,
        optimizer=None,
        paths=None,
        sampler=None,
        ckpt_path=None,
        *args,
        **kwargs,
    ):
        self.save_hyperparameters(logger=False)
        super().__init__()

        # ---------- Main network and EMA ----------
        self.model = model_helper.make_unet(unet_config)
        self.ema_model = EMAModel(self.model, inv_gamma=1.0, power=3 / 4, max_value=0.9999)
        count_params(self.model, verbose=True)

        # ---------- record metric ----------
        self.valid_loss_metric = torchmetrics.MeanMetric()
       
        # ---------- scheduler ----------
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=sampler["num_train_timesteps"],
            beta_start=sampler["beta_start"],
            beta_end=sampler["beta_end"],
            variance_type=sampler["variance_type"],
            tensor_format="pt",
        )
        self.noise_scheduler_ddim = DDIMScheduler(
            num_train_timesteps=sampler["num_train_timesteps"],
            beta_start=sampler["beta_start"],
            beta_end=sampler["beta_end"],
            tensor_format="pt",
        )

        # ---------- Identify model ----------
        self.recognition_model: RecognitionModel = make_recognition_model(self.hparams.recognition)
        if same_config(
            self.hparams.recognition,
            self.hparams.recognition_eval,
            skip_keys=["return_spatial", "center_path"],
        ):
            self.recognition_model_eval = self.recognition_model
        else:
            self.recognition_model_eval = make_recognition_model(self.hparams.recognition_eval)

        # ---------- Other auxiliary modules ----------
        self.label_mapping = make_label_mapping(self.hparams.label_mapping, self.hparams.unet_config)
        self.external_mapping = make_external_mapping(self.hparams.external_mapping, self.hparams.unet_config)

        # ---------- VGG16 slices (for sensing loss) ----------
        self._build_vgg16_slices()

        # ---------- Freeze UNet (if needed) ----------
        if self.hparams.unet_config["freeze_unet"]:
            print("freeze unet")
            self.model = self.model.eval()
            self.model.train = partial(disabled_train, self=self.model)
            for p in self.model.parameters():
                p.requires_grad_(False)

    # ──────────────────────────────────────────────────────────────────────
    #  VGG construction (multi-scale perceptual features)
    # ──────────────────────────────────────────────────────────────────────
    def _build_vgg16_slices(self):
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_FEATURES).features.eval()
        layer_map = {"relu1_2": 4, "relu2_2": 9, "relu3_3": 16, "relu4_3": 23}
        self.vgg_slices = nn.ModuleList()
        start = 0
        for name in ("relu1_2", "relu2_2", "relu3_3", "relu4_3"):
            end = layer_map[name]
            self.vgg_slices.append(vgg[start : end + 1])
            start = end + 1
        for p in self.vgg_slices.parameters():
            p.requires_grad_(False)
        
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.register_buffer("vgg_mean", mean)
        self.register_buffer("vgg_std", std)

    # ──────────────────────────────────────────────────────────────────────
    #  Optimizer
    # ──────────────────────────────────────────────────────────────────────
    def get_parameters(self):
        params = [] if self.hparams.unet_config["freeze_unet"] else list(self.model.parameters())
        if self.external_mapping is not None:
            params += list(self.external_mapping.parameters())
        if self.label_mapping is not None:
            params += list(self.label_mapping.parameters())
        return params

    def configure_optimizers(self):
        opt = self.hparams.optimizer.optimizer_model(params=self.get_parameters())
        return [opt], []

    # ──────────────────────────────────────────────────────────────────────
    #  Hooks
    # ──────────────────────────────────────────────────────────────────────
    @property
    def num_samples(self):
        return self.global_step * self.hparams.datamodule.keywords["total_gpu_batch_size"]

    @rank_zero_only
    def on_train_start(self):
        if self.current_epoch == 0:
            os.makedirs(self.hparams.paths.output_dir, exist_ok=True)
            copy_project_files(self.hparams.paths.root_dir, self.hparams.paths.output_dir)

    # ──────────────────────────────────────────────────────────────────────
    #  conditional encoding
    # ──────────────────────────────────────────────────────────────────────
    def get_encoder_hidden_states(self, batch, batch_size=None):
        enc = make_condition(
            pl_module=self,
            condition_type=self.hparams.unet_config.params["condition_type"],
            condition_source=self.hparams.unet_config.params["condition_source"],
            batch=batch,
        )
        if batch_size and enc:
            for k, v in enc.items():
                if v is not None:
                    enc[k] = v[:batch_size]
        return enc

    # ──────────────────────────────────────────────────────────────────────
    #  Core forward
    # ──────────────────────────────────────────────────────────────────────
    # trainer_weight_opt_v9.py Modified shared_step method
    def shared_step(self, batch, stage="train", optimizer_idx=0):
        clean = batch["image"]
        noise = torch.randn_like(clean)
        bsz = clean.size(0)

        t = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps,
            (bsz,),
            device=clean.device,
        ).long()

        noisy = self.noise_scheduler.add_noise(clean, noise, t)
        enc_states = self.get_encoder_hidden_states(batch)
        noise_pred = self.model(noisy, t, encoder_hidden_states=enc_states).sample

        loss_dict = {}
        Λ = self.hparams.losses

        # 1. MSE
        mse = F.mse_loss(noise_pred, noise)
        loss_dict["mse"] = mse

        # 2. loss of identity
        if Λ.identity_consistency_loss_lambda > 0:
            id_loss, spatial_loss = calc_identity_consistency_loss(
                eps=noise_pred,
                timesteps=t,
                noisy_images=noisy,
                batch=batch,
                pl_module=self,
            )
            loss_dict["id"] = id_loss
            spatial_loss = spatial_loss if spatial_loss is not None else torch.zeros_like(id_loss)
            loss_dict["spatial"] = spatial_loss
        else:
            id_loss = torch.zeros_like(mse)
            spatial_loss = torch.zeros_like(mse)

        # 3. Calculate x0_pred (calculate consistently to avoid duplication).
        alphas_cumprod = self.noise_scheduler.alphas_cumprod.to(clean.device)
        alpha_prod_t = alphas_cumprod[t].view(-1, 1, 1, 1)
        x0_pred = (noisy - noise_pred * (1 - alpha_prod_t).sqrt()) / alpha_prod_t.sqrt()
        x0_pred = x0_pred.clamp(-1, 1)

        # 4. Improved perceptual loss (with time-dependent weights)
        if Λ.perceptual_loss_lambda > 0:
           
            time_weight = 1.0 - (t.float() / self.noise_scheduler.config.num_train_timesteps)
            time_weight = time_weight.view(-1, 1, 1, 1)

            x0_vgg = (x0_pred + 1) * 0.5
            clean_vgg = (clean + 1) * 0.5
            x0_vgg = (x0_vgg - self.vgg_mean) / self.vgg_std
            clean_vgg = (clean_vgg - self.vgg_mean) / self.vgg_std

            perceptual = 0.0
            weights = [1.0, 0.5, 0.25, 0.125]  
            for i, slice_ in enumerate(self.vgg_slices):
                x0_vgg = slice_(x0_vgg)
                clean_vgg = slice_(clean_vgg)
                perceptual += weights[i] * F.l1_loss(x0_vgg, clean_vgg)
            perceptual = perceptual / sum(weights)
            perceptual = perceptual * time_weight.mean() 
        else:
            perceptual = torch.zeros_like(mse)
        loss_dict["perceptual"] = perceptual

        # 5. Improved feature matching loss
        if Λ.feature_matching_loss_lambda > 0:
           
            fm_loss = 0.0

            
            mean_p = x0_pred.mean(dim=(2, 3))
            mean_t = clean.mean(dim=(2, 3))
            std_p = x0_pred.std(dim=(2, 3))
            std_t = clean.std(dim=(2, 3))
            fm_loss += F.l1_loss(mean_p, mean_t) + F.l1_loss(std_p, std_t)

            
            h, w = x0_pred.shape[2:]
            x0_patches = x0_pred.unfold(2, h // 2, h // 2).unfold(3, w // 2, w // 2)
            clean_patches = clean.unfold(2, h // 2, h // 2).unfold(3, w // 2, w // 2)

            local_mean_p = x0_patches.mean(dim=(4, 5))
            local_mean_t = clean_patches.mean(dim=(4, 5))
            fm_loss += 0.5 * F.l1_loss(local_mean_p, local_mean_t)

        else:
            fm_loss = torch.zeros_like(mse)
        loss_dict["fm"] = fm_loss

        # 6. Total loss (adjusted weight)
        total = (
                Λ.mse_loss_lambda * mse
                + Λ.identity_consistency_loss_lambda * id_loss
                + Λ.spatial_consistency_loss_lambda * spatial_loss
                + Λ.perceptual_loss_lambda * perceptual
                + Λ.feature_matching_loss_lambda * fm_loss
        )
        loss_dict["total"] = total

        
        return total
    # ──────────────────────────────────────────────────────────────────────
    #  Lightning steps
    # ──────────────────────────────────────────────────────────────────────
    def training_step(self, batch, batch_idx):
        loss = self.shared_step(batch, stage="train")
        if self.hparams.use_ema:
            if self.ema_model.averaged_model.device != self.device:
                self.ema_model.averaged_model.to(self.device)
            self.ema_model.step(self.model)
            self.log("ema_decay", self.ema_model.decay, prog_bar=True, on_step=True)
        return loss

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        _ = self.shared_step(batch, stage="val")
        self.valid_loss_metric.update(_.detach())

    def validation_epoch_end(self, outputs):
        self.log("val/mse_loss", self.valid_loss_metric.compute())
        self.valid_loss_metric.reset()

    def test_step(self, batch, batch_idx):
        self.validation_step(batch, batch_idx)

    # Direct forwarding is prohibited
    def forward(self, *args, **kwargs):
        raise RuntimeError("Use diffusion sampling scripts for inference.")

    # ──────────────────────────────────────────────────────────────────────
    #  Other auxiliary attributes
    # ──────────────────────────────────────────────────────────────────────
    @property
    def x_T_size(self):
        in_c = self.hparams.unet_config.params.in_channels
        img_sz = self.hparams.unet_config.params.image_size
        return [in_c, img_sz, img_sz]
