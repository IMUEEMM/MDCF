# extra_visualizationnew.py (updated)
import pandas as pd
import torch
import numpy as np
import os
import cv2
from src.visualizations.sample_visual import render_condition
from tqdm import tqdm
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import heapq  # for merging top-k in chunks

def batched_label_name_list(batch_size, num_subject, num_image_per_subject, num_partition, partition_idx):
    labels = torch.tensor([[i] * num_image_per_subject for i in range(num_subject)]).view(-1)
    names = torch.arange(num_image_per_subject).repeat(num_subject)
    if num_partition > 1:
        labels = np.array_split(labels, num_partition)[partition_idx]
        names = np.array_split(names, num_partition)[partition_idx]
    labels_split = torch.split(labels, batch_size)
    names_split = torch.split(names, batch_size)
    return labels_split, names_split

class ListDatasetWithIndex(Dataset):
    def __init__(self, img_list, flip_color=True):
        super().__init__()
        self.img_list = img_list
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
        ])
        self.flip_color = flip_color

    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, idx):
        img = cv2.imread(self.img_list[idx])
        if img is None:
            raise ValueError(self.img_list[idx])
        img = img[:, :, :3]
        if self.flip_color:
            img = img[:, :, ::-1]
        img = Image.fromarray(img)
        img = self.transform(img)
        return img, idx

class StyleIdDataset(Dataset):
    def __init__(self, labels_splits, names_splits,
                 style_index_splits, id_index_splits,
                 style_dataset, id_dataset):
        super().__init__()
        self.labels_splits = labels_splits
        self.names_splits = names_splits
        self.style_index_splits = style_index_splits
        self.id_index_splits = id_index_splits
        self.style_dataset = style_dataset
        self.id_dataset = id_dataset

        assert len(self.labels_splits) == len(self.names_splits)
        assert len(self.labels_splits) == len(self.style_index_splits)
        assert len(self.labels_splits) == len(self.id_index_splits)

    def __len__(self):
        return len(self.labels_splits)

    def __getitem__(self, idx):
        labels = self.labels_splits[idx]
        names = self.names_splits[idx]

        id_indexes = self.id_index_splits[idx]
        id_images = torch.stack([self.id_dataset[i.item()][0] for i in id_indexes])

        style_indexes = self.style_index_splits[idx]
        style_images = [
            (batch['image'] if isinstance(batch, dict) else batch[0])
            for batch in [self.style_dataset[i.item()] for i in style_indexes]
        ]
        style_images = torch.stack(style_images)

        return id_images, style_images, labels, names


def style_image_sampler(style_sampling_method, num_image_per_subject, id_index_splits, names_splits,
                        id_dataset, style_dataset, pl_module, idx_splits=None):
    if 'feature_sim' in style_sampling_method:
        sim_df_path = '/media/data2/code/dcface-master/dcface/pretrained_models/simlist_ir_101_adaface_webface4m_faces_webface_112x112.pth'
        # Load similarity DataFrame on CPU to reduce GPU memory
        sim_df_dict = torch.load(sim_df_path, map_location='cpu')['similarity_df']

        # Prepare dataloader for id features
        id_dataloader = DataLoader(id_dataset, batch_size=32, num_workers=0, shuffle=False)
        topk_similar_centers_all = []

        # Extract center embeddings, convert to half precision on CPU to save memory
        center = pl_module.recognition_model.center.weight.data.half().cpu()
        chunk_size = 20000  # tune according to memory constraints

        with torch.no_grad():
            for id_batch in tqdm(id_dataloader, total=len(id_dataloader), desc='inferring id features'):
                imgs = id_batch[0].to(pl_module.device)
                id_feats, _ = pl_module.recognition_model(imgs)
                id_feats = id_feats.half() / id_feats.norm(dim=-1, keepdim=True).half()
                B, D = id_feats.shape

                # For each sample, collect (score, idx) pairs
                batch_candidates = [[] for _ in range(B)]
                for st in range(0, center.size(0), chunk_size):
                    ct = center[st:st+chunk_size].to(pl_module.device)
                    sims = (id_feats @ ct.t()).cpu()
                    vals, idxs = sims.topk(num_image_per_subject, dim=1)
                    for i in range(B):
                        for v, j in zip(vals[i].tolist(), idxs[i].tolist()):
                            batch_candidates[i].append((v, j + st))
                    del sims, vals, idxs
                    torch.cuda.empty_cache()

                # Final topk per sample
                for candidates in batch_candidates:
                    topk_pairs = heapq.nlargest(num_image_per_subject, candidates, key=lambda x: x[0])
                    indices = [idx for (_, idx) in topk_pairs]
                    topk_similar_centers_all.append(torch.tensor(indices, dtype=torch.int32))

                del id_feats, imgs, batch_candidates
                torch.cuda.empty_cache()

        # Build style_index_splits using topk centers
        style_index_splits = []
        for id_index_split, names_split in zip(id_index_splits, names_splits):
            batch_indices = []
            for id_index, name in zip(id_index_split, names_split):
                center_candidates = topk_similar_centers_all[id_index]
                if style_sampling_method == 'feature_sim_center:topk_sampling_top1':
                    center_idx = center_candidates[name % len(center_candidates)].item()
                    style_idx = sim_df_dict[center_idx].loc[0, 'data_index']
                else:
                    raise ValueError('Unknown sampling method')
                batch_indices.append(style_idx)
            style_index_splits.append(torch.tensor(batch_indices, dtype=torch.int32))

        # Free sim_df_dict after use
        del sim_df_dict
        import gc; gc.collect()
        torch.cuda.empty_cache()

    elif style_sampling_method == 'list':
        style_index_splits = []
        for labels_split, names_split in zip(id_index_splits, names_splits):
            batch_indices = [
                (label.item() * num_image_per_subject + name.item()) % len(style_dataset)
                for label, name in zip(labels_split, names_split)
            ]
            style_index_splits.append(torch.tensor(batch_indices, dtype=torch.int32))

    elif style_sampling_method == 'random':
        style_index_splits = []
        for id_index_split, _ in zip(id_index_splits, names_splits):
            batch_size = len(id_index_split)
            style_index_splits.append(torch.tensor(
                np.random.randint(0, len(style_dataset), size=batch_size), dtype=torch.int32
            ))

    else:
        raise ValueError('Unknown style_sampling_method')

    return style_index_splits


def dataset_generate(pl_module, style_dataset, id_dataset, num_image_per_subject,
                     num_subject=10000, batch_size=4, num_workers=0, save_root='./',
                     style_sampling_method='random', num_partition=1, partition_idx=0, writer=None):
    os.makedirs(save_root, exist_ok=True)
    labels_splits, names_splits = batched_label_name_list(
        batch_size, num_subject, num_image_per_subject, num_partition, partition_idx
    )
    id_index_splits = labels_splits
    style_index_splits = style_image_sampler(
        style_sampling_method, num_image_per_subject,
        id_index_splits, names_splits,
        id_dataset, style_dataset, pl_module
    )
    datagen_dataset = StyleIdDataset(
        labels_splits, names_splits,
        style_index_splits, id_index_splits,
        style_dataset, id_dataset
    )
    datagen_dataloader = DataLoader(
        datagen_dataset, batch_size=1, shuffle=False,
        num_workers=num_workers, collate_fn=lambda x: x[0]
    )

    for batch in tqdm(datagen_dataloader, total=len(datagen_dataloader), desc='Generating dataset'):
        id_images, style_images, labels, names = batch
        plotting_images = sample_batch(id_images, style_images, pl_module, seed=labels[0].item())
        for img, label, name in zip(plotting_images, labels, names):
            save_path = os.path.join(save_root, f"{label.item()}/{name.item()}.jpg")
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            cv2.imwrite(save_path, img)


def sample_batch(id_images, style_images, pl_module, seed=None):
    batch = {
        'image': style_images,
        'class_label': torch.arange(len(style_images)),
        'index': torch.arange(len(style_images)),
        'orig': style_images,
        'id_image': id_images
    }
    generator = torch.manual_seed(seed) if seed is not None else None
    pred = render_condition(
        batch, pl_module, sampler='ddim', between_zero_and_one=True,
        show_progress=False, generator=generator, mixing_batch=None,
        return_x0_intermediates=False
    )
    return (pred * 255)[:, :, :, ::-1]


