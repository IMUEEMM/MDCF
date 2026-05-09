import pandas as pd
import pyrootutils
import dotenv
import os
import torch
root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)
dotenv.load_dotenv(dotenv_path=root.parent.parent / '.env', override=True)
assert os.getenv('DATA_ROOT')
# assert os.path.isdir(os.getenv('DATA_ROOT'))

LOG_ROOT = str(root.parent.parent / 'experiments')
os.environ.update({'LOG_ROOT': LOG_ROOT})
os.environ.update({'PROJECT_TASK': root.stem})
os.environ.update({'REPO_ROOT': str(root.parent.parent)})

import hydra
from pytorch_lightning import LightningModule, LightningDataModule
from argparse import ArgumentParser
import omegaconf
from src.visualizations.extra_visualization import dataset_generate
from src.general_utils.os_utils import get_all_files
from src.visualizations.extra_visualizationradf import ListDatasetWithIndex
import numpy as np
from src.visualizations.record import Writer
import re

def natural_sort(l):
    convert = lambda text: int(text) if text.isdigit() else text.lower()
    alphanum_key = lambda key: [convert(c) for c in re.split('([0-9]+)', key)]
    return sorted(l, key=alphanum_key)


def main():
    parser = ArgumentParser()
    parser.add_argument('--ckpt_path', type=str,
                        default='/media/data2/code/dcface-master/dcface/experiments/dcface/test_06-24_0/checkpoints/epoch_009.ckpt')
    parser.add_argument('--num_image_per_subject', type=int, default=20)
    parser.add_argument('--num_subject', type=int, default=200)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--batch_size', type=int, default=30)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--num_partition', type=int, default=1)
    parser.add_argument('--partition_idx', type=int, default=0)
    parser.add_argument('--save_root', type=str, default='/media/gq/A40BA5C01A2F41D31/dacface/RaFD_style/624'
                                                         '')
    parser.add_argument('--id_images_root', default='/media/gq/A40BA5C01A2F41D31/dacface/unconditional_samplesgq_aligned1')
    parser.add_argument('--style_sampling_method', type=str, default='list',
                        choices=['random', 'feature_sim_center:topk_sampling_top1',
                                 'feature_sim_center:top1_sampling_topk', 'list'])
    parser.add_argument('--use_writer', action='store_true')

    args = parser.parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    args.id_images_root = os.path.join(root, args.id_images_root)

    # 加载模型
    ckpt = torch.load(os.path.join(root, args.ckpt_path))
    model_hparam = ckpt['hyper_parameters']
    model_hparam['unet_config']['params']['pretrained_model_path'] = os.path.join(root,
                                                                                  model_hparam['unet_config']['params'][
                                                                                      'pretrained_model_path'])
    model_hparam['recognition']['ckpt_path'] = os.path.join(root, model_hparam['recognition']['ckpt_path'])
    model_hparam['recognition']['center_path'] = os.path.join(root, model_hparam['recognition']['center_path'])
    model_hparam['recognition_eval']['center_path'] = os.path.join(root,
                                                                   model_hparam['recognition_eval']['center_path'])
    model_hparam['_target_'] = 'src.trainer.Trainer'
    model_hparam['_partial_'] = True

    pl_module: LightningModule = hydra.utils.instantiate(model_hparam)()
    print('Instantiated ', model_hparam['_target_'])
    pl_module.load_state_dict(ckpt['state_dict'], strict=True)
    pl_module.to('cuda')
    pl_module.eval()

    # 加载ID图像
    if os.path.isdir(args.id_images_root):
        id_images = get_all_files(args.id_images_root, extension_list=['.png', '.jpg', '.jpeg'])
        if len(id_images) < args.num_subject:
            id_images = id_images * args.num_subject
        id_dataset = ListDatasetWithIndex(id_images, flip_color=True)
    elif os.path.isfile(args.id_images_root):
        id_images = [args.id_images_root] * args.num_image_per_subject
        id_dataset = ListDatasetWithIndex(id_images, flip_color=True)
    else:
        print('id_images_root is not a file or directory')
        raise ValueError(args.id_images_root)

    # 循环处理1m到6m的style roots
    for i in range(0, 8):
        # 设置当前的style_images_root
        style_images_root = f'/media/gq/A40BA5C01A2F41D31/dacface/RaFDsource/emotion_{i}'
        style_images_root = os.path.join(root, style_images_root)

        # 设置对应的save_root
        save_root = os.path.join(args.save_root, f'style_{i}m')
        os.makedirs(save_root, exist_ok=True)
        print(f'Processing style root: {style_images_root}, saving to: {save_root}')

        # 加载style_dataset
        style_images = get_all_files(style_images_root, extension_list=['.png', '.jpg', '.jpeg'])
        style_images = natural_sort(style_images)
        style_dataset = ListDatasetWithIndex(style_images, flip_color=True)
        assert len(style_dataset) > 0, f"No images found in {style_images_root}"

        # 如果ID图像是单个文件，调整id_images数量与style_dataset一致
        if os.path.isfile(args.id_images_root):
            id_images = [args.id_images_root] * len(style_dataset)
            id_dataset = ListDatasetWithIndex(id_images, flip_color=True)
            args.num_image_per_subject = len(style_dataset)

        # 设置writer（如果启用）
        if args.use_writer:
            writer_save_root = os.path.join(save_root, 'record')
            writer = Writer(writer_save_root)
            print(f'Using writer, saving records to: {writer_save_root}')
        else:
            writer = None

        # 调用dataset_generate生成图像
        dataset_generate(pl_module, style_dataset, id_dataset,
                         num_image_per_subject=args.num_image_per_subject, num_subject=args.num_subject,
                         batch_size=args.batch_size, num_workers=args.num_workers, save_root=save_root,
                         style_sampling_method=args.style_sampling_method,
                         num_partition=args.num_partition, partition_idx=args.partition_idx, writer=writer)

        # 关闭writer（如果使用）
        if args.use_writer:
            writer.close()


if __name__ == "__main__":
    main()
