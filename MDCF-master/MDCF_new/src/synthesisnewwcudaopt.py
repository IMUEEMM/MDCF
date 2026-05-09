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
from src.visualizations.extra_visualizationnew import dataset_generate
from src.general_utils.os_utils import get_all_files
from src.visualizations.extra_visualizationnew import ListDatasetWithIndex
import numpy as np
from src.visualizations.record import Writer
import re

def natural_sort(l):
    convert = lambda text: int(text) if text.isdigit() else text.lower()
    alphanum_key = lambda key: [convert(c) for c in re.split('([0-9]+)', key)]
    return sorted(l, key=alphanum_key)


def main():

    parser = ArgumentParser()
    parser.add_argument('--ckpt_path', type=str, default='/media/data2/code/dcface-master/dcface/experiments/dcface/test_04-11_0/checkpoints/epoch_047.ckpt')
    parser.add_argument('--num_image_per_subject', type=int, default=50)
    parser.add_argument('--num_subject', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--batch_size', type=int, default=16
                        )
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--num_partition', type=int, default=10)
    parser.add_argument('--partition_idx', type=int, default=0)

    parser.add_argument('--save_root', type=str, default='/media/gq/A40BA5C01A2F41D31/dacface/webstyle/our4090')
    # parser.add_argument('--id_images_root', default='sample_images/id_images/2377.jpg')
    # parser.add_argument('--style_images_root', type=str, default='sample_images/style_images/combined')

    parser.add_argument('--id_images_root', default='/media/gq/A40BA5C01A2F41D31/dacface/unconditional_samplesgq_aligned')
    parser.add_argument('--style_images_root', type=str, default='/media/gq/A40BA5C01A2F41D31/dacface/raw_aligned_webface')

    parser.add_argument('--style_sampling_method', type=str, default='feature_sim_center:topk_sampling_topk',
                        choices=['random', 'feature_sim_center:topk_sampling_top1',
                                 'feature_sim_center:top1_sampling_topk', 'list'])
    parser.add_argument('--use_writer', action='store_true')

    args = parser.parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    args.id_images_root = os.path.join(root, args.id_images_root)
    args.style_images_root = os.path.join(root, args.style_images_root)

    ckpt = torch.load(os.path.join(root, args.ckpt_path))
    model_hparam = ckpt['hyper_parameters']
    model_hparam['unet_config']['params']['pretrained_model_path'] = os.path.join(root, model_hparam['unet_config']['params']['pretrained_model_path'])
    model_hparam['recognition']['ckpt_path'] = os.path.join(root, model_hparam['recognition']['ckpt_path'])
    model_hparam['recognition']['center_path'] = os.path.join(root, model_hparam['recognition']['center_path'])
    model_hparam['recognition_eval']['center_path'] = os.path.join(root, model_hparam['recognition_eval']['center_path'])

    model_hparam['_target_'] = 'src.trainernew.Trainer'
    model_hparam['_partial_'] = True

    # load pl_module实例化 pl_module
    pl_module: LightningModule = hydra.utils.instantiate(model_hparam)()
    print('Instantiated ', model_hparam['_target_'])
    pl_module.load_state_dict(ckpt['state_dict'], strict=True)
    pl_module.to('cuda')
    pl_module.eval()

    # load style dataset (training data
    #如果样式图像根目录为 'train'，则加载训练数据集配置并实例化 FaceDataModule 数据模块。

    if args.style_images_root == 'train':
        dataconfig = omegaconf.OmegaConf.create(model_hparam['datamodule'].keywords['keywords'])
        dataconfig['_target_'] = 'src.datamodules.face_datamodule.FaceDataModule'
        dataconfig['_partial'] = True
        datamodule: LightningDataModule = hydra.utils.instantiate(dataconfig)
        datamodule.setup()
        style_dataset = datamodule.data_train
        style_dataset.deterministic = True
    else:#否则，从指定路径加载样式图像列表，并将它们存储在 ListDatasetWithIndex 数据集中。
        style_images = get_all_files(args.style_images_root, extension_list=['.png', '.jpg', '.jpeg'])
        style_images = natural_sort(style_images)
        style_dataset = ListDatasetWithIndex(style_images, flip_color=True)
        assert len(style_dataset) > 0, args.style_images_root

    # load id images
    if os.path.isdir(args.id_images_root):
        id_images = get_all_files(args.id_images_root, extension_list=['.png', '.jpg', '.jpeg'])
        #若获取到的 id_images 数量小于参数 num_subject，则将 id_images 列表按比例扩充。
        print('len(id_images',len(id_images))
        if len(id_images) < args.num_subject-1:
            id_images = id_images * args.num_subject
        id_dataset = ListDatasetWithIndex(id_images, flip_color=True)
    elif os.path.isfile(args.id_images_root):#如果 id_images_root 是单一文件（非目录），!!!!!!
        #将 id_images 设置为一个列表，内容为该文件路径重复 style_dataset 的数量（即每个样式都有一张 ID 图像）。
        id_images = [args.id_images_root] * len(style_dataset)
        #args.num_image_per_subject 设置为样式数据集的长度，以确保每个主体的 ID 图像数与样式图像数一致。
        args.num_image_per_subject = len(style_dataset)
        id_dataset = ListDatasetWithIndex(id_images, flip_color=True)
    else:
        print('id_images_root is not a file or directory')
        raise ValueError(args.id_images_root)

    if args.save_root is None:
        runname_name = os.path.basename(args.ckpt_path).split('.')[0]
        id_name = os.path.basename(args.id_images_root).split('.')[0]
        style_dir_name = os.path.basename(args.style_images_root)
        args.save_root = os.path.join(root, 'generated_images', runname_name, f'id:{id_name}/sty:{args.style_sampling_method}_{style_dir_name}')
        os.makedirs(args.save_root, exist_ok=True)

    print('saving at {}'.format(args.save_root))
    if args.use_writer:
        if args.num_partition > 1:
            args.save_root = os.path.join(args.save_root, f"record_{args.partition_idx}-{args.num_partition}")
        else:
            args.save_root = os.path.join(args.save_root, 'record')
        print('using writer', args.save_root)
        writer = Writer(args.save_root)
    else:
        writer = None

    dataset_generate(pl_module, style_dataset, id_dataset,
                     num_image_per_subject=args.num_image_per_subject, num_subject=args.num_subject,
                     batch_size=args.batch_size, num_workers=args.num_workers, save_root=args.save_root,
                     style_sampling_method=args.style_sampling_method,
                     num_partition=args.num_partition, partition_idx=args.partition_idx, writer=writer)

    if args.use_writer:
        writer.close()

if __name__ == "__main__":
    main()
