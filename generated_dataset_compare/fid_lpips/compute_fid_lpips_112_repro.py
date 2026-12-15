import os
import csv
import json
import time
import math
import random
import argparse
from typing import List, Tuple, Dict

import numpy as np
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import torch
from torchvision import transforms
import lpips
from tqdm import tqdm
from cleanfid import fid

VALID_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def is_image_file(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in VALID_EXTS


def list_images_recursive(folder: str) -> List[str]:
    paths = []
    for root, _, files in os.walk(folder):
        for f in files:
            p = os.path.join(root, f)
            if is_image_file(p):
                paths.append(p)
    paths.sort()
    return paths


class ImageLoader:
    def __init__(self, image_size: int):
        self.tf = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

    def __call__(self, path: str):
        img = Image.open(path).convert('RGB')
        return self.tf(img)


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def ensure_custom_stats(stats_name: str, real_dir: str, device: str) -> str:
    # test_stats_exists checks for <name>_clean_custom_na.npz
    if fid.test_stats_exists(stats_name, mode='clean'):
        return 'custom'
    print(f"[FID] custom stats '{stats_name}' not found. Creating from: {real_dir}")
    fid.make_custom_stats(name=stats_name, fdir=real_dir, mode='clean')
    if not fid.test_stats_exists(stats_name, mode='clean'):
        raise FileNotFoundError(
            f"Failed to create clean-fid custom stats for '{stats_name}' from '{real_dir}'."
        )
    return 'custom'


def compute_fid_score(
    syn_dir: str,
    real_dir: str,
    stats_name: str,
    device: str,
    num_workers: int,
    batch_size: int,
    use_folder_fallback: bool,
) -> Tuple[float, str]:
    try:
        ensure_custom_stats(stats_name, real_dir, device)
        score = fid.compute_fid(
            fdir1=syn_dir,
            dataset_name=stats_name,
            dataset_split='custom',
            dataset_res='na',
            mode='clean',
            device=device,
            num_workers=num_workers,
            batch_size=batch_size,
        )
        return float(score), 'custom_stats'
    except Exception as e:
        if not use_folder_fallback:
            raise RuntimeError(f"FID with custom stats failed: {e}") from e
        print(f"[FID] custom-stats mode failed. Falling back to folder-vs-folder. Reason: {e}")
        score = fid.compute_fid(
            fdir1=syn_dir,
            fdir2=real_dir,
            mode='clean',
            device=device,
            num_workers=num_workers,
            batch_size=batch_size,
        )
        return float(score), 'folder_fallback'


def make_pairs_intra(paths: List[str], n_pairs: int, rng: random.Random) -> List[Tuple[str, str]]:
    if len(paths) < 2:
        raise ValueError('Need at least 2 images to compute LPIPS-intra.')
    pairs = []
    for _ in range(n_pairs):
        i, j = rng.sample(range(len(paths)), 2)
        pairs.append((paths[i], paths[j]))
    return pairs


def make_pairs_cross(real_paths: List[str], syn_paths: List[str], n_pairs: int, rng: random.Random) -> List[Tuple[str, str]]:
    if len(real_paths) < 1 or len(syn_paths) < 1:
        raise ValueError('Need at least 1 image in both real and synthetic sets for LPIPS-real2syn.')
    pairs = []
    for _ in range(n_pairs):
        i = rng.randrange(len(real_paths))
        j = rng.randrange(len(syn_paths))
        pairs.append((real_paths[i], syn_paths[j]))
    return pairs


def compute_lpips_from_pairs(
    pairs: List[Tuple[str, str]],
    loader: ImageLoader,
    lpips_model,
    device: str,
    batch_size: int,
    desc: str,
) -> Tuple[float, int]:
    scores = []
    used = 0
    for start in tqdm(range(0, len(pairs), batch_size), desc=desc, leave=False):
        batch = pairs[start:start + batch_size]
        x_list, y_list = [], []
        for p1, p2 in batch:
            try:
                x_list.append(loader(p1))
                y_list.append(loader(p2))
            except Exception:
                continue
        if not x_list:
            continue
        x = torch.stack(x_list, dim=0).to(device, non_blocking=True)
        y = torch.stack(y_list, dim=0).to(device, non_blocking=True)
        with torch.no_grad():
            d = lpips_model(x, y)
        d = d.view(-1).detach().cpu().numpy().astype(np.float64)
        scores.append(d)
        used += len(d)
    if used == 0:
        return float('nan'), 0
    return float(np.concatenate(scores).mean()), used


def read_completed(output_csv: str) -> set:
    done = set()
    if not os.path.exists(output_csv):
        return done
    with open(output_csv, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            done.add(row['Dataset'])
    return done


def append_row(output_csv: str, row: Dict[str, object]) -> None:
    ensure_parent_dir(output_csv)
    file_exists = os.path.exists(output_csv)
    with open(output_csv, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def save_manifest(path: str, payload: Dict[str, object]) -> None:
    ensure_parent_dir(path)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def parse_named_datasets(args) -> Dict[str, str]:
    datasets = {}
    for item in args.dataset:
        if '=' not in item:
            raise ValueError(f"Invalid --dataset '{item}'. Use NAME=/path/to/dir")
        name, path = item.split('=', 1)
        name, path = name.strip(), path.strip()
        if not name or not path:
            raise ValueError(f"Invalid --dataset '{item}'. Use NAME=/path/to/dir")
        datasets[name] = path

    if args.mdcf_dir:
        datasets['MDCF'] = args.mdcf_dir
    if args.synface_dir:
        datasets['SynFace'] = args.synface_dir
    if args.digiface_dir:
        datasets['DigiFace'] = args.digiface_dir
    if args.dcface_dir:
        datasets['DCFace'] = args.dcface_dir
    if not datasets:
        raise ValueError('No synthetic dataset provided.')
    return datasets


def main():
    parser = argparse.ArgumentParser(description='Reproducible FID + LPIPS evaluation with 112x112 preprocessing.')
    parser.add_argument('--real_dir', required=True, help='Path to real dataset directory.')
    parser.add_argument('--real_stats_name', default='real_webface', help='Name of clean-fid custom stats.')

    parser.add_argument('--dataset', action='append', default=[], help='Generic dataset input: NAME=/path/to/dir. Can repeat.')
    parser.add_argument('--mdcf_dir', default='')
    parser.add_argument('--synface_dir', default='')
    parser.add_argument('--digiface_dir', default='')
    parser.add_argument('--dcface_dir', default='')

    parser.add_argument('--output_csv', required=True, help='CSV file to append/save results.')
    parser.add_argument('--image_size', type=int, default=112, help='All images are resized to this square size for LPIPS.')
    parser.add_argument('--n_pairs', type=int, default=5000, help='Number of random pairs for each LPIPS metric.')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for FID feature extraction.')
    parser.add_argument('--lpips_batch_size', type=int, default=128, help='Batch size for LPIPS pair scoring.')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of workers for clean-fid.')
    parser.add_argument('--seed', type=int, default=42, help='Global seed for reproducibility.')
    parser.add_argument('--resume', action='store_true', help='Skip datasets already present in CSV.')
    parser.add_argument('--use_folder_fallback', action='store_true', help='If custom-stats FID fails, fallback to folder-vs-folder FID.')
    parser.add_argument('--lpips_net', default='alex', choices=['alex', 'vgg', 'squeeze'], help='LPIPS backbone.')

    args = parser.parse_args()

    set_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[Init] device={device}")
    print(f"[Init] image_size={args.image_size}, seed={args.seed}")

    datasets = parse_named_datasets(args)
    completed = read_completed(args.output_csv) if args.resume else set()

    manifest = {
        'real_dir': args.real_dir,
        'real_stats_name': args.real_stats_name,
        'datasets': datasets,
        'image_size': args.image_size,
        'n_pairs': args.n_pairs,
        'fid_batch_size': args.batch_size,
        'lpips_batch_size': args.lpips_batch_size,
        'num_workers': args.num_workers,
        'seed': args.seed,
        'resume': args.resume,
        'use_folder_fallback': args.use_folder_fallback,
        'lpips_net': args.lpips_net,
        'device': device,
    }
    manifest_path = os.path.splitext(args.output_csv)[0] + '_manifest.json'
    save_manifest(manifest_path, manifest)

    print('[Scan] scanning real dataset images...')
    real_paths = list_images_recursive(args.real_dir)
    if not real_paths:
        raise FileNotFoundError(f'No images found under real_dir: {args.real_dir}')
    print(f"[Scan] real images found: {len(real_paths)}")

    loader = ImageLoader(args.image_size)
    lpips_model = lpips.LPIPS(net=args.lpips_net).to(device)
    lpips_model.eval()

    dataset_items = list(datasets.items())
    outer_bar = tqdm(dataset_items, desc='Datasets', position=0)
    for name, syn_dir in outer_bar:
        outer_bar.set_postfix_str(name)
        if args.resume and name in completed:
            print(f"[Resume] skip completed dataset: {name}")
            continue
        if not os.path.isdir(syn_dir):
            print(f"[Skip] dataset dir not found: {name} -> {syn_dir}")
            continue

        t0 = time.time()
        print('\n' + '=' * 80)
        print(f"[Dataset] {name}")
        print(f"[Path] {syn_dir}")

        syn_paths = list_images_recursive(syn_dir)
        if not syn_paths:
            print(f"[Skip] no images found for dataset: {name}")
            continue
        print(f"[Scan] synthetic images found: {len(syn_paths)}")

        fid_score, fid_mode = compute_fid_score(
            syn_dir=syn_dir,
            real_dir=args.real_dir,
            stats_name=args.real_stats_name,
            device=device,
            num_workers=args.num_workers,
            batch_size=args.batch_size,
            use_folder_fallback=args.use_folder_fallback,
        )
        print(f"[FID] {fid_score:.6f} ({fid_mode})")

        rng_intra = random.Random(args.seed + 1000)
        intra_pairs = make_pairs_intra(syn_paths, args.n_pairs, rng_intra)
        lpips_intra, used_intra = compute_lpips_from_pairs(
            intra_pairs,
            loader,
            lpips_model,
            device,
            args.lpips_batch_size,
            desc=f'{name} LPIPS-intra',
        )
        print(f"[LPIPS-intra] {lpips_intra:.6f} (used {used_intra}/{args.n_pairs} pairs)")

        rng_cross = random.Random(args.seed + 2000)
        cross_pairs = make_pairs_cross(real_paths, syn_paths, args.n_pairs, rng_cross)
        lpips_r2s, used_r2s = compute_lpips_from_pairs(
            cross_pairs,
            loader,
            lpips_model,
            device,
            args.lpips_batch_size,
            desc=f'{name} LPIPS-real2syn',
        )
        print(f"[LPIPS-real2syn] {lpips_r2s:.6f} (used {used_r2s}/{args.n_pairs} pairs)")

        elapsed = time.time() - t0
        row = {
            'Dataset': name,
            'SynDir': syn_dir,
            'RealDir': args.real_dir,
            'FID↓': f'{fid_score:.6f}',
            'LPIPS-intra↑': f'{lpips_intra:.6f}',
            'LPIPS-real2syn↓': f'{lpips_r2s:.6f}',
            'SynCount': len(syn_paths),
            'RealCount': len(real_paths),
            'PairsRequested': args.n_pairs,
            'PairsUsedIntra': used_intra,
            'PairsUsedReal2Syn': used_r2s,
            'ImageSize': args.image_size,
            'FIDBatchSize': args.batch_size,
            'LPIPSBatchSize': args.lpips_batch_size,
            'NumWorkers': args.num_workers,
            'LPIPSNet': args.lpips_net,
            'FIDMode': fid_mode,
            'Seed': args.seed,
            'ElapsedSec': f'{elapsed:.2f}',
        }
        append_row(args.output_csv, row)
        print(f"[Save] appended to CSV: {args.output_csv}")
        print(f"[Time] {elapsed:.2f} sec")

    print('\n[Done] evaluation finished.')
    print(f"[Done] CSV: {args.output_csv}")
    print(f"[Done] Manifest: {manifest_path}")


if __name__ == '__main__':
    main()
