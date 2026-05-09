#!/usr/bin/env python
"""
trainer_quality_v2.py
=====================

Patch utility that **injects MS-SSIM + LPIPS losses** (含“隔 N 步计算 LPIPS”逻辑)
以及重新平衡动态权重到你现有的 `trainernew.py` / `trainer_improved.py`.

Usage
-----
    python trainer_quality_v2.py --in trainernew.py --out trainer_quality_patched.py --lpips-every 2

Dependencies:
    pip install lpips pytorch-msssim
"""
import argparse
import re
from pathlib import Path
import textwrap

# ----------------------------------------------------------------------
# Regex helpers
# ----------------------------------------------------------------------
def insert_after(pattern: str, addition: str, content: str) -> str:
    match = re.search(pattern, content, flags=re.MULTILINE)
    if not match:
        raise ValueError(f"Pattern not found:\n{pattern}")
    idx = match.end()
    return content[:idx] + addition + content[idx:]

def ensure_imports(content: str) -> str:
    addition = textwrap.dedent("""        from pytorch_msssim import ms_ssim
        from src.losses.lpips import LPIPSLoss
    """)
    matches = list(re.finditer(r'^import .+$', content, flags=re.MULTILINE))
    if matches:
        last = matches[-1]
        idx = last.end()
        return content[:idx] + addition + content[idx:]
    else:
        return addition + content

def patch_init(content: str, lpips_every: int) -> str:
    pattern = r'def __init__\(.*?\):'
    match = re.search(pattern, content, flags=re.DOTALL)
    if not match:
        raise ValueError("__init__ not found")
    insert_code = textwrap.indent(textwrap.dedent(f"""        # Quality loss components (auto-injected)
        self.lpips_loss_fn = LPIPSLoss(net_type='vgg').eval()
        self.lpips_update_every = {lpips_every}
        self._last_lpips_value = None
    """), ' ' * 8)
    return insert_after(r'def __init__\(.*?\):[^\n]*\n', insert_code, content)

def patch_get_dynamic_weights(content: str) -> str:
    pattern = r'base_weights\s*=\s*\{'
    addition = textwrap.indent(textwrap.dedent("""        'ssim': 0.5,
        'lpips': 0.5,
    """), ' ' * 8)
    return insert_after(pattern, addition, content)

def patch_shared_step(content: str) -> str:
    pattern = r'# 获取动态权重.+?weights = self\.get_dynamic_weights\(\)'
    addition = textwrap.indent(textwrap.dedent("""            # ------------------ MS-SSIM & LPIPS ------------------ #
            try:
                ssim_loss = 1.0 - ms_ssim(noisy_norm_01, clean_norm_01, data_range=1.0, size_average=True)
                ssim_loss = torch.clamp(ssim_loss, 0.0, 1.0)
            except Exception as e:
                print(f"Error in SSIM loss: {e}")
                ssim_loss = torch.tensor(0.0, device=clean_images.device)

            if stage == 'train' and (self.global_step % self.lpips_update_every != 0):
                lpips_loss = self._last_lpips_value if self._last_lpips_value is not None else torch.tensor(0.0, device=clean_images.device)
                lpips_computed = False
            else:
                try:
                    lpips_loss = self.lpips_loss_fn(noisy_norm_01 * 2 - 1, clean_norm_01 * 2 - 1).mean()
                    self._last_lpips_value = lpips_loss.detach()
                    lpips_computed = True
                except Exception as e:
                    print(f"Error in LPIPS loss: {e}")
                    lpips_loss = torch.tensor(0.0, device=clean_images.device)
                    lpips_computed = False

            loss_dict[f'{stage}/ssim_loss'] = ssim_loss
            loss_dict[f'{stage}/lpips_loss'] = lpips_loss
            loss_dict[f'{stage}/lpips_calc'] = torch.tensor(float(lpips_computed))
    """), ' ' * 12)
    content = insert_after(pattern, addition, content)

    # terms
    pattern_terms = r'perceptual_term\s*=\s*.+'
    addition_terms = textwrap.indent(textwrap.dedent("""            ssim_term = ssim_loss * weights.get('ssim', 0.5)
            lpips_term = lpips_loss * weights.get('lpips', 0.5)
    """), ' ' * 12)
    content = insert_after(pattern_terms, addition_terms, content)

    # total loss
    pattern_total = r'total_loss\s*=\s*\('
    addition_sum = textwrap.indent(textwrap.dedent("""                + ssim_term
                + lpips_term
    """), ' ' * 12)
    content = insert_after(pattern_total, addition_sum, content)
    return content

def main():
    parser = argparse.ArgumentParser(description='Patch Trainer with MS-SSIM & LPIPS losses.')
    parser.add_argument('--in', dest='inp', required=True, help='Path to original trainer file')
    parser.add_argument('--out', dest='outp', required=True, help='Path to save patched trainer')
    parser.add_argument('--lpips-every', dest='lpips_every', type=int, default=2, help='Compute LPIPS every N steps')
    args = parser.parse_args()

    original = Path(args.inp).read_text(encoding='utf-8')
    modified = original
    modified = ensure_imports(modified)
    modified = patch_init(modified, args.lpips_every)
    modified = patch_get_dynamic_weights(modified)
    modified = patch_shared_step(modified)

    Path(args.outp).write_text(modified, encoding='utf-8')
    print(f'Patched file saved to {args.outp}')

if __name__ == '__main__':
    main()
