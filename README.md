# MDCF

## Identity-preserving, emotion-faithful face synthesis via multi-dimensional conditional fusion

**Qi Guo · Kefan Li · Zhihui Wang**

*Applied Soft Computing* 201 (2026), 115593

How can a generator change a facial expression while keeping the same person recognizable? **Multi-Dimensional Conditional Fusion (MDCF)** separates the identity of a synthetic subject from the expression and appearance of a reference image. The resulting images can support two different tasks, face verification and emotion recognition.

[Pipeline](#pipeline) · [Synthesis](#run-synthesis) · [Recognition](#downstream-evaluation)

## Pipeline

[![MDCF pipeline with separate identity and reference encoders, conditional diffusion and training constraints](docs/mdcf-pipeline.png)](docs/mdcf-pipeline.png)

*Figure 2 from the paper. Follow the two inputs on the left through the fusion network in the center. The right side shows the supervision used during training.*

1. **Choose an identity.** An identity encoder extracts the facial structure that should stay consistent across generated images of one subject.
2. **Choose a reference.** A global representation captures overall appearance. Local features from a 5 × 5 grid retain smaller changes around the eyes, cheeks and mouth.
3. **Fuse the conditions.** Spatial, channel and semantic signals guide the diffusion U-Net at each denoising step. Training combines reconstruction, identity, perceptual and style constraints.
4. **Evaluate the generated data.** For face verification, group images by identity. For emotion recognition, organize them by the expression labels associated with their references.

## Run synthesis

The release splits the sample inputs and synthesis code across two directories. The commands below start at the repository root and point to both explicitly.

| Resource | Location |
| --- | --- |
| Example aligned faces | [Identity and style images](MDCF-master/MDCF/sample_images/) |
| Generate new identities | [Unconditional generation](MDCF-master/MDCF/stage1/unconditional_generation/README.md) |
| Prepare aligned references | [Style bank](MDCF-master/MDCF/stage1/style_bank/README.md) |
| Generator | [Synthesis](MDCF-master/MDCF_new/src/synthesis.py) · [Training](MDCF-master/MDCF_new/src/train.py) · [Hydra configurations](MDCF-master/MDCF_new/src/configs/) |

**Prerequisites.** Use a CUDA environment compatible with the [dependency list](MDCF-master/requirements.txt), including PyTorch Lightning 1.7.1 and Hydra 1.2.0. The synthesis script requires a compatible generator checkpoint and the auxiliary model weights and class centers named in its hyperparameters. The repository includes example images but does not bundle those weights.

In a fresh environment, install the dependencies and replace the two paths below with local paths. Check that the checkpoint's auxiliary paths resolve on your machine.

```bash
python -m pip install -r MDCF-master/requirements.txt
export DATA_ROOT="/absolute/path/to/data"
export CKPT="/absolute/path/to/generator.ckpt"
export PYTHONPATH="$PWD/MDCF-master/MDCF_new${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p generated_images
python MDCF-master/MDCF_new/src/synthesis.py \
  --ckpt_path "$CKPT" \
  --id_images_root "$PWD/MDCF-master/MDCF/sample_images/id_images/sample_57.png" \
  --style_images_root "$PWD/MDCF-master/MDCF/sample_images/style_images/man" \
  --num_subject 1 --num_image_per_subject 2 --batch_size 2 \
  --save_root "$PWD/generated_images"
```

To compare expressions, keep the identity image fixed and change the reference directory. Use images that you have permission to process. For training, review the [data and output paths](MDCF-master/MDCF_new/src/configs/paths/default.yaml) before starting a run.

## Downstream evaluation

| Task | What the evaluation measures | Implementation |
| --- | --- | --- |
| Face verification | Whether two portraits represent the same identity despite changes in expression or appearance | [AdaFace overview](AdaFace-master/README.md) · [Training guide](AdaFace-master/README_TRAIN.md) |
| Emotion recognition | Whether a classifier trained with synthetic faces can distinguish expressions | [Classification trainer](PyTorch-Classification-Trainer/README.md) |

The paper reports **86.83% mean verification accuracy** across LFW, CFP-FP, CPLFW, AgeDB and CALFW using 10,000 synthetic identities with 50 images each. The emotion recognition experiments cover four datasets and seven backbones. These figures describe the paper's evaluation protocol. The two-image example above only illustrates synthesis.

The synthesis implementation builds on [DCFace](https://github.com/mk-minchul/dcface).
