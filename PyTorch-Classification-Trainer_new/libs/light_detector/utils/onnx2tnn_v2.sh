#!/usr/bin/env bash

#docker run --rm --volume=$(pwd):/opt/TNN/tools/onnx2tnn/onnx-converter/workspace  -it tnn-convert:latest  /bin/bash
#cd /opt/TNN/tools/onnx2tnn/onnx-converter
#bash workspace/utils/convert_tools/onnx2tnn.sh


model_name="model_model_mobilenet_v2_193_0.9415"
onnx_path="workspace/"$model_name".onnx"
sim_onnx_path="workspace/"$model_name"_sim.onnx"
tnn_model="workspace/"


# https://github.com/daquexian/onnx-simplifier
# pip3 install onnx-simplifier
# pip install --upgrade onnx
# python -m onnxsim path/to/src.onnx path/to/src_sim.onnx 0 --input-shape 1,112,112,3
python3 -m onnxsim  \
    $onnx_path \
    $sim_onnx_path \
    0 \
    --input-shape 1,3,256,256

onnx_path=$sim_onnx_path


# https://github.com/Tencent/TNN/blob/master/doc/cn/user/onnx2tnn.md
#python3 converter.py onnx2tnn \
#    $onnx_path  \
#    -optimize \
#    -v=v3.0 \
#    -o $tnn_model \
#    -align \
#    -input_file in.txt \
#    -ref_file ref.txt


python3 onnx2tnn.py \
    $onnx_path \
    -version=v3.0 \
    -optimize=1 \
    -half=1 \
    -o $tnn_model \
#####################################################
#Parameter Description:
#-version
#Model version number, for easy tracking in subsequent algorithms
#-optimize
#1 (default, enabled): Used for lossless fusion optimization of the model, such as BN+Scale, f fusion into the Conv layer;
#0: If fusion errors occur, try setting this value.
#-half
#1: Convert to FP16 model storage to reduce model size.
#0 (default, disabled): Store as an FP32 model.
#Note: Whether to use FP16 for actual computation depends on the characteristics of each platform. Mobile GPUs currently only support FP16 operations.
#-o
#output_dir: Specifies the folder path for storing the TNN model. This folder must exist.
#-input_shape
#The shape of the model input, used for dynamic batching of the model.
#####################################################
