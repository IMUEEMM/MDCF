#!/usr/bin/env bash
# https://github.com/Tencent/TNN/blob/master/doc/cn/user/onnx2tnn.md

model_name="rfb-face-mask-320-320"
#model_name="rfb_landm_face_320_320_freeze"
onnx_path="workspace/data/pretrained/onnx/"$model_name".onnx"
sim_onnx_path="workspace/data/pretrained/sim/"$model_name"_sim.onnx"
tnn_model="workspace/data/pretrained/tnn/"


# https://github.com/daquexian/onnx-simplifier
# pip3 install onnx-simplifier
# pip install --upgrade onnx
# python -m onnxsim path/to/src.onnx path/to/src_sim.onnx 0(不做check) --input-shape 1,112,112,3
python3 -m onnxsim  \
    $onnx_path \
    $sim_onnx_path \
    0 \
    --input-shape 1,3,320,320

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
    -half=0 \
    -o $tnn_model \

#python3 converter.py onnx2tnn \
# $onnx_path \
# -optimize \
# -v=v3.0 \
# -o $tnn_model


