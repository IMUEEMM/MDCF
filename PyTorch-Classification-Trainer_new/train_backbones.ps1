$ErrorActionPreference = "Stop"

python train.py -c configs/config_vgg16.yaml
python train.py -c configs/config_ghostnet.yaml
python train.py -c configs/config_mobilenetv4.yaml
