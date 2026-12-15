#!/usr/bin/env bash
# test picture
image_dir='data/test_image' # Test image directory
model_file="data/pretrained/mobilenet_v2_1.0_CrossEntropyLoss_20230313090258/model/latest_model_099_94.7200.pth" # model file
out_dir="output/" # Save test results
python demo.py --image_dir $image_dir --model_file $model_file --out_dir $out_dir

# Test video file
video_file="data/video-test.mp4" # Test video files, such as *.mp4, *.avi, etc.
model_file="data/pretrained/mobilenet_v2_1.0_CrossEntropyLoss_20230313090258/model/latest_model_099_94.7200.pth" # model file
out_dir="output/" # Save test results
#python demo.py --video_file $video_file --model_file $model_file --out_dir $out_dir


# test camera
video_file=0 # Test camera ID
model_file="data/pretrained/mobilenet_v2_1.0_CrossEntropyLoss_20230313090258/model/latest_model_099_94.7200.pth" # model file
out_dir="output/" # Save test results
#python demo.py --video_file $video_file --model_file $model_file --out_dir $out_dir
