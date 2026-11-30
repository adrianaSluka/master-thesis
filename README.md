# Mitigating Sim-to-Real Gap in Fixed-Wing Drone Pose Estimation

In this master's thesis, we adapt an instance-level deep learning pipeline for 6DoF pose estimation from monocular RGB images to fixed-wing UAVs. The work addresses two sources of domain shift: the shift from the benchmark objects and scenes the pipeline was designed for to aerial targets, and the shift from synthetic training data to real-world imagery. We investigate approaches to sim-to-real transfer that narrow this gap, evaluating on real open-source data.

![demo1](assets/000081_6d.jpg)
![demo2](assets/000119_6d_real.jpg)

## Results
The main benchmark for RGB-only rigid-body pose estimation, [BOP: Benchamark for 6D Object Pose Estimation](https://bop.felk.cvut.cz/home/), evaluates methods on datasets of predefined objects, so no published results exist for comparable approaches applied to drones. The table below therefore compares three sets of metrics for the same model:

1. results on the BOP leaderboard objects, as submitted by the model's authors (on standard BOP data);
2. results of our approach after adaptation to fixed-wing UAVs, evaluated on our synthetically generated data;
3. results after sim-to-real transfer on manually labeled open-source data.

| Source           | AR(BOP)  | AR(ADD) |
|------------------|----------|---------|
| Synthetic data   | 0.98     | 0.97    |
| Real data        | 0.77     | 0.71    |
| BOP leaderboard  | 0.77     | -       |

## Approach

The project consists of next parts:
1. Synthetic data generation pipeline with various randomization techniques using NVIDIA's Isaac Sim
3. Camera intrinsics estimation using COLMAP's Structure-from-Motion
4. Real-world dataset preparation
5. Manual labeling of real data using custom Python script based on PnP solver in Blender
6. YOLOv11 training for detection
7. Pose estimation model (HCCEPose) training for pose estimation

![general_pipeline](assets/pipeline.png)

## Dataset

Dataset consists of two parts: synthetic and real. Resulting synthetic dataset consist of 44,000 images, 2,000 of which are used as hard negatives to train detector correctly. During generation part aggressive appearance randomizations were applied (position, light, color, background) to make the model robust to these factors during sim-to-real transfer. The pipeline for data generation is illustrated below:
![data_gen_pipeline](assets/data_gen_pipeline.png)

Real world dataset consists of 449 images which are screenshots from the open source videos and is used only as a test set. Each image was manually annotated with a custom add-on in Blender using EPnP solver with at least 4 keypoints. 

Datasets can be found on HuggingFace: [purely data](https://huggingface.co/datasets/AdrianaSl/skywalker-drone-bop) and [data along with best weights for detector and pose estimation models](https://huggingface.co/datasets/AdrianaSl/skywalker-drone-full) (on demand)

## Installation

​```bash
git clone https://github.com/username/uav-pose-estimation.git
cd uav-pose-estimation
pip install -r requirements.txt
​```

## Usage
Both data generation and model training was run on NVIDIA RTX 5090 GPU (128 GB VRAM, CUDA 13.0) with Ubuntu 22.04 - for data generation one GPU core was used, YOLOv11 and HCCEPose were trainied on 4 GPU cores.

​```bash
# Training
pip install -r requirements.txt
python train.py --config configs/default.yaml
# TBC

# Inference
pip install -r requirements-inference.txt
python predict.py --image path/to/image.jpg --weights checkpoints/best.pth
# TBC
​```

## Project Structure

​```
├── isaac_project/  # purely data generation 
├── skywalker/      # 3D model of a Skywalker-X8 drone in a format compatible with Isaac Sim
├── HCCEPose/       # Detection and pose estimation pipeline
└── train.py
​```

