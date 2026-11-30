# Mitigating Sim-to-Real Gap in Fixed-Wing Drone Pose Estimation

In this master's thesis project we migrated instance-level deep learning pipeline for estimating the 6DoF pose of objects from monocular RGB images to fixed-wing UAVs and researched approaches to close the sim-to-real gap between synthetic training data and real open-source data.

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
1. Synthetic data generation pipeline with various randomization techniques (position, light, color, background) using NVIDIA's Isaac Sim
   ![data_gen_pipeline](assets/data_gen_pipeline.png)
3. Camera intrinsics estimation using COLMAP's Structure-from-Motion
4. Real-world dataset preparation
5. Manual labeling of real data using custom Python script based on PnP solver in Blender
6. YOLOv11 training for detection
7. Pose estimation model (HCCEPose) training for pose estimation

![general_pipeline](assets/pipeline.png)

## Dataset

Description of the data, how it was collected or generated, and where to get it.

## Installation

​```bash
git clone https://github.com/username/uav-pose-estimation.git
cd uav-pose-estimation
pip install -r requirements.txt
​```

## Usage

​```bash
# Training
python train.py --config configs/default.yaml

# Inference
python predict.py --image path/to/image.jpg --weights checkpoints/best.pth
​```

## Project Structure

​```
├── configs/        # Training configs
├── data/           # Data loaders and preprocessing
├── models/         # Model architectures
├── scripts/        # Evaluation and visualization
└── train.py
​```

