# Self-Driving Through Lane Detection w/ Convolutional 
This is the README.md file for a personal project.

## Overview
A general overview, this overview will be about what self-driving is and why I decided to work on this. Originally, before doing robotics, computer vision, and machine learning research, my research interests were mainly focussed on autonomous self-driving agents. 

Following my penultimate semester, I was introduced to the idea of policy gradients for self-driving. However, after getting very deep in other research topics, I haven't had the time to explore my original interest. Given the 

## Abstract
Frontier methods of self-driving revolve around using reinforcement-based learning methods to gradually learn the road. However, with sparse reward being a problem with agentic learning, the use of Convolutional Neural Networks (ConvNNs, CNNs) are simple enough to provide a strong enough signal for agentic learning. Throughout this repo and README, I talk about why we can use ConvNNs as a suitable architecture for a self-driving agent to learn the road.

## Getting Started
To get started with this project, you must install the following conda environment I have created. You can do that by going to the root directory of the project and running the following commands to install and enter the environment:

```
# install self_driving_env
conda env create -f self_driving_env.yaml 

# enter self_driving env
conda activate self_driving

```

You should be good to go after entering the conda environment!

## Training
Once entered the self_driving environment, you can train your own model on a different set of hyperparameters by running the following script:
```
cd steering
python train.py
```

You can tune the hyperparameters by either modifying the YAML config file in the [configs/](configs/) directory, or directly in the script. Below is an example of passing in the hyperparameters through the training script:

```
python train.py \
hyperparams.lr=2e-4 \
hyperparams.batch_size=32 \
hyperparams.epochs=5 \
hyperparams.split_ratio=0.75 \
wandb.project="your_project_name" \
wandb.entity="your_wandb_username"
```

Following that script, if you have access to GPUs, you can edit the following environment variables:

```
CUDA_VISIBILE_GPUS=<GPU_ID> python train.py \
hyperparams.lr=2e-4 \
hyperparams.batch_size=32 \
hyperparams.epochs=5 \
hyperparams.split_ratio=0.75 \
wandb.project="your_project_name" \
wandb.entity="your_wandb_username"
```