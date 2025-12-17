# Self-Driving Through Lane Detection w/ Convolutional 
This is the README.md file for my final project for CSCI-UA 480: Deep Learning.

## Overview
This repo is my final project for CSCI-UA 480: Deep Learning, taught by Professor Alfredo Canziani. A general overview, this overview will be about what self-driving is and why I decided to work on this. Originally, before doing robotics research, my research interests were mainly focussed on self-driving agents. 

Following my penultimate semester, I was introduced to the idea of policy gradients for self-driving. However, after getting very deep in other research topics, I haven't had the time to explore my original interest. However, given the open-ended nature of this project, I decided to look at how Convolutions can be used for self-driving.

## Abstract
Frontier methods of self-driving revolve around using reinforcement-based learning methods to gradually learn the road. However, with sparse reward being a problem with agentic learning, the use of Convolutional Neural Networks (ConvNNs, CNNs) are simple enough to provide a strong enough signal for agentic learning. Throughout this repo and README, I talk about why we can use ConvNNs as a suitable architecture for a self-driving agent to learn the road.

## Getting Started
To get started with this project, you must install the following conda environment I have created. You can do that by going to the root directory of the project and running the following commands to install and enter the environment:

```
# install self_driving_env
conda env create -f self_driving_env.yaml 

# enter
conda activate self_driving
```

You should be good to go after entering the conda environment!
