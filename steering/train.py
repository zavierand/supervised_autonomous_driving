# import libraries for training
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms

# we'll use hydra for configuration management + experiment tracking
# + some experience debugging hydra with other projects
import hydra
from omegaconf import DictConfig

import os
from tqdm import tqdm
import wandb

# import our dataloader and model
from dataloader.loader import UdacityIndexDataset
from model.network import AttentivePilotNet
 
@hydra.main(version_base=None, config_path="config", config_name="train")
def train(cfg: DictConfig):

    # init wandb
    wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity, 
    )

    print("Configuration:\n", wandb.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # apply our transforms to image idx stored in dataloader (better for hardware memory) 
    train_transforms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(tuple(cfg.model.input_size)), 
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # get the dataset into training and validation sets
    full_dataset = UdacityIndexDataset(
        index_csv=cfg.paths.csv_path,
        base_dir=cfg.paths.img_dir, 
        transform=train_transforms
    )

   # declare size of the training and the test sets using len dataloader 
    train_size = int(cfg.hyperparams.split_ratio * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=cfg.hyperparams.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.hyperparams.batch_size, shuffle=False)

    # initialize model
    model = AttentivePilotNet().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.hyperparams.lr)

    # training loop
    for epoch in range(cfg.hyperparams.epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        for images, angles in pbar:
            images, angles = images.to(device), angles.to(device).unsqueeze(1)
            
            outputs = model(images)
            loss = criterion(outputs, angles)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            pbar.set_postfix(loss=f"{loss.item():.5f}")

        # save checkpoints
        if (epoch + 1) % 10 == 0 or epoch == cfg.hyperparams.epochs - 1:
            save_path = f"{cfg.misc.save_path}/model_epoch_{epoch+1}.pt"
            os.makedirs(cfg.misc.save_path, exist_ok=True) # Defensive check
            torch.save(model.state_dict(), save_path)
            print(f"Saved: {save_path}")

        wandb.log({"train/loss": loss.item()}, step=epoch)

if __name__ == "__main__":
    train()