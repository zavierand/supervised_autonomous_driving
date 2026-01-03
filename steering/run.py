import torch
import cv2
import numpy as np
from pathlib import Path
from torchvision import transforms
import hydra
from omegaconf import DictConfig
from hydra.utils import get_original_cwd
import os
from model.network import AttentivePilotNet

class PilotInference:
    def __init__(self, cfg: DictConfig, model_path, device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = AttentivePilotNet().to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        
        # Matches PilotNet standard input
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((66, 200)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def predict(self, frame):
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_cropped = img[60:135, :] # Crop sky/hood
        
        input_tensor = self.transform(img_cropped).unsqueeze(0).to(self.device)
        with torch.no_grad():
            steering_angle = self.model(input_tensor).item()
        return steering_angle

@hydra.main(version_base=None, config_path="config", config_name="run")
def main(cfg: DictConfig):
    # 1. Path Setup using get_original_cwd()
    orig_cwd = get_original_cwd()
    
    # Anchor paths to your project root
    model_path = os.path.join(orig_cwd, cfg.inference_model)
    video_path = os.path.join(orig_cwd, cfg.video_source)
    
    # 2. Create the dynamic results directory
    # We want this folder inside your project root, not inside Hydra's output folder
    run_date = cfg.misc.date
    results_dir = os.path.join(orig_cwd, "inference_outputs", run_date)
    os.makedirs(results_dir, exist_ok=True)
    
    save_name = os.path.join(results_dir, "inference_output.mp4")
    
    # Initialize inference
    inf = PilotInference(cfg=cfg, model_path=model_path)
    
    # 3. MP4 Setup
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    width, height = 320, 160
    out = cv2.VideoWriter(save_name, fourcc, 20.0, (width, height))

    # 4. Image Discovery
    img_paths = sorted(list(Path(video_path).glob("*.jpg")))
    
    if not img_paths:
        print(f"No images found in: {video_path}")
        return

    print(f"Creating video: {save_name}")
    print(f"Using {len(img_paths[:500])} frames for this run.")

    for p in img_paths[:500]: 
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        
        # Get prediction
        angle = inf.predict(frame)
        
        # 5. Explicit Resize BEFORE HUD
        viz_frame = cv2.resize(frame, (width, height))
        
        # Draw Steering HUD
        center_x, center_y = width // 2, height - 10
        line_length = 50
        # Convert prediction to x,y coords
        end_x = int(center_x + line_length * np.sin(angle))
        end_y = int(center_y - line_length * np.cos(angle))
        
        cv2.line(viz_frame, (center_x, center_y), (end_x, end_y), (0, 255, 0), 3)
        cv2.putText(viz_frame, f"Steer: {angle:.3f}", (10, 25), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # 6. Write frame
        out.write(viz_frame)

    out.release()
    
    # Final check and feedback
    if os.path.exists(save_name) and os.path.getsize(save_name) > 0:
        print(f"Video saved! File size: {os.path.getsize(save_name) / 1024:.2f} KB")
        print(f"Final Path: {save_name}")
    else:
        print(f"Video writing failed. Check if {results_dir} is writable.")

if __name__ == "__main__":
    main()