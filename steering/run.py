# dependencies needed for inference
import torch
import cv2
import numpy as np
from pathlib import Path
from torchvision import transforms

# import our model
from model.network import AttentivePilotNet

# import for command line args
import argparse

class PilotInference:
    def __init__(self, model_path, device="cuda"):
        self.device = torch.device(device)
        self.model = AttentivePilotNet().to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        
        # Must match training transforms exactly
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((66, 200)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def predict(self, frame):
        # 1. Preprocess (Mirroring the Dataset logic)
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_cropped = img[60:135, :] # Crop sky/hood
        
        # 2. Forward Pass
        input_tensor = self.transform(img_cropped).unsqueeze(0).to(self.device)
        with torch.no_grad():
            steering_angle = self.model(input_tensor).item()
        
        return steering_angle

    def visualize_prediction(self, frame, angle):
        """Draws a steering wheel representation on the frame."""
        h, w, _ = frame.shape
        center_x, center_y = w // 2, h - 50
        
        end_x = int(center_x + 100 * np.sin(angle))
        end_y = int(center_y - 100 * np.cos(angle))
        
        cv2.line(frame, (center_x, center_y), (end_x, end_y), (0, 255, 0), 5)
        cv2.putText(frame, f"Steering: {angle:.2f}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        return frame

if __name__ == "__main__":
    inf = PilotInference("checkpoints/model_epoch_20.pth")
    # arg parser for dataset name
    img_folder = Path(f"dataset/self_driving_car_dataset_jungle/IMG")
    
    # create video writer to save the res
    # Use 'avc1' for H.264 - this is what QuickTime/Macs love
    fourcc = cv2.VideoWriter_fourcc(*'avc1')

    # Set resolution (must match the frame size exactly)
    width, height = 320, 160 
    out = cv2.VideoWriter('run_result.mp4', fourcc, 20.0, (width, height))

    for img_p in sorted(img_folder.glob("*.jpg"))[:500]:
        frame = cv2.imread(str(img_p))
        if frame is None: continue
        
        # Process
        angle = inf.predict(frame)
        viz_frame = inf.visualize_prediction(frame, angle)
        
        # CRITICAL: Ensure the frame is resized to the Writer's dimensions
        # If viz_frame is 160x320, this ensures no mismatch
        out_frame = cv2.resize(viz_frame, (width, height))
        
        out.write(out_frame)

    out.release()
    print("✅ Video saved! QuickTime should play this now.")