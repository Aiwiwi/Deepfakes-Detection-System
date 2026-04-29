
import torch
from glob import glob
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import imageio
import numpy as np
import cv2
import os
import random

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


fake_path = r'D:\AudioDeepfakes\faceforensics\versions\1\FF++\fake'
real_path = r'D:\AudioDeepfakes\faceforensics\versions\1\FF++\real'

class VideoDataset(Dataset):
    def __init__(self, frame_size = (227,227), max_frames=5):
        fake_paths = glob(f"{fake_path}/*.mp4")
        real_paths = glob(f"{real_path}/*.mp4")

        self.paths = fake_paths + real_paths
        self.org_labels = []
        for i in range(len(fake_paths)):
            self.org_labels.append(torch.Tensor([0.,1.]))
        for i in range(len(real_paths)):
            self.org_labels.append(torch.Tensor([1.,0.]))
        
        self.frame_size = frame_size
        self.max_frames = max_frames
        
        self.org_videos = []
        n = len(self.paths)
        
        self.n_fake=len(fake_paths)
        self.n_pairs = min(len(fake_paths), len(real_paths)) 
        
        self.interleaved_indices = []
        for i in range(self.n_pairs):
            self.interleaved_indices.append(i + len(fake_paths))
            self.interleaved_indices.append(i)   
        
        
        for i in range(n):
            path = self.paths[i]
            
            reader = imageio.get_reader(path)
        
            frames = []
            for frame in reader:
                frame_rgb = frame 
                frame_resize = cv2.resize(frame_rgb,self.frame_size)
                frames.append(frame_resize/255)

                if len(frames) > self.max_frames:
                    break
                
            reader.close()

            while len(frames) < self.max_frames:
                frames.append(frames[-1])

            video_tensor = torch.FloatTensor(np.array(frames)).permute(0, 3, 1, 2)
            
            self.org_videos.append(video_tensor)
                
        
    def change_sequence(self):
        fakes = self.interleaved_indices[::2].copy()
        reals = self.interleaved_indices[1::2].copy()   
        
        random.shuffle(fakes)
        random.shuffle(reals)
        
        self.interleaved_indices = []
        for fake_idx, real_idx in zip(fakes, reals):
            self.interleaved_indices.extend([real_idx, fake_idx])
        
        self.videos = [self.org_videos[i] for i in self.interleaved_indices]
        self.labels = [self.org_labels[i] for i in self.interleaved_indices]
    
            
        
    def __len__(self):
        return len(self.org_labels)
    
    def __getitem__(self, index):
        return self.videos[index], self.labels[index].to(device)