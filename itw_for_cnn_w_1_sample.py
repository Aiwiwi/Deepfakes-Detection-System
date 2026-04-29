import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
from glob import glob
import librosa
import os


import random as rand

import torch
from torch.utils.data import dataloader, dataset, DataLoader, Dataset



device = torch.device('cuda')

filename = 'release_in_the_wild'

audio_path = glob(f'./{filename}/*.wav')
meta = pd.DataFrame(pd.read_csv(f'./{filename}/meta.csv'))

target_duration_sec = 3 
sample_rate = 16000      
target_length = target_duration_sec * sample_rate



def fix_audio_length(audio, target_length):
    length = len(audio)
    if length < target_length:
        padding = target_length - length
        audio = np.pad(audio, (0, padding), mode='constant')
        return audio
    else:
        return audio[:target_length]


class InTheWild(Dataset):
    def __init__(self, audio_path):
        super().__init__()
        meta = pd.DataFrame(pd.read_csv(f'./{filename}/meta.csv'))
        self.fake_count = 0
        self.real_count = 0
        
        self.audios = []
        self.targets = []
        
        self.length = len(audio_path)
        for i in range(len(audio_path)):
            name = audio_path[i]
            
            waveform, sample = librosa.load(name)    
            fixed_audio = fix_audio_length(waveform, target_length)
            
            
            audio_spectrogram = librosa.stft(fixed_audio)
            self.audios.append(audio_spectrogram)
            
            cls = meta[meta['file'] == os.path.basename(name)]

            if cls['label'].item() == 'spoof':
                self.targets.append(torch.Tensor([0.0, 1.0]))
                self.fake_count += 1
            elif cls['label'].item() == 'bona-fide':
                self.targets.append(torch.Tensor([1.0, 0.0]))
                self.real_count += 1         
            else:
                print(f'Class at file {name} is not defined')
                break

    
    def __len__(self):
        return self.length
    
    def __getitem__(self,index):
        spect = np.abs(self.audios[index])
        spect_db = librosa.amplitude_to_db(spect, ref=np.max)
        return torch.Tensor(spect_db).to(device), self.targets[index].to(device)
    
    def __len__(self):
        return self.length
    
    
inTheWild = InTheWild(audio_path)