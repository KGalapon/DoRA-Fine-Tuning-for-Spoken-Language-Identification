import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T

class SpeechCNN(nn.Module):
    def __init__(self,in_channels = 1, num_classes = 2):
        super(SpeechCNN,self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channels,out_channels=32,kernel_size=3, padding = 1) # (B, 1 , 128 , 313 ) --> (B, 32, 128, 313)
        self.pool1 = nn.MaxPool2d(2) # (B, 32 , 128 , 313 ) --> (B, 32, 64, 156)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels = 64, kernel_size=3, padding = 1 ) # (B, 32, 64, 156) --> (B, 64, 64, 156)
        self.pool2 = nn.MaxPool2d(2) # (B, 64, 64, 156) --> (B, 64, 32, 78)
        self.conv3 = nn.Conv2d(in_channels=64,out_channels=128,kernel_size=3, padding = 1) # (B, 64, 32, 78) --> (B, 128, 32, 78)
        self.pool3 = nn.AdaptiveAvgPool2d((4,8)) # (B, 128, 32, 78) --> (B, 128, 4, 8)

        self.fc = nn.Linear(128*4*8,num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = F.relu(self.conv3(x))
        x = self.pool3(x)
        x = torch.flatten(x,1)
        x = self.fc(x)
        return x