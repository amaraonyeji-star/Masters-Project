import torch
import torch.nn as nn
import torchvision.models as models

class ResNetEmotionClassifier(nn.Module):
    """
    Speech Emotion Recognition model using a pre-trained ResNet-18 backbone.
    Adapts 1-channel spectrogram inputs and freezes feature extraction layers to prevent overfitting.
    """
    def __init__(self, num_classes=8, pretrained=True):
        super(ResNetEmotionClassifier, self).__init__()
        
        # Load pre-trained ResNet-18
        if pretrained:
            weights = models.ResNet18_Weights.DEFAULT
            self.resnet = models.resnet18(weights=weights)
        else:
            self.resnet = models.resnet18()
            
        # 1. Modify the first Conv layer to accept 1-channel (grayscale) spectrograms
        # instead of 3-channel (RGB) images.
        original_conv1 = self.resnet.conv1
        self.resnet.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=original_conv1.out_channels,
            kernel_size=original_conv1.kernel_size,
            stride=original_conv1.stride,
            padding=original_conv1.padding,
            bias=original_conv1.bias is not None
        )
        
        # If pre-trained, initialize the new conv1 weights by summing across the 3 channels
        if pretrained:
            with torch.no_grad():
                # sum weights along RGB dimension: [64, 3, 7, 7] -> [64, 1, 7, 7]
                new_weight = original_conv1.weight.sum(dim=1, keepdim=True)
                self.resnet.conv1.weight.copy_(new_weight)
                
        # 2. Freeze the ResNet backbone to prevent overfitting on the small dataset
        for param in self.resnet.parameters():
            param.requires_grad = False
            
        # Unfreeze the adapted first conv layer and BatchNorm layers so they can fine-tune
        for param in self.resnet.conv1.parameters():
            param.requires_grad = True
            
        for name, module in self.resnet.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                for param in module.parameters():
                    param.requires_grad = True
                    
        # 3. Replace the final fully connected classification layer
        in_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
        
        # Ensure the new classification head parameters are trainable
        for param in self.resnet.fc.parameters():
            param.requires_grad = True

    def forward(self, x):
        return self.resnet(x)
