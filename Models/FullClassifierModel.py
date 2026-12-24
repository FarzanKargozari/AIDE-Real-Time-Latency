import torch
import torch.nn as nn

class AllClassifier(nn.Module):
    def __init__(self, num_emotion_classes, num_traffic_classes, num_driver_classes, num_vehicle_classes):
        super().__init__()
        self.embedding_emotion = nn.Embedding(num_emotion_classes, 8)
        self.embedding_traffic = nn.Embedding(num_traffic_classes, 4)
        self.embedding_driver = nn.Embedding(num_driver_classes, 6)
        self.embedding_vehicle = nn.Embedding(num_vehicle_classes, 6)

        input_dim = 8 + 4 + 6 + 6
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 4)
        )

    def forward(self, emotion_idx, traffic_idx, driver_idx, vehicle_idx):
        e = self.embedding_emotion(emotion_idx)
        t = self.embedding_traffic(traffic_idx)
        d = self.embedding_driver(driver_idx)
        v = self.embedding_vehicle(vehicle_idx)

        x = torch.cat((e, t, d, v), dim=1)
        return self.classifier(x)
    
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class AllClassifier_V2(nn.Module):
    def __init__(self, num_emotion_classes, num_traffic_classes, num_driver_classes, num_vehicle_classes,
                 pretrained=True):
        super().__init__()

        base_model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.cnn_backbone = nn.Sequential(*list(base_model.children())[:-1]) 
        for param in self.cnn_backbone.parameters():
            param.requires_grad = False  

        # Embeddings
        self.embedding_emotion = nn.Embedding(num_emotion_classes, 8)
        self.embedding_traffic = nn.Embedding(num_traffic_classes, 4)
        self.embedding_driver = nn.Embedding(num_driver_classes, 6)
        self.embedding_vehicle = nn.Embedding(num_vehicle_classes, 6)

        # Final classifier
        self.classifier = nn.Sequential(
            nn.Linear(512*2 + 8 + 4 + 6 + 6, 128), 
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 4) 
        )

    def forward(self, in_car_img, front_img, emotion_idx, traffic_idx, driver_idx, vehicle_idx):
        # Image features
        in_car_feat = self.cnn_backbone(in_car_img).view(in_car_img.size(0), -1)    # (B, 512)
        front_feat = self.cnn_backbone(front_img).view(front_img.size(0), -1)       # (B, 512)

        # Embeddings with equal scaling
        e = self.embedding_emotion(emotion_idx) * 3
        t = self.embedding_traffic(traffic_idx) * 3
        d = self.embedding_driver(driver_idx) * 3
        v = self.embedding_vehicle(vehicle_idx) * 3

        # Combine all features
        x = torch.cat((in_car_feat, front_feat, e, t, d, v), dim=1) 
        return self.classifier(x)

