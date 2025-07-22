import torch
import torch.nn as nn

class SemiClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding_emotion = nn.Embedding(num_embeddings=5, embedding_dim=8)
        self.embedding_traffic = nn.Embedding(num_embeddings=3, embedding_dim=4)

        self.classifier = nn.Sequential(
            nn.Linear(8 + 4, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 4) 
        )

    def forward(self, emotion_idx, traffic_idx):
        e = self.embedding_emotion(emotion_idx)
        t = self.embedding_traffic(traffic_idx)
        x = torch.cat((e, t), dim=1)
        return self.classifier(x)
    

import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class SemiClassifier_V2(nn.Module):
    def __init__(self, image_feature_dim=512):
        super().__init__()

        base_model = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.cnn_backbone = nn.Sequential(*list(base_model.children())[:-1])
        for param in self.cnn_backbone.parameters():
            param.requires_grad = False

        # Embeddings
        self.embedding_emotion = nn.Embedding(num_embeddings=5, embedding_dim=8)
        self.embedding_traffic = nn.Embedding(num_embeddings=3, embedding_dim=4)

        # Branch for image features
        self.image_branch = nn.Sequential(
            nn.Linear(image_feature_dim * 2, 64),
            nn.ReLU()
        )

        # Branch for embeddings (emotion & traffic)
        self.embedding_branch = nn.Sequential(
            nn.Linear(8 + 4, 64),
            nn.ReLU()
        )

        # Final classifier
        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 4)
        )

    def forward(self, in_car_img, front_img, emotion_idx, traffic_idx):
        # Extract image features
        in_car_feat = self.cnn_backbone(in_car_img).view(in_car_img.size(0), -1)
        front_feat = self.cnn_backbone(front_img).view(front_img.size(0), -1)
        img_feat = torch.cat((in_car_feat, front_feat), dim=1)
        img_feat = self.image_branch(img_feat)

        # Process embeddings and amplify importance
        e_embed = self.embedding_emotion(emotion_idx) * 3
        t_embed = self.embedding_traffic(traffic_idx) * 3
        embed_feat = torch.cat((e_embed, t_embed), dim=1)
        embed_feat = self.embedding_branch(embed_feat)

        # Fuse with weighting: emotion/traffic emphasized more
        fused = img_feat * 0.5 + embed_feat * 1.5
        return self.classifier(fused)