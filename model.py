import torch
import torch.nn as nn
import torchvision.models as models

class ProjectionHead(nn.Module):
    """2-layer MLP projection head for MoCo v2."""
    def __init__(self, in_dim=2048, hidden_dim=2048, out_dim=256):
        super(ProjectionHead, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x):
        return self.mlp(x)

class MoCoV2(nn.Module):
    """MoCo v2 model containing both Online and Momentum encoders."""
    def __init__(self, base_encoder=models.resnet50, dim=256, K=4096, m=0.999, T=0.07):
        super(MoCoV2, self).__init__()
        self.K = K
        self.m = m
        self.T = T

        # Create online and momentum encoders
        self.encoder_q = base_encoder(weights=None)
        self.encoder_k = base_encoder(weights=None)

        # Replace final fc layer with projection head
        num_features = self.encoder_q.fc.in_features
        self.encoder_q.fc = ProjectionHead(in_dim=num_features, out_dim=dim)
        self.encoder_k.fc = ProjectionHead(in_dim=num_features, out_dim=dim)

        # Copy parameters from Q to K, and freeze K gradients
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False

        # Create queue
        self.register_buffer("queue", torch.randn(dim, K))
        self.queue = nn.functional.normalize(self.queue, dim=0)
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        """EMA update of key encoder parameters."""
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        """Update negative-key FIFO queue."""
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)
        
        # If batch_size exceeds queue space, truncate or wrap around
        if ptr + batch_size <= self.K:
            self.queue[:, ptr:ptr + batch_size] = keys.T
        else:
            # Wrap around
            rem = self.K - ptr
            self.queue[:, ptr:] = keys[:rem].T
            self.queue[:, :batch_size - rem] = keys[rem:].T

        ptr = (ptr + batch_size) % self.K
        self.queue_ptr[0] = ptr

    def forward(self, im_q, im_k):
        """
        Input:
            im_q: batch of query images
            im_k: batch of key images
        Output:
            logits, targets
        """
        # Compute query features
        q = self.encoder_q(im_q)  # queries: NxC
        q = nn.functional.normalize(q, dim=1)

        # Compute key features
        with torch.no_grad():
            self._momentum_update_key_encoder()
            k = self.encoder_k(im_k)  # keys: NxC
            k = nn.functional.normalize(k, dim=1)

        # Compute logits
        # Einstein sum for batch inner product: positive logits
        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
        # Cosine similarity with negative queue keys
        l_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()])

        # Logits: Nx(1+K)
        logits = torch.cat([l_pos, l_neg], dim=1)
        # Scale by temperature
        logits /= self.T

        # Target labels: first column is the positive key
        targets = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)

        # Update queue
        self._dequeue_and_enqueue(k)

        return logits, targets


class DownstreamClassifier(nn.Module):
    """Classifier model containing the feature encoder and classification head."""
    def __init__(self, pretrained_backbone=None, num_classes=2):
        super(DownstreamClassifier, self).__init__()
        # If no pretrained backbone provided, initialize ResNet-50
        if pretrained_backbone is None:
            resnet = models.resnet50(weights=None)
            self.backbone = nn.Sequential(*list(resnet.children())[:-1]) # up to global pooling
        else:
            self.backbone = pretrained_backbone

        # Head design matching "512 -> 2, with batch normalisation and dropout p=0.3"
        self.fc_proj = nn.Linear(2048, 512)
        self.bn = nn.BatchNorm1d(512)
        self.dropout = nn.Dropout(p=0.3)
        self.relu = nn.ReLU(inplace=True)
        self.fc_out = nn.Linear(512, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        features = torch.flatten(features, 1) # N x 2048
        
        out = self.fc_proj(features)
        out = self.bn(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc_out(out)
        return out
