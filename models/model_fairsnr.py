import torch
from torch import nn
from torch.nn import Linear
from torch_geometric.nn import GCNConv
import torch.nn.functional as F
import torch.nn.init as init


class Intervenor_encoder(torch.nn.Module):
    def __init__(
            self,
            num_hidden,
            device='cuda:0'            
    ):
        super(Intervenor_encoder, self).__init__()
        
        self.lin = Linear(num_hidden, num_hidden)
        self.reset_parameters()
        self.to(device) 

    def reset_parameters(self):
        self.lin.reset_parameters()

    def forward(self, x):
        z = self.lin(x)
        return z   

class VGAE(nn.Module):
    def __init__(
            self,
            num_feature,
            num_hidden,
            dropout,
            device="cuda:0"
    ):
        super(VGAE, self).__init__()
        self.conv1 = GCNConv(num_feature, num_hidden)
        self.transition = nn.Sequential(
            nn.ReLU(),
            nn.BatchNorm1d(num_hidden),
            nn.Dropout(p=dropout)
        )
        self.conv2_mean = GCNConv(num_hidden, num_hidden)
        self.conv2_var = GCNConv(num_hidden, num_hidden)
        self.reset_parameters()        
        self.to(device)
        
    def reset_parameters(self):
        self.conv1.reset_parameters()
        self.conv2_mean.reset_parameters()
        self.conv2_var.reset_parameters()

    def forward(self, x, edge_index, edge_weight=None):
        x = self.conv1(x, edge_index, edge_weight)
        x = self.transition(x)
        m = self.conv2_mean(x, edge_index, edge_weight)
        v = F.softplus(self.conv2_var(x, edge_index, edge_weight))
        return m, v
    def kl_loss(self,mu, log_std):
        return -0.5 * (1 + 2 * log_std - mu.pow(2) - log_std.exp().pow(2)).mean()


class Discriminator(nn.Module):
    def __init__(
            self, 
            input_dim,
            device='cuda:0'
    ):
        super(Discriminator, self).__init__()
        self.layer = nn.Sequential(
            nn.Linear(input_dim, 18),
            nn.ReLU(),
            nn.Linear(18, 1)
        )
        self.reset_parameters()
        self.to(device)

    def forward(self, x):
        return self.layer(x)

    def reset_parameters(self):
        for layer in self.layer:
            if isinstance(layer, nn.Linear):
                init.kaiming_uniform_(layer.weight, nonlinearity='relu')
                init.constant_(layer.bias, 0)


