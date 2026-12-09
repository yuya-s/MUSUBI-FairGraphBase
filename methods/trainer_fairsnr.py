import csv
import platform
import time
import torch

from torch import optim
import torch.nn.functional as F
from tqdm import tqdm
from torch import nn

from models.model import Encoder, Classifier
from models.model_fairsnr import Intervenor_encoder, Discriminator, VGAE
from methods.trainer_utils import Early_stopper
from utils.utils import params_count


def run_trial_fairsnr(data, args, trial=1):

    device = args.device
    labels = data.y
    edge_index  = data.edge_index
    features = data.x
    sens = data.sens
    counter_features = data.counter_x
    train_mask=data.train_mask[trial-1]
    val_mask = data.val_mask[trial-1]

    encoder = Encoder(args.encoder, args.num_features, args.hidden, hidden_size=args.gnn_hidden, num_layers=args.gnn_layer_size, data=data).to(args.device)
    classifier = Classifier(args.hidden, 1, args.cls_layer_size, False).to(args.device)
    Intervenor = Intervenor_encoder(args.hidden, args.device)
    discriminator = Discriminator(input_dim=args.hidden, device=args.device)
    encoder_mv = VGAE(num_feature=features.shape[1], num_hidden=args.hidden, dropout=args.dropout, device=device)    
    
    optimizer_e = optim.Adam(params=encoder.parameters(), lr=args.e_lr, weight_decay=args.e_wd)
    optimizer_c = optim.Adam(params=classifier.parameters(), lr=args.c_lr, weight_decay=args.c_wd)
    optimizer_i = optim.Adam(params=Intervenor.parameters(), lr=args.i_lr, weight_decay=args.i_wd)
    optimizer_d = optim.Adam(discriminator.parameters(), lr=args.d_lr)
    optimizer_mv = optim.Adam(encoder_mv.parameters(), lr=args.mv_lr)
    
    model_name = args.inprocessing
    params_num = params_count(encoder) + params_count(classifier) + params_count(Intervenor) + params_count(discriminator) + params_count(encoder_mv)
    early_stopper = Early_stopper(20, args.metrics, args.alpha, trial, params_num)
    loss_fn = SNLoss(num_classes=2, int_lambda=args.int_lambda, int_reg=args.int_reg, target_lambda=args.target_lambda, kl_lambda=args.kl_lambda, bias=args.bias, prior_type='conditional')
    
    with open(
            f'{args.output_dir}/train_time/train_time_VGCN_{model_name}_{trial}.csv', 'w', newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train time"])
    
        for epoch in tqdm(range(0, args.epochs)):
                start_time = time.time()
                optimizer_d.zero_grad()
                encoder.eval() 
                with torch.no_grad():
                    z_detach = encoder(features, edge_index)
                pred_s = discriminator(z_detach)
                loss_disc = F.binary_cross_entropy_with_logits(pred_s[train_mask],
                                                            sens[train_mask].unsqueeze(1).float().to(device).to(
                                                                device))
                loss_disc.backward()
                optimizer_d.step()

        
                encoder.train()
                classifier.train()
                encoder_mv.train()
                Intervenor.train()

                optimizer_e.zero_grad()
                optimizer_c.zero_grad()
                optimizer_mv.zero_grad()

                z = encoder(features, edge_index)
                m, v = encoder_mv(features, edge_index)


                adv_pred = discriminator(grad_reverse(z, alpha=args.alpha_d))
                loss_adv = F.binary_cross_entropy_with_logits(adv_pred[train_mask],
                                                            sens[train_mask].unsqueeze(1).float().to(
                                                                device))
                z_c = Intervenor(z)
                int_z = z + z_c

                out_real = classifier(z)
                out_int = classifier(int_z)

                loss_main = loss_fn(z, int_z, m, v,
                                    labels[train_mask].unsqueeze(1).float().to(device), out_real[train_mask],
                                    out_int[train_mask], z_c,
                                    train_mask, turn='min')

                loss = (loss_main + args.lambda_adv * loss_adv)

                loss.backward()
                optimizer_e.step()
                optimizer_c.step()
                optimizer_mv.step()

                if epoch % args.warmup == 0:
                    optimizer_i.zero_grad()
                    encoder.eval()
                    classifier.eval()
                    encoder_mv.eval()

                    with torch.no_grad():
                        z_frozen, (m_frozen, v_frozen) = encoder(features, edge_index), \
                            encoder_mv(features, edge_index)

                    intervention = Intervenor(z_frozen)
                    int_z_frozen = z_frozen + intervention
                    out_real = classifier(z_frozen)
                    out_int = classifier(int_z_frozen)

                    loss_interv = loss_fn(
                        z_frozen, int_z_frozen, m_frozen, v_frozen,
                        labels[train_mask].unsqueeze(1).float().to(device), out_real[train_mask], out_int[train_mask],
                        intervention, train_mask, turn='max')
                    loss_interv.backward()
                    optimizer_i.step()


                encoder.eval()
                classifier.eval()
                with torch.no_grad():
                    z_val = encoder(features, edge_index)
                    output = classifier(z_val)
                    counter_z_val = encoder(counter_features.to(args.device), edge_index)
                    counter_output = classifier(counter_z_val)
                
                    val_bce_loss = F.binary_cross_entropy_with_logits(output[val_mask],
                                                            labels[val_mask].unsqueeze(1).float().to(
                                                                device))


                if early_stopper.check_stop(output, counter_output, data, embedding=z_val):
                    break

                end_time = time.time()
                train_time = end_time - start_time
                writer.writerow([epoch, train_time])

    all_metrics = early_stopper.get_all_metrics(data)
    return all_metrics, early_stopper.best_output


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None

def grad_reverse(x, alpha=1.0):
    return GradReverse.apply(x, alpha)


class SNLoss(nn.Module):
    def __init__(self, 
                 num_classes, 
                 int_lambda=0.05, 
                 int_reg=0.001, 
                 target_lambda=0.2, 
                 kl_lambda=0.001, 
                 bias=1,
                 prior_type='conditional'
    ):
        
        super().__init__()
        self.num_classes = num_classes
        self.int_lambda = int_lambda
        self.int_reg = int_reg
        self.target_lambda = target_lambda
        self.kl_lambda = kl_lambda
        self.bias = bias
        self.prior_type = prior_type
        self.mse = nn.MSELoss()

    def kl_normal(self, qm, qv, pm, pv):
        # qm, pm: (N, dim)
        # qv, pv: (N, dim)
        return ((qm - pm) ** 2 / (pv + 1e-6)).mean()  

    def condition_prior(self, scale, label, dim, device):
        mean = ((label - scale[0]) / (scale[1] - scale[0])).reshape(-1, 1).repeat(1, dim)
        var = torch.ones(label.size(0), dim, device=device)
        return mean, var

    def kl_loss(self, m, v, y):
        # m, v: (N, dim)
        device = m.device
        if self.prior_type == 'conditional':
            pm, pv = self.condition_prior([0, self.num_classes], y, m.size(1), device)
        else:
            pm, pv = torch.zeros_like(m), torch.ones_like(m)
        return self.kl_normal(m, v * 0.0001, pm, pv * 0.0001)

    def intervention_loss(self, intervention):
        return torch.norm(torch.pow(intervention, 2) - self.bias)

    def targets_loss(self, y_pred, int_y_pred):
        return -self.mse(torch.sigmoid(y_pred), torch.sigmoid(int_y_pred))

    def forward(self, z, int_z, m, v, y, y_pred, int_y_pred, z_c, train_mask, turn='min'):

        int_z_train = int_z[train_mask]
        m_train = m[train_mask]
        v_train = v[train_mask]
        intervention_train = z_c[train_mask]
        y_float = y.float()
        int_m_train = int_z_train
        int_v_train = torch.zeros_like(int_z_train)
        nll = F.binary_cross_entropy_with_logits(y_pred, y_float).mean()
        int_nll = -F.binary_cross_entropy_with_logits(int_y_pred, y_float).mean()
        inter_norm = self.intervention_loss(intervention_train)
        targets_loss = self.targets_loss(y_pred, int_y_pred).mean()
        kl = self.kl_loss(m_train, v_train, y).mean() + self.kl_loss(int_m_train, int_v_train, y).mean()


        all_loss = nll + self.int_lambda * int_nll + self.int_reg * inter_norm + self.target_lambda * targets_loss
        if turn == 'min':
            return all_loss + self.kl_lambda * kl
        else:
            return -all_loss + self.kl_lambda * kl
