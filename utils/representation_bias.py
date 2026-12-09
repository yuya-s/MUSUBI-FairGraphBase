"""

This file tests Embedding-level Fairness Metric: Representation bias. This is based on the idea
of estimating how well the sensitive attribute can be recovered from the node embeddings outputted by the GNN.

The MLP used is trained on train split and scored on test split. It uses the validation split to choose the best epoch.
If result is 0.5, it means the embedding is "fair" and the sensitive attribute can't be recovered.
If it's closer to 1, it means the embedding "contains info" that allows to recover the sensitive attribute.

Produced with Claude Opus 5.5. All code was reviewed.
"""
import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score


def probe_sensitive_attribute(emb, data, split, seed=42, hidden=64, dropout=0.5,
                              lr=1e-3, weight_decay=1e-5, epochs=500, patience=50):
    """
    Returns:
        dict with
          rb_auc      test AUC of the probe (the RB metric for a binary attribute)
          rb_acc      test accuracy (logit > 0)
          rb_bal_acc  test balanced accuracy
          majority    test accuracy of always predicting the train majority group
          best_epoch  probe epoch selected on validation
    """

    emb = emb.detach().float()
    device = emb.device
    sens = data.sens.to(device)

    # if there are nodes with sensitive values with -1, remove them.
    valid = (sens == 0) | (sens == 1)
    train, val, test = (m[split].to(device) & valid
                        for m in (data.train_mask, data.val_mask, data.test_mask))
    y = sens.float()
    y_train = y[train]
    if len(torch.unique(y_train)) < 2:
        raise ValueError('The probe needs both sensitive groups in the train split.')

    # Standardise the embeddings
    mean = emb[train].mean(dim=0)
    std = emb[train].std(dim=0)
    std[std < 1e-8] = 1.0
    x = (emb - mean) / std

    # Weight the positive group so both groups count equally in the loss.
    pos_rate = y_train.mean()
    pos_weight = (1 - pos_rate) / pos_rate

    y_val_np = y[val].cpu().numpy()

    # Fork the RNG so the probe does not shift the "random" numbers used by
    # later training runs.
    with torch.random.fork_rng(devices=[device] if device.type == 'cuda' else []):
        torch.manual_seed(seed)

        probe = nn.Sequential(
            nn.Linear(x.shape[1], hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        ).to(device)
        optimizer = torch.optim.Adam(probe.parameters(), lr=lr, weight_decay=weight_decay)

        best_score = (float('-inf'),)
        best_state = copy.deepcopy(probe.state_dict())
        best_epoch = 0
        wait = 0

        for epoch in range(epochs):
            probe.train()
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(
                probe(x[train]).squeeze(-1), y_train, pos_weight=pos_weight)
            loss.backward()
            optimizer.step()

            probe.eval()
            with torch.no_grad():
                val_logits = probe(x[val]).squeeze(-1)
                val_loss = F.binary_cross_entropy_with_logits(
                    val_logits, y[val], pos_weight=pos_weight).item()
            
            # Select on validation AUC. Break tie with validation loss
            # Guarantees that loss keeps decreasing
            score = (roc_auc_score(y_val_np, val_logits.cpu().numpy()), -val_loss)

            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(probe.state_dict())
                best_epoch = epoch
                wait = 0
            else:
                wait += 1
                if wait >= patience: # if no improvement for 50 epochs, break
                    break

        # results from the best epoch on test split
        probe.load_state_dict(best_state)
        probe.eval()
        with torch.no_grad():
            test_logits = probe(x[test]).squeeze(-1).cpu().numpy()

    y_test = y[test].cpu().numpy()
    pred_test = (test_logits > 0).astype(y_test.dtype)
    majority_group = float(pos_rate >= 0.5)

    return {
        'rb_auc': float(roc_auc_score(y_test, test_logits)),
        'rb_acc': float(accuracy_score(y_test, pred_test)),
        'rb_bal_acc': float(balanced_accuracy_score(y_test, pred_test)),
        'majority': float(np.mean(y_test == majority_group)),
        'best_epoch': best_epoch,
    }
