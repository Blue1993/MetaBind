import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
import math
import time
import pickle
import random
import numpy as np
import pandas as pd

import torch
from metrics import get_results
from adabelief_pytorch import AdaBelief

def train(model, device, train_loader, validation_loader, loss_fn, optimizer, 
            scheduler = None, is_scheduler_patience = False):
    
    model.train()
    losses = list()
    
    for batch_idx, data in enumerate(train_loader):
        optimizer.zero_grad()
        label = data.y.view(-1, 1).float().to(device)
        pred = model(data.to(device)).view(-1, 1)
        
        loss = loss_fn(pred, label)
        loss.backward()
        
        optimizer.step()
        losses.append(loss.item())

    training_loss = np.array(losses).mean()
    validation_loss = evaluation(model, validation_loader, device, loss_fn = loss_fn)
    
    if scheduler is not None:
        if is_scheduler_patience:
            scheduler.step(validation_loss)
        else:
            scheduler.step()
    return training_loss, validation_loss
        
def evaluation(model, loader, device, loss_fn):

    model.eval()
    total_preds, total_labels = torch.Tensor(), torch.Tensor()
    
    with torch.no_grad():
        for data in loader:
            label = data.y
            pred = model(data.to(device))
            total_preds = torch.cat((total_preds, pred.cpu()), 0)
            total_labels = torch.cat((total_labels.view(-1, 1), label.view(-1, 1).cpu()), 0)
        
        validation_loss = loss_fn(total_preds, total_labels)
        return validation_loss

def prediction(model, test_loader, device, return_pred = False):
    
    model.eval()
    total_IDs, total_labels, total_preds = list(), torch.Tensor(), torch.Tensor()
    
    with torch.no_grad():
        for data in test_loader:
            label = data.y
            pred = model(data.to(device))
            total_IDs.append(data.IDs)
            total_labels = torch.cat((total_labels.view(-1, 1), label.view(-1, 1).cpu()), 0)
            total_preds = torch.cat((total_preds, pred.cpu()), 0)

        results = get_results(total_labels, total_preds)
        
        if return_pred:
            return results, total_IDs, total_labels, total_preds 
        else:
            return results

def prediction_test_datasets(model, test_loaders, device, return_pred = False):
    
    model.eval()
    
    results_dict = dict()
    
    with torch.no_grad():
        for k, loader in test_loaders.items():

            total_IDs, total_labels, total_preds = list(), torch.Tensor(), torch.Tensor()
            
            for data in loader:

                label = data.y
                pred = model(data.to(device))
                total_IDs.extend(data.IDs)
                total_labels = torch.cat((total_labels.view(-1, 1), label.view(-1, 1).cpu()), 0)
                total_preds = torch.cat((total_preds, pred.cpu()), 0)
                
            results = get_results(total_labels, total_preds)
            total_IDs = np.array(total_IDs)[:, -1]
            results_dict[k] = [results, total_IDs, total_labels, total_preds]
        
        return results_dict

def print_results(dataset, results):
    metrics = ['MSE', 'MAE', 'RMSE', 'PCC', 'SPEARMAN']
    print(f"[{dataset}] MSE: {results[0]:.4f}, MAE: {results[1]:.4f}, RMSE: {results[2]:.4f}, PCC: {results[3]:.4f}, SPEARMAN: {results[4]:.4f}")
    
def print_test_dataset_results(dataset, results_dict):
    metrics = ['MSE', 'MAE', 'RMSE', 'PCC', 'SPEARMAN']
    
    for dataset_name in dataset:
        results = results_dict[dataset_name][0]
        print(f"[{dataset_name}] MSE: {results[0]:.4f}, MAE: {results[1]:.4f}, RMSE: {results[2]:.4f}, PCC: {results[3]:.4f}, SPEARMAN: {results[4]:.4f}")
        
def save_results(sample_ids, labels, predictions, write_path):
    labels = np.round(labels, 2)
    predictions = np.round(predictions, 2)
    data = pd.DataFrame({"PDB":sample_ids, "Labels":labels, "Predictions":predictions})
    data.to_csv(f'{write_path}', sep='\t', index = False)

def set_optimizer(model, optimizer_type, optimizer_param):
    
    assert optimizer_type in ['Adam', 'AdamW', 'AdaBelief'], f'{optimizer_type} is invalid optimization module' 
    
    if optimizer_type == 'Adam':
        lr, amsgrad, decay = optimizer_param
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, amsgrad=amsgrad, weight_decay=decay)
        
    elif optimizer_type == 'AdamW':
        lr, amsgrad, decay = optimizer_param
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, amsgrad=amsgrad, weight_decay=decay)
        
        lr, amsgrad = optimizer_param
    else:
        optimizer = AdaBelief(
            model.parameters(), 
            lr=1e-4,           
            eps=1e-8,           
            betas=(0.9, 0.999), 
            rectify=True     
        )

    return optimizer
    
def set_scheduler(optimizer, scheduler_type='ReduceLROnPlateau', scheduler_param=[10, 0.1]):
    patience, factor = scheduler_param
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=patience, factor=factor, cooldown=1, verbose=True)
    is_scheduler_patience = True
    return scheduler, is_scheduler_patience
    
def save_checkpoint(progress, model, optimizer, checkpoint_path,scheduler=None):
    
    checkpoint = {
    'progress': progress,
    'model_state': model.state_dict(),
    'optimizer_state': optimizer.state_dict(),
    'rng_state_torch': torch.get_rng_state(),
    'rng_state_np': np.random.get_state(),
    'rng_state_py': random.getstate()
    }
    
    if scheduler is not None:
        checkpoint['scheduler_state'] = scheduler.state_dict()
        
    torch.save(checkpoint, checkpoint_path)

def load_checkpoint(checkpoint_path, model, device, optimizer=None, scheduler=None):
    
    if os.path.isfile(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state'])
        
        if optimizer is not None:
            optimizer.load_state_dict(checkpoint['optimizer_state'])
            # Move optimizer state to GPU if necessary
            if device == torch.device('cuda'):
                for state in optimizer.state.values():
                    for k, v in state.items():
                        if isinstance(v, torch.Tensor):
                            state[k] = v.to(device)

        if scheduler is not None and 'scheduler_state' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state'])
        print(f"Checkpoint loaded, starting from epoch {checkpoint['progress'][0]}")
        return checkpoint['progress']
        
    else:
        print("No checkpoint found at specified path!")
        return (0, -1, np.inf)

def seed_fix(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    #torch.backends.cudnn.benchmark = False
    #torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"