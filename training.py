import sys
import os
#sys.path.append(os.path.abspath(os.path.dirname(__file__)))
#sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import random
import pickle
import torch
import numpy as np
import pandas as pd

import torch

from src.modules.MetaBind import *
from src.utils.data_utils import *
from src.utils.train_utils import *
from src.utils.arguments import argparser

def main():
    
    ## Load argument file
    FLAGS = argparser()
    USE_CUDA = torch.cuda.is_available()
    device = torch.device(FLAGS.cuda_name if USE_CUDA else 'cpu')
    seed_fix(FLAGS.seed)
    
    ## Parameters setting
    case = FLAGS.test_case_name
    fold = FLAGS.fold
    exist_ok = True
    checkpoint_path = f"{FLAGS.checkpoint_path}/{case}/{fold}/"
    model_name = checkpoint_path + "MetaBind.model"
    os.makedirs(checkpoint_path, exist_ok=exist_ok)

    ## Dataset setting
    print(f"[Dataset setting]")
    print(f"\tData setting config:{FLAGS.data_config_path}")
    print(f"\tTraining Data fold: {FLAGS.fold}")
    print(f"\tBatch_size:{FLAGS.batch_size}")

    train_loader, validation_loader, test_loader = set_cross_validation_dataloader(FLAGS)
    print(f"\tNumber of training dataset: {len(train_loader.dataset)}")
    print(f"\tNumber of validation dataset: {len(validation_loader.dataset)}")
    print(f"\tNumber of test dataset: {len(test_loader.dataset)}")
    print()
    
    ## Model settings
    print(f"[Model description]")
    indepdent_encoders = IndepedentEncoders(*FLAGS.indepdent_encoder_param, device = device)
    binding_environment_encoder = BindingEnvironmentEncoder(*FLAGS.binding_environment_encoder_param, device = device)
    model = MetaBind(indepdent_encoders, binding_environment_encoder, *FLAGS.regressor_param, device = device)
    model = model.to(device)
    print(model)
    print()
    
    ## Training parameters setting
    print(f"[Training parameters description]")
    best_epoch, best_loss = -1, np.inf
    max_epoch = FLAGS.num_epoch
    loss_fn = nn.MSELoss()
    optimizer = set_optimizer(model, FLAGS.optimizer, FLAGS.optimizer_param)
    scheduler, is_scheduler_patience = set_scheduler(optimizer, FLAGS.scheduler, FLAGS.scheduler_param)
    print(f"Optimizer type: {FLAGS.optimizer}")
    print(f"Optimizer parameters: {FLAGS.optimizer_param}")
    print(f"Scheduler type: {FLAGS.scheduler}")
    print(f"Scheduler parameters: {FLAGS.scheduler_param}")
    print()

    ## Training
    for epoch in range(0, 1):
        if epoch > best_epoch + FLAGS.early_stop_patience:
            print(f"Training Finished at epoch {epoch}")
            break
            
        print(f"Running Epoch {epoch} (best epoch: {best_epoch}/ best loss:{best_loss})")
        train_loss, val_loss = train(model, device, train_loader, validation_loader, loss_fn, optimizer, scheduler = scheduler, is_scheduler_patience = is_scheduler_patience)
        print(f"Train_loss: {train_loss}, Validation_loss: {val_loss}")

        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            save_checkpoint(progress = (epoch, best_epoch, best_loss), model = model, optimizer = optimizer, checkpoint_path = model_name, scheduler = scheduler)
    
    results = prediction(model, train_loader, device)
    print_results(f"Train", results)
    results = prediction(model, validation_loader, device)
    print_results(f"Validation", results)
    results= prediction(model, test_loader, device)
    print_results(f"Test", results)

if __name__ == "__main__":
    main()