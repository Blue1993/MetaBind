import sys, os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import random
import logging

import pickle
import numpy as np
import pandas as pd

import torch

from src.modules.MetaBind import *
from src.utils.data_utils import *
from src.utils.train_utils import *
from src.utils.arguments import argparser

def main():
    FLAGS = argparser()
    USE_CUDA = torch.cuda.is_available()
    device = torch.device(FLAGS.cuda_name if USE_CUDA else 'cpu')
    print(device)
    case = FLAGS.test_case_name
    fold = FLAGS.fold
    metrics = FLAGS.metrics.split()
    seed_fix(FLAGS.seed) 
    
    ## Dataset load
    checkpoint_path = f"{FLAGS.checkpoint_path}/{case}/{fold}/"
    model_name = checkpoint_path + "MetaBind.model"
    results_path = f"{FLAGS.results_path}/{case}/{fold}/"

    test_dataset_loaders = set_test_dataset_loaders(FLAGS)
    print(f"[Test datasets]")
    for k, loader in test_dataset_loaders.items():
        print(f"\t[{k}] Number of data: {loader.dataset}")
    print()

    ## Model settings
    print(f"[Model description]")
    indepdent_encoders = IndepedentEncoders(*FLAGS.indepdent_encoder_param, device = device)
    binding_environment_encoder = BindingEnvironmentEncoder(*FLAGS.binding_environment_encoder_param, device = device)
    model = MetaBind(indepdent_encoders, binding_environment_encoder, *FLAGS.regressor_param, device = device)
    model = model.to(device)
    print(model)
    print()
    
    ## Model load
    checkpoint = torch.load(model_name, map_location=device)
    model.load_state_dict(checkpoint['model_state'], strict = False)

    ## Predictions
    test_dataset = FLAGS.test_dataset.split()
    test_dataset_results = prediction_test_datasets(model, test_dataset_loaders, device, return_pred = False)
    print_test_dataset_results(test_dataset, test_dataset_results)

    ## Save results
    for dataset in test_dataset:
        save_results(test_dataset_results[dataset][1], 
            test_dataset_results[dataset][2].numpy().flatten(), 
                test_dataset_results[dataset][3].numpy().flatten(), f"{results_path}/{dataset}_results.tsv")
    
if __name__ == "__main__":
    main()
    