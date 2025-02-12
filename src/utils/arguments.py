import argparse
import os
import yaml

def argparser():
    parser = argparse.ArgumentParser()
    # for model
    parser.add_argument("--config_file", 
                        default="config.json", 
                        help="Path to configuration file")
    args, remaining_args = parser.parse_known_args()
    # Read the configuration file
    with open(args.config_file, "r") as file:
        config = yaml.safe_load(file)
    #* Model Settings
    parser.add_argument(
        '--test_case_name',
        type=str,
        default=config['test_case_name'],
        help='test_case_name'
    )
    parser.add_argument(
        '--indepdent_encoder_param',
        type=list,
        default=config['indepdent_encoder_param'],
        help='Embedding module parameter, [model_type, protein_hidden_dim, ligand_hidden_dim, protein_dropout, ligand_dropout]'
    )
    parser.add_argument(
        '--binding_environment_encoder_param',
        type=list,
        default=config['binding_environment_encoder_param'],
        help='interaction module parameter, [model_type, hidden_dim, num_layers, num_head, dropout]'
    )
    parser.add_argument(
        '--regressor_param',
        type=list,
        default=config['regressor_param'],
        help='regression module parameter, [dropout]'
    )
    # * Training param settings
    parser.add_argument(
        '--early_stop_patience',
        type=int,
        default=config['early_stop_patience'],
        help='Number of Epoch to stop when validation not improved.'
    )
    parser.add_argument(
        '--optimizer',
        type=str,
        default=config['optimizer'],
        help='optimizer name.'
    )
    parser.add_argument(
        '--optimizer_param',
        type=list,
        default=config['optimizer_param'],
        help='optimizer parameters.'
    )
    parser.add_argument(
        '--scheduler',
        type=str,
        default=config['scheduler'],
        help='scheduler name.'
    )
    parser.add_argument(
        '--scheduler_param',
        type=list,
        default=config['scheduler_param'],
        help='scheduler name.'
    )
    parser.add_argument(
        '--num_workers',
        type=list,
        default=config['num_workers'],
        help='dataloader num_workers.'
    )
    # * Training data settings
    parser.add_argument(
        '--batch_size',
        type=int,
        default=config['batch_size'],
        help='Batch size. Must divide evenly into the dataset sizes.'
    )
    parser.add_argument(
        '--num_epoch',
        type=int,
        default=config['num_epoch'],
        help='Number of epochs to train.'
    )

    #* Path setting
    parser.add_argument(
        '--data_config_path',
        type=str,
        default=config['data_config_path'],
        help='(Processed) dataset configuration path.'
    )
    parser.add_argument(
        '--train_dataset_index',
        type=str,
        default=config['train_dataset_index'],
        help='(Processed) Train dataset splict index file path.'
    )
    parser.add_argument(
        '--log_path',
        type=str,
        default=config['log_path'],
        help='Directory for save log data.'
    )
    parser.add_argument(
        '--checkpoint_path',
        type=str,
        default=config['checkpoint_path'],
        help='Directory for save checkpoint(model) data.'
    )
    parser.add_argument(
        '--results_path',
        type=str,
        default=config['results_path'],
        help='Directory for save results data path.'
    )
    #* Data Setting
    parser.add_argument(
        '--train_dataset',
        type=str,
        default=config['train_dataset'],
        help='(Processed) Train dataset file name list(seperated by ' ').'
    )
    parser.add_argument(
        '--test_dataset',
        type=str,
        default=config['test_dataset'],
        help='(Processed) Test dataset file name list(seperated by ' ').'
    )
    parser.add_argument(
        '--num_fold',
        type=int,
        default=config['num_fold'],
        help='Cross validation fold number. Default is 5'
    )
    parser.add_argument(
        '--fold',
        type=int,
        default=config['fold'],
        help='Now using fold'
    )
    #* extra setting
    parser.add_argument(
        '--metrics',
        type=str,
        default=config['metrics'],
        help='Test metrics name list(seperated by ' ').'
    )
    parser.add_argument(
        '--cuda_name',
        type=str,
        default=config['cuda_name'],
        help='cuda name.'
    )
    
    parser.add_argument(
        '--save_model',
        type=bool,
        default=config['save_model'],
        help='whether save model or not.'
    )
   
    parser.add_argument(
        '--resume_training',
        type=str,
        default=config['resume_training'],
        help='resume_training.'
    )
    parser.add_argument(
        '--seed',
        type=str,
        default=config['seed'],
        help='random seed.'
    )
    
    FLAGS, unparsed = parser.parse_known_args()

    # check validity
    #assert( len(FLAGS.window_lengths) == len(FLAGS.num_windows) )

    return FLAGS

def logging(msg, FLAGS):
  fpath = os.path.join( FLAGS.log_dir, f"fold{FLAGS.fold}_log.txt" )
  with open( fpath, "a" ) as fw:
    fw.write("%s\n" % msg)
  #print(msg)
