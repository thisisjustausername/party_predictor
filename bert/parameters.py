'''
Set up parameters for finetuning the BERT model on the Classification task and evaluating it.
'''

import json
from pathlib import Path

import numpy as np
import torch

#########################
# INITIALIZE PARAMETERS
#########################

# after what length of tokens (subword tokens) to cut off the input speech
cutoff = 2500

# model to use
mdl = 'german-bert-cased'
mdl = 'modern-german-bert'

# random seed for training and train / val / test split generation
seed = 42
test_size = 0.2
val_size = 0.15

# training hyperparameters
num_epochs = 32

# early stopping
early_stopping_patience: int | None = None

# NOTE: The effective batch size is the product of the batch size and the number of gradient accumulation steps.
batch_size = 4
accum_steps = 4

learning_rate = 3e-5
betas=(0.9,0.999)
epsilon=1e-08

print(f'Effective batch size: {batch_size * accum_steps}')


#########################
# OTHER PARAMETERS
#########################

# paths to dataset, model and repo
dataset_base_path = 'datasets/'
model_base_path = 'models/'
repo_base_path = str(Path(__file__).resolve().parents[1]) + '/'

# parties
ner_labels = ['CDU/CSU', 'SPD', 'BÜNDNIS 90/DIE GRÜNEN', 'Die Linke', 'AfD', 'FDP']
# all parties in the protocols since WP 18, not used anywhere yet
all_parties = [*ner_labels, 'BSW']

# TODO: maybe remove this
one_hot_encoded_labels = np.identity(len(ner_labels))
def label_to_one_hot(label):
    return one_hot_encoded_labels[ner_labels.index(label)]

# match label to index in ner_labels list
def label_to_index(label):
    return ner_labels.index(label)

# inialize party colors for plotting
party_colors =  ['black', 'red', 'green', 'purple', 'blue', 'yellow']

# set device for fast computation
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# input length for tokenized articles
with open(repo_base_path + f'models/{mdl}/config.json', 'r') as f:
    config = json.load(f)
input_length = config['max_position_embeddings']
