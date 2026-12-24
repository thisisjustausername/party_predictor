# Party Predictor
*A german version can be found under [Deutsches README](README.de.md).*\
The European wide trend to right-wing politics hasn't missed Germany. For the first time ever a state of the Federal Republic of Germany has elected a Minister-President of a right-extremist party (to be precise, currently only the branch of the Minister-President's state is confirmed right-extremist). In the Bundestag this trend can be observed especially well with the far right AfD leading in current polls. Though, how clearly can this shift into far right territory be observed in the rethoric used in the Bundestag?

We went out to analyze differences in the speeches of different political orientations and quantify such differences. 
Additionally, using Explainable-AI methods we looked at the causes for the classifications in order to pinpoint specific choices of words and discover phrases that are unique to different political orientations. Subsequently, we compared them with similar phrases from historical speeches. 
We used further methods for distinguishing claims from rethorics in order to analyze political goals and the phrasing of those separately.

It is important to mention, that the latter two points are still in an ongoing progress of development and not yet fully finished.

# Getting started
To guarantee simple reproduction of our results, we provide a full setup guide for this project. 
Please note, that due to ongiong development, this guide will be extended and contain, like the repository, more detailed information in the future (e.g. a uv.lock file).

## Setup
This section includes the initial setup which has to be performed once in order to run the project.
1. Clone the repository
   ```bash
   git clone https://github.com/thisisjustausername/party_predictor.git
   cd party_predictor
   ```
2. Install dependencies\
  We recommend using uv as package manager, though pip works just fine as well.
  Additionally, at least Python 3.13 should be used. Despite version 3.7 being a strict lower boundary based on methods used in the code, same might not hold for the dependencies used.
    * uv
      ```bash
      # Install virtual environment
      uv venv --python 3.13 venv
      source venv/bin/activate
      
      # Install dependencies
      uv pip install -r requirements.txt
      ```
    * pip
      ```bash
      # Install virtual environment
      python3 -m venv venv
      source venv/bin/activate
      
      # Install dependencies
      pip3 install -r requirements.txt
      ```

3. Initialize the ENV-variables\
  Simply use the publically available API-key of the Bundestag API and replace `<Input your API Key here>` in the following code snippet with it.
   ```bash
   # Create .env file
   touch .env
   echo "API_KEY=<Input your API Key here>" >> .env
   ```

4. Download the BERT-model and metrics from Huggingface.\
   Optionally to guarantee a faster download first run `hf auth login` in your terminal to login to Huggingface.
   ```bash
   python3 -m bert.download.download_bert

   python3 -m bert.download.download_metrics
   ```

5. Running modules\
  Note, that all the files are written with absolute imports and should be run from the root directory of the repository as modules.
  We provide a simple example of how to run a file as module below.\
   ```bash
   # THIS FILE DOESN'T EXIST. Simply a placeholder for files you want to run.
   # Check for correct file path
   [[ "$(basename "$PWD")" == "party_predictor" ]] || {echo 'Please run this file from the root directory of the repository.';}
 
   # Run file
   python3 -m bert.test_python_file
   ```

## Training pipeline
In case you want to finetune the BERT-model yourself, use this pipeline. We heavily recommend using a NVIDIA GPU with at least 40GB of VRAM and an Ampere architecture.\
This code contains tweaks specific to the Ampere architecture and might have to be adjusted for other architectures.\
1. Download and preprocess the data
   ```bash
   # Download data (Wahlperiode 18-21, i.e. since late 2013)
   python3 -m dataset_generation.fetch_data
   
   # Preprocess data
   python3 -m dataset_generation.clean_data
   
   # OPTIONAL: For the interested ones
   python3 -m dataset_generation.investigate_data
   ```

2. Train the model\
  The hyperparameters used for training can be adjusted in the file `bert/parameters.py`.\
  For `NUM_GPUS` select the amount of GPUs you want to use for training.
   ```bash
   # Create directories for model stats and finetuned models
   mkdir finetuned_model_stats
   mkdir finetuned_models
   ```

   ```bash
   # Train model
   torchrun --nproc_per_node=<NUM_GPUS> -m bert.train

   # OR WITH MULTIPLE CPU THREADS
   OMP_NUM_THREADS=<NUM_CPU_THREADS> torchrun --nproc_per_node=<NUM_GPUS> -m bert.train
   ```

3. Evaluate the model
   ```bash
   python3 -m bert.label_test
   ```

### Factors

## Model results
Training modern-BERT takes around 12 hours (utilizing 2 GPUs) and consumes aroung 7 kWh for the mentioned hardware for reaching around .85 F1-score.\
The version with Standard-BERT often requires chunking of speeches, though heavily outperforms the modern-BERT approach in puncto training time and also requires far less ressources, already running on a NVIDIA RTX 5000 Mobile (110W) with 16GB VRAM and 4 min/epoch. Less than 3GB of VRAM were required for training and evaluation when using a batch size of 4 and 4 accumulation steps for Standard-BERT.

The current best model was trained on a train split on 65% of the data (shuffled and randomly selected).\
Hyperparameters were tuned on a validation set that contained 15% of the dataset.\
Finally after training the model was evaluated on a test set making up 20% of the dataset.\
We achieved following scores on the test data:

*Modern BERT*\
__Parameters__
| Parameter | Value |
| --------- | ----- |
| model | LSX-UniWue/ModernGBERT_1B |
| context length | 2500 tokens |
| batch size | 16 |
| epochs | 32 |
| learning rate | 3e-5 |
| betas | (0.9,0.999) |
| epsilon | 1e-08 |
| seed | 42 |
| loss | CrossEntropyLoss |
| Optimizer | AdamW |
| Scheduler | LambdaLR |
| Classifier | single linear layer (no activation func) |

__Results__
| Measure | Value |
| ------- | ----- |
| F1-Score | ![0.85](https://img.shields.io/badge/0.85-brightgreen) |
| Precision | 0.85 |
| Recall | 0.84 |
| Accuracy | 0.86 |

\
*Standard BERT*\
__Parameters__
| Parameter | Value |
| --------- | ----- |
| model | google-bert/bert-base-german-cased |
| context length | 512 tokens |
| batch size | 24 |
| epochs | 32 |
| learning rate | 3e-5 |
| betas | (0.9,0.999) |
| epsilon | 1e-08 |
| seed | 42 |
| loss | CrossEntropyLoss |
| Optimizer | AdamW |
| Scheduler | LambdaLR |
| Classifier | single linear layer (no activation func) |

__Results__

[TODO: finish]: #

We want to clarify possible problems that could cause better results.\
We completely avoid data leakage, though implicit information leakage has not yet been handled. For example could a talker mention their colleage or talk positively about their own party. Therefore we need to run NER in order to mask names, organizations, and other information, that gives a hint to the party without carrying any to this project relevant information.\
In general we screened the data for such information leakage and not much has been found. Therefore we assume that this would only have a minor impact.\
Despite that we assume, that the test set is not completely balanced and may produce better results than expected.


# Results
We pick `model_7_latest` as the best model according to F1-score. Therefore all following results are based on this model.
Please note, that this model is not yet on the GitHub repository, but will be made available with completion of this project.

## Visualization of the classification results
Note that the clusters vary a lot depending on the model used. This can be observed by comparing a few of the visualizations in the `finetuned_model_visualized` folder.
This may partially be caused by using PCA for dimensionality reduction.\
It is important to mention, that the axes differ from plot to plot as each plot is reduced to 2 (or 3) dimensions using PCA individually.\
In the following plot despite a reduction onto a three-dimensional around 94% of variance are being explained.
![PCA of the classification results](finetuned_model_visualized/pca_model_7_latest_3d.gif)

As an example we classify a piece of a speech from Goebbels (the Propaganda Minister of the Third Reich) and map it onto the space of the speeches from the current parties of the Bundestag.\
![Classification results of Goebbels speech](finetuned_model_visualized/other_speeches/speech_Goebbels_model_6_latest.png)

[TODO: finish]: #

## Explain classifications

[TODO: finish]: #

# TODOs
| task | status |
| ---- | ------ |
| Using NER mask the names of persons and organizations in speeches to avoid classifying based on them. | x |
| Make training deterministic using random seeds | x |
| Update German README | paused |
| Avoid implicit information leakage | in progress |

# Malicious use cases
Knowing how successful a past speech was this tool can be used to help generate new speeches that are similar in the choice of words and phrases. This can lead to generating populistical and right-extreme speeches (the same applies for left-extreme speeches, too) as such speeches are contained in the training data to allow classifying and analyzing them.
