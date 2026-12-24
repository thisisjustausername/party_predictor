'''
Create datasets for training, validation and testing.
* datasets are created from the json files in the dataset folder
* datasets are tokenized using the BERT tokenizer and the labels are created using the ner_labels_reverse dictionary
* datasets are then returned as DataLoader objects
'''

# TODO: for training no overlap but still render edges unusable because of missing context (avoid óverlaps as they will be duplicates if trained on, maybe it is excluded)

import json
import os
import random
from typing import Any, Literal, overload

import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

import bert.parameters as params
from bert.datatypes import ClsDataset

# set up tokenizer
tokenizer = AutoTokenizer.from_pretrained(os.path.join(params.model_base_path, params.mdl), do_lower_case=True)
print('Is fast encoder (should be True):', tokenizer.is_fast) # type: ignore


def ds_path(subpath: str) -> str:
    '''
    create the full path to the dataset file given a subpath
    Args:
        subpath (str): the subpath to the dataset file
    Returns:
        str: the full path to the dataset file
    '''
    return os.path.join(params.repo_base_path, params.dataset_base_path, subpath)

def split_by_speaker(
    y: list[int],
    speakers: list[str],
    test_size: float = 0.2,
    val_size: float | None = 0.1,
    seed: int = 42,
) -> dict[str, list[int]]:
    """
    Split entries into train, val and test with equal party ratios and no shared speakers.

    Args:
        y (list[int]): Party class of every entry.
        speakers (list[str]): Speaker id of every entry.
        test_size (float): Share of entries for the test split. Defaults to 0.2.
        val_size (float | None): Share of entries for the validation split, None for no validation split. Defaults to 0.1.
        seed (int): Random seed. Defaults to 42.
    Returns:
        dict[str, list[int]]: Entry indices for 'train', ('val') and 'test'.
    """
    rng = random.Random(seed)

    def split_off(indices: list[int], share: float) -> tuple[list[int], list[int]]:
        """
        Split off a share of the indices.

        Args:
            indices (list[int]): Indices to split.
            share (float): Fraction to split off.
        Returns:
            tuple[list[int], list[int]]: Remaining and split-off indices.
        """
        kfold = StratifiedGroupKFold(n_splits=round(1 / share), shuffle=True, random_state=seed)
        folds = list(kfold.split(indices, [y[i] for i in indices], [speakers[i] for i in indices]))
        # random fold: the most frequent speaker is always placed in the first one
        rest, part = rng.choice(folds)
        return [indices[i] for i in rest], [indices[i] for i in part]

    rest, test = split_off(list(range(len(y))), test_size)
    if val_size is None:
        return {'train': rest, 'test': test}
    train, val = split_off(rest, val_size / (1 - test_size))
    return {'train': train, 'val': val, 'test': test}

def train_test_split(
        X: list[Any],
        y: list[int],
        speakers: list[str],
        test_size: float = 0.2,
        val_size: float | None = 0.1,
        random_seed: int = 42
    ) -> tuple:
    '''
    Split the data into train, (val) and test sets with equal party ratios and no shared speakers.

    Args:
        X (list[Any]): The X data.
        y (list[int]): Party class of every entry.
        speakers (list[str]): Speaker id of every entry. Must be in the exact same order as X and y.
        test_size (float): Share of entries for the test split. Defaults to 0.2.
        val_size (float | None): Share of entries for the validation split, None for no validation split. Defaults to 0.1.
        random_seed (int): Random seed. Defaults to 42.
    Returns:
        tuple: X_train, (X_val), X_test, y_train, (y_val), y_test.
    '''
    splits = split_by_speaker(y, speakers, test_size, val_size, random_seed)
    X_splits = [[X[i] for i in idx] for idx in splits.values()]
    y_splits = [[y[i] for i in idx] for idx in splits.values()]
    return (*X_splits, *y_splits)

def load_data(
        path: str,
        create_y: bool = True,
    ) -> tuple[list[str], list[int], list[str]] | list[str]:
    '''
    Load data from json file
    For avoiding test and val set create_y to False

    Args:
        path (str): path to json file
        create_y (bool): whether to create y labels or not

    Returns:
        tuple[list[str], list[int], list[str]] | list[str]: X, y and speaker ids if create_y is True, else only X
    '''
    # load the data from the json file
    with open(path, 'r') as f:
        data = json.load(f)
    # initialize X and y
    X = [i['speech'] for i in data]
    y = None
    # create y if create_y is True
    if create_y:
        y = [i['class'] for i in data]
        speakers = [i['talker']['id'] for i in data]
        return X, y, speakers
    return X


def tokenize(tokens: list[str] | str, cutoff: int | None = 2500):
    '''
    Tokenize a list of tokens using the BERT tokenizer.
    NOTE: when creating the dataset use cutoff = None, when training you can choose

    Args:
        tokens (list[str] | str): A list of speeches or a speech.
        cutoff (int): The maximum number of tokens to keep. Tokens beyond this limit will be truncated.

    Returns:
        dict: A dictionary containing the tokenized input IDs, attention mask, and alignment data.
    '''
    # if not list of lists (dataset, so set of instances), make it a list of lists as each instance is a list of tokens again
    if not isinstance(tokens, list):
        tokens = [tokens]

    # additional parameters for the tokenizer based on whether a cutoff is provided
    prms = {
        'padding': 'max_length' if cutoff is not None else True,
        }
    # if a cutoff is provided, set truncation to True and specify the maximum length
    if cutoff is not None:
        prms['truncation'] = True
        prms['max_length'] = cutoff

    # tokenize the tokens using the BERT tokenizer
    result = tokenizer(
        tokens,
        return_tensors='pt',
        add_special_tokens=True,
        return_attention_mask=True,
        is_split_into_words=False,
        **prms
    ) # type: ignore

    # return the tokenized input IDs, attention mask, and alignment data
    return {
      'attention_mask': result['attention_mask'],
      'input_ids': result['input_ids'],
    }


def label(tokens: list[str] | str,
    tags: list[str] | None) -> list[dict]:
    '''
    Label the tokens using the provided tags and the BERT tokenizer.

    Args:
        tokens (list[list[str]] | list[str]): a train / val / test set of tokens
        tags (list[str] | None): a train / val / test set of class tags
    Returns:
        list[dict]: a list of dictionaries containing the processed tokens, labels, attention mask, and input IDs.
    '''

    # tokenize tokens using BERT tokenizer
    output = tokenize(tokens, cutoff=params.cutoff)
    # fetch the important outputs
    attention_mask = output['attention_mask']
    input_ids = output['input_ids']
    # initialize new data list to store the processed tokens and labels
    new_data = []
    # iterate over the attention mask and input IDs and create a dictionary for each instance
    for index, i in enumerate(zip(attention_mask, input_ids)):
        mask, ids = i

        # create a dictionary for the processed tokens and labels and append it to the new_data list
        res = {
                'attention_mask': mask,
                'input_ids': ids,
            }
        # if tags are provided, add the corresponding class label to the instance
        if tags is not None:
            res['class'] = tags[index]

        new_data.append(res)

    # return the list of processed tokens and labels
    return new_data


@overload
def do_all(path: str, create_val: Literal[True] = True, create_y: Literal[True] = True, shuffle: tuple[bool, bool, bool] = (True, False, False)) -> tuple[DataLoader, DataLoader, DataLoader]: ...
"""Used for training when creating training, validation and test sets."""

@overload
def do_all(path: str, create_val: Literal[False] = False, create_y: Literal[True] = True, shuffle: tuple[bool, bool] = (True, False)) -> tuple[DataLoader, DataLoader]: ...
"""Used for training when creating training and test sets without validation set."""

@overload
def do_all(path: str, create_val: bool = False, create_y: Literal[False] = False, shuffle: bool = False) -> DataLoader: ...
"""Used for testing when creating a single DataLoader object without labels."""

def do_all(path: str, create_val = True, create_y: bool = True, shuffle: tuple[bool, bool, bool] | tuple[bool, bool] | bool = (True, False, False)) -> tuple[DataLoader, DataLoader, DataLoader] | tuple[DataLoader, DataLoader] | DataLoader:
    '''
    Load data from json file, split into train, val and test sets, tokenize the data and create DataLoader objects for each set.

    Args:
        path (str): path to json file
        create_val (bool). Whether to create a validation set
        create_y (bool): whether to create y labels or not
        shuffle (tuple[bool, bool, bool] | tuple[bool, bool] | bool): whether to shuffle the train, val, test split
    Returns:
        tuple[DataLoader, DataLoader, DataLoader] | tuple[DataLoader, DataLoader] | DataLoader: DataLoader object for the train, val and test sets if create_y is True, else only DataLoader object for the data, if creat_val is True Dataloader object for train and test
    '''
    # load the data from the json file
    res = load_data(path, create_y=create_y)
    # split the data into train, val and test sets if create_y is True
    if create_y:
        X_all, y_all, speakers = res
        if create_val is True:
            X_train, X_val, X_test, y_train, y_val, y_test = train_test_split(X=X_all, y=y_all, speakers=speakers, random_seed=params.seed) # type: ignore
            # create data for clean enumeration
            data = ({'input': (X_train, y_train)},
                    {'input': (X_val, y_val)},
                    {'input': (X_test, y_test)})
        else:
            X_train, X_test, y_train, y_test = train_test_split(X=X_all, y=y_all, speakers=speakers, val_size=None, random_seed=params.seed) # type: ignore
            # create data for clean enumeration
            data = ({'input': (X_train, y_train)},
                    {'input': (X_test, y_test)})


    else:
        X_all = res
        y_all = None
        # create data for clean enumeration
        data = ({'input': (X_all, y_all)}, )
        if isinstance(shuffle, bool):
            shuffle = (shuffle, ) # type: ignore

    # iterate over the data and create DataLoader objects for each set
    for index, (i, shfl) in enumerate(zip(data, shuffle)): # type: ignore
        # tokenize the data and create a list of dictionaries containing the processed tokens and labels
        res = label(*i['input']) # type: ignore

        # create a ClsDataset object for the processed tokens and labels and create a DataLoader object for the dataset
        res = ClsDataset(res, [i['class'] for i in res] if create_y else None)
        dl = DataLoader(res, batch_size=params.batch_size, shuffle=shfl)

        # store the DataLoader object in the data dictionary
        data[index]['dataloader'] = dl # type: ignore

    # return single DataLoader if only one set of data was provided
    if len(data) == 1:
        return data[0]['dataloader'] # type: ignore
    # return a tuple of DataLoader objects for the train, val and test sets
    return tuple([i['dataloader'] for i in data]) # type: ignore


def pad_split(X: list[dict[str, list[int]]]) -> list[dict[str, torch.Tensor]]:
    """
    Pad all chunks of a split to the length of its longest chunk.

    Args:
        X (list[dict[str, list[int]]]): Chunks with 'input_ids' and 'attention_mask'.
    Returns:
        list[dict[str, torch.Tensor]]: Chunks as tensors of equal length.
    """
    longest = max((len(i['input_ids']) for i in X), default=0)
    padded = []
    for i in X:
        missing = longest - len(i['input_ids'])
        padded.append({
            'input_ids': torch.tensor(i['input_ids'] + [tokenizer.pad_token_id] * missing),
            'attention_mask': torch.tensor(i['attention_mask'] + [0] * missing),
        })
    return padded


def split_to_loader(path: str, shuffle: tuple[bool, bool, bool] | tuple[bool, bool] = (True, False, False)) -> dict[str, DataLoader] | ValueError:
    '''
    Turn a train / (val) / test split into a tuple of DataLoader objects
    This is the equivalent to do_all func, but for data that was split before and saved to disk.
    Args:
        path (str): path to the dataset file
        shuffle (tuple[bool, bool, bool] | tuple[bool, bool]): a tuple of booleans indicating whether to shuffle the data for each split
    Returns:
        dict[str, DataLoader]: a dictionary of DataLoader objects, keyed by split name (train, val, test)
    '''
    with open(path, 'r') as f:
        data = json.load(f)
    if len(shuffle) == 3 and set(data.keys()) != {'train', 'val', 'test'}:
        raise ValueError('Dataset must contain keys "train", "val" and "test".')
    if len(shuffle) == 2 and set(data.keys()) != {'train', 'test'}:
        raise ValueError('Dataset must contain keys "train" and "test".')

    # NOTE: this uses implicit shuffling as shuffle is ordered train, val, test !!!
    # TODO: make shuffling explicit by creating a better function param
    data = {k: (pad_split(v['X']), v['y'], shuffle[i]) for i, (k, v) in enumerate(data.items())}

    return_data = {}
    for k, (X, y, sh) in data.items():
        res = ClsDataset(X, y)
        dl = DataLoader(res, batch_size=params.batch_size, shuffle=sh)
        return_data[k] = dl

    return return_data


if __name__ == '__main__':
    # test the do_all function with the protocols_speeches_clean.json dataset
    path = ds_path('protocols_speeches_clean.json')
    data = do_all(path, create_y=True, shuffle=(False, False, False))

    print('Validation DataLoader:', data)
