'''
Evaluate the model by computing metrics.
'''

import evaluate
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset

from bert.parameters import *

f1_metric = evaluate.load('f1', 'models/metrics/f1')
precision_metric = evaluate.load('precision', 'models/metrics/precision')
recall_metric = evaluate.load('recall', 'models/metrics/recall')
accuracy_metric = evaluate.load('accuracy', 'models/metrics/accuracy')

def evaluate_model(model: torch.nn.Module, data_loader: DataLoader) -> tuple[dict, dict]:
    """
    Evaluate the model on the given data loader, sharing the work between all GPUs if DDP is active.

    With DDP this must be called on every rank. All ranks return the same result.

    Args:
        model (torch.nn.Module): Model to evaluate, not wrapped in DDP.
        data_loader (DataLoader): Evaluation data. With DDP its dataset is evaluated in order, without shuffling.
    Returns:
        tuple[dict, dict]: Overall scores and the labels with predictions.
    """
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if world_size > 1:
        # NOTE: DistributedSampler would duplicate samples to even out the ranks and distort the metrics
        dataset = data_loader.dataset
        data_loader = DataLoader(
            Subset(dataset, range(dist.get_rank(), len(dataset), world_size)), # type: ignore
            batch_size=data_loader.batch_size,
            collate_fn=data_loader.collate_fn,
        )

    labels = []
    predictions = []
    model.eval()
    with torch.no_grad():
        for X, y in data_loader:
            # trim the padding to the longest chunk of the batch
            longest = int(X['attention_mask'].sum(dim=1).max().item())
            X = {k: v[:, :longest].to(device, non_blocking=True) for k, v in X.items()}
            y_preds = torch.argmax(model(X), dim=-1)

            predictions.extend(y_preds.cpu().tolist())
            labels.extend(y.cpu().tolist())

    if world_size > 1:
        parts: list = [None] * world_size
        dist.all_gather_object(parts, (labels, predictions))
        # restore the original order, as every rank evaluated every n-th sample
        labels = [0] * sum(len(part[0]) for part in parts)
        predictions = [0] * len(labels)
        for part_rank, (part_labels, part_predictions) in enumerate(parts):
            labels[part_rank::world_size] = part_labels
            predictions[part_rank::world_size] = part_predictions

    results = [None]
    if world_size == 1 or dist.get_rank() == 0:
        results = [{
            'overall_f1': f1_metric.compute(references=labels, predictions=predictions, average='macro')['f1'], # type: ignore
            'overall_precision': precision_metric.compute(references=labels, predictions=predictions, average='macro', zero_division=0)['precision'], # type: ignore
            'overall_recall': recall_metric.compute(references=labels, predictions=predictions, average='macro', zero_division=0)['recall'], # type: ignore
            'overall_accuracy': accuracy_metric.compute(references=labels, predictions=predictions)['accuracy'], # type: ignore
        }]
    if world_size > 1:
        dist.broadcast_object_list(results, src=0)

    return results[0], {'labels': labels, 'predictions': predictions} # type: ignore


def clean_eval(eval_res, add_key_name: str | None = None) -> dict:
    '''
    Clean the evaluation results by converting all values to float.

    Args:
        eval_res (dict): The evaluation results to clean.

    Returns:
        dict: The cleaned evaluation results.
    '''
    if add_key_name is None:
        add_key_name = ''
    return {add_key_name + k: {vk: float(vv) for vk, vv in v.items()} if isinstance(v, dict) else float(v) for k, v in eval_res.items()}
