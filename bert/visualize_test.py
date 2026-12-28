
import os
import json

import matplotlib

matplotlib.use("Agg")

import numpy as np
import seaborn as sns
import torch
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.decomposition import PCA

import bert.parameters as params
from bert.data_set import ds_path, split_to_loader
from bert.datatypes import BertClsModel

model_name = 'model_8_latest'
dims = 3

random_state = np.random.RandomState(params.seed)


load_file: str | None = os.path.join(params.repo_base_path, f'finetuned_model_stats/{model_name}.json')
load_file = None

if load_file is None:

    predictions = []

    model = BertClsModel()
    model.load_state_dict(torch.load(os.path.join(params.repo_base_path, f'finetuned_models/{model_name}.pth')))
    model = model.to(params.device)

    test = split_to_loader(ds_path('datasplits.json'), shuffle=(True, False, False))['test'] # type: ignore

    labels = []
    outputs = []
    with torch.no_grad():
        model.eval()

    predictions = []

    model = BertClsModel()
    model.load_state_dict(torch.load(os.path.join(params.repo_base_path, f'finetuned_models/{model_name}.pth')))
    model = model.to(params.device)

    test = split_to_loader(ds_path('datasplits.json'), shuffle=(True, False, False))['test'] # type: ignore

    labels = []
    outputs = []
    with torch.no_grad():
        model.eval()

        for i in iter(test):
            X, y = i
            X = {k: v.to(params.device) for k, v in X.items()}
            y_probs = model(X)

            outputs.extend(y_probs.cpu().numpy().tolist())
            labels.extend(y.cpu().numpy().tolist())

    labels = [params.ner_labels[i] for i in labels]

    with open(os.path.join(params.repo_base_path, f'finetuned_model_stats/{model_name}.json'), 'w') as f:
        json.dump([labels, outputs], f)
else:
     with open(os.path.join(params.repo_base_path, f'finetuned_model_stats/{model_name}.json'), 'r') as f:
        labels, outputs = json.load(f)


np.random.seed(params.seed)
pca = PCA(n_components=dims)
reduced = pca.fit_transform(np.array(outputs))
print(f'Explained variance ratio: {pca.explained_variance_ratio_}')
print(f'Total explained variance: {np.sum(pca.explained_variance_ratio_)}')

out_base = os.path.join(params.repo_base_path, f'finetuned_model_visualized/pca_{model_name.split(".", 1)[0]}_{dims}d')

if dims == 2:
    plt.figure(figsize=(10, 10))
    sns.scatterplot(x=reduced[:, 0], y=reduced[:, 1], hue=labels, hue_order=params.ner_labels, palette=params.party_colors, legend='full')
else:
    labels = np.asarray(labels)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection='3d')

    for index, label in enumerate(params.ner_labels):                      # same order as hue_order
        mask = labels == label
        ax.scatter(
            reduced[mask, 0], reduced[mask, 1], reduced[mask, 2],
            color=params.party_colors[index],            # see note below
            label=label,
            s=20, alpha=0.8,
        )

    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.set_zlabel("Component 3")
    ax.legend(title="Label")

plt.title(f'PCA of BERT Predictions (dims={dims})')
if dims == 2:
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
plt.legend(title='Labels', loc='best')
plt.tight_layout()
plt.savefig(f'{out_base}.png')

if dims == 3:
    def rotate(angle: float) -> tuple:
        """
        Rotate the 3D view to the given azimuth for one animation frame.

        Args:
            angle (float): Azimuth angle in degrees.
        Returns:
            tuple: Empty tuple of changed artists (whole figure is redrawn).
        """
        ax.view_init(elev=20, azim=angle)
        return ()

    FuncAnimation(fig, rotate, frames=np.linspace(0, 360, 1800, endpoint=False)).save(f'{out_base}.gif', writer=PillowWriter(fps=50))  # 10°/s, 36 s per turn

plt.show()
