import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix

import numpy as np

def plot_confusion_matrix(
    y_test,
    predictions
):

    cm = confusion_matrix(
        y_test,
        predictions
    )

    plt.figure(figsize=(8,6))

    plt.imshow(cm)

    plt.colorbar()

    plt.title(
        "Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        "outputs/confusion_matrix.png"
    )

    plt.show()