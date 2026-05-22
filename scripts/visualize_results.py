import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay



def plot_confusion_matrix(confusion_matrix, title):

    plt.figure(figsize=(5, 5))

    display = ConfusionMatrixDisplay(
        confusion_matrix=confusion_matrix
    )

    display.plot(cmap='Blues')

    plt.title(title)

    plt.savefig(f"outputs/{title}.png")

    plt.show()