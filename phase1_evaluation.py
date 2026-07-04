# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns

# from sklearn.metrics import (
#     classification_report,
#     confusion_matrix,
#     roc_curve,
#     auc,
#     log_loss
# )
# from sklearn.preprocessing import label_binarize


# # ---------------------------
# # 1. Classification Metrics
# # ---------------------------

# def classification_metrics(y_true, y_pred, class_names):
#     print("\nClassification Report:\n")
#     print(classification_report(y_true, y_pred, target_names=class_names))


# def plot_confusion_matrix(y_true, y_pred, class_names):
#     cm = confusion_matrix(y_true, y_pred, normalize="true")

#     plt.figure(figsize=(8, 6))
#     sns.heatmap(cm, annot=True, fmt=".2f",
#                 xticklabels=class_names,
#                 yticklabels=class_names,
#                 cmap="Blues")

#     plt.xlabel("Predicted")
#     plt.ylabel("Actual")
#     plt.title("Normalized Confusion Matrix")
#     plt.tight_layout()
#     plt.show()


# # ---------------------------
# # 2. Probabilistic Evaluation
# # ---------------------------

# def compute_log_likelihood(y_true, y_probs):
#     """
#     Returns negative log likelihood (cross entropy).
#     Lower is better.
#     """
#     ll = log_loss(y_true, y_probs)
#     print(f"\nNegative Log-Likelihood: {ll:.4f}")
#     return ll


# def plot_multiclass_roc(y_true, y_probs, class_names):
#     n_classes = len(class_names)

#     y_bin = label_binarize(y_true, classes=list(range(n_classes)))

#     plt.figure(figsize=(8, 6))

#     for i in range(n_classes):
#         fpr, tpr, _ = roc_curve(y_bin[:, i], y_probs[:, i])
#         roc_auc = auc(fpr, tpr)
#         plt.plot(fpr, tpr, label=f"{class_names[i]} (AUC={roc_auc:.2f})")

#     plt.plot([0, 1], [0, 1], "k--")
#     plt.xlabel("False Positive Rate")
#     plt.ylabel("True Positive Rate")
#     plt.title("Multi-Class ROC Curves")
#     plt.legend()
#     plt.tight_layout()
#     plt.show()


# # ---------------------------
# # 3. Error / Hard Sample Analysis
# # ---------------------------

# def find_hard_samples(y_true, y_probs, file_paths, top_k=10):
#     """
#     Returns indices of samples with lowest log probability
#     """

#     sample_ll = -np.log(y_probs[np.arange(len(y_true)), y_true] + 1e-9)
#     hardest = np.argsort(sample_ll)[-top_k:]

#     print("\nHard Samples:")
#     for idx in hardest:
#         print(file_paths[idx], "loss:", sample_ll[idx])

#     return hardest


# def plot_label_distribution(y_true, y_pred, class_names):
#     true_counts = np.bincount(y_true)
#     pred_counts = np.bincount(y_pred)

#     x = np.arange(len(class_names))

#     plt.figure(figsize=(8, 5))
#     plt.bar(x - 0.2, true_counts, width=0.4, label="Actual")
#     plt.bar(x + 0.2, pred_counts, width=0.4, label="Predicted")

#     plt.xticks(x, class_names, rotation=30)
#     plt.ylabel("Count")
#     plt.title("Actual vs Predicted Distribution")
#     plt.legend()
#     plt.tight_layout()
#     plt.show()


# # ---------------------------
# # Example Driver
# # ---------------------------

# if __name__ == "__main__":

#     # Load these from your test pipeline
#     y_true = np.load("outputs/y_true.npy")
#     y_pred = np.load("outputs/y_pred.npy")
#     y_probs = np.load("outputs/y_probs.npy")
#     file_paths = np.load("outputs/file_paths.npy")

#     # class_names = ["Prolongation", "Block", "Interjection", "SoundRep", "WordRep"]
#     class_names = ["Fluent", "Disfluent"]


#     classification_metrics(y_true, y_pred, class_names)

#     plot_confusion_matrix(y_true, y_pred, class_names)

#     compute_log_likelihood(y_true, y_probs)

#     plot_multiclass_roc(y_true, y_probs, class_names)

#     find_hard_samples(y_true, y_probs, file_paths, top_k=15)

#     plot_label_distribution(y_true, y_pred, class_names)



import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    log_loss
)

# ---------------------------
# 1. Classification Metrics
# ---------------------------

def classification_metrics(y_true, y_pred, class_names):
    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred, target_names=class_names))


def plot_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred, normalize="true")

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt=".2f",
                xticklabels=class_names,
                yticklabels=class_names,
                cmap="Blues")

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Normalized Confusion Matrix")
    plt.tight_layout()
    plt.show()


# ---------------------------
# 2. Probabilistic Evaluation
# ---------------------------

def compute_log_likelihood(y_true, y_probs):
    ll = log_loss(y_true, y_probs)
    print(f"\nNegative Log-Likelihood: {ll:.4f}")
    return ll


# def plot_binary_roc(y_true, y_probs):
#     """
#     Binary ROC curve (Disfluent = positive class)
#     """

#     # y_probs shape (N,1) → flatten
#     y_score = y_probs[:, 0]

#     fpr, tpr, _ = roc_curve(y_true, y_score)
#     roc_auc = auc(fpr, tpr)

#     plt.figure(figsize=(6, 5))
#     plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
#     plt.plot([0, 1], [0, 1], "k--")

#     plt.xlabel("False Positive Rate")
#     plt.ylabel("True Positive Rate")
#     plt.title("Binary ROC Curve (Disfluent)")
#     plt.legend()
#     plt.tight_layout()
#     plt.show()


def plot_binary_roc(y_true, y_probs):
    """
    ROC for Disfluent (class 1)
    """

    # Ensure correct shape
    if y_probs.ndim == 2:
        disfluent_probs = y_probs[:, 1]   # POSITIVE CLASS
    else:
        disfluent_probs = y_probs

    fpr, tpr, _ = roc_curve(y_true, disfluent_probs)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(7,6))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0,1], [0,1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Binary ROC Curve (Disfluent)")
    plt.legend()
    plt.tight_layout()
    plt.show()

    print(f"\nROC AUC (Disfluent): {roc_auc:.4f}")


# ---------------------------
# 3. Hard Sample Analysis
# ---------------------------

def find_hard_samples(y_true, y_probs, file_paths, top_k=15):
    """
    Highest loss samples
    """

    probs = y_probs[:, 0]

    sample_loss = -np.log(
        probs * y_true + (1 - probs) * (1 - y_true) + 1e-9
    )

    hardest = np.argsort(sample_loss)[-top_k:]

    print("\nHard Samples:\n")

    for idx in hardest:
        print(file_paths[idx], "loss:", round(sample_loss[idx], 4))

    return hardest


def plot_label_distribution(y_true, y_pred, class_names):

    true_counts = np.bincount(y_true)
    pred_counts = np.bincount(y_pred)

    x = np.arange(len(class_names))

    plt.figure(figsize=(6, 4))
    plt.bar(x - 0.2, true_counts, width=0.4, label="Actual")
    plt.bar(x + 0.2, pred_counts, width=0.4, label="Predicted")

    plt.xticks(x, class_names)
    plt.ylabel("Count")
    plt.title("Actual vs Predicted Distribution")
    plt.legend()
    plt.tight_layout()
    plt.show()


# ---------------------------
# Driver
# ---------------------------

if __name__ == "__main__":

    y_true = np.load("outputs/y_true.npy")
    y_pred = np.load("outputs/y_pred.npy")
    y_probs = np.load("outputs/y_probs.npy")
    file_paths = np.load("outputs/file_paths.npy")

    class_names = ["Fluent", "Disfluent"]

    classification_metrics(y_true, y_pred, class_names)

    plot_confusion_matrix(y_true, y_pred, class_names)

    compute_log_likelihood(y_true, y_probs)

    plot_binary_roc(y_true, y_probs)

    find_hard_samples(y_true, y_probs, file_paths)

    plot_label_distribution(y_true, y_pred, class_names)
