#!/usr/bin/python3
# -*- coding: utf-8 -*-

# Remember: don't import or use anything else besides base python and numpy!

import numpy as np
import numpy.typing as npt


def n_choose_2(n: int) -> int:
    """
    Returns the value of n choose 2 as an int.

    2 is a special case of k:
    >>> import math
    >>> import random
    >>> for _ in range(5):
    ...     n = random.randint(2, 200)
    ...     assert ((n * (n - 1)) / 2) == math.factorial(n) / ( math.factorial(2) * math.factorial(n - 2))

    >>> n_choose_2(9)
    36

    >>> n_choose_2(99)
    4851
    """
    return int(((n * (n - 1)) / 2))


def contingency_table(
    labels_true: npt.NDArray[np.str_], labels_pred: npt.NDArray[np.int64]
) -> npt.NDArray[np.int64]:
    """
    Returns the contingency table as an np array of integers.

    >>> actuald = np.array(["a", "a", "b", "confusion", "d"])
    >>> guesses = np.array([1, 1, 0, 0, 2])
    >>> contingency_table(actuald, guesses)
    array([[0, 2, 0],
           [1, 0, 0],
           [1, 0, 0],
           [0, 0, 1]])

    >>> from sklearn.metrics.cluster import contingency_matrix
    >>> actuald = np.array(["a", "a", "b", "confusion", "d"])
    >>> guesses = np.array([1, 1, 0, 0, 2])
    >>> contingency = contingency_table(actuald, guesses)
    >>> (contingency_matrix(actuald, guesses) == contingency).all()
    True
    """
    # Get the unique labels from the true array, then get the index of label in the original actual array
    true_labels, rows = np.unique(labels_true, return_inverse=True)

    # Get the unique labels from the prediction array, then get the index of label in the original guess array
    guess_labels, cols = np.unique(labels_pred, return_inverse=True)

    # Initialize array
    contingency = np.zeros((len(true_labels), len(guess_labels)), int)

    # Fill array with values
    for i in range(len(cols)):
        contingency[rows[i], cols[i]] += 1

    return contingency


def confusion_table(contingency: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """
    Returns the confusion matrix as an np array of integers.

    >>> actuald = np.array(["a", "a", "b", "confusion", "d"])
    >>> guesses = np.array([1, 1, 0, 0, 2])
    >>> contingency = contingency_table(actuald, guesses)
    >>> confusion_table(contingency)
    array([[16,  2],
           [ 0,  2]])

    >>> from sklearn.metrics.cluster import contingency_matrix
    >>> from sklearn.metrics.cluster import pair_confusion_matrix
    >>> actuald = np.array(["a", "a", "b", "confusion", "d"])
    >>> guesses = np.array([1, 1, 0, 0, 2])
    >>> contingency = contingency_table(actuald, guesses)
    >>> confusion = confusion_table(contingency)
    >>> (pair_confusion_matrix(actuald, guesses) == confusion).all()
    True
    """
    # Total number of samples
    num_samples = np.int64(contingency.sum())

    # Sums across axis = 0, axis = 1
    sum_a1 = np.ravel(contingency.sum(axis=1))
    sum_a2 = np.ravel(contingency.sum(axis=0))

    # Squared sum
    sum_square = (contingency**2).sum()

    # Initialize empty matrix
    confusion = np.empty((2, 2), dtype=np.int64)

    # True Negative
    confusion[1, 1] = sum_square - num_samples

    # False Positive
    confusion[0, 1] = (contingency.dot(sum_a2).sum()) - sum_square

    # False Negative
    confusion[1, 0] = (contingency.transpose().dot(sum_a1).sum()) - sum_square

    # True Positive
    confusion[0, 0] = (num_samples**2) - confusion[0, 1] - confusion[1, 0] - sum_square

    return confusion


def rand(confusion: npt.NDArray[np.int64]) -> float:
    """
    Returns the Rand Index as a float.

    >>> from sklearn.metrics.cluster import pair_confusion_matrix
    >>> actuald = np.array(["a", "a", "b", "confusion", "d"])
    >>> guesses = np.array([1, 1, 0, 0, 2])
    >>> confusion = pair_confusion_matrix(actuald, guesses)
    >>> rand(confusion)
    0.9

    >>> from sklearn.metrics.cluster import pair_confusion_matrix
    >>> from sklearn.metrics.cluster import rand_score
    >>> actuald = np.array(["a", "a", "b", "confusion", "d"])
    >>> guesses = np.array([1, 1, 0, 0, 2])
    >>> confusion = pair_confusion_matrix(actuald, guesses)
    >>> abs(rand_score(actuald, guesses) - rand(confusion)) < 0.1
    True
    """
    # TP + TN
    numerator = (confusion.diagonal()).sum()

    # TP + FP + FN + TN
    denominator = confusion.sum()

    # Safety
    if numerator == denominator or denominator == 0:
        return 1.0

    return float(numerator / denominator)
