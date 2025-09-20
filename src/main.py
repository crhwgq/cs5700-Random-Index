#!/usr/bin/python3
# -*- coding: utf-8 -*-

# Remember: don't import or use anything else besides base python and numpy!
# This is a demonstration of how your functions could be used.
# They should match the ones from sklearn and scipy,
# but not use those as imports!

import rand
import numpy as np
from scipy.special import comb  # type: ignore
from sklearn.metrics.cluster import contingency_matrix  # type: ignore
from sklearn.metrics.cluster import pair_confusion_matrix
from sklearn.metrics.cluster import rand_score

labels_true = np.array(
    [
        "x",
        "x",
        "x",
        "x",
        "x",
        "o",
        "x",
        "o",
        "o",
        "o",
        "o",
        "v",
        "x",
        "x",
        "v",
        "v",
        "v",
    ]
)
labels_pred = np.array([1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3])

print("Your n_choose_2 with n=7\n", rand.n_choose_2(7))
print("SciPy's comb with n=7, k=2\n", comb(7, 2))

contingency = rand.contingency_table(labels_true, labels_pred)
print("\nYour contingency:\n", contingency)
print("sklearn's contingency:\n", contingency_matrix(labels_true, labels_pred))

confusion = rand.confusion_table(contingency)
print("\nYour confusion:\n", confusion)
print("sklearn's confusion:\n", pair_confusion_matrix(labels_true, labels_pred))

print("\nYour rand:", rand.rand(confusion))
print("sklearn's rand:", rand_score(labels_true, labels_pred))
