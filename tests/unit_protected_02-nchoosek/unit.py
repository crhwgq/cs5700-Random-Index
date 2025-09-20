#!/usr/bin/python3
# -*- coding: utf-8 -*-

import os
import sys

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    + "/src/"
)
sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    + "/.admin_files/"
)

# Your code tests start here:
# To debug in pudb3
# Highlight the line of code below below
# Type 't' to jump 'to' it
# Type 's' to 'step' deeper
# Type 'n' to 'next' over
# Type 'f' or 'r' to finish/return a function call and go back to caller
from test_wrapper import test_wrapper
from rand import n_choose_2
from scipy.special import comb


def test() -> bool:
    for n in range(2, 10):
        if int(comb(n, 2)) != n_choose_2(n):
            return False
    return True


test_wrapper(test)
