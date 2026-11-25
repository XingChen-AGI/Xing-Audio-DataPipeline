import os
import math
import numpy as np
import json


def load_cmvn(cmvn_file):
    with open(cmvn_file) as f:
        cmvn_stats = json.load(f)

    means = cmvn_stats['mean_stat']
    variance = cmvn_stats['var_stat']
    count = cmvn_stats['frame_num']
    for i in range(len(means)):
        means[i] /= count
        variance[i] = variance[i] / count - means[i] * means[i]
        if variance[i] < 1.0e-20:
            variance[i] = 1.0e-20
        variance[i] = 1.0 / math.sqrt(variance[i])
    cmvn = np.array([means, variance])
    return cmvn


def read_symbol_table(symbol_table_file):
    symbol_table = {}
    with open(symbol_table_file, 'r', encoding='utf8') as fin:
        for line in fin:
            arr = line.strip().split()
            assert len(arr) == 2
            arr[0] = arr[0].replace('▁', ' ')
            symbol_table[int(arr[1])] = arr[0]
    return symbol_table

def read_prior_data(prior_file):
    prior_dict = {}
    with open(prior_file, 'r', encoding='utf8') as fin:
        for line in fin:
            arr = line.strip().split()
            assert len(arr) == 2
            prior_dict[arr[0]] = float(arr[1])
    return prior_dict

def read_confusion_data(confusion_file):
    confusion_matrix = {}
    with open(confusion_file, 'r', encoding='utf8') as fin:
        for line in fin:
            arr = line.strip().split()
            assert len(arr) > 2
            value = [float(a) for a in arr[2:]]
            if arr[0] not in confusion_matrix.keys():
                confusion_matrix[arr[0]] = {}
            try:
                confusion_matrix[arr[0]][arr[1]] = value
            except KeyError:
                confusion_matrix[arr[0]] = {}
                confusion_matrix[arr[0]][arr[1]] = value
    return confusion_matrix

