from cProfile import label

import numpy as np
import matplotlib.pyplot as plt

def plot_raw_emg(n, sig, ex_num, restim, t):

    fig, axes = plt.subplots(n, 1, figsize=(12, 9), sharex=True)
    plt.subplots_adjust(hspace=0.3)

    for i in range(n):
        ch = sig[:, i]
        axes[i].plot(t, ch)
        axes[i].set_ylabel(f'"Электрод" {i + 1}', rotation=0, labelpad=30, va='center')
        axes[i].grid(True, linestyle='--', alpha=0.6)
        axes[i].fill_between(t, 0, np.max(ch), where=(restim[:, 0] == ex_num[0]),
                             color='#2ecc71', alpha=0.25, label='Сгибание')
        axes[i].fill_between(t, 0, np.max(ch), where=(restim[:, 0] == ex_num[1]),
                             color='#2980b9', alpha=0.25, label='Разгибание')
    axes[-1].set_xlabel('Время (с)')

    # plt.plot(t, restim)
    # plt.plot(t, rerepit)
    plt.show()

def plot_roc_auc(y:tuple[list, list], labels:tuple, x:list=None):
    count = len(y)
    for i in range(count):
        plt.subplot(count, 1, i)
        if y:
            plt.plot(x[i], y[i])
        else:
            plt.plot(y[i])
    plt.show()