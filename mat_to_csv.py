import scipy.io as sio
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def plot_raw_emg(n, sig):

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

class Extractor:

    def __init__(self, fs, exs):
        self.fs = fs
        self.exs = exs
        self.classes = dict.fromkeys(list(exs.keys()) + ['Фон'])

    def _exctract_segment(self, slice:np.ndarray):
        window = int(self.fs * 0.2)
        step = int(window * 0.25)
        extracted_segment = []
        for i in range(0, np.shape(slice)[0] - window + 1, step):
            fragment = slice[i:i + window, :]
            extracted_segment.append(fragment)
        return np.array(extracted_segment)

    def extract_emg(self, sig:np.ndarray, rest:np.ndarray, rep:np.ndarray):
        attempts = np.unique(rep)

        for item in self.exs.items():
            subclass = {
                'Activity': {str(a): [] for a in attempts},
                'Phone': {str(a): [] for a in attempts}
            }
            # Начало отрывка с серией нужных упражнений
            start = np.size(rest) - np.where(rest[::-1] == item[1] - 1)[0][0]
            # Конец отрывка
            end = np.size(rest) - np.where(rest[::-1] == item[1])[0][0]
            frag_sig, frag_rest, frag_rep = sig[start:end], rest[start:end], rep[start:end]

            for a in attempts:
                mask = ((frag_rep == a) & (frag_rest > 0))[:, 0]
                extracted_slice = self._exctract_segment(frag_sig[mask, :])
                subclass['Activity'][f'{a}'].append(extracted_slice.copy())
                mask = ((frag_rep == a) & (frag_rest == 0))[:, 0]
                extracted_slice = self._exctract_segment(frag_sig[mask, :])
                subclass['Phone'][f'{a}'].append(extracted_slice.copy())

            self.classes[item[0]] = subclass.copy()
            subclass.clear()

    def make_train_test(self):
        classes = {'Razgibaniye': [], 'Sgybaniye': [], 'Phone': []}
        # data
        # X_Train = self.classes['Sgybaniye']['Activity'].reshape(arr.shape[0], -1)
# Данные из справки
offset = {'B': 0, 'C': 17, 'D': 40}
ex = {'Sgybaniye': 13, 'Razgybaniye':14}
ex_num = [num + offset['B'] for num in ex.values()]

# Извлекаем данные из mat-файла
mat_file = 's1_0/DB3_s1/S1_E1_A1.mat'

mat = sio.loadmat(mat_file)
mat = {k: v for k, v in mat.items()}
restim = mat['restimulus']
rerepit = mat['rerepetition']
emg = mat['emg']

# Задаём базовые параметры сигнала
fs = 2000
T = 1/fs
extractor = Extractor(fs, ex)

# Задаём параметры конкретного сигнала
N = np.size(restim)
t = np.linspace(start=0, stop=N / fs, num=N)

ch_num = np.shape(emg)[1]

# plt.plot(t, restim)
# plt.plot(t, rerepit)
# plt.show()

# plot_raw_emg(ch_num, emg)
extractor.extract_emg(emg[:, 8:10], restim, rerepit)
extractor.make_train_test()
x = 0

