import scipy.io as sio
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import joblib

class Extractor:

    def __init__(self, fs:int, exs:dict, attempts:tuple):
        self.fs = fs
        self.exs = exs
        self.raw_windows = dict()
        self.attempts = attempts
        keys = dict.fromkeys(list(exs.keys()))
        for key in keys:
            self.raw_windows[key] = {
            'Activity': {str(a): [] for a in self.attempts},
            'Phone': {str(a): [] for a in self.attempts}
        }

    def _exctract_segment(self, slice:np.ndarray):
        window = int(self.fs * 0.2)
        step = int(window * 0.25)
        extracted_segment = []
        for i in range(0, np.shape(slice)[0] - window + 1, step):
            fragment = slice[i:i + window, :]
            extracted_segment.append(fragment.ravel(order='F'))
        return np.array(extracted_segment)

    def extract_emg(self, sig:np.ndarray, rest:np.ndarray, rep:np.ndarray):
        attempts = np.unique(rep)

        for item in self.exs.items():

            # Начало отрывка с серией нужных упражнений
            start = np.size(rest) - np.where(rest[::-1] == item[1] - 1)[0][0]
            # Конец отрывка
            end = np.size(rest) - np.where(rest[::-1] == item[1])[0][0]

            k = 10**6
            frag_sig, frag_rest, frag_rep = sig[start:end] * k, rest[start:end], rep[start:end]

            for a in self.attempts:
                mask = ((frag_rep == a) & (frag_rest > 0))[:, 0]
                extracted_slice = self._exctract_segment(frag_sig[mask, :])
                self.raw_windows[item[0]]['Activity'][f'{a}'].append(extracted_slice.copy())
                mask = ((frag_rep == a) & (frag_rest == 0))[:, 0]
                extracted_slice = self._exctract_segment(frag_sig[mask, :])
                self.raw_windows[item[0]]['Phone'][f'{a}'].append(extracted_slice.copy())