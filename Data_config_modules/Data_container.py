from scipy.io import loadmat
import numpy as np
from Plot_modules.Plot_module import plot_raw_emg
''' Создадим контейнер, в котором для каждого упражнения будем 
записывать участки с мышечным сокращением и фон (2 категории) для каждой попытки 
каждого пациента без ампутации data_container1 и с ампутацией data_container2'''
class DataContainer:

    def __init__(self, fs, exercises, indexes, attempts, categories):
        self.fs = fs
        self.indexes = indexes
        self.container = {}

        self.rec = []
        self.stimulus = []
        self.repitition = []

        self.stimulus_key = 'restimulus'
        self.repitition_key = 'rerepetition'
        self.rec_key = 'emg'

        self.attempts = attempts
        self.categories = categories
        self.exercises = exercises

        for ex in self.exercises:
            self.container[ex] = dict(
                [(category, {str(a): [] for a in attempts}) for category in self.categories]
            )

    def fill_data_container(self, mat_file, plot=False):

        for filepath in mat_file:

            mat = self._read_mat(filepath)

            self.stimulus = mat[self.stimulus_key]
            self.repitition = mat[self.repitition_key]
            self.rec = mat[self.rec_key]

            if plot:
                n = np.size(self.stimulus)
                t = np.linspace(start=0, stop=n / self.fs, num=n)
                ch_num = np.shape(self.rec)[1]
                plot_raw_emg(ch_num, self.rec, (13, 14), self.stimulus, t)

            self._extract_data()

    def clear_data_container(self):
        self.rec = []
        self.stimulus = []
        self.repitition = []
        for ex in self.exercises:
            self.container[ex] = dict(
                [(category, {str(a): [] for a in self.attempts}) for category in self.categories]
            )

    @staticmethod
    def _read_mat(filepath):
        mat = loadmat(filepath)
        return {k: v for k, v in mat.items()}

    def _extract_data(self):

        for ex, idx in self.indexes.items():

            # Начало отрывка с серией нужных упражнений
            start = np.size(self.stimulus) - np.where(self.stimulus[::-1] == idx - 1)[0][0]
            # Конец отрывка
            end = np.size(self.stimulus) - np.where(self.stimulus[::-1] == idx)[0][0]

            k = 10**6 # Переводим данные в микровольты
            frag_sig, frag_rest, frag_rep = (
                self.rec[start:end] * k,
                self.stimulus[start:end],
                self.repitition[start:end]
            )

            for a in self.attempts:
                mask = ((frag_rep == a) & (frag_rest > 0))[:, 0]
                extracted_slice = self._extract_segment(frag_sig[mask, :])
                self.container[ex][self.categories[0]][f'{a}'].append(extracted_slice.copy())
                mask = ((frag_rep == a) & (frag_rest == 0))[:, 0]
                extracted_slice = self._extract_segment(frag_sig[mask, :])
                self.container[ex][self.categories[1]][f'{a}'].append(extracted_slice.copy())

    def _extract_segment(self, slice:np.ndarray):
        window = int(self.fs * 0.2)
        step = int(window * 0.25)
        extracted_segment = []
        for i in range(0, np.shape(slice)[0] - window + 1, step):
            fragment = slice[i:i + window, :]
            extracted_segment.append(fragment.ravel(order='F'))
        return np.array(extracted_segment)