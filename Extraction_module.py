import numpy as np

class Extractor:

    def __init__(self, fs:int, ex_idx:dict, attempts:tuple):
        self.fs = fs
        self.ex_idx = ex_idx
        self.attempts = attempts

    def _exctract_segment(self, slice:np.ndarray):
        window = int(self.fs * 0.2)
        step = int(window * 0.25)
        extracted_segment = []
        for i in range(0, np.shape(slice)[0] - window + 1, step):
            fragment = slice[i:i + window, :]
            extracted_segment.append(fragment.ravel(order='F'))
        return np.array(extracted_segment)

    def extract_emg(self, data:tuple, container:dict, categories):

        emg, rest, rerep = data

        for ex, idx in self.ex_idx.items():

            # Начало отрывка с серией нужных упражнений
            start = np.size(rest) - np.where(rest[::-1] == idx - 1)[0][0]
            # Конец отрывка
            end = np.size(rest) - np.where(rest[::-1] == idx)[0][0]

            k = 10**6
            frag_sig, frag_rest, frag_rep = emg[start:end] * k, rest[start:end], rerep[start:end]

            for a in self.attempts:
                mask = ((frag_rep == a) & (frag_rest > 0))[:, 0]
                extracted_slice = self._exctract_segment(frag_sig[mask, :])
                container[ex][categories[0]][f'{a}'].append(extracted_slice.copy())
                mask = ((frag_rep == a) & (frag_rest == 0))[:, 0]
                extracted_slice = self._exctract_segment(frag_sig[mask, :])
                container[ex][categories[1]][f'{a}'].append(extracted_slice.copy())

        return container