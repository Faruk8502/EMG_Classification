import numpy as np
from sklearn.preprocessing import StandardScaler

class DataProcessor:
    @staticmethod
    def make_train_test(
            raw_data,
            selected_train_keys=None,
            selected_val_keys=None,
            selected_test_keys=None,
            val=False):

        exs = {
            'Activity': {
                'Razgibaniye':
                    {
                        'label': 1
                    },
                'Sgybaniye':
                    {
                        'label': 2
                    },
            },
            'Phone': {
                'Razgibaniye':
                    {
                        'label': 0
                    },
                'Sgybaniye':
                    {
                        'label': 0
                    },
            }
        }
        # selected_train_keys = ('1', '3', '4', '6') if not val else ('1', '4', '6')
        # selected_val_keys = ('3',) if val else None
        # selected_test_keys = ('2', '5')

        xtr, ytr = [], []
        xval, yval = [], []
        xte, yte = [], []

        for category in exs.items():
            for ex in category[1].items():
                activity_data = raw_data[ex[0]][category[0]]

                train_part = np.concatenate([np.concatenate(activity_data[k], axis=0) for k in selected_train_keys],
                                            axis=0)
                val_part = np.concatenate([np.concatenate(activity_data[k], axis=0) for k in selected_val_keys],
                                          axis=0) if val else None
                test_part = np.concatenate([np.concatenate(activity_data[k], axis=0) for k in selected_test_keys],
                                           axis=0)

                xtr.append(train_part)
                ytr.append(np.full(train_part.shape[0], ex[1]['label']))

                if val:
                    xval.append(val_part)
                    yval.append(np.full(val_part.shape[0], ex[1]['label']))

                xte.append(test_part)
                yte.append(np.full(test_part.shape[0], ex[1]['label']))

        return (
            np.concatenate(xtr, axis=0),
            np.concatenate(ytr, axis=0),
            np.concatenate(xval, axis=0) if val else None,
            np.concatenate(yval, axis=0) if val else None,
            np.concatenate(xte, axis=0),
            np.concatenate(yte, axis=0)
        )

    @staticmethod
    def extract_emg_features(x: np.ndarray, zc_threshold: float = 0.5) -> np.ndarray:
        # Разделяем на 2 канала по 400 отсчетов
        ch1 = x[:, :400]
        ch2 = x[:, 400:]

        features = []
        ch_rms = []

        for ch in (ch1, ch2):
            # Убираем постоянную составляющую
            ch_centered = ch - np.mean(ch, axis=1, keepdims=True)

            mav = np.mean(np.abs(ch_centered), axis=1)
            rms = np.sqrt(np.mean(ch_centered ** 2, axis=1))
            wl = np.sum(np.abs(np.diff(ch_centered, axis=1)), axis=1)

            # ZC с порогом против шума
            sign_change = (ch_centered[:, :-1] * ch_centered[:, 1:]) < 0
            amp_diff = np.abs(np.diff(ch_centered, axis=1)) > zc_threshold
            zc = np.sum(sign_change & amp_diff, axis=1)

            features.extend([mav, rms, wl, zc])
            ch_rms.append(rms)

        # Добавляем признак баланса мышц
        antagonist_ratio = np.log((ch_rms[0] + 1e-6) / (ch_rms[1] + 1e-6))
        features.append(antagonist_ratio)

        return np.column_stack(features)

    @staticmethod
    def preprocess_features(xtr: np.ndarray, xte: np.ndarray):
        scaler = StandardScaler()
        xtr_scaled = scaler.fit_transform(xtr)
        xte_scaled = scaler.transform(xte)
        return xtr_scaled, xte_scaled