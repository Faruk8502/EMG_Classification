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

class Learning:

    def __init__(self, raw_data):
        self.raw_data = raw_data

    def _preprocess_features(self, X_train: np.ndarray, X_test: np.ndarray):
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        return X_train_scaled, X_test_scaled

    def _extract_emg_features(self, X: np.ndarray, zc_threshold: float = 0.5) -> np.ndarray:
        # Разделяем на 2 канала по 400 отсчетов
        ch1 = X[:, :400]
        ch2 = X[:, 400:]

        features = []
        ch_rms = []

        for ch in (ch1, ch2):
            # Убираем постоянную составляющую для корректного ZC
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

        # Добавляем признак баланса мышц-антагонистов
        antagonist_ratio = np.log((ch_rms[0] + 1e-6) / (ch_rms[1] + 1e-6))
        features.append(antagonist_ratio)

        return np.column_stack(features)

    def execute(self, Xtr, Xte, Ytr, Yte):

        Xtr_n, Xte_n = self._extract_emg_features(Xtr), self._extract_emg_features(Xte)
        Xtr_n, Xte_n = self._preprocess_features(Xtr_n, Xte_n)

        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(Xtr_n, Ytr)
        #
        print("LogReg ROC-AUC:", roc_auc_score(Yte, clf.predict_proba(Xte_n)[:, 1]))

        model = MLPClassifier(
            hidden_layer_sizes=(128, 32),
            activation='relu',
            solver='adam',
            alpha=0.1,
            batch_size=32,
            learning_rate_init=1e-3,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            max_iter=500,
            random_state=42
        )

        # model = MLPClassifier(
        #     hidden_layer_sizes=(16,),
        #     activation='tanh',
        #     solver='adam',
        #     alpha=2.0,
        #     # batch_size=32,
        #     learning_rate_init=1e-3,
        #     # early_stopping=False,
        #     # validation_fraction=0.15,
        #     # n_iter_no_change=15,
        #     max_iter=300,
        #     random_state=42
        # )

        if len(np.shape(Xtr_n)) > 2:
            Xtr_n = [np.concatenate(x) for x in Xtr_n]
            Xte_n = [np.concatenate(x) for x in Xte_n]

        model.fit(Xtr_n, Ytr)
        plt.plot(model.loss_curve_)
        plt.show()

        filename = 'MLP_model'

        joblib.dump(model, filename)

        model = joblib.load(filename)

        y_proba = model.predict_proba(Xte_n)[:, 1]
        yhat = (y_proba >= 0.6).astype(int)
        # acc = accuracy_score(y_test, yhat)
        TP = int(sum(np.array(yhat) * np.array(Yte)))
        FN = sum(Yte) - TP
        se = round(TP / (TP + FN) * 100, 2)
        TN = sum([not (x or y) for x, y in zip(Yte, yhat)])
        FP = sum([1 if x > y else 0 for x, y in zip(yhat, Yte)])
        sp = round(TN / (TN + FP) * 100, 2)

        l = len(yhat)
        d = sum([abs(Yte[i] - yhat[i]) for i in range(l)])

        acc = round((TN + TP) / l * 100, 2)
        print('Точность:', acc, '%')
        print('Количество элементов тестовой выборки:', l)
        print('TP:', TP)
        print('TN:', TN)
        print('FP:', FP)
        print('FN:', FN)
        print('Количество несовпадений:', d)
        print('Чувствительность:', se, '%')
        print('Специфичность:', sp, '%')
        fpr, tpr, _ = roc_curve(Yte, y_proba)

        # create ROC curve
        plt.plot(fpr, tpr)
        plt.ylabel('True Positive Rate')
        plt.xlabel('False Positive Rate')
        plt.show()

    def make_train_test(self):
        # Явно задаём соответствие: класс -> метка
        target_classes = {'Razgibaniye': 1, 'Sgybaniye': 0}
        selected_train_keys = ('1', '3', '5', '6')
        selected_test_keys = ('2', '4')

        X_train, Y_train = [], []
        X_test, Y_test = [], []

        for class_name, label in target_classes.items():
            activity_data = self.raw_data[class_name]['Activity']

            train_part = np.concatenate([np.concatenate(activity_data[k], axis=0) for k in selected_train_keys], axis=0)
            test_part = np.concatenate([np.concatenate(activity_data[k], axis=0) for k in selected_test_keys], axis=0)

            X_train.append(train_part)
            Y_train.append(np.full(train_part.shape[0], label))

            X_test.append(test_part)
            Y_test.append(np.full(test_part.shape[0], label))

        return (
            np.concatenate(X_train, axis=0),
            np.concatenate(Y_train, axis=0),
            np.concatenate(X_test, axis=0),
            np.concatenate(Y_test, axis=0)
        )