import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.neural_network import MLPClassifier

import joblib

from Learning_modules.Base_class import ModelAnalyzer

class SklearnModelLearning(ModelAnalyzer):

    def execute(self, xtr, xte, ytr, yte):

        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(xtr, ytr)
        #
        print("LogReg ROC-AUC:", roc_auc_score(yte, clf.predict_proba(xte)[:, 1]))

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

        if len(np.shape(xtr)) > 2:
            xtr = [np.concatenate(x) for x in xtr]
            xte = [np.concatenate(x) for x in xte]

        model.fit(xtr, ytr)
        plt.plot(model.loss_curve_)
        plt.show()

        filename = 'Trained_models/sklearn_models/MLP_model'

        joblib.dump(model, filename)

        model = joblib.load(filename)

        y_proba = model.predict_proba(xte)[:, 1]

        self.calc_metrics(xte, yte, y_proba)