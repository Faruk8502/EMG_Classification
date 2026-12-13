import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    balanced_accuracy_score,
    f1_score,
    roc_curve,
    roc_auc_score
)

class ModelAnalyzer:
    @staticmethod
    def calc_metrics3(xte, yte, y_proba, active_threshold=0.75):
        """
        Оценка качества 3-классовой классификации ЭМГ:
        0 - Покой (Rest)
        1 - Сгибание (Sgybaniye)
        2 - Разгибание (Razgibaniye)

        y_proba: массив формы (N, 3) с вероятностями всех трех классов.
        active_threshold: порог уверенности для выхода из состояния покоя.
        """
        y_proba = np.asarray(y_proba)
        yte = np.asarray(yte)
        class_names = ['Покой (0)', 'Сгибание (1)', 'Разгибание (2)']

        # 1. Принятие решения с защитой от ложных срабатываний
        # По умолчанию выбираем класс с максимальной вероятностью
        yhat = np.argmax(y_proba, axis=1)

        # Если модель выбрала движение (1 или 2), но уверенность ниже порога — оставляем в покое (0)
        low_confidence_mask = (yhat != 0) & (np.max(y_proba[:, 1:], axis=1) < active_threshold)
        yhat[low_confidence_mask] = 0

        # 2. Матрица ошибок 3x3
        cm = confusion_matrix(yte, yhat, labels=[0, 1, 2])

        # 3. Специфичные для протезирования показатели безопасности
        total_rest = np.sum(yte == 0)
        false_activations = cm[0, 1] + cm[0, 2]  # Ошибки 0 -> 1 и 0 -> 2
        far = round((false_activations / total_rest) * 100, 2) if total_rest > 0 else 0.0
        rest_recall = round((cm[0, 0] / total_rest) * 100, 2) if total_rest > 0 else 0.0

        # Ошибки направления среди активных движений (1 <-> 2)
        total_active = np.sum(yte != 0)
        direction_errors = cm[1, 2] + cm[2, 1]
        dir_err_rate = round((direction_errors / total_active) * 100, 2) if total_active > 0 else 0.0

        # 4. Общие сбалансированные метрики
        acc = round(np.mean(yhat == yte) * 100, 2)
        bal_acc = round(balanced_accuracy_score(yte, yhat) * 100, 2)
        macro_f1 = round(f1_score(yte, yhat, average='macro') * 100, 2)

        # Оценка стабильности (частота переключений предсказаний подряд)
        switches = np.sum(np.diff(yhat) != 0)
        jitter_rate = round((switches / len(yhat)) * 100, 2)

        print(f"=== Результаты (порог активации: {active_threshold}) ===")
        print(f"Общая точность (Accuracy):       {acc} %")
        print(f"Сбалансированная точность:       {bal_acc} %")
        print(f"Macro F1-score:                  {macro_f1} %")
        print("-" * 45)
        print(f"Удержание покоя (Recall 0):      {rest_recall} % ({cm[0, 0]}/{total_rest})")
        print(f"Ложные активации из покоя (FAR): {far} % ({false_activations} срабатываний)")
        print(f"Путаница направлений (1 <-> 2):  {dir_err_rate} % ({direction_errors}/{total_active})")
        print(f"Частота переключений (Jitter):   {jitter_rate} % ({switches} переходов)")
        print("-" * 45)
        print("Матрица ошибок (строки - истина, столбцы - прогноз):")
        print(cm)
        print("\nПодробный отчет по классам:")
        print(classification_report(yte, yhat, target_names=class_names, digits=3, zero_division=0))

        # 5. Построение ROC-кривых (One-vs-Rest) для каждого класса
        plt.figure(figsize=(7, 5))
        for i, name in enumerate(class_names):
            y_true_bin = (yte == i).astype(int)
            if len(np.unique(y_true_bin)) > 1:
                fpr, tpr, _ = roc_curve(y_true_bin, y_proba[:, i])
                auc_val = roc_auc_score(y_true_bin, y_proba[:, i])
                plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})")

        plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC-кривые (One-vs-Rest)')
        plt.legend(loc='lower right')
        plt.grid(alpha=0.3)
        plt.show()

    @staticmethod
    def calc_metrics(xte, yte, y_proba):

        yhat = (y_proba >= 0.6).astype(int)
        # acc = accuracy_score(y_test, yhat)
        TP = int(sum(np.array(yhat) * np.array(yte)))
        FN = sum(yte) - TP
        se = round(TP / (TP + FN) * 100, 2)
        TN = sum([not (x or y) for x, y in zip(yte, yhat)])
        FP = sum([1 if x > y else 0 for x, y in zip(yhat, yte)])
        sp = round(TN / (TN + FP) * 100, 2)

        l = len(yhat)
        d = sum([abs(yte[i] - yhat[i]) for i in range(l)])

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
        fpr, tpr, _ = roc_curve(yte, y_proba)

        # create ROC curve
        plt.plot(fpr, tpr)
        plt.ylabel('True Positive Rate')
        plt.xlabel('False Positive Rate')
        plt.show()