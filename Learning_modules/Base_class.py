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
    def macro_auc(yte, y_proba):
        return roc_auc_score(yte, y_proba, multi_class='ovr', average='macro') * 100
    @staticmethod
    def _compute_single_model_stats(yte, y_proba, active_threshold=0.75):
        """Вспомогательный метод для расчета всех метрик одной модели."""
        y_proba = np.asarray(y_proba)
        yte = np.asarray(yte)

        # Принятие решения с защитой от ложных срабатываний
        # По умолчанию выбираем класс с максимальной вероятностью
        yhat = np.argmax(y_proba, axis=1)

        # Если модель выбрала движение (1 или 2), но уверенность ниже порога — оставляем в покое (0)
        low_conf_mask = (yhat != 0) & (np.max(y_proba[:, 1:], axis=1) < active_threshold)
        yhat[low_conf_mask] = 0

        # Матрица ошибок 3x3
        cm = confusion_matrix(yte, yhat, labels=[0, 1, 2])

        # Показатели безопасности связанные с протезированием
        total_rest = np.sum(yte == 0)
        false_activations = cm[0, 1] + cm[0, 2]
        far = (false_activations / total_rest) * 100 if total_rest > 0 else 0.0
        rest_recall = (cm[0, 0] / total_rest) * 100 if total_rest > 0 else 0.0

        # Ошибки направления среди активных движений (1 <-> 2)
        total_active = np.sum(yte != 0)
        direction_errors = cm[1, 2] + cm[2, 1]
        dir_err_rate = (direction_errors / total_active) * 100 if total_active > 0 else 0.0

        # Чувствительность (Recall) отдельно по сгибанию (1) и разгибанию (2)
        total_flex = np.sum(yte == 1)
        flex_recall = (cm[1, 1] / total_flex) * 100 if total_flex > 0 else 0.0

        total_ext = np.sum(yte == 2)
        ext_recall = (cm[2, 2] / total_ext) * 100 if total_ext > 0 else 0.0

        # сбалансированные метрики
        acc = np.mean(yhat == yte) * 100
        bal_acc = balanced_accuracy_score(yte, yhat) * 100
        macro_f1 = f1_score(yte, yhat, average='macro') * 100

        # Оценка стабильности (частота переключений предсказаний подряд)
        switches = np.sum(np.diff(yhat) != 0)
        jitter_rate = (switches / len(yhat)) * 100

        # Macro ROC-AUC (One-vs-Rest)
        try:
            macro_auc = roc_auc_score(yte, y_proba, multi_class='ovr', average='macro') * 100
        except ValueError:
            macro_auc = 0.0

        return {
            'yhat': yhat,
            'cm': cm,
            'acc': acc,
            'bal_acc': bal_acc,
            'macro_f1': macro_f1,
            'macro_auc': macro_auc,
            'rest_recall': rest_recall,
            'far': far,
            'flex_recall': flex_recall,
            'ext_recall': ext_recall,
            'dir_err_rate': dir_err_rate,
            'jitter_rate': jitter_rate
        }

    @classmethod
    def calc_metrics(cls, yte, y_proba_global, y_proba_ft, active_threshold=0.55, yte_ft=None):
        """
        Сравнительный анализ Глобальной (Global) и Настроенной (Fine-Tuned) моделей
        для 3-классовой задачи ЭМГ (0 - Покой, 1 - Сгибание, 2 - Разгибание).
        """
        if yte_ft is None:
            yte_ft = yte

        g = cls._compute_single_model_stats(yte, y_proba_global, active_threshold)
        f = cls._compute_single_model_stats(yte_ft, y_proba_ft, active_threshold)

        # (Название метрики, ключ, единица измерения, чем больше тем лучше?)
        metrics_spec = [
            ("Общая точность (Accuracy)", "acc", "%", True),
            ("Сбалансированная точность", "bal_acc", "%", True),
            ("Macro F1-score", "macro_f1", "%", True),
            ("Macro ROC-AUC (OvR)", "macro_auc", "%", True),
            ("Удержание покоя (Recall 0)", "rest_recall", "%", True),
            ("Ложные активации (FAR)", "far", "%", False),
            ("Чувствит. сгибания (Recall 1)", "flex_recall", "%", True),
            ("Чувствит. разгибания (Recall 2)", "ext_recall", "%", True),
            ("Путаница направлений (1<->2)", "dir_err_rate", "%", False),
            ("Частота переключений (Jitter)", "jitter_rate", "%", False),
        ]

        print(f"Сравнение моделей (порог активации: {active_threshold})")
        print(f"{'Метрика':<33} | {'Global':>10} | {'Fine-Tuned':>10} | {'Дельта':>10}")

        for label, key, unit, higher_is_better in metrics_spec:
            val_g = g[key]
            val_f = f[key]
            diff = val_f - val_g

            diff_str = f"{diff:+.2f}{unit}"
            print(f"{label:<33} | {val_g:>8.2f}{unit} | {val_f:>8.2f}{unit} | {diff_str:>10}")

        # Вывод матриц ошибок рядом
        print("Матрица ошибок — global (строки: истина, столбцы: прогноз):")
        print(g['cm'])
        print("\nМатрица ошибок — fine-tuned (строки: истина, столбцы: прогноз):")
        print(f['cm'])

        # Визуализация ROC-кривых (OvR) рядом на двух графиках
        class_names = ['Покой (0)', 'Сгибание (1)', 'Разгибание (2)']
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

        datasets = [
            ("Global Model", yte, np.asarray(y_proba_global), axes[0]),
            ("Fine-Tuned Model", yte_ft, np.asarray(y_proba_ft), axes[1])
        ]

        for title, y_true, probs, ax in datasets:
            for i, name in enumerate(class_names):
                y_true_bin = (np.asarray(y_true) == i).astype(int)
                if len(np.unique(y_true_bin)) > 1:
                    fpr, tpr, _ = roc_curve(y_true_bin, probs[:, i])
                    auc_val = roc_auc_score(y_true_bin, probs[:, i])
                    ax.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})")

            ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
            ax.set_title(title)
            ax.set_xlabel('False Positive Rate')
            ax.grid(alpha=0.3)
            ax.legend(loc='lower right')

        axes[0].set_ylabel('True Positive Rate')
        plt.tight_layout()
        plt.show()
