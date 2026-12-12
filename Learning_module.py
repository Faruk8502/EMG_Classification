import copy
import random
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
# from sklearn.pipeline import make_pipeline

import torch
import torch.nn as nn
from torch.fx.experimental.dynamic_spec import STATIC
from torch.utils.data import TensorDataset, DataLoader

import joblib

class ModelAnalyzer:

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

    @staticmethod
    def make_train_test(raw_data, val=False):

        target_classes = {'Razgibaniye': 1, 'Sgybaniye': 0}
        selected_train_keys = ('1', '3', '4', '6') if not val else ('1', '4', '6')
        selected_val_keys = ('3',) if val else None
        selected_test_keys = ('2', '5')

        xtr, ytr = [], []
        xval, yval = [], []
        xte, yte = [], []

        for class_name, label in target_classes.items():
            activity_data = raw_data[class_name]['Activity']

            train_part = np.concatenate([np.concatenate(activity_data[k], axis=0) for k in selected_train_keys], axis=0)
            val_part = np.concatenate([np.concatenate(activity_data[k], axis=0) for k in selected_val_keys], axis=0) if val else None
            test_part = np.concatenate([np.concatenate(activity_data[k], axis=0) for k in selected_test_keys], axis=0)

            xtr.append(train_part)
            ytr.append(np.full(train_part.shape[0], label))

            if val:
                xval.append(val_part)
                yval.append(np.full(val_part.shape[0], label))

            xte.append(test_part)
            yte.append(np.full(test_part.shape[0], label))

        return (
            np.concatenate(xtr, axis=0),
            np.concatenate(ytr, axis=0),
            np.concatenate(xval, axis=0) if val else None,
            np.concatenate(yval, axis=0) if val else None,
            np.concatenate(xte, axis=0),
            np.concatenate(yte, axis=0)
        )
    @staticmethod
    def _extract_emg_features(x: np.ndarray, zc_threshold: float = 0.5) -> np.ndarray:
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
    def _preprocess_features(xtr: np.ndarray, xte: np.ndarray):
        scaler = StandardScaler()
        xtr_scaled = scaler.fit_transform(xtr)
        xte_scaled = scaler.transform(xte)
        return xtr_scaled, xte_scaled

class SklearnModelLearning(ModelAnalyzer):

    def execute(self, xtr, xte, ytr, yte):

        xtr_n, xte_n = self._extract_emg_features(xtr), self._extract_emg_features(xte)
        xtr_n, xte_n = self._preprocess_features(xtr_n, xte_n)

        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(xtr_n, ytr)
        #
        print("LogReg ROC-AUC:", roc_auc_score(yte, clf.predict_proba(xte_n)[:, 1]))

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

        if len(np.shape(xtr_n)) > 2:
            xtr_n = [np.concatenate(x) for x in xtr_n]
            xte_n = [np.concatenate(x) for x in xte_n]

        model.fit(xtr_n, ytr)
        plt.plot(model.loss_curve_)
        plt.show()

        filename = 'Trained_models/sklearn_models/MLP_model'

        joblib.dump(model, filename)

        model = joblib.load(filename)

        y_proba = model.predict_proba(xte_n)[:, 1]

        self.calc_metrics(xte_n, yte, y_proba)

class TorchModelLearning(ModelAnalyzer, nn.Module):

    def __init__(self, input_dim, hidden_sizes=(128, 32), output_dim=2,
                 max_iter=500, patience=15, epochs_no_improve=0,
                 criterion=nn.CrossEntropyLoss()):
        super().__init__()

        self.seed_everything(42)

        # Архитектура модели
        layers = []
        in_features = input_dim

        for h_size in hidden_sizes:
            layers.append(nn.Linear(in_features, h_size))
            layers.append(nn.ReLU())
            in_features = h_size

        layers.append(nn.Linear(in_features, output_dim))  # Выходной слой (логиты)
        self.net = nn.Sequential(*layers)

        # Параметры обучения
        self.max_iter = max_iter
        self.patience = patience
        self.epochs_no_improve = epochs_no_improve
        self.criterion = criterion

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

    def set_learning_params(self, max_iter=500, patience=15, epochs_no_improve=0,
                            criterion=nn.CrossEntropyLoss()):
        # Параметры обучения
        self.max_iter = max_iter
        self.patience = patience
        self.epochs_no_improve = epochs_no_improve
        self.criterion = criterion

    def forward(self, x):
        return self.net(x)

    def train_without_val(self, train_loader, use_scheduler=True):
        best_train_loss = float('inf')
        epochs_no_improve = 0
        best_weights = copy.deepcopy(self.state_dict())
        tol = 1e-4

        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=1e-3,
            weight_decay=0.1  # L2-регуляризация
        )

        # Плавное снижение learning rate к концу обучения
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.max_iter, eta_min=1e-6
        ) if use_scheduler else None

        for epoch in range(self.max_iter):
            self.train()
            train_loss = 0.0

            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)

                optimizer.zero_grad()
                outputs = self(batch_x)
                loss = self.criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

                train_loss += loss.item() * batch_x.size(0)

            train_loss /= len(train_loader.dataset)

            if scheduler:
                scheduler.step()

            # Контроль сходимости по train_loss
            if train_loss < best_train_loss - tol:
                best_train_loss = train_loss
                best_weights = copy.deepcopy(self.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if (epoch + 1) % 20 == 0 or epochs_no_improve == 0:
                print(f"Эпоха {epoch + 1:03d}/{self.max_iter} | Train Loss: {train_loss:.4f}")

            if epochs_no_improve >= self.patience:
                print(f"\nСходимость достигнута на эпохе {epoch + 1}. Лучший Train Loss: {best_train_loss:.4f}")
                break

        return best_weights

    def train_with_val(self, train_loader, val_loader, optimizer=None):
        # Контрольные значения
        best_model_weights = copy.deepcopy(self.state_dict())
        epochs_no_improve = 0
        best_val_loss = float('inf')

        if not optimizer:
            optimizer = torch.optim.Adam(
                self.parameters(),
                lr=1e-3,
                weight_decay=1e-4  # L2-регуляризация
            )

        for epoch in range(self.max_iter):
            # Фаза обучения
            self.train()
            train_loss = 0.0
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)

                optimizer.zero_grad()  # Обнуляем градиенты
                outputs = self(batch_x)  # Прямой проход
                loss = self.criterion(outputs, batch_y)
                loss.backward()  # Обратное распространение ошибки
                optimizer.step()  # Шаг оптимизатора

                train_loss += loss.item() * batch_x.size(0)
            train_loss /= len(train_loader.dataset)

            # Фаза валидации
            self.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                    outputs = self(batch_x)
                    loss = self.criterion(outputs, batch_y)
                    val_loss += loss.item() * batch_x.size(0)
            val_loss /= len(val_loader.dataset)

            if val_loss < best_val_loss - 1e-4:  # Порог улучшения (tol в sklearn)
                best_val_loss = val_loss
                best_model_weights = copy.deepcopy(self.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if (epoch + 1) % 20 == 0 or epochs_no_improve == 0:
                print(f"Эпоха {epoch + 1:03d}/{self.max_iter} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

            if epochs_no_improve >= self.patience:
                print(f"\nРанняя остановка на эпохе {epoch + 1}. Лучший Val Loss: {best_val_loss:.4f}")
                break

        return best_model_weights

    def testing(self, best_model_weights, test_loader, xte, yte, mode:str):
        # Загружаем лучшие веса, сохраненные до начала переобучения
        self.load_state_dict(best_model_weights)

        # 6. Инференс (использование модели на тестовых данных)
        self.eval()
        all_preds = []
        all_probs = []

        with torch.no_grad():
            for batch_x, _ in test_loader:
                batch_x = batch_x.to(self.device)
                logits = self(batch_x)
                probs = torch.softmax(logits, dim=1)  # Вероятности классов
                preds = torch.argmax(probs, dim=1)  # Предсказанные метки классов

                all_probs.extend(probs.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())

        print("\nМатрица ошибок:")
        print(confusion_matrix(yte, all_preds))
        print("\nОтчет о классификации:")
        print(classification_report(yte, all_preds))

        all_probs = np.array([all_probs[i][1] for i, _ in enumerate(yte)])
        self.calc_metrics(xte, yte, all_probs)

        base_filename = 'Trained_models/torch_models/'

        model_type = 'глобальную' if mode=='global' else 'адаптированную'
        default_name = base_filename + 'mlp_pretrained.pth' if mode=='global' else 'mlp_finetuned.pth'
        ans = input(f'Сохранить полученную {model_type} модель? (1 - да, 0 - нет)\n')
        if ans == '1':
            # Сохранение для дальнейшего Fine-Tuning
            ans = input(f'Введите название файла (0 - по умолчанию {default_name}):\n')
            torch.save(self.state_dict(), default_name if ans == '0' else ans)

    def fine_tuning(self, ft_train_loader, ft_val_loader, patient_name):

        ans = input(f'Начать процедуру тонкой настройки модели под пациента {patient_name}?(1 - да, 0 - нет)\n')

        if ans == '0':
            return None

        # Этап 1: Обучение только выходного слоя
        print("Этап 1: Дообучение выходного слоя...")
        optimizer_stage1 = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.parameters()),
            lr=1e-3,  # Для нового/верхнего слоя можно оставить стандартный lr
            weight_decay=0.01  # Ослабляем регуляризацию, так как данных меньше
        )
        best_model_weights = self.train_with_val(ft_train_loader, ft_val_loader, optimizer_stage1)
        self.load_state_dict(best_model_weights)

        # Этап 2: Разморозка второго скрытого слоя и тонкая настройка
        print("\nЭтап 2: Частичный Fine-Tuning (слои 32 и выходной)...")
        for param in self.net[2].parameters():
            param.requires_grad = True

        #learning rate меньше для скрытого слоя и чуть больше для выходного
        optimizer_stage2 = torch.optim.Adam([
            {'params': self.net[2].parameters(), 'lr': 1e-4},
            {'params': self.net[4].parameters(), 'lr': 5e-4}
        ], weight_decay=0.01)

        best_model_weights = self.train_with_val(ft_train_loader, ft_val_loader, optimizer_stage2)

        return best_model_weights

    def make_torch_tensors(self, xtr_full, ytr_full, xte, yte):

        xtr_full, xte = self._extract_emg_features(xtr_full), self._extract_emg_features(xte)
        xtr_full, xte = self._preprocess_features(xtr_full, xte)

        xtr, xval, ytr, yval = train_test_split(
            xtr_full, ytr_full, test_size=0.15, random_state=42, stratify=ytr_full
        )

        scaler = StandardScaler()
        xtr = scaler.fit_transform(xtr)
        xval = scaler.transform(xval)
        xte = scaler.transform(xte)

        train_dataset = TensorDataset(torch.tensor(xtr, dtype=torch.float32),
                                      torch.tensor(ytr, dtype=torch.long))
        val_dataset = TensorDataset(torch.tensor(xval, dtype=torch.float32),
                                    torch.tensor(yval, dtype=torch.long))
        test_dataset = TensorDataset(torch.tensor(xte, dtype=torch.float32),
                                     torch.tensor(yte, dtype=torch.long))

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

        return train_loader, val_loader, test_loader

    @staticmethod
    def seed_everything(seed=42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True