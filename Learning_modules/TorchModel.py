import copy
import random
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from Learning_modules.Base_class import ModelAnalyzer


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_sizes=(128, 32), output_dim=3):
        super().__init__()
        layers = []
        in_features = input_dim

        for h_size in hidden_sizes:
            layers.append(nn.Linear(in_features, h_size))
            layers.append(nn.ReLU())
            in_features = h_size

        layers.append(nn.Linear(in_features, output_dim))
        self.net = nn.Sequential(*layers)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

    def forward(self, x):
        return self.net(x)

class TorchModelLearning(ModelAnalyzer):

    def __init__(self, max_iter=500, patience=15, epochs_no_improve=0,
                 criterion=nn.CrossEntropyLoss()):
        super().__init__()

        self.seed_everything(42)

        # Параметры обучения
        self.max_iter = max_iter
        self.patience = patience
        self.epochs_no_improve = epochs_no_improve
        self.criterion = criterion

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # self.to(self.device)

    def set_learning_params(self, max_iter=500, patience=15, epochs_no_improve=0,
                            criterion=nn.CrossEntropyLoss()):
        # Параметры обучения
        self.max_iter = max_iter
        self.patience = patience
        self.epochs_no_improve = epochs_no_improve
        self.criterion = criterion

    def train_with_val(self, model, train_loader, val_loader, optimizer=None):
        # Контрольные значения
        best_model_weights = copy.deepcopy(model.state_dict())
        epochs_no_improve = 0
        best_val_loss = float('inf')

        if not optimizer:
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=1e-3,
                weight_decay=1e-4  # L2-регуляризация
            )

        for epoch in range(self.max_iter):
            # Фаза обучения
            model.train()
            train_loss = 0.0
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)

                optimizer.zero_grad()  # Обнуляем градиенты
                outputs = model(batch_x)  # Прямой проход
                loss = self.criterion(outputs, batch_y)
                loss.backward()  # Обратное распространение ошибки
                optimizer.step()  # Шаг оптимизатора

                train_loss += loss.item() * batch_x.size(0)
            train_loss /= len(train_loader.dataset)

            # Фаза валидации
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                    outputs = model(batch_x)
                    loss = self.criterion(outputs, batch_y)
                    val_loss += loss.item() * batch_x.size(0)
            val_loss /= len(val_loader.dataset)

            if val_loss < best_val_loss - 1e-4:  # Порог улучшения (tol в sklearn)
                best_val_loss = val_loss
                best_model_weights = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if (epoch + 1) % 20 == 0 or epochs_no_improve == 0:
                print(f"Эпоха {epoch + 1:03d}/{self.max_iter} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

            if epochs_no_improve >= self.patience:
                print(f"\nРанняя остановка на эпохе {epoch + 1}. Лучший Val Loss: {best_val_loss:.4f}")
                break

        model.load_state_dict(best_model_weights)

        return model

    def fine_tuning(self, model, ft_train_loader, ft_val_loader):

        model = copy.deepcopy(model)
        # Этап 1: Обучение только выходного слоя
        print("Этап 1: Дообучение выходного слоя...")
        # Сначала замораживаем все слои
        for param in model.parameters():
            param.requires_grad = False

        for param in model.net[4].parameters():
            param.requires_grad = True

        optimizer_stage1 = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=1e-3,
            weight_decay=1e-4  # Ослабляем регуляризацию, так как данных меньше
        )
        model = self.train_with_val(model, ft_train_loader, ft_val_loader, optimizer_stage1)

        # Этап 2: Разморозка второго скрытого слоя и тонкая настройка
        print("\nЭтап 2: Частичный Fine-Tuning (слои 32 и выходной)...")
        for param in model.net[2].parameters():
            param.requires_grad = True

        #learning rate меньше для скрытого слоя и чуть больше для выходного
        optimizer_stage2 = torch.optim.Adam([
            {'params': model.net[2].parameters(), 'lr': 1e-4},
            {'params': model.net[4].parameters(), 'lr': 5e-4}
        ], weight_decay=0.01)

        model = self.train_with_val(model, ft_train_loader, ft_val_loader, optimizer_stage2)

        return model

    def testing(self, model, test_loader, yte):

        # 6. Инференс (использование модели на тестовых данных)
        model.eval()
        all_preds = []
        all_probs = []

        with torch.no_grad():
            for batch_x, _ in test_loader:
                batch_x = batch_x.to(self.device)
                logits = model(batch_x)
                probs = torch.softmax(logits, dim=1)  # Вероятности классов
                preds = torch.argmax(probs, dim=1)  # Предсказанные метки классов

                all_probs.extend(probs.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())

        print("\nОтчет о классификации:")
        print(classification_report(yte, all_preds))

        # Для двухклассовой задачи
        # all_probs = np.array([all_probs[i][1] for i, _ in enumerate(yte)])
        all_probs = np.array(all_probs)

        return all_probs
    @staticmethod
    def load_model(model, filepath):
        device = next(model.parameters()).device
        model.load_state_dict(torch.load(filepath, map_location=device, weights_only=True))
        return model

    @staticmethod
    def save_model(model, filepath):
        torch.save(model.state_dict(), filepath)

    @staticmethod
    def make_torch_tensors(xtr_full, ytr_full, xte, yte):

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