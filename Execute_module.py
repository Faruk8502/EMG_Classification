import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
from Extraction_module import Extractor
from Learning_module import SklearnModelLearning, TorchModelLearning, ModelAnalyzer
from Plot_module import plot_raw_emg

# def make_train_test(self):
#         classes = {'Razgibaniye': [], 'Sgybaniye': [], 'Phone': []}
#         # data
#         # X_Train = self.classes['Sgybaniye']['Activity'].reshape(arr.shape[0], -1)
#         selected_train_keys = ('1', '3', '5', '6')
#         selected_test_keys = ('2', '4')
#         X_train = []
#         X_test = []
#         for item in self.classes.items():
#             X_train.append(np.concatenate([item[1]['Activity'][k][0] for k in selected_train_keys], axis=0))
#             X_test.append(np.concatenate([item[1]['Activity'][k][0] for k in selected_test_keys], axis=0))
#
#         Y_train = np.concatenate((np.ones(np.shape(X_train[0])[0]), np.zeros(np.shape(X_train[1])[0])))
#         X_train = np.concatenate(X_train, axis=0)
#         Y_test = np.concatenate((np.ones(np.shape(X_test[0])[0]), np.zeros(np.shape(X_test[1])[0])))
#         X_test = np.concatenate(X_test, axis=0)
#         return X_train, Y_train, X_test, Y_test
# Данные из справки
offset = {'B': 0, 'C': 17, 'D': 40}
ex = {'Sgybaniye': 13 + offset['B'], 'Razgibaniye': 14 + offset['B']}
ex_num = [num + offset['B'] for num in ex.values()]
sgibaniye_electroge = 9
razgibaniye_electrode = 10
use_electrodes = (sgibaniye_electroge - 1, razgibaniye_electrode - 1)
attempts = (1, 2, 3, 4, 5, 6)

# Задаём базовые параметры сигнала
fs = 2000
T = 1/fs

base_dir1 = 'Patients_with_amp/'
base_dir2 = 'Patients_without_amp/'

# Извлекаем данные из mat-файла
mat_file1 = (
    base_dir1 + 's1_0/DB3_s1/S1_E1_A1.mat',
    base_dir1 + 's2_0/DB3_s2/S2_E1_A1.mat',
    base_dir1 + 's3_0/DB3_s3/S3_E1_A1.mat',
    base_dir1 + 's4_0/DB3_s4/S4_E1_A1.mat',
    base_dir1 + 's5_0/DB3_s5/S5_E1_A1.mat',
)

mat_file2 = (
    base_dir2 + 'DB2_s1/S1_E1_A1.mat',
    base_dir2 + 'DB2_s5/S5_E1_A1.mat',
)

extractor = Extractor(fs, ex, attempts)

for filepath in mat_file2:
    mat = sio.loadmat(filepath)
    mat = {k: v for k, v in mat.items()}
    restim = mat['restimulus']
    rerepit = mat['rerepetition']
    emg = mat['emg']
    # attempts = np.unique(rerepit)

    # Задаём параметры конкретной записи
    N = np.size(restim)
    t = np.linspace(start=0, stop=N / fs, num=N)
    ch_num = np.shape(emg)[1]

    # plot_raw_emg(ch_num, emg, ex_num, restim, t)

    # plt.plot(t, restim)
    # plt.plot(t, rerepit)
    # plt.show()

    # Разбиваем сигнал на отрывки
    extractor.extract_emg(emg[:, use_electrodes], restim, rerepit)

method = input(f'Доступны методы классификации\n с помощью библеотек:\n1) Scikit-Learn\n2) Torch\n Выберите метод\n')
m = ModelAnalyzer()

if method == '1':
    learning = SklearnModelLearning()
    X_train, Y_train, _, _, X_test, Y_test = learning.make_train_test(extractor.raw_windows)

    plt.subplot(2, 1, 1)
    plt.plot(extractor.raw_windows['Razgibaniye']['Activity']['5'][0].transpose())
    plt.subplot(2, 1, 2)
    plt.plot(extractor.raw_windows['Sgybaniye']['Activity']['5'][0].transpose())
    plt.show()

    x = 0
    learning.execute(X_train, X_test, Y_train, Y_test)

elif method == '2':
    X_train, Y_train, _, _, X_test, Y_test = m.make_train_test(extractor.raw_windows, val=False)
    learning = TorchModelLearning(9)
    train_loader, val_loader, test_loader = learning.make_torch_tensors(X_train, Y_train, X_test, Y_test)
    # best_model_weights = learning.train_without_val(train_loader, False)
    best_model_weights = learning.train_with_val(train_loader, val_loader)
    learning.testing(best_model_weights, test_loader, X_test, Y_test, "global")

    extractor2 = Extractor(fs, ex, attempts)

    pat_idx = 2

    for filepath in [mat_file1[pat_idx]]:
        mat = sio.loadmat(filepath)
        mat = {k: v for k, v in mat.items()}
        restim = mat['restimulus']
        rerepit = mat['rerepetition']
        emg = mat['emg']
        # attempts = np.unique(rerepit)

        # Задаём параметры конкретной записи
        N = np.size(restim)
        t = np.linspace(start=0, stop=N / fs, num=N)
        ch_num = np.shape(emg)[1]

        # plot_raw_emg(ch_num, emg, ex_num, restim, t)

        # plt.plot(t, restim)
        # plt.plot(t, rerepit)
        # plt.show()

        # Разбиваем сигнал на отрывки
        extractor2.extract_emg(emg[:, use_electrodes], restim, rerepit)

    X_train, Y_train, _, _, X_test, Y_test = m.make_train_test(extractor2.raw_windows, val=False)
    train_loader, val_loader, test_loader = learning.make_torch_tensors(X_train, Y_train, X_test, Y_test)
    best_model_weights = learning.fine_tuning(train_loader, val_loader, mat_file1[pat_idx])
    if best_model_weights:
        learning.testing(best_model_weights, test_loader, X_test, Y_test, "fine_tuning")