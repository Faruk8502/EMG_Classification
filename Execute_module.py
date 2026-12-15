import os
import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
from Extraction_module import Extractor
# from Learning_module import SklearnModelLearning, TorchModelLearning, ModelAnalyzer
from Learning_modules.TorchModel import MLP, TorchModelLearning
from Learning_modules.SklearnModel import SklearnModelLearning, stratify_k_fold

from Data_process_module import DataProcessor
from Plot_module import plot_raw_emg


def get_files_tuple(dir):
    entries = os.listdir(dir)
    file_paths = [
        os.path.join(dir, entry) for entry in entries if os.path.isfile(os.path.join(dir, entry))
    ]
    return tuple(file_paths)

def fill_data_container(mat_file, container):

    for filepath in mat_file:
        mat = sio.loadmat(filepath)
        mat = {k: v for k, v in mat.items()}
        rest = mat['restimulus']
        rerep = mat['rerepetition']
        emg = mat['emg']
        mat_data = (emg[:, use_electrodes], rest, rerep)
        # attempts = np.unique(rerepit)

        # Задаём параметры конкретной записи
        N = np.size(rest)
        t = np.linspace(start=0, stop=N / fs, num=N)
        ch_num = np.shape(emg)[1]

        # plot_raw_emg(ch_num, emg, (13, 14), rest, t)

        # plt.plot(t, restim)
        # plt.plot(t, rerepit)
        # plt.show()

        # Разбиваем сигнал на отрывки
        container = extractor.extract_emg(mat_data, container, categories)
    return container

# Данные из справки по БД

ex_blocks = ('E1', 'E2', 'E3')

ex_blocks_data = {
    ex_blocks[0]: {
        'ex_block': 'B',
        'offset': 0
    },
    ex_blocks[1]: {
        'ex_block': 'C',
        'offset': 17
    },
    ex_blocks[2]: {
        'ex_block': 'D',
        'offset': 40
    }
}

exs = ('Sgybaniye', 'Razgibaniye')
ex_num = {
    exs[0]: {
        'ex_block': ex_blocks[0],
        'ex_num': 13
    },
    exs[1]: {
        'ex_block': ex_blocks[0],
        'ex_num': 14
    }
}

ex_idx = {
    exs[0]: ex_num[exs[0]]['ex_num'] + ex_blocks_data[ex_blocks[0]]['offset'],
    exs[1]: ex_num[exs[1]]['ex_num'] + ex_blocks_data[ex_blocks[0]]['offset'],
}

sgibaniye_electroge = 9
razgibaniye_electrode = 10
use_electrodes = (sgibaniye_electroge - 1, razgibaniye_electrode - 1)
attempts = (1, 2, 3, 4, 5, 6)

# Задаём базовые параметры сигнала
fs = 2000
T = 1/fs

base_dir1 = 'DataBase/Patients_with_amp/'
base_dir2 = 'DataBase/Patients_without_amp/'

# Информация о расположении mat-файлов пациентов с ампутацией и без
mat_file2 = (
    base_dir1 + 's1_0/DB3_s1/S1_E1_A1.mat',
    base_dir1 + 's2_0/DB3_s2/S2_E1_A1.mat',
    base_dir1 + 's3_0/DB3_s3/S3_E1_A1.mat',
    base_dir1 + 's4_0/DB3_s4/S4_E1_A1.mat',
    base_dir1 + 's5_0/DB3_s5/S5_E1_A1.mat',
)

mat_file1 = (
    base_dir2 + 'DB2_s1/S1_E1_A1.mat',
    base_dir2 + 'DB2_s2/S2_E1_A1.mat',
    base_dir2 + 'DB2_s5/S5_E1_A1.mat',
)

''' Создадим контейнер, в котором для каждого упражнения будем 
записывать участки с мышечным сокращением и фон (2 категории) для каждой попытки 
каждого пациента без ампутации data_container1 и с ампутацией data_container2'''

categories = ('Activity', 'Phone')

raw_data_container1 = {}
for ex in exs:
    raw_data_container1[ex] = dict(
        [(category, {str(a): [] for a in attempts}) for category in categories]
    )

raw_data_container2 = {}
for ex in exs:
    raw_data_container2[ex] = dict(
        [(category, {str(a): [] for a in attempts}) for category in categories]
    )
# Инструмент для разделения записей на окна
extractor = Extractor(fs, ex_idx, attempts)

raw_data_container1 = fill_data_container(mat_file1, raw_data_container1)

data_processor = DataProcessor()

method = input(f'Доступны методы классификации\n с помощью библеотек:\n1) Scikit-Learn\n2) Torch\n Выберите метод\n')

if method == '1':
    learning = SklearnModelLearning()
    X_train, Y_train, _, _, X_test, Y_test = data_processor.make_train_test(raw_data_container1, val=False)
    X_train, X_test = data_processor.extract_emg_features(X_train), data_processor.extract_emg_features(X_test)
    X_train, X_test = data_processor.preprocess_features(X_train, X_test)

    plt.subplot(2, 1, 1)
    plt.plot(raw_data_container1['Razgibaniye']['Activity']['5'][0].transpose())
    plt.subplot(2, 1, 2)
    plt.plot(raw_data_container1['Sgybaniye']['Activity']['5'][0].transpose())
    plt.show()

    x = 0
    learning.execute(X_train, X_test, Y_train, Y_test)

elif method == '2':

    global_model = MLP(9)
    fine_tuning_model = MLP(9)
    learning = TorchModelLearning()

    selected_train_keys = ('1', '3', '4', '6')
    selected_test_keys = ('2', '5')

    X_train, Y_train, _, _, X_test, Y_test = (
        data_processor.make_train_test(
            raw_data_container1,
            selected_train_keys=selected_train_keys,
            selected_test_keys=selected_test_keys,
            val=False
        )
    )
    X_train, X_test = data_processor.extract_emg_features(X_train), data_processor.extract_emg_features(X_test)
    X_train, X_test = data_processor.preprocess_features(X_train, X_test)

    ans = input('Произвести стратифицированную кросс-валидацию по k-фолдам? (1 - да, 0 - нет)\n')
    if ans == '1':
        stratify_k_fold(X_train, Y_train)

    menu = "\n".join(f"- {item}" for i, item in enumerate(mat_file1, start=1))
    ans = input(f'Создать глобальную модель по пациентам:\n{menu}?\n(1 - да, 0 - нет)\n')

    if ans == '1':

        train_loader, val_loader, test_loader = learning.make_torch_tensors(X_train, Y_train, X_test, Y_test)
        global_model = learning.train_with_val(global_model, train_loader, val_loader)
        learning.testing(global_model, test_loader, X_test, Y_test, "global")

        base_filename = 'Trained_models/torch_models/'

        default_name = base_filename + 'mlp_pretrained.pth'
        ans = input(f'Сохранить полученную глобальную модель? (1 - да, 0 - нет)\n')
        if ans == '1':
            # Сохранение для дальнейшего Fine-Tuning
            ans = input(f'Введите название файла (0 - по умолчанию {default_name}):\n')
            learning.save_model(
                global_model, default_name if ans == '0' else base_filename + ans
            )
        else:
            x=0
    else:
        directory = 'Trained_models\\torch_models'
        files = get_files_tuple(directory)
        menu = "\n".join(f"{i}) {item}" for i, item in enumerate(files, start=1))
        ans = input(f'Какую тогда загрузить глобальную модель?\n{menu}\n')
        while not ans.isdigit():
            print(f'Введите целое число от 1 до {len(files)}\n')
        global_model = learning.load_model(global_model, files[int(ans) - 1])

    menu = "\n".join(f"{i}) {item}" for i, item in enumerate(mat_file2, start=1))
    ans = input(f'Какого пациента выбрать для тонкой настройки:\n{menu}?\n')
    while not ans.isdigit():
        ans = input(f'Введите целое число от 1 до {len(mat_file2)}\n')
    pat_idx = int(ans) - 1

    raw_data_container2 = fill_data_container([mat_file2[pat_idx]], raw_data_container2)

    X_train, Y_train, _, _, X_test, Y_test = (
        data_processor.make_train_test(
            raw_data_container2,
            selected_train_keys=selected_train_keys,
            selected_test_keys=selected_test_keys,
            val=False
        )
    )
    X_train, X_test = data_processor.extract_emg_features(X_train), data_processor.extract_emg_features(X_test)
    X_train, X_test = data_processor.preprocess_features(X_train, X_test)

    train_loader, val_loader, test_loader = learning.make_torch_tensors(X_train, Y_train, X_test, Y_test)

    ans = input(f'Начать процедуру тонкой настройки выбранной/\n'
                f'рассчитанной глобальной модели?(1 - да, 0 - нет)\n')

    if ans == '1':

        fine_tuning_model = learning.fine_tuning(global_model, train_loader, val_loader)
        base_filename = 'Trained_models/torch_models/'

        default_name = base_filename + 'mlp_finetuned.pth'
        ans = input(f'Сохранить полученную настроенную модель? (1 - да, 0 - нет)\n')
        if ans == '1':
            # Сохранение для дальнейшего Fine-Tuning
            ans = input(f'Введите название файла (0 - по умолчанию {default_name}):\n')
            learning.save_model(
                fine_tuning_model, default_name if ans == '0' else base_filename + ans
            )
    elif ans == '0':
        directory = 'Trained_models\\torch_models'
        files = get_files_tuple(directory)

        menu = "\n".join(f"{i}) {item}" for i, item in enumerate(files, start=1))
        ans = input(f'Какую тогда загрузить настроенную модель '
                    f'пациента {mat_file2[pat_idx]}?\n{menu}\n'
                    f'для сравнения c глобальной моделью?\n')
        while not ans.isdigit():
            ans = input(f'Введите целое число от 1 до {len(files)}\n')
        fine_tuning_model = learning.load_model(fine_tuning_model, files[int(ans) - 1])

    ans = input('Произвести поэтапный fine-tuning (наберите 1) или в один заход (наберите 2)?')
    if ans == '1':
        selected_train_keys = ('1', '2', '3', '4', '5')
        selected_test_keys = ('6')

        global_ROC_AUC = []
        fine_tuned_ROC_AUC = []
        for key in selected_train_keys:
            X_train, Y_train, _, _, X_test, Y_test = (
                data_processor.make_train_test(
                    raw_data_container2,
                    selected_train_keys=(key,),
                    selected_test_keys=selected_test_keys,
                    val=False
                )
            )

            X_train, X_test = data_processor.extract_emg_features(X_train), data_processor.extract_emg_features(X_test)
            X_train, X_test = data_processor.preprocess_features(X_train, X_test)

            train_loader, val_loader, test_loader = learning.make_torch_tensors(X_train, Y_train, X_test, Y_test)

            fine_tuning_model = learning.fine_tuning(global_model, train_loader, val_loader)

            print('Оценка глобальной модели по критериям:\n')
            global_probs = learning.testing(global_model, test_loader, Y_test)
            global_ROC_AUC.append(learning.macro_auc(Y_test, global_probs))
            print('Оценка настроенной модели по критериям:\n')
            fine_tuning_probs = learning.testing(fine_tuning_model, test_loader, Y_test)
            fine_tuned_ROC_AUC.append(learning.macro_auc(Y_test, fine_tuning_probs))

        plt.subplot(2, 1, 1)
        plt.plot(global_ROC_AUC)
        plt.subplot(2, 1, 2)
        plt.plot(fine_tuned_ROC_AUC)
        plt.show()
    elif ans == '2':
        print('Оценка глобальной модели по критериям:\n')
        global_probs = learning.testing(global_model, test_loader, Y_test)
        print('Оценка настроенной модели по критериям:\n')
        fine_tuning_probs = learning.testing(fine_tuning_model, test_loader, Y_test)
        learning.calc_metrics(Y_test, global_probs, fine_tuning_probs)