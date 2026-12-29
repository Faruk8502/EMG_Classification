import matplotlib.pyplot as plt
from Data_config_modules.Data_container import DataContainer
from Learning_modules.TorchModel import MLP, TorchModelLearning
from Learning_modules.SklearnModel import SklearnModelLearning, stratify_k_fold
from Data_process_modules.Data_process_module import DataProcessor
from Plot_modules.Plot_module import plot_roc_auc
from Quantization_modules.Quantization_module import test_model
from Plot_modules import *
import os

def get_files_tuple(dir):
    entries = os.listdir(dir)
    file_paths = [
        os.path.join(dir, entry) for entry in entries if os.path.isfile(os.path.join(dir, entry))
    ]
    return tuple(file_paths)

if __name__ == "__main__":

    """
    Воспроизводим структуру базы данных NinaPro
    """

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
            'ex_num': 13
        },
        exs[1]: {
            'ex_num': 14
        }
    }

    ex_idx = {
        exs[0]:
            ex_num[exs[0]]['ex_num'] +
            ex_blocks_data[ex_blocks[0]]['offset'],
        exs[1]:
            ex_num[exs[1]]['ex_num'] +
            ex_blocks_data[ex_blocks[0]]['offset'],
    }

    sgibaniye_electroge = 9
    razgibaniye_electrode = 10
    use_electrodes = (sgibaniye_electroge - 1, razgibaniye_electrode - 1)
    attempts = (1, 2, 3, 4, 5, 6)

    categories = ('Activity', 'Phone')

    labels = {
        categories[0]: {
            exs[0]:
                {
                    'label': 1
                },
            exs[1]:
                {
                    'label': 2
                },
        },
        categories[1]: {
            exs[0]:
                {
                    'label': 0
                },
            exs[1]:
                {
                    'label': 0
                },
        }
    }

    # Задаём базовые параметры сигнала
    fs = 2000
    T = 1 / fs

    """
    Считываем mat-файлы и конфигурируем данные
    """
    base_dir1 = 'C:/Users/F_S/PycharmProjects/EMG_Classification/DataBase/Patients_with_amp/'
    base_dir2 = 'C:/Users/F_S/PycharmProjects/EMG_Classification/DataBase/Patients_without_amp/'

    # Информация о расположении mat-файлов пациентов с ампутацией и без
    mat_file1 = (
        base_dir2 + 'DB2_s1/S1_E1_A1.mat',
        base_dir2 + 'DB2_s2/S2_E1_A1.mat',
        base_dir2 + 'DB2_s5/S5_E1_A1.mat',
    )

    mat_file2 = (
        base_dir1 + 's1_0/DB3_s1/S1_E1_A1.mat',
        base_dir1 + 's2_0/DB3_s2/S2_E1_A1.mat',
        base_dir1 + 's3_0/DB3_s3/S3_E1_A1.mat',
        base_dir1 + 's4_0/DB3_s4/S4_E1_A1.mat',
        base_dir1 + 's5_0/DB3_s5/S5_E1_A1.mat',
    )

    # scenario_1(fs, exs, ex_idx, categories, attempts, mat_file1, mat_file2)

    data_container = DataContainer(fs, exs, ex_idx, attempts, categories)

    data_processor = DataProcessor(labels)

    method = input(
        f'Доступны методы классификации\n с помощью библеотек:\n1) Scikit-Learn\n2) Torch\n Выберите сначала метод 2\n')

    if method == '1':
        learning = SklearnModelLearning()
        X_train, Y_train, X_test, Y_test = data_processor.make_train_test(data_container)
        X_train, X_test = data_processor.extract_emg_features(X_train), data_processor.extract_emg_features(X_test)
        X_train, X_test = data_processor.preprocess_features(X_train, X_test)

        plt.subplot(2, 1, 1)
        plt.plot(data_container.container['Razgibaniye']['Activity']['5'][0].transpose())
        plt.subplot(2, 1, 2)
        plt.plot(data_container.container['Sgybaniye']['Activity']['5'][0].transpose())
        plt.show()

        x = 0
        learning.execute(X_train, X_test, Y_train, Y_test)

    elif method == '2':

        global_model = MLP(9)
        fine_tuning_model = MLP(9)
        learning = TorchModelLearning()

        menu = "\n".join(f"- {item}" for i, item in enumerate(mat_file1, start=1))
        ans = input(f'Создать глобальную модель по пациентам:\n{menu}?\n(1 - да, 0 - нет)\n')

        data_container.fill_data_container(mat_file1)

        selected_train_keys = ('1', '3', '4', '6')
        selected_test_keys = ('2', '5')

        X_train, Y_train, X_test, Y_test = (
            data_processor.make_train_test(
                data_container,
                selected_train_keys=selected_train_keys,
                selected_test_keys=selected_test_keys,
            )
        )
        X_train, X_test = data_processor.extract_emg_features(X_train), data_processor.extract_emg_features(X_test)
        X_train, X_test = data_processor.preprocess_features(X_train, X_test)

        if ans == '1':

            ans = input('Произвести стратифицированную кросс-валидацию по k-фолдам? (1 - да, 0 - нет)\n')
            if ans == '1':
                stratify_k_fold(X_train, Y_train)

            train_loader, val_loader, test_loader = learning.make_torch_tensors(X_train, Y_train, X_test, Y_test)
            global_model = learning.train_model(global_model, train_loader, val_loader)
            learning.testing(global_model, test_loader, Y_test)

            base_filename = 'Models/Trained_models/torch_models/'

            default_name = base_filename + 'mlp_pretrained.pth'
            ans = input(f'Сохранить полученную глобальную модель? (1 - да, 0 - нет)\n')
            if ans == '1':
                # Сохранение для дальнейшего Fine-Tuning
                ans = input(f'Введите название файла (0 - по умолчанию {default_name}):\n')
                learning.save_model(
                    global_model, default_name if ans == '0' else base_filename + ans
                )
            else:
                x = 0
        else:
            directory = 'C:\\Users\\F_S\\PycharmProjects\\EMG_Classification\\Models\\Trained_models\\torch_models'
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

        data_container.clear_data_container()
        data_container.fill_data_container([mat_file2[pat_idx]])

        X_train, Y_train, X_test, Y_test = (
            data_processor.make_train_test(
                data_container,
                selected_train_keys=selected_train_keys,
                selected_test_keys=selected_test_keys,
            )
        )
        X_train, X_test = data_processor.extract_emg_features(X_train), data_processor.extract_emg_features(X_test)
        X_train, X_test = data_processor.preprocess_features(X_train, X_test)

        ans = input(f'Отправить тестовые данные на внешнее устройство?')

        if ans == '1':
            quant_probs = test_model(X_test)
            learning.calc_metrics(Y_test, quant_probs, quant_probs)

        train_loader, val_loader, test_loader = learning.make_torch_tensors(X_train, Y_train, X_test, Y_test)

        ans = input(f'Начать процедуру тонкой настройки выбранной/\n'
                    f'рассчитанной глобальной модели?(1 - да, 0 - нет)\n')

        if ans == '1':

            fine_tuning_model = learning.fine_tuning(global_model, train_loader, val_loader)
            base_filename = 'Models/Trained_models/torch_models/'

            default_name = base_filename + 'mlp_finetuned.pth'
            ans = input(f'Сохранить полученную настроенную модель? (1 - да, 0 - нет)\n')
            if ans == '1':
                # Сохранение для дальнейшего Fine-Tuning
                ans = input(f'Введите название файла (0 - по умолчанию {default_name}):\n')
                learning.save_model(
                    fine_tuning_model, default_name if ans == '0' else base_filename + ans
                )
        elif ans == '0':
            directory = 'C:\\Users\\F_S\\PycharmProjects\\EMG_Classification\\Models\\Trained_models\\torch_models'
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
            selected_test_keys = ('6',)

            global_ROC_AUC = []
            fine_tuned_ROC_AUC = []
            for key in selected_train_keys:
                X_train, Y_train, _, _, X_test, Y_test = (
                    data_processor.make_train_test(
                        data_container,
                        selected_train_keys=(key,),
                        selected_test_keys=selected_test_keys,
                    )
                )

                X_train, X_test = data_processor.extract_emg_features(X_train), data_processor.extract_emg_features(
                    X_test)
                X_train, X_test = data_processor.preprocess_features(X_train, X_test)

                train_loader, val_loader, test_loader = learning.make_torch_tensors(X_train, Y_train, X_test, Y_test)

                fine_tuning_model = learning.fine_tuning(global_model, train_loader, val_loader)

                print('Оценка глобальной модели по критериям:\n')
                global_probs = learning.testing(global_model, test_loader, Y_test)
                global_ROC_AUC.append(learning.macro_auc(Y_test, global_probs))
                print('Оценка настроенной модели по критериям:\n')
                fine_tuning_probs = learning.testing(fine_tuning_model, test_loader, Y_test)
                fine_tuned_ROC_AUC.append(learning.macro_auc(Y_test, fine_tuning_probs))

            plot_roc_auc(
                (
                    global_ROC_AUC,
                    fine_tuned_ROC_AUC
                ),
                (
                    'Кривая катострофического забывания',
                    'Кривая калибровки'
                ),
            )

        elif ans == '2':
            print('Оценка глобальной модели по критериям:\n')
            global_probs = learning.testing(global_model, test_loader, Y_test)
            print('Оценка настроенной модели по критериям:\n')
            fine_tuning_probs = learning.testing(fine_tuning_model, test_loader, Y_test)
            learning.calc_metrics(Y_test, global_probs, fine_tuning_probs)