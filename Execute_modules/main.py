import matplotlib.pyplot as plt
from Data_config_modules.Data_container import DataContainer
from Learning_modules.TorchModel import MLP, TorchModelLearning
from Learning_modules.SklearnModel import SklearnModelLearning, stratify_k_fold
from Data_process_modules.Data_process_module import DataProcessor
from Plot_modules.Plot_module import plot_roc_auc
from Quantization_modules.Quantization_module import test_model
from Plot_modules import *
import os

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import copy

def get_files_tuple(dir):
    entries = os.listdir(dir)
    file_paths = [
        os.path.join(dir, entry) for entry in entries if os.path.isfile(os.path.join(dir, entry))
    ]
    return tuple(file_paths)


def safe_macro_auc(y_true, probs):
    try:
        val = learning.macro_auc(y_true, probs)
        return float(val) if val is not None else float('nan')
    except Exception:
        return float('nan')


def compute_metrics(y_true, probs):
    preds = np.asarray(probs).argmax(axis=1)
    y_true_np = np.asarray(y_true)
    return {
        'macro_roc_auc': safe_macro_auc(y_true, probs),
        'accuracy': accuracy_score(y_true_np, preds),
        'macro_f1': f1_score(y_true_np, preds, average='macro'),
    }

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

        # ________Отдельно статистика____________
        ans = input('Построить усреднённые кривые калибровки/забывания (поэтапный fine-tuning)\n'
                    'и распределения критериев оценки для глобальной/настроенной моделей?\n'
                    '(1 - да, 0 - нет)\n')

        if ans == '1':

            stages = ('1', '2', '3', '4', '5')
            selected_test_keys_patient = ('6',)
            selected_train_keys_global = ('1', '3', '4', '6')
            selected_test_keys_global = ('2', '5')

            criteria_names = ('macro_roc_auc', 'accuracy', 'macro_f1')

            # Подготовка глобальной тестовой выборки
            data_container.clear_data_container()
            data_container.fill_data_container(mat_file1)
            X_train_global_raw, Y_train_global, X_test_global_raw, Y_test_global = (
                data_processor.make_train_test(
                    data_container,
                    selected_train_keys=selected_train_keys_global,
                    selected_test_keys=selected_test_keys_global,
                )
            )
            X_train_global_feat = data_processor.extract_emg_features(X_train_global_raw)
            X_test_global_feat = data_processor.extract_emg_features(X_test_global_raw)

            X_train_global_proc, X_test_global_proc = data_processor.preprocess_features(
                X_train_global_feat, X_test_global_feat
            )

            train_loader_global_ft, val_loader_global_ft, test_loader_global_ft = learning.make_torch_tensors(
                X_train_global_proc, Y_train_global, X_test_global_proc, Y_test_global
            )

            calib_curves = []
            forget_curves = []
            metrics_global = {c: [] for c in criteria_names}
            metrics_finetuned = {c: [] for c in criteria_names}

            for mat_file in mat_file2:
                print(f'\nПациент: {mat_file}\n')

                data_container.clear_data_container()
                data_container.fill_data_container([mat_file])

                # Данные пациента для full fine-tuning и распределений
                X_train_pat_raw, Y_train_pat, X_test_pat_raw, Y_test_pat = (
                    data_processor.make_train_test(
                        data_container,
                        selected_train_keys=selected_train_keys_global,
                        selected_test_keys=selected_test_keys_global,
                    )
                )
                X_train_pat_feat = data_processor.extract_emg_features(X_train_pat_raw)
                X_test_pat_feat = data_processor.extract_emg_features(X_test_pat_raw)

                # Для настроенной модели: нормировка по статистикам пациента
                X_train_pat_proc, X_test_pat_proc_ft = data_processor.preprocess_features(
                    X_train_pat_feat, X_test_pat_feat
                )

                train_loader_ft, val_loader_ft, test_loader_ft = learning.make_torch_tensors(
                    X_train_pat_proc, Y_train_pat, X_test_pat_proc_ft, Y_test_pat
                )

                patient_ft_model = learning.fine_tuning(
                    global_model, train_loader_ft, val_loader_ft
                )

                # Распределения: глобальная модель на тесте пациента
                global_probs = learning.testing(
                    global_model, test_loader_ft, Y_test_pat
                )
                # Распределения: настроенная модель на тесте пациента
                ft_probs = learning.testing(
                    patient_ft_model, test_loader_ft, Y_test_pat
                )

                m_global = compute_metrics(Y_test_pat, global_probs)
                m_ft = compute_metrics(Y_test_pat, ft_probs)
                for c in criteria_names:
                    metrics_global[c].append(m_global[c])
                    metrics_finetuned[c].append(m_ft[c])

                # Поэтапные кривые (только настроенная модель)
                calib_curve = []
                forget_curve = []

                stage_ft_model = copy.deepcopy(global_model)

                for stage in stages:
                    X_train_s_raw, Y_train_s, X_test_s_raw, Y_test_s = (
                        data_processor.make_train_test(
                            data_container,
                            selected_train_keys=(stage,),
                            selected_test_keys=selected_test_keys_patient,
                        )
                    )
                    X_train_s_feat = data_processor.extract_emg_features(X_train_s_raw)
                    X_test_s_feat = data_processor.extract_emg_features(X_test_s_raw)

                    # Нормировка по статистикам пациента
                    X_train_s_proc, X_test_s_proc = data_processor.preprocess_features(
                        X_train_s_feat, X_test_s_feat
                    )

                    train_loader_s, val_loader_s, test_loader_s = learning.make_torch_tensors(
                        X_train_s_proc, Y_train_s, X_test_s_proc, Y_test_s
                    )

                    stage_ft_model = learning.fine_tuning(
                        stage_ft_model,
                        train_loader_s,
                        val_loader_s
                    )

                    # Кривая калибровки (тест выбранного пациента)
                    probs_s_pat = learning.testing(
                        stage_ft_model, test_loader_s, Y_test_s
                    )
                    calib_curve.append(safe_macro_auc(Y_test_s, probs_s_pat))

                    # Кривая катастрофического забывания (глобальный тест)
                    probs_s_glob = learning.testing(
                        stage_ft_model, test_loader_global_ft, Y_test_global
                    )
                    forget_curve.append(safe_macro_auc(Y_test_global, probs_s_glob))

                calib_curves.append(calib_curve)
                forget_curves.append(forget_curve)

            calib_arr = np.array(calib_curves, dtype=float)
            forget_arr = np.array(forget_curves, dtype=float)
            calib_mean = np.nanmean(calib_arr, axis=0)
            calib_std = np.nanstd(calib_arr, axis=0)
            forget_mean = np.nanmean(forget_arr, axis=0)
            forget_std = np.nanstd(forget_arr, axis=0)

            stage_nums = [int(s) for s in stages]

            plt.figure(figsize=(12, 5))

            plt.subplot(1, 2, 1)
            plt.errorbar(stage_nums, calib_mean, yerr=calib_std,
                         marker='o', capsize=5)
            plt.title('Усреднённая кривая калибровки\n(настроенная модель, тест пациента)')
            plt.xlabel('Этап fine-tuning')
            plt.ylabel('macro ROC-AUC')
            plt.grid(True)

            plt.subplot(1, 2, 2)
            plt.errorbar(stage_nums, forget_mean, yerr=forget_std,
                         marker='s', capsize=5)
            plt.title('Усреднённая кривая катастрофического забывания\n(настроенная модель, глобальный тест)')
            plt.xlabel('Этап fine-tuning')
            plt.ylabel('macro ROC-AUC')
            plt.grid(True)

            plt.tight_layout()
            plt.show()

            # Гистограммы распределений
            plt.figure(figsize=(15, 4))
            for i, crit in enumerate(criteria_names, start=1):
                plt.subplot(1, 3, i)
                g_vals = np.array(metrics_global[crit], dtype=float)
                f_vals = np.array(metrics_finetuned[crit], dtype=float)
                plt.hist(g_vals, bins=8, alpha=0.7, label='Глобальная модель')
                plt.hist(f_vals, bins=8, alpha=0.7, label='Настроенная модель')
                plt.title(f'Распределение: {crit}')
                plt.xlabel(crit)
                plt.ylabel('Число пациентов')
                plt.legend()
                plt.grid(True)

            plt.tight_layout()
            plt.show()

            # Статистика
            print('\nИтоговая статистика (среднее ± std)')
            for crit in criteria_names:
                g = np.array(metrics_global[crit], dtype=float)
                f = np.array(metrics_finetuned[crit], dtype=float)
                print(f'{crit}:')
                print(f'  Глобальная:  {np.nanmean(g):.4f} ± {np.nanstd(g):.4f}')
                print(f'  Настроенная: {np.nanmean(f):.4f} ± {np.nanstd(f):.4f}')
                print(f'  delta = {np.nanmean(f) - np.nanmean(g):+.4f}')