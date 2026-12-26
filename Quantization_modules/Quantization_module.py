import time

import torch
import torch.nn as nn
import numpy as np
from Learning_modules.TorchModel import MLP
import serial.tools.list_ports

import serial
import serial.tools.list_ports

def export_int8_mlp(model, calib_x, filename="mlp_int8.h"):
    layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    assert len(layers) == 3, "Ожидается 3 линейных слоя: In -> 128 -> 32 -> Out"

    # Прогоняем калибровочные данные и запоминаем максимумы на входе каждого слоя
    scales_x = []
    curr_x = calib_x
    with torch.no_grad():
        for i, layer in enumerate(layers):
            max_val = torch.max(torch.abs(curr_x)).item()
            scales_x.append(max_val / 127.0 if max_val > 0 else 1.0)
            curr_x = layer(curr_x)
            if i < len(layers) - 1:  # ReLU на скрытых слоях
                curr_x = torch.relu(curr_x)

    # Масштаб для выхода последнего слоя
    max_out = torch.max(torch.abs(curr_x)).item()
    scales_x.append(max_out / 127.0 if max_out > 0 else 1.0)

    lines = [
        "#ifndef MLP_INT8_H",
        "#define MLP_INT8_H",
        "#include <avr/pgmspace.h>",
        "#include <stdint.h>",
        "",
        f"const float INPUT_SCALE = {scales_x[0]:.8f}f;",
        f"const float OUTPUT_SCALE = {scales_x[-1]:.8f}f;",
        ""
    ]

    for i, layer in enumerate(layers):
        w = layer.weight.detach().numpy()
        b = layer.bias.detach().numpy()

        in_dim, out_dim = w.shape[1], w.shape[0]
        s_in = scales_x[i]
        s_out = scales_x[i + 1]

        # Квантуем веса в int8
        w_max = np.max(np.abs(w))
        s_w = w_max / 127.0 if w_max > 0 else 1.0
        w_q = np.clip(np.round(w / s_w), -127, 127).astype(np.int8)

        # Квантуем bias в int32
        b_q = np.round(b / (s_in * s_w)).astype(np.int32)

        # Коэффициент квантования в следующий слой
        real_multiplier = (s_in * s_w) / s_out
        mult_fixed = int(np.round(real_multiplier * (1 << 16)))

        lines.append(f"// Слой {i}: {in_dim} -> {out_dim}")
        lines.append(f"const int L{i}_IN = {in_dim};")
        lines.append(f"const int L{i}_OUT = {out_dim};")
        lines.append(f"const int32_t L{i}_MULT = {mult_fixed}L;")

        w_str = ", ".join(map(str, w_q.flatten()))
        b_str = ", ".join(map(str, b_q.flatten()))
        lines.append(f"const int8_t L{i}_W[{out_dim * in_dim}] PROGMEM = {{{w_str}}};")
        lines.append(f"const int32_t L{i}_B[{out_dim}] PROGMEM = {{{b_str}}};")
        lines.append("")

    lines.append("#endif")
    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Готово! Файл {filename} создан.")


def list_ports():
    ports = serial.tools.list_ports.comports()
    if not ports:
        print("COM-порты не найдены")
        return []
    print("\nДоступные COM-порты:")
    for i, port in enumerate(ports, start=1):
        print(f"  {i}. {port.device} — {port.description}")
    return ports


def choose_port():
    ports = list_ports()
    if not ports:
        return None
    while True:
        choice = input(f"\nВведите номер порта (1-{len(ports)}): ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(ports):
            return ports[int(choice) - 1].device
        print("Некорректный ввод, попробуйте снова.")


def test_model(test_data=None):
    port_name = choose_port()
    if not port_name:
        return

    try:
        ser = serial.Serial(port_name, baudrate=115200, timeout=5)
    except serial.SerialException as e:
        print(f"Не удалось открыть {port_name}: {e}")
        return

    print(f"\nПодключено к {port_name}. Для выхода введите 'exit' или нажмите Ctrl+C.\n")
    y_pred = []
    try:
        # while True:
        for d in test_data:
            # либо
            time.sleep(0.001)
            data = str(d)[1:-1]
            print(data)
            # либо
            # data = input("> ").strip()
            if data.lower() == "exit":
                break
            if not data:
                continue

            try:
                ser.write((data + "\n").encode("utf-8"))
            except serial.SerialException as e:
                print(f"Ошибка отправки: {e}")
                break

            response = ser.readline().decode("utf-8", errors="replace").strip()
            if response:
                y_pred.append(int(response))
                print(f"Ответ: {response}")
            else:
                print("Ответ не получен (таймаут).")

    except KeyboardInterrupt:
        print("\nПрервано пользователем.")
    finally:
        ser.close()
        print("Порт закрыт.")
    return y_pred


if __name__ == "__main__":

    # 1 - Загружаем обученную модель
    model = MLP(9)
    model.load_state_dict(torch.load("Trained_models/torch_models/3_classes_trained_model.pth", map_location="cpu"))
    model.eval()

    # 2 - Загружаем калибровочные данные
    calibration_data = torch.randn(200, 9)

    # test_model()
