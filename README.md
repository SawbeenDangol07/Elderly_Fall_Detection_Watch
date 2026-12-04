# VigilPulse Elderly Fall Detection Watch

VigilPulse is an ESP32 based wearable health monitoring and fall alert prototype. Its firmware combines motion sensing and an embedded TinyML classifier with a local OLED interface, audible fall countdown, Bluetooth Low Energy telemetry, and optional Wi-Fi/Firebase reporting.

## Features

- Samples the MPU6050 at 50 Hz and runs an 8-channel, 512-sample-window TensorFlow Lite Micro fall classifier.
- Confirms a possible fall with impact and post-event stillness checks, then gives the wearer 10 seconds to cancel the alert.
- Displays heart rate, estimated SpO2, body and room temperature, humidity, activity, and alarm state on a 128x64 OLED.
- Sends JSON telemetry over BLE and periodically syncs live data to Firebase Realtime Database when Wi-Fi is available.
- Logs confirmed falls to Firebase and provides local audible and visual alarms.

This is a prototype project, not a certified medical device. Sensor readings and fall detection should not be used as a substitute for medical care or an emergency response system.

## Repository layout

```text
Watch_Source_Code/
  Watch_Source_Code.cpp              ESP32 watch firmware
Machine_Learning/
  Code/Watch_Model_Train_Code.py      Colab based model training and export script
  Model_Evaluation/Visualization.png  Evaluation visualization
  ScreenShots/                        Project screenshots
```

## Hardware

The firmware expects an ESP32 development board and the following components:

| Component | Connection / notes |
| --- | --- |
| MPU6050 accelerometer and gyroscope | I2C; address `0x68` |
| MAX30102 pulse oximeter | I2C |
| SH1106 128x64 OLED | I2C |
| DS18B20 body temperature sensor | Data pin GPIO 4; use the required pull-up resistor |
| DHT11 room temperature and humidity sensor | Data pin GPIO 19 |
| Buzzer | GPIO 25 |
| Cancel button | GPIO 18 to ground (internal pull-up) |
| I2C bus | SDA GPIO 21, SCL GPIO 22 |

The ESP32 onboard BOOT button (GPIO 0) also cancels an active fall countdown. Confirm the pinout and power requirements for your exact modules before wiring them.

## Firmware setup

1. Install the ESP32 Arduino board support package and the libraries used by the sketch: U8g2, OneWire, DallasTemperature, DHT sensor library, ESP32 BLE, Chirale TensorFlowLite, and SparkFun MAX3010x/MAX30105.
2. Provide `model.h` with the trained TensorFlow Lite Micro model and the symbols expected by the sketch, including `fall_detection_model_data`, `MODEL_INPUT_WINDOW_SIZE`, `MODEL_INPUT_CHANNELS`, `IN_SCALE`, `IN_ZERO_POINT`, `OUT_SCALE`, and `OUT_ZERO_POINT`.
3. Provide `BuzzerMelody.h` implementing the `NonBlockingAudioEngine` interface used by the sketch (`init`, `playTone`, `stop`, and `update`).
4. Set `WIFI_SSID`, `WIFI_PASSWORD`, and `FIREBASE_DB_URL` in `Watch_Source_Code/Watch_Source_Code.cpp` for your own network and Firebase project. Configure Firebase authentication and database rules securely; do not use publicly writable rules or commit private credentials.
5. Open the sketch in Arduino IDE, select the matching ESP32 board and port, then compile and upload.

**Build files not included:** `model.h` and `BuzzerMelody.h` are referenced by the firmware but are not present in this repository snapshot. The sketch will not compile until these project-specific headers are supplied. The training script exports a model byte header named `fall_model_data.h`; the firmware expects `fall_detection_model_data` and quantization constants in `model.h`. There is also an input shape mismatch: the training script uses 512 samples with 1 channel, while the firmware expects 512 samples with 8 motion features. Retrain or adapt the model and its quantization values for the firmware's 8-feature input before deploying it; changing symbol names alone is not sufficient.

## TinyML training

`Machine_Learning/Code/Watch_Model_Train_Code.py` is intended to run in Google Colab. It mounts Google Drive and reads the binary training, validation, and test arrays (`x_train_3`, `x_val_3`, `x_test_3`, `y_train_3`, `y_val_3`, `y_test_3`) and `weights_3.txt` from the configured `Three Classes/` directory. Update `base_path` and `out_dir` to match your Drive folders before running it.

The script trains and evaluates a 1D CNN, converts it to int8 TensorFlow Lite, and writes a Keras model, `.tflite` model, and C header to Google Drive. Dataset files are not included in this repository. Review the labels and class-weight mapping in the script against your dataset before training; the current network and metrics use a binary fall/non-fall output. Its current 512x1 input is not compatible with the firmware's 512x8 input.

## Telemetry

BLE notifications use JSON fields `hr`, `spo2`, `bt`, `rt`, `hum`, `bat`, `fall`, `act`, and `g`. The BLE service and characteristic UUIDs are defined near the top of the firmware source. Firebase writes live data under `/vigilpulse/live` and posts confirmed fall events under `/vigilpulse/fall_alerts`.

The firmware currently calls `WiFiClientSecure::setInsecure()`, which disables TLS certificate verification. Use this only for prototyping on a trusted network; production deployments should validate the server certificate and use appropriate Firebase security rules and credentials.

## License

No license is currently provided. All rights remain with the respective copyright holder until a license is added.
