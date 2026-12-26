
name: Entrenar A56 AI Graphics Engine

on:
  workflow_dispatch:
  push:
    paths:
      - ".github/workflows/crear-apk.yml"

permissions:
  contents: read

jobs:
  train-model:
    name: Entrenar modelo neuronal x2
    runs-on: ubuntu-latest
    timeout-minutes: 360

    steps:
      - name: Descargar proyecto
        uses: actions/checkout@v4

      - name: Preparar Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Instalar TensorFlow
        run: |
          python -m pip install --upgrade pip
          pip install tensorflow-cpu==2.15.1 numpy==1.26.4

      - name: Descargar datos de entrenamiento DIV2K
        run: |
          mkdir -p data
          curl -L --fail --retry 4 \
            -o data/DIV2K_train_HR.zip \
            https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip
          unzip -q data/DIV2K_train_HR.zip -d data
          find data -type f -iname "*.png" | head

      - name: Crear entrenador neuronal
        run: |
          cat > train_sr.py <<'PY'
          import os
          import json
          import random
          from pathlib import Path

          import numpy as np
          import tensorflow as tf
          from tensorflow.keras import layers, Model

          SEED = 42
          random.seed(SEED)
          np.random.seed(SEED)
          tf.keras.utils.set_random_seed(SEED)

          tf.config.threading.set_intra_op_parallelism_threads(4)
          tf.config.threading.set_inter_op_parallelism_threads(2)

          os.makedirs("artifacts", exist_ok=True)

          # Buscar las imágenes originales del conjunto DIV2K.
          image_paths = sorted(
              str(p) for p in Path("data").rglob("*.png")
          )

          if len(image_paths) < 100:
              raise RuntimeError(
                  f"Solo se encontraron {len(image_paths)} imágenes."
              )

          random.shuffle(image_paths)

          # Reservar imágenes para comprobar la evolución del entrenamiento.
          validation_paths = image_paths[-40:]
          training_paths = image_paths[:-40]

          print("Imágenes de entrenamiento:", len(training_paths))
          print("Imágenes de validación:", len(validation_paths))

          def decode_image(path):
              image = tf.io.read_file(path)
              image = tf.io.decode_png(image, channels=3)
              return tf.image.convert_image_dtype(image, tf.float32)

          def train_pair(path):
              hr = decode_image(path)

              # Recorte de alta resolución: 64x64.
              hr = tf.image.random_crop(hr, [64, 64, 3])
              hr = tf.image.random_flip_left_right(hr)
              hr = tf.image.random_flip_up_down(hr)

              rotations = tf.random.uniform(
                  [], minval=0, maxval=4, dtype=tf.int32
              )
              hr = tf.image.rot90(hr, rotations)

              # Crear la imagen de baja resolución x2.
              lr = tf.image.resize(
                  hr, [32, 32],
                  method="bicubic",
                  antialias=True
              )
              return lr, hr

          def validation_pair(path):
              hr = decode_image(path)
              shape = tf.shape(hr)

              top = tf.maximum((shape[0] - 64) // 2, 0)
              left = tf.maximum((shape[1] - 64) // 2, 0)

              hr = tf.slice(
                  hr, [top, left, 0], [64, 64, 3]
              )

              lr = tf.image.resize(
                  hr, [32, 32],
                  method="bicubic",
                  antialias=True
              )
              return lr, hr

          def make_dataset(paths, parser, training):
              ds = tf.data.Dataset.from_tensor_slices(paths)

              if training:
                  ds = ds.shuffle(
                      len(paths),
                      seed=SEED,
                      reshuffle_each_iteration=True
                  )

              ds = ds.map(
                  parser,
                  num_parallel_calls=2,
                  deterministic=False
              )
              ds = ds.batch(4, drop_remainder=training)

              if training:
                  ds = ds.repeat()

              return ds.prefetch(2)

          train_ds = make_dataset(
              training_paths, train_pair, True
          )
          validation_ds = make_dataset(
              validation_paths, validation_pair, False
          )

          # Modelo neuronal residual de superresolución.
          # Entrada: 32x32 RGB.
          # Salida: 64x64 RGB.
          inputs = layers.Input(
              shape=(32, 32, 3),
              name="low_resolution_rgb"
          )

          features = layers.Conv2D(
              160, 3, padding="same",
              activation="relu",
              name="stem"
          )(inputs)

          long_skip = features

          # Seis bloques residuales convolucionales.
          for index in range(6):
              residual = layers.Conv2D(
                  160, 3,
                  padding="same",
                  activation="relu",
                  name=f"res_{index}_conv1"
              )(features)

              residual = layers.Conv2D(
                  160, 3,
                  padding="same",
                  name=f"res_{index}_conv2"
              )(residual)

              features = layers.Add(
                  name=f"res_{index}_add"
              )([features, residual])

          features = layers.Conv2D(
              160, 3,
              padding="same",
              name="body_end"
          )(features)

          features = layers.Add()(
              [features, long_skip]
          )

          # Preparar los canales para ampliación x2.
          features = layers.Conv2D(
              12, 3,
              padding="same",
              name="x2_reconstruction"
          )(features)

          # Pixel Shuffle: 32x32 -> 64x64.
          output = layers.Lambda(
              lambda value: tf.nn.depth_to_space(
                  value, block_size=2
              ),
              name="pixel_shuffle_x2"
          )(features)

          output = layers.Activation(
              "sigmoid",
              name="rgb_output"
          )(output)

          model = Model(
              inputs=inputs,
              outputs=output,
              name="A56_SR_X2"
          )

          parameter_count = model.count_params()
          estimated_size = parameter_count * 4

          print("Parámetros:", parameter_count)
          print("Tamaño estimado FP32:", estimated_size)

          if estimated_size < 10 * 1024 * 1024:
              raise RuntimeError(
                  "La arquitectura no alcanza el tamaño mínimo."
              )

          model.compile(
              optimizer=tf.keras.optimizers.Adam(
                  learning_rate=0.0001
              ),
              loss="mae",
              metrics=["mse"]
          )

          callbacks = [
              tf.keras.callbacks.ReduceLROnPlateau(
                  monitor="val_loss",
                  factor=0.5,
                  patience=1,
                  min_lr=0.000001
              ),
              tf.keras.callbacks.EarlyStopping(
                  monitor="val_loss",
                  patience=2,
                  restore_best_weights=True
              ),
              tf.keras.callbacks.TerminateOnNaN()
          ]

          steps = len(training_paths) // 4

          history = model.fit(
              train_ds,
              validation_data=validation_ds,
              steps_per_epoch=steps,
              epochs=5,
              callbacks=callbacks,
              verbose=1
          )

          # Exportar modelo TensorFlow Lite en precisión FP32.
          converter = tf.lite.TFLiteConverter.from_keras_model(
              model
          )
          tflite_model = converter.convert()

          model_path = "artifacts/a56_sr_x2.tflite"

          with open(model_path, "wb") as file:
              file.write(tflite_model)

          actual_size = os.path.getsize(model_path)

          print("Tamaño final:", actual_size, "bytes")

          if actual_size < 10 * 1024 * 1024:
              raise RuntimeError(
                  "El modelo exportado no supera los 10 MiB."
              )

          # Comprobar que TensorFlow Lite puede ejecutar el modelo.
          interpreter = tf.lite.Interpreter(
              model_path=model_path,
              num_threads=2
          )
          interpreter.allocate_tensors()

          input_info = interpreter.get_input_details()[0]
          output_info = interpreter.get_output_details()[0]

          sample = np.zeros(
              (1, 32, 32, 3),
              dtype=np.float32
          )

          interpreter.set_tensor(
              input_info["index"], sample
          )
          interpreter.invoke()

          result = interpreter.get_tensor(
              output_info["index"]
          )

          if result.shape != (1, 64, 64, 3):
              raise RuntimeError(
                  f"Salida inesperada: {result.shape}"
              )

          if not np.isfinite(result).all():
              raise RuntimeError(
                  "El modelo produjo valores no válidos."
              )

          report = {
              "model": "A56_SR_X2",
              "parameters": int(parameter_count),
              "model_size_bytes": int(actual_size),
              "model_size_mib": round(
                  actual_size / (1024 * 1024), 2
              ),
              "input_shape": [1, 32, 32, 3],
              "output_shape": [1, 64, 64, 3],
              "training_images": len(training_paths),
              "validation_images": len(validation_paths),
              "epochs_completed": len(
                  history.history["loss"]
              ),
              "final_validation_loss": float(
                  history.history["val_loss"][-1]
              ),
              "format": "TensorFlow Lite FP32"
          }

          with open(
              "artifacts/training_report.json",
              "w"
          ) as file:
              json.dump(report, file, indent=2)

          print(json.dumps(report, indent=2))
          print("MODELO ENTRENADO Y VALIDADO.")
          PY

      - name: Entrenar y exportar modelo
        run: python train_sr.py

      - name: Guardar modelo neuronal
        uses: actions/upload-artifact@v4
        with:
          name: A56-AI-Graphics-Trained-Model
          path: artifacts/
          if-no-files-found: error
          retention-days: 30
