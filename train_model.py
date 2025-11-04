# ================================
# 🚗 EfficientNetB3 Stanford Cars Training (Google Colab)
# High-accuracy, low-overfitting fine-tuning version
# ================================

# ✅ STEP 1: Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# ✅ STEP 2: Import libraries
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras import layers, models
import os, json, datetime
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# ✅ STEP 3: Check GPU
print("Num GPUs Available:", len(tf.config.list_physical_devices('GPU')))
if tf.config.list_physical_devices('GPU'):
    print("✅ GPU is active and ready!")
else:
    print("⚠️ No GPU detected. Go to Runtime → Change runtime type → Hardware accelerator → GPU")

# ✅ STEP 4: Config
BASE_DIR = "/content/drive/MyDrive/RideVision/cars_dataset_auto"
SAVE_DIR = "/content/drive/MyDrive/RideVision"
IMG_SIZE = (300, 300)
BATCH_SIZE = 32
EPOCHS_PHASE1 = 10
EPOCHS_PHASE2 = 20

# ✅ Enable mixed precision for speed
tf.keras.mixed_precision.set_global_policy('mixed_float16')

# ================================
# Data setup with advanced augmentation
# ================================
def setup_data():
    train_datagen = ImageDataGenerator(
        rescale=1/255.,
        validation_split=0.2,
        rotation_range=40,
        width_shift_range=0.25,
        height_shift_range=0.25,
        shear_range=0.25,
        zoom_range=0.4,
        horizontal_flip=True,
        brightness_range=[0.6, 1.4],
        channel_shift_range=25,
        fill_mode="nearest"
    )

    val_test_datagen = ImageDataGenerator(rescale=1/255., validation_split=0.2)

    train_gen = train_datagen.flow_from_directory(
        os.path.join(BASE_DIR, "train"),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training"
    )

    val_gen = val_test_datagen.flow_from_directory(
        os.path.join(BASE_DIR, "train"),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation"
    )

    test_gen = ImageDataGenerator(rescale=1/255.).flow_from_directory(
        os.path.join(BASE_DIR, "test"),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )

    # Save class indices
    with open(os.path.join(SAVE_DIR, "class_indices.json"), "w") as f:
        json.dump(train_gen.class_indices, f, indent=2)
    print("✅ Class indices saved to Drive!")

    return train_gen, val_gen, test_gen


# ================================
# Model setup
# ================================
def build_model(num_classes):
    base_model = EfficientNetB3(weights='imagenet', include_top=False, input_shape=IMG_SIZE + (3,))
    base_model.trainable = False  # Phase 1: freeze base

    inputs = layers.Input(shape=IMG_SIZE + (3,))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax', dtype='float32')(x)

    model = models.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.TopKCategoricalAccuracy(k=5)]
    )
    return model


# ================================
# Training pipeline
# ================================
def train_model():
    train_gen, val_gen, test_gen = setup_data()
    num_classes = len(train_gen.class_indices)
    model = build_model(num_classes)
    model.summary()

    # ✅ TensorBoard setup
    log_dir = os.path.join(SAVE_DIR, "logs", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    tensorboard_cb = tf.keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1)

    # ✅ Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor='val_accuracy'),
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(SAVE_DIR, "best_car_model.h5"),
            save_best_only=True, monitor='val_accuracy'
        ),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.3, patience=3),
        tensorboard_cb
    ]

    print("\n=== Phase 1: Training classifier layers ===")
    history1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_PHASE1,
        callbacks=callbacks,
        verbose=1
    )

    # ✅ Phase 2: Fine-tuning
    print("\n=== Phase 2: Fine-tuning deeper layers ===")
    base_model = model.layers[1]
    base_model.trainable = True
    for layer in base_model.layers[:-40]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.TopKCategoricalAccuracy(k=5)]
    )

    history2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_PHASE2,
        initial_epoch=len(history1.history['accuracy']),
        callbacks=callbacks,
        verbose=1
    )

    print("\n=== Evaluating final model ===")
    test_loss, test_acc, test_top5 = model.evaluate(test_gen)
    print(f"✅ Final Test Accuracy: {test_acc:.4f}")
    print(f"✅ Final Top-5 Accuracy: {test_top5:.4f}")

    final_path = os.path.join(SAVE_DIR, "final_high_acc_car_model.h5")
    model.save(final_path)
    print(f"🎯 Model saved to {final_path}")

    return model, log_dir


# ================================
# Run training
# ================================
if __name__ == "__main__":
    print("🚀 Starting training with advanced augmentation & TensorBoard...")
    model, log_dir = train_model()
    print("✅ Training complete! Models saved in Drive.")
    print(f"📊 View live training at TensorBoard below: {log_dir}")
