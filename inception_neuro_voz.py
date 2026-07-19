import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.applications.inception_v3 import InceptionV3

from sklearn import metrics
from sklearn.metrics import confusion_matrix

#
target_names = ['healthy', 'parkinson']
img_rows = 299
img_cols = 299
batch_size = 4
epochs = 10
gradcam_examples = 3

os.makedirs('results', exist_ok=True)
os.makedirs('results/gradcam', exist_ok=True)

data_path_train = 'D:/neurovoz/zenodo_upload/preprocessed/vowel_train'
data_path_val = 'D:/neurovoz/zenodo_upload/preprocessed/vowel_val'

train_datagen = ImageDataGenerator(rescale=1.0/255)
val_datagen = ImageDataGenerator(rescale=1.0/255)

train_generator = train_datagen.flow_from_directory(data_path_train,
                                                    target_size=(img_rows, img_cols),
                                                    batch_size=batch_size,
                                                    class_mode='categorical',
                                                    classes=target_names,
                                                    shuffle=True)

validation_generator = val_datagen.flow_from_directory(data_path_val,
                                                        target_size=(img_rows, img_cols),
                                                        batch_size=batch_size,
                                                        class_mode='categorical',
                                                        classes=target_names,
                                                        shuffle=False)

pre_trained = InceptionV3(weights='imagenet', include_top=False, input_shape=(img_rows, img_cols, 3), pooling='avg')
for layer in pre_trained.layers:
    layer.trainable = False

x = pre_trained.output
x = BatchNormalization()(x)
x = Dense(512, activation='relu')(x)
x = Dropout(0.3)(x)
predictions = Dense(2, activation='softmax')(x)

model = Model(inputs=pre_trained.input, outputs=predictions)
model.compile(loss='categorical_crossentropy',
              optimizer=Adam(learning_rate=1e-4),
              metrics=['accuracy'])

model.fit(train_generator,
          steps_per_epoch=train_generator.samples // batch_size,
          epochs=epochs,
          validation_data=validation_generator,
          validation_steps=validation_generator.samples // batch_size,
          callbacks=[
              tf.keras.callbacks.ModelCheckpoint(filepath='results/vowel_best.h5', save_best_only=True,
                                                  save_weights_only=False, monitor='val_accuracy')
          ])

model.save('results/vowel_final.h5')

Y_pred = model.predict(validation_generator)
y_pred = np.argmax(Y_pred, axis=1)
y_true = validation_generator.classes
y_score = Y_pred[:, 1]

fpr, tpr, thresholds = metrics.roc_curve(y_true, y_score)
auc_value = metrics.auc(fpr, tpr)

tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
accuracy = (tp + tn) / (tp + tn + fp + fn)
sensitivity = tp / (tp + fn)
specificity = tn / (tn + fp)

print(f'vowel AUC: {auc_value:.3f}')
print(f'vowel Accuracy: {accuracy:.3f}')
print(f'vowel Sensitivity: {sensitivity:.3f}')
print(f'vowel Specificity: {specificity:.3f}')

vowel_model = model
vowel_fpr, vowel_tpr, vowel_auc = fpr, tpr, auc_value
vowel_val_path = data_path_val

data_path_train = 'D:/neurovoz/zenodo_upload/preprocessed/speech_train'
data_path_val = 'D:/neurovoz/zenodo_upload/preprocessed/speech_val'

train_datagen = ImageDataGenerator(rescale=1.0 / 255)
val_datagen = ImageDataGenerator(rescale=1.0 / 255)

train_generator = train_datagen.flow_from_directory(data_path_train,
                                                    target_size=(img_rows, img_cols),
                                                    batch_size=batch_size,
                                                    class_mode='categorical',
                                                    classes=target_names,
                                                    shuffle=True)

validation_generator = val_datagen.flow_from_directory(data_path_val,
                                                        target_size=(img_rows, img_cols),
                                                        batch_size=batch_size,
                                                        class_mode='categorical',
                                                        classes=target_names,
                                                        shuffle=False)

pre_trained = InceptionV3(weights='imagenet', include_top=False, input_shape=(img_rows, img_cols, 3), pooling='avg')
for layer in pre_trained.layers:
    layer.trainable = False

x = pre_trained.output
x = BatchNormalization()(x)
x = Dense(512, activation='relu')(x)
x = Dropout(0.3)(x)
predictions = Dense(2, activation='softmax')(x)

model = Model(inputs=pre_trained.input, outputs=predictions)
model.compile(loss='categorical_crossentropy',
              optimizer=Adam(learning_rate=1e-4),
              metrics=['accuracy'])

model.fit(train_generator,
          steps_per_epoch=train_generator.samples // batch_size,
          epochs=epochs,
          validation_data=validation_generator,
          validation_steps=validation_generator.samples // batch_size,
          callbacks=[
              tf.keras.callbacks.ModelCheckpoint(filepath='results/speech_best.h5', save_best_only=True,
                                                  save_weights_only=False, monitor='val_accuracy')
          ])

model.save('results/speech_final.h5')

Y_pred = model.predict(validation_generator)
y_pred = np.argmax(Y_pred, axis=1)
y_true = validation_generator.classes
y_score = Y_pred[:, 1]

fpr, tpr, thresholds = metrics.roc_curve(y_true, y_score)
auc_value = metrics.auc(fpr, tpr)

tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
accuracy = (tp + tn) / (tp + tn + fp + fn)
sensitivity = tp / (tp + fn)
specificity = tn / (tn + fp)

print(f'speech AUC: {auc_value:.3f}')
print(f'speech Accuracy: {accuracy:.3f}')
print(f'speech Sensitivity: {sensitivity:.3f}')
print(f'speech Specificity: {specificity:.3f}')

speech_model = model
speech_fpr, speech_tpr, speech_auc = fpr, tpr, auc_value
speech_val_path = data_path_val

plt.figure(figsize=(5, 5))
plt.plot(vowel_fpr, vowel_tpr, label=f'vowel (AUC={vowel_auc:.3f})')
plt.plot(speech_fpr, speech_tpr, label=f'speech (AUC={speech_auc:.3f})')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC curve')
plt.legend()
plt.tight_layout()
plt.savefig('results/roc_curve.png', dpi=200)
plt.close()

grad_model = Model(vowel_model.inputs, [vowel_model.get_layer('mixed10').output, vowel_model.output])

gradcam_datagen = ImageDataGenerator(rescale=1.0 / 255)
gradcam_generator = gradcam_datagen.flow_from_directory(vowel_val_path,
                                                        target_size=(img_rows, img_cols),
                                                        batch_size=batch_size,
                                                        class_mode='categorical',
                                                        classes=target_names,
                                                        shuffle=False)

filepaths = np.array(gradcam_generator.filepaths)
y_true = gradcam_generator.classes
Y_pred = vowel_model.predict(gradcam_generator)
y_pred = np.argmax(Y_pred, axis=1)
correct = y_pred == y_true

for class_name, class_idx in gradcam_generator.class_indices.items():
    class_paths = filepaths[(y_true == class_idx) & correct][:gradcam_examples]

    for path in class_paths:
        img = load_img(path, target_size=(img_rows, img_cols))
        arr = img_to_array(img) / 255.0
        img_array = np.expand_dims(arr, axis=0)

        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(img_array)
            class_channel = preds[:, 1]

        grads = tape.gradient(class_channel, conv_out)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_out = conv_out[0]
        heatmap = conv_out @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        heatmap = heatmap.numpy()
        pred_probs = preds[0].numpy()

        heatmap_img = Image.fromarray(np.uint8(255 * heatmap)).resize((img_cols, img_rows), Image.BICUBIC)
        heatmap_resized = np.array(heatmap_img) / 255.0
        colored = plt.get_cmap('jet')(heatmap_resized)[:, :, :3]
        overlay = np.clip(0.55 * arr + 0.45 * colored, 0, 1)

        case_name = os.path.splitext(os.path.basename(path))[0]

        fig, axes = plt.subplots(1, 2, figsize=(6, 3))
        axes[0].imshow(arr)
        axes[0].set_title('original')
        axes[0].axis('off')
        axes[1].imshow(overlay)
        axes[1].set_title('Grad-CAM')
        axes[1].axis('off')
        fig.suptitle(f'vowel - {class_name} - {case_name}\n P(parkinson)={pred_probs[1]:.3f}')
        plt.tight_layout()
        plt.savefig(f'results/gradcam/vowel_{class_name}_{case_name}.png', dpi=150)
        plt.close()

grad_model = Model(speech_model.inputs, [speech_model.get_layer('mixed10').output, speech_model.output])

gradcam_datagen = ImageDataGenerator(rescale=1.0 / 255)
gradcam_generator = gradcam_datagen.flow_from_directory(speech_val_path,
                                                        target_size=(img_rows, img_cols),
                                                        batch_size=batch_size,
                                                        class_mode='categorical',
                                                        classes=target_names,
                                                        shuffle=False)

filepaths = np.array(gradcam_generator.filepaths)
y_true = gradcam_generator.classes
Y_pred = speech_model.predict(gradcam_generator)
y_pred = np.argmax(Y_pred, axis=1)
correct = y_pred == y_true

for class_name, class_idx in gradcam_generator.class_indices.items():
    class_paths = filepaths[(y_true == class_idx) & correct][:gradcam_examples]

    for path in class_paths:
        img = load_img(path, target_size=(img_rows, img_cols))
        arr = img_to_array(img) / 255.0
        img_array = np.expand_dims(arr, axis=0)

        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(img_array)
            class_channel = preds[:, 1]

        grads = tape.gradient(class_channel, conv_out)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_out = conv_out[0]
        heatmap = conv_out @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        heatmap = heatmap.numpy()
        pred_probs = preds[0].numpy()

        heatmap_img = Image.fromarray(np.uint8(255 * heatmap)).resize((img_cols, img_rows), Image.BICUBIC)
        heatmap_resized = np.array(heatmap_img) / 255.0
        colored = plt.get_cmap('jet')(heatmap_resized)[:, :, :3]
        overlay = np.clip(0.55 * arr + 0.45 * colored, 0, 1)

        case_name = os.path.splitext(os.path.basename(path))[0]

        fig, axes = plt.subplots(1, 2, figsize=(6, 3))
        axes[0].imshow(arr)
        axes[0].set_title('original')
        axes[0].axis('off')
        axes[1].imshow(overlay)
        axes[1].set_title('Grad-CAM')
        axes[1].axis('off')
        fig.suptitle(f'speech - {class_name} - {case_name}\n P(parkinson)={pred_probs[1]:.3f}')
        plt.tight_layout()
        plt.savefig(f'results/gradcam/speech_{class_name}_{case_name}.png', dpi=150)
        plt.close()