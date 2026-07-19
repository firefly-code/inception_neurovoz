import os
import numpy as np
import pandas as pd
import librosa
import matplotlib.pyplot as plt

base_split = "D:/neurovoz/zenodo_upload/splits"
base_dir = "D:/neurovoz/zenodo_upload/preprocessed"
audio_dir = "D:/neurovoz/zenodo_upload"

datasets = ["vowel_train", "vowel_val", "speech_train", "speech_val"]

for set_name in datasets:
    csv_path = os.path.join(base_split, f"{set_name}.csv")
    df = pd.read_csv(csv_path)

    dataset_output_dir = os.path.join(base_dir, set_name)
    os.makedirs(dataset_output_dir, exist_ok=True)

    for idx, row in df.iterrows():
        rel_path = row["filepath"]
        print("working on: "+rel_path)
        file = os.path.join(audio_dir, rel_path).replace("\\", "/")

        label = row["label"]
        class_name = "parkinson" if label == "PD" else "healthy"

        class_dir = os.path.join(dataset_output_dir, class_name)
        os.makedirs(class_dir, exist_ok=True)

        file_name = os.path.splitext(os.path.basename(file))[0]
        out_path = os.path.join(class_dir, f"{file_name}.jpg")

        y, sr = librosa.load(file, sr=16000, mono=False)
        if y.ndim > 1:
            y = y[0]

        peak = np.max(np.abs(y))
        y_norm = y / peak

        energy = np.convolve(y_norm.astype(np.float64) ** 2, np.ones(101), mode="valid")
        idx_active = np.where(energy > 1.0)[0]

        start, end = int(idx_active[0]), int(idx_active[-1])

        target_len = int(sr * 1.5)
        y_cropped = y_norm[start: start + target_len]

        mel = librosa.feature.melspectrogram(
            y=y_cropped,
            sr=sr,
            n_fft=1024,
            win_length=400,
            hop_length=80,
            n_mels=300,
            fmin=0,
            fmax=4000,
            window="hann",
            power=2.0,
        )

        mel_log2 = np.log2(np.maximum(mel, 1e-10))
        fig = plt.figure(figsize=(2, 2), dpi=300)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.imshow(mel_log2, aspect="auto", origin="lower", cmap="viridis")
        fig.savefig(out_path, dpi=300, pil_kwargs={"quality": 100})
        plt.close(fig)