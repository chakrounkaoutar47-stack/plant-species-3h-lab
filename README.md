# Plant Species Detection with CNNs

Five-class flower classifier (tf_flowers: daisy, dandelion, roses, sunflowers, tulips) with a
Baseline CNN vs. a fine-tuned MobileNetV2, served by a responsive Streamlit app
(image upload + device camera capture, top-3 predictions).

| File | Role |
|---|---|
| `train_species_lab.py` | Training, fine-tuning, evaluation, model selection (TODOs 1–6) |
| `app.py` | Responsive Streamlit inference app (TODOs 7–9) |
| `requirements.txt` | Inference-only dependencies for Streamlit Community Cloud |
| `best_plant_species_model.keras` | Selected model (MobileNetV2, 20.6 MB) |
| `species_labels.json` | Class names in label-ID order |

## Run locally (Windows, Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install tensorflow-cpu==2.19.0 numpy==2.1.3 pillow==11.1.0 streamlit==1.67.0 tensorflow-datasets==4.9.9 tensorflow-metadata==1.17.2 scikit-learn matplotlib
python train_species_lab.py          # full split (FAST_LAB_MODE = False); add --fast for the 40/15/15 dev split
streamlit run app.py
```

Live app: `https://<your-app>.streamlit.app` *(fill in after deployment)*

---

## Results (final run, full split 65 / 17 / 18 %, CPU: Intel i5-13450HX)

Class balance in the training split (2,386 images): dandelion 603 (25.3 %), daisy 410 (17.2 %),
tulips 491 (20.6 %), sunflowers 455 (19.1 %), roses 427 (17.9 %). Mildly imbalanced, so
dandelion is the majority class.

| Metric | Baseline CNN | MobileNetV2 (Fine-Tuned) |
|---|---|---|
| Training Time (s) | 515.6 | 105.5 |
| Validation Accuracy (%) | 26.65 | 89.73 |
| Test Accuracy (%) | 22.69 | 89.26 |
| Most Confused Pair | tulips → dandelion (156) | tulips → roses (26) |

Selected and saved model: **MobileNetV2** (higher validation accuracy).

MobileNetV2 test per-class metrics (precision / recall / F1):
dandelion 0.970 / 0.915 / 0.942 · daisy 0.938 / 0.930 / 0.934 · tulips 0.947 / 0.753 / 0.839 ·
sunflowers 0.839 / 0.976 / 0.902 · roses 0.784 / 0.940 / 0.855.

Fast-mode development run (40/15/15): Baseline 23.45 % val / 26.68 % test;
MobileNetV2 88.18 % val / 85.84 % test.

> Note on timing: the baseline time was measured while the machine was busy with other work,
> so the absolute numbers are indicative. MobileNetV2 trains only the head and the last 25 layers.

## Lab Analysis Questions

**1. Architecture & fine-tuning.**
MobileNetV2's ImageNet weights already encode general features (edges, textures, petal shapes).
The lower layers are generic, so they stay frozen. Only the last 25 layers, which hold
more task-specific features, are unfrozen. A small learning rate (1e-4) makes small
weight updates, so these layers adapt to flowers without large gradients (from the newly trained
head) overwriting the pretrained representation ("catastrophic forgetting"). Keeping the base
call at `training=False` also keeps BatchNorm statistics frozen, which avoids destabilising the
network on a small dataset.
The baseline CNN, trained from scratch for only 5 epochs on ~2.4k images, did not converge: at
evaluation it predicts "dandelion" (the majority class) for almost everything. Its BatchNorm
running statistics are also unreliable after so few steps. Pretrained transfer learning gives
≈ 89 % with less training compute.
We select the saved model on **validation** accuracy because the test set must stay an unbiased,
held-out estimate. Choosing on test accuracy would leak test information into the
decision and make the reported test score optimistic.

**2. Data augmentation & pooling.**
Augmentation creates plausible variations (flip, rotation, zoom) to reduce overfitting and
improve invariance, so it is a *training* regulariser. Validation and test sets must reflect
real, unmodified images so that the metrics measure true generalisation and stay comparable and
deterministic between runs.
`GlobalAveragePooling2D` averages each feature map to one value. For the baseline's last block
(20×20×128 at 160 px input) it outputs 128 features, so the Dense layer has 128×5+5 = 645
parameters. `Flatten` would output 20·20·128 = 51,200 features → 256,005 Dense parameters,
about 400× more. GAP gives a much smaller model, less overfitting and some translation robustness.

**3. Confusion matrix & out-of-distribution behaviour.**
For MobileNetV2 the weakest class is **tulips** (recall 0.753), mostly confused with **roses**
(26 test images; roses precision 0.784). Both are often red or pink, cup-shaped flowers photographed
close-up. For the baseline, every class except dandelion has near-zero recall.
The final layer is a softmax, which always normalises the scores into a distribution summing
to 100 % over the 5 known classes. It has no "none of these" option, so an unrelated photo
(cat, car) is still forced into one flower class, sometimes with high confidence. The 60 %
threshold only flags *some* uncertain inputs. It is **not** sufficient to detect every non-flower,
because OOD inputs can produce confident wrong predictions. Real rejection would need an
"other" class, OOD detection (e.g. energy/entropy scores) or a separate flower/non-flower model.

**4. Responsive design & camera integration.**
The app uses Streamlit's single-column `layout="centered"`, flexible-width images and charts
(`width="stretch"`), a vertical radio and no fixed-width elements. The same page therefore
reflows from desktop width down to a 375 px phone (verified: no horizontal overflow).
`st.file_uploader()` selects an existing JPG/PNG file from disk or the phone gallery.
`st.camera_input()` opens a live camera preview in the browser (via `getUserMedia`) and returns
a JPEG snapshot. Both return an uploaded file object, so they go through one shared pipeline:
EXIF transpose → RGB → resize to 160×160 → float32 batch → model. This guarantees the same
preprocessing as training (size, channel order, 0–255 range; the model rescales internally),
so predictions are consistent whatever the source.

**5. Cloud inference & permissions.**
Inference runs on the **Streamlit Community Cloud server**. The phone only captures the photo and
sends it over the network, and the server runs TensorFlow and returns the results.
Browsers expose the camera (`getUserMedia`) only in a **secure context** (HTTPS or localhost).
A plain-HTTP LAN address is blocked. HTTPS also encrypts the image in transit. Explicit camera
permission protects user privacy, so the app explains how to grant it and keeps upload as a
fallback.
*Cloud vs on-device:* latency – cloud adds upload time, network round-trip and cold starts, while
on-device is near-instant after loading. Privacy – cloud sends images to a server, while on-device
keeps them local. Connectivity – cloud needs internet, while on-device (e.g. TFLite/TF.js) works
offline. The advantage of cloud is that the model is centrally updated, the client needs no
heavy compute, and the same URL works on every device.

**6. Cross-platform results.**
Tested locally: desktop Chromium (upload → correct preview and top-3, e.g. sunflower 97.9 %,
tulip 89.1 %), mobile-emulated 375×812 viewport (single column, no horizontal overflow, rose
99.9 %), invalid file (`Cannot read this image` message, no crash), and mode switching (switching
to *Take photo* clears the previous result). In the embedded test browser the camera was blocked,
which reproduced the *camera denied* scenario: the guidance message appeared and the
"upload instead" fallback stayed usable.
*Issue & fix:* the camera cannot work over plain HTTP on a phone. The fix is to test on the HTTPS
Streamlit URL, and to show permission guidance plus an upload fallback inside camera mode.
*Remaining limitations:* physical phone/tablet camera tests must be done on the deployed
HTTPS URL. Front/rear camera choice depends on the browser. Free hosting has cold starts and
limited resources. The model only knows 5 species and cannot reject non-flowers.

## Cross-platform acceptance tests

| Device / scenario | Browser / device | Pass/Fail |
|---|---|---|
| Desktop/laptop upload | Chromium (desktop) | Pass |
| Phone (portrait) camera | *to test on deployed URL* | |
| Phone (landscape) | *to test on deployed URL* | |
| Phone upload | 375×812 emulation (local) – Pass; *confirm on real phone* | |
| Tablet | *to test / or record emulation-only* | |
| Camera denied | Chromium (camera blocked) | Pass |
| Invalid / unrelated image | Chromium (corrupted PNG) | Pass |
| Mode switching | Chromium | Pass |
