# DeepGuard AI

DeepGuard is an experimental real/fake media classifier with a local Flask upload interface for images, audio, and video. It can use the project's custom trained checkpoints or pinned public pretrained baselines. Its scores are estimates, not proof of authenticity.

## Setup (Windows PowerShell)

From this project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python download_models.py
```

The pretrained image and audio weights use about 750 MB of disk space. The downloader fetches pinned revisions from Hugging Face and stores them under `models/pretrained/`; it does not upload media. If PowerShell prevents virtual-environment activation, run commands using `.\.venv\Scripts\python.exe` instead.

In VS Code, run **Python: Select Interpreter** and choose `.venv\Scripts\python.exe` after setup so Pylance and the app use the installed project dependencies.

Start the app:

```powershell
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). The interface accepts batches of up to 10 files and 100 MiB total. It validates each file, analyzes supported files independently, and removes temporary upload copies after processing. Recent report summaries stay in the current browser tab's session storage and can be cleared from the page.

## Pretrained model baselines

- **Images and video frames:** [`prithivMLmods/deepfake-detector-model-v1`](https://huggingface.co/prithivMLmods/deepfake-detector-model-v1), pinned in `model_store.py`. The model card describes a binary real/fake image classifier trained on OpenDeepfake-Preview. It is an experimental baseline and can be out of domain.
- **Audio:** [`WWWxp/wav2vec2_spoof_dection1`](https://huggingface.co/WWWxp/wav2vec2_spoof_dection1), pinned in `model_store.py`. It is an ASVspoof2019 LA baseline. Its model card does not provide strong cross-domain evaluation evidence, so results on other languages, codecs, or spoofing methods are uncertain.

The downloaded models run locally. Image analysis passes the full RGB image through the model's bundled processor, consistent with the model's published inference example. A class score below 65% is returned as `UNVERIFIED`, not as `REAL`; this is a conservative abstention heuristic, not a calibrated probability. Video analysis samples up to 60 frames distributed across the clip and requires a confident majority of frame scores for a primary frame-based estimate. Its confidence display is frame-vote consensus, not a probability. It does not analyze the audio track or audio/video synchronization. Audio analysis uses up to the first 20 seconds and also abstains below a 65% top-class score.

Each report presents the predicted class, uncalibrated model scores, an explanation, and a warning for unverified results. These are model predictions, not verified facts. The image classifier is a still-image baseline and the audio model is an ASVspoof2019 LA anti-spoofing baseline; neither can reliably identify every kind of AI-generated media.

Batch reports group filenames into `AI-GENERATED`, `REAL`, `UNVERIFIED` (low confidence or video detectors are missing or disagree), and `UNCLASSIFIED` (analysis failed) lists.

The image model is not a dedicated temporal video detector. Without the optional STALL model below, the video-level verdict stays `UNVERIFIED VIDEO`, even when the frame classifier has a primary opinion. Custom image checkpoints are also evaluated on the full image and must match the data used to train them. Displayed class scores are raw model outputs, not calibrated probabilities or validated accuracy measurements.

## Optional STALL video second opinion

Video reports can include STALL, a separate training-free detector that evaluates spatial and temporal video patterns. It is shown as a second opinion and is not fused with the face-deepfake baseline.

1. Download the pinned STALL implementation and its VATEX calibration data:

   ```powershell
   python download_stall.py
   ```

2. Review and accept the [DINOv3 license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md).
3. Clone the [DINOv3 repository](https://github.com/facebookresearch/dinov3):

   ```powershell
   git clone --depth 1 https://github.com/facebookresearch/dinov3.git models\pretrained\dinov3
   ```

4. Request the weights from [Meta's DINOv3 download page](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/), accept its terms, and place the ViT-L/16 `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` weights into `models\pretrained\dinov3\weights\`.

The STALL code and calibration data are licensed CC BY-NC 4.0; DINOv3 has separate terms. The setup panel shows whether these local files are ready. STALL samples up to two seconds at 8 frames per second. Its displayed real-likeness percentile is a ranking score, not a probability; the 50% split is only a decision threshold. The authors report 0.852 average AUC for Sora and Veo3 on ComGenVid, which is not a guarantee of accuracy on other videos. CPU inference can be slow. See the [STALL paper](https://arxiv.org/abs/2603.15026) and [official implementation](https://github.com/OmerBenHayun/STALL).

## Optional custom training

If you have your own labeled datasets, custom checkpoints take precedence over the public baselines.

For image training, arrange images as:

```text
dataset/
  images/
    train/
      fake/
      real/
    val/
      fake/
      real/
    test/                 # optional; used only for final independent metrics
      fake/
      real/
```

You can also use `split_images.py`, which expects source images in `dataset/raw/Au` (real) and `dataset/raw/Tp` (fake) and creates train, validation, and test folders. Training selects the best checkpoint using validation F1; if a test folder exists, final precision, recall, F1, and confusion-matrix results are reported on it. Otherwise, only validation metrics are reported.

```powershell
python train_image_model.py --epochs 10
```

This writes `models/image_model/best_image_model.pth`. Use `--pretrained` to initialize ResNet18 from torchvision weights; that option may download additional weights.

For audio training, place the extracted ASVspoof 2019 LA train/dev files and protocol files under `dataset/raw_audio/LA/`, then run:

```powershell
python prepare_audio_dataset.py
python train_audio_model.py
```

This writes `models/audio_model/best_audio_model.pth`. A custom checkpoint replaces the corresponding pretrained baseline in app inference.

No labeled genuine/generated test-media set is included in this project, so no accuracy, precision, recall, F1, or confusion-matrix result for your media can be claimed until you evaluate on representative, held-out examples. The audio training script reports validation metrics; it does not have an independent test split in the generated manifest.
