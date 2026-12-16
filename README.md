# Motorcycle helmet detection in Cambodian traffic

Computer vision internship · Institute of Technology of Cambodia · July–September 2026

[Intersection](#one-crowded-intersection) · [Results](#results) · [Experiments](#experiments) · [Demo](#demo) · [Code](#code)

This study investigates how well a motorcycle helmet detector trained on Indian traffic images generalizes to Cambodian traffic and whether fine-tuning with limited local data improves detection performance.

YOLO11s achieved **92.08%** mAP50 on the Indian test set and **41.13%** on 600 Cambodian traffic images. After fine-tuning on 160 Cambodian images, mAP50 increased to **58.69%** on the same evaluation set.

Although overall mAP50 improved, the fine-tuned baseline still missed approximately two-thirds of uncovered heads. I examined the precision and recall of this class separately to understand the remaining errors.  

### Available resources

This repository contains the training and evaluation code, experiment configurations, recorded results and example predictions. The original datasets and the four experimental checkpoints are not included. A separate trained model is provided for the dashboard demonstration.  

## One crowded intersection

![Labeled traffic scene with motorcycles passing under a pedestrian bridge in Cambodia](docs/helmet-study/labelled.png)

Blue boxes mark motorcycles with their riders. Green marks a helmeted head and orange marks an uncovered head.

| Before fine-tuning | After fine-tuning (v1) |
| :--- | :--- |
| ![Baseline predictions on the same intersection](docs/helmet-study/baseline.png) | ![Predictions after training on 160 Cambodian images](docs/helmet-study/tuned.png) |
| 5 of 41 motorcycles · 0 of 40 helmets | 16 of 41 motorcycles · 6 of 40 helmets |

The two riders just to the right of the black SUV are wearing helmets. My baseline marked both heads in orange. After fine-tuning, it marked both in green. Across the whole frame, it still missed **34 of the 40 helmets**.

<details>
<summary>Detection counts and all four model outputs</summary>

I used the same confidence threshold of 0.25 for all four models in this frame.

<picture>
  <source media="(max-width: 650px)" srcset="docs/helmet-study/intersection-mobile.png">
  <img src="docs/helmet-study/intersection.png" width="100%" alt="Motorcycle matches rose from 5 to 16. Helmet matches rose from 0 to 6.">
</picture>

![Ground truth and the four predictions for this intersection](docs/helmet-study/all-models.jpg)

</details>

## Results

I trained two versions of YOLO11s. The baseline gave all three classes equal weight. In the second version, I gave more weight to the two head classes. I then fine-tuned both models on the same Cambodian images, using equal class weights for both runs.

| Model | mAP50 before | mAP50 after | Gain |
| :--- | ---: | ---: | ---: |
| Baseline | 41.13% | **58.69%** (v1) | +17.56 points |
| Class-weighted | 42.01% | **58.81%** (v2) | +16.80 points |

**Did the model find more riders without helmets?** For the baseline, `NoHelmet` precision rose from 34.76% to 49.65%. When the model flagged an uncovered head, it was more often right. But recall fell slightly, from 35.10% to 34.34%. It still missed about two out of three uncovered heads.

<details>
<summary>Results by class</summary>

| Class | Labeled boxes | AP50, baseline → v1 | AP50, weighted → v2 |
| :--- | ---: | ---: | ---: |
| `BikeWithRider` | 4,336 | 56.25% → 77.62% | 57.98% → 77.47% |
| `Helmet` | 3,436 | 43.80% → 64.93% | 44.04% → 64.20% |
| `NoHelmet` | 1,191 | 23.34% → 33.53% | 24.02% → 34.77% |

| Model | mAP50–95 | `NoHelmet` precision | `NoHelmet` recall |
| :--- | ---: | ---: | ---: |
| Baseline | 27.97% | 34.76% | 35.10% |
| Fine-tuned baseline (v1) | 39.62% | 49.65% | 34.34% |
| Class-weighted | 28.04% | 35.20% | 36.27% |
| Fine-tuned weighted model (v2) | 39.51% | 54.96% | 32.27% |

[Download the detection results](docs/helmet-study/detection.csv)

</details>

## Experiments

| Cambodian images | How I used them |
| :--- | :--- |
| **160** for training | Fine-tuned each model for 40 epochs |
| **40** for validation | Selected the model with the highest mAP50–95 in each run |
| **600** for evaluation | Compared all four models on the same 8,963 labeled objects |

I kept the 600 images out of training and model selection. I had already seen the baseline results when I planned the fine-tuning runs, and some camera locations appeared in more than one split. I still want to see how well these models work at new intersections.

<details>
<summary>Tracking motorcycles in video</summary>

I used ByteTrack to follow motorcycles through a 225-frame clip sampled at 10 FPS. The clip had 43 labeled tracks. With the fine-tuned baseline, the tracker switched IDs 58 times, down from 82.

| Detector | MOTA | IDF1 | ID switches |
| :--- | ---: | ---: | ---: |
| Baseline | 51.62% | 47.20% | 82 |
| v1 | 62.12% | 54.38% | 58 |
| Class-weighted | 53.16% | 49.60% | 73 |
| v2 | 61.56% | 54.59% | 58 |

Four tracks have long gaps in their labels. I’d review those before drawing conclusions from a single clip. I only measured motorcycle tracking here. I didn’t test how often the dashboard matched a head to the right rider.

</details>

## Demo

I built a FastAPI dashboard for images, video and webcam input. In video, it saves a crop for review when it matches an uncovered head to the same motorcycle for five consecutive frames.

<details>
<summary>Run the dashboard locally</summary>

These commands use Python 3.12 and run from the repository root on Linux or macOS.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ultralytics==8.4.115 torch torchvision opencv-python numpy pillow pyyaml lap
python -m pip install fastapi uvicorn jinja2 python-multipart
python dashboard/run_dashboard.py --device auto
```

1. Open [the dashboard](http://127.0.0.1:8000/).
2. Under **Model → Change model**, select `dashboard/weights/best.pt` and click **Load selected weights**.
3. Choose **Still image** and click **Analyze image**, or select **Recorded video** and open **View captures** after processing.

The included model is for the demo. The four models used in the experiments and the training images are separate.

Runs are saved in `artifacts/dashboard/`. Browser playback uses FFmpeg with `libx264`.

</details>

## Code

| Task | Files |
| :--- | :--- |
| Training and data augmentation | [train.py](train.py) · [study_common.py](study_common.py) |
| Fine-tuning | [fine_tune_cambodia.py](fine_tune_cambodia.py) |
| Detection scores and visual comparisons | [test.py](test.py) · [generate_qualitative_figures.py](generate_qualitative_figures.py) |
| Tracking evaluation | [bytetrack_eval.py](bytetrack_eval.py) · [bytetrack_report.py](bytetrack_report.py) |
| Dashboard | [app.py](dashboard/app.py) · [inference.py](dashboard/procedures/inference.py) · [events.py](dashboard/procedures/events.py) · [jobs.py](dashboard/procedures/jobs.py) |

[Dataset layout and experiment commands](docs/helmet-study/experiments.md)

## What I’d try next

At a 960 px input size, about **56% of the labeled heads were less than 16 pixels tall**. I’d compare the same images as full frames and as smaller, overlapping crops. I’m interested in how many more small heads the model could find without adding more false alarms.
