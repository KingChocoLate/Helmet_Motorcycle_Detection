# Helmet detection experiments

[Back to the README](../../README.md) · [Environment setup](../../README.md#demo)

The examples below use `ultralytics==8.4.115` and paths relative to the repository root. The repository includes one demo model. The original data and the four models used for evaluation are separate.

## Data

I kept the Cambodian training and validation images separate from the 600 evaluation images. Each image has a matching label file, for example `train/images/001.jpg` and `train/labels/001.txt`.

Each line contains `class_id cx cy width height` with normalized coordinates. The class IDs are `0 BikeWithRider`, `1 Helmet` and `2 NoHelmet`. During the label check, I converted 31 polygons in 14 files to bounding boxes and kept the original class IDs.

### Fine-tuning

`data/cambodia/adapt.yaml` contains only the training and validation splits. The script checks for 160 training images and 40 validation images.

```yaml
train: train/images
val: val/images
names: [BikeWithRider, Helmet, NoHelmet]
```

### Evaluation

`data/cambodia/eval.yaml` adds the test split.

```yaml
train: train/images
val: val/images
test: test/images
names: [BikeWithRider, Helmet, NoHelmet]
```

The initial training run uses `data/source/data.yaml` with the same three split names and paths to the original dataset.

## Training

Both models start from `yolo11s.pt`. In each epoch, the model sees the original image and two augmented versions. The weighted run gives rarer classes more weight based on the number of labeled objects in the training set.

```bash
python train.py --data data/source/data.yaml --experiment both \
  --weights yolo11s.pt --epochs 100 --seed 42 --output runs/source
```

## Fine-tuning

I used the same settings for both runs, including 40 epochs, a batch size of 16, 960 px inputs and AdamW with a starting learning rate of 0.0001. The first run starts from the baseline and the second starts from the weighted model.

```bash
python fine_tune_cambodia.py \
  --data data/cambodia/adapt.yaml \
  --weights runs/source/baseline_s42/weights/best.pt \
  --source baseline \
  --output runs/v1

python fine_tune_cambodia.py \
  --data data/cambodia/adapt.yaml \
  --weights runs/source/weighted_s42/weights/best.pt \
  --source weighted \
  --output runs/v2
```

The script creates a folder called `baseline_adapted_s42` in both runs. The parent folders `runs/v1` and `runs/v2` keep the outputs separate. Each run needs a fresh output folder.

## Detection results

`test.py` uses validation by default. The command below evaluates all four models on the test split.

```bash
python test.py --data data/cambodia/eval.yaml --split test \
  --weights runs/source/baseline_s42/weights/best.pt \
            runs/v1/baseline_adapted_s42/weights/best.pt \
            runs/source/weighted_s42/weights/best.pt \
            runs/v2/baseline_adapted_s42/weights/best.pt \
  --output runs/cambodia_eval
```

`runs/cambodia_eval/comparison.csv` contains one row per model and class. I averaged the three AP50 scores to get each model’s mAP50.

## Scene comparisons

The comparison script uses the four images named in `SCENES` and their matching labels. The example expects `source_baseline.pt`, `source_weighted.pt`, `adapted_v1.pt` and `adapted_v2.pt` in `models/`.

```bash
python generate_qualitative_figures.py --dataset data/cambodia/test \
  --models-dir models --check-only
```

Without `--check-only`, the script generates the comparison images at a confidence threshold of 0.25.

## Video tracking

I evaluated motorcycle tracks on 225 frames sampled at 10 FPS. Labels run from `frame_000000.txt` to `frame_000224.txt`. The last column in each row identifies the track.

```text
class_id cx cy width height track_id
```

### Frame alignment

```bash
python -m pip install motmetrics==1.4.0 pandas scipy
python bytetrack_eval.py --video data/clip10.mp4 --labels data/track_labels \
  --out runs/track_audit --audit-only
```

### Tracking scores

```bash
python bytetrack_eval.py --video data/clip10.mp4 --labels data/track_labels \
  --model models/adapted_v1.pt --out runs/track_v1
```

The evaluator saves `metrics.json`, `metrics.csv` and `per_frame_counts.csv`. The following command builds a summary from the saved scores, even if the last export step stopped after writing the metrics.

```bash
python bytetrack_report.py --metrics runs/track_v1/metrics.json \
  --evaluator bytetrack_eval.py --out runs/track_v1/summary.md
```
