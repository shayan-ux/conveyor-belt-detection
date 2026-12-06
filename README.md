# Coal conveyor foreign object detection

This project evaluates YOLO detectors for oversized coal and foreign objects on an industrial coal conveyor. The selected model, **M3**, uses YOLO11m with camera-adaptive mask-guided training augmentation and an evaluation image size of 960 pixels.

## Reported M3 results

| Evaluation set | Images | Overall mAP50 | Foreign-object AP50 | Foreign-object precision | Foreign-object recall |
|---|---:|---:|---:|---:|---:|
| Original industrial test split | 147 | 78.92% | 66.34% | 96.57% | 66.67% |
| Supplementary synthetic challenge | 6 | — | 85.23% | 95.65% | 83.33% |

The industrial test split is the primary benchmark. It contains three annotated foreign objects. The synthetic challenge evaluates only the foreign-object class and contains one annotated object per image. All six synthetic images had visually similar nearest matches in the training split, so the challenge is a small, supplementary stress test with limited independence. See the [dataset notes](dataset/README.md), [challenge manifest](dataset/challenge_manifest.csv), and [reported metrics CSV](results/m3_960.csv).

AP50 measures average precision at a matching IoU of 0.50. Overall mAP50 averages AP50 over the evaluated classes. The reported precision and recall are Ultralytics summary values.

## Re-run the evaluations

Use Python 3.13 and install the recorded Ultralytics version. The synthetic run log records Python 3.13.16, PyTorch 2.14.1+cu130 and a Tesla T4. Match that stack where available for closer replication.

```sh
python -m pip install -r requirements.txt
python src/evaluate.py --weights weights/best.pt --data dataset/local/real/data.yaml --set real --device 0
python src/evaluate.py --weights weights/best.pt --data dataset/local/challenge/data.yaml --set challenge --device 0
```

Use `--device cpu` on a CPU-only machine. Each command prints metrics as JSON and writes Ultralytics outputs under the ignored `runs/` directory. Copy the appropriate YAML template from [configs](configs/) into each local dataset root as `data.yaml`, then replace its root placeholder with the absolute path to that dataset. The challenge YAML points all three required split keys at the same six images for compatibility. Use it exclusively for challenge evaluation.

## Artifacts needed for full reproduction

The current release contains evaluation code, configuration templates, reported results and provenance metadata. To rerun both evaluations, supply the original M3 `best.pt` checkpoint, the authorized V5 industrial images and labels, and the six synthetic images with their final paired labels. See the dataset notes for the expected layouts. Exact training reproduction additionally needs the original Colab notebook or training and augmentation scripts, the resolved M3 training configuration and initialization, and dataset/checkpoint checksums. Original run logs, predictions and figures are also absent.

Keep industrial data, credentials, checkpoints and unreviewed output artifacts local.
