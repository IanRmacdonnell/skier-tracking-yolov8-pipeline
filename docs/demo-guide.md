# Skier tracking demo guide

Only demonstrate footage you own or have permission to share. The repository intentionally excludes private internship footage, trained weights, and generated runs.

## 60–90 second recording

1. Show a short licensed input clip and the corresponding tracked output.
2. Pause on a weak frame and explain detection confidence, IoU, and identity drift.
3. Open the frame diagnostics and tracking summary.
4. Show how weak moments enter the human review queue.
5. Close the loop by explaining how reviewed frames improve the next dataset version.

## Five-minute live interview demo

- Run the synthetic evaluator and explain precision, recall, F1, and matched IoU.
- Walk through deterministic dataset partitions and provenance requirements.
- Explain why model output becomes structured tables rather than ending as an annotated video.
- State the portfolio boundary clearly: the public repository contains no YULLR footage, models, code, or data.

## Safe modification exercise

Practice adding a CLI threshold for review-queue priority and covering it with a unit test.
