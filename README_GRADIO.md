# Gradio interface

This project now includes a Gradio app for interactive inference with the saved checkpoint weights.

## Run locally

```powershell
python -m pip install -r requirements-gradio.txt
python gradio_app.py
```

If `python` is not on PATH in this Codex workspace, use:

```powershell
C:\Users\ADMIN\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m pip install -r requirements-gradio.txt
C:\Users\ADMIN\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe gradio_app.py
```

The app loads:

- `checkpoints-20260509T050929Z-3-001/checkpoints/densenet_best.pt`
- `checkpoints-20260509T050929Z-3-001/checkpoints/efficientnet_best.pt`
- `checkpoints-20260509T050929Z-3-001/checkpoints/resnet_best.pt`

The default interface uses a soft-vote ensemble of DenseNet121 and EfficientNet-B0, matching the ensemble direction explored in the notebook. You can also select any single checkpoint model.
