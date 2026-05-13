# Streamlit interface

This project includes a Streamlit app for the final interactive model demo.

## Run locally

```powershell
cd C:\Users\ADMIN\Downloads\data3888gradiowork
C:\Users\ADMIN\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m pip install -r requirements-streamlit.txt
C:\Users\ADMIN\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m streamlit run streamlit_app.py
```

Then open the local URL printed by Streamlit, usually:

```text
http://localhost:8501
```

The default mode uses the project final approach: a DenseNet121 + EfficientNet-B0 soft-vote ensemble.
