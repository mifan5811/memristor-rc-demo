# Environment Snapshot

Date: 2026-06-15

## Confirmed

- Workspace: `C:\codexpro\USTC\ZhongguangXv`
- VS Code CLI: `C:\Users\86185\AppData\Local\Programs\Microsoft VS Code\bin\code.cmd`
- VS Code version: 1.124.2
- Anaconda root from `C:\Users\86185\.conda\environments.txt`: `C:\Anaconda`
- Conda environment list:
  - `base`: `C:\Anaconda`
- Conda config:
  - channels: `defaults`
- Anaconda Python:
  - executable: `C:\Anaconda\python.exe`
  - version: Python 3.13.5 packaged by Anaconda

## Important Package Versions

| Package | Version |
| --- | --- |
| numpy | 2.1.3 |
| pandas | 2.2.3 |
| scikit-learn | 1.6.1 |
| scipy | 1.15.3 |
| matplotlib | 3.10.0 |
| seaborn | 0.13.2 |
| streamlit | 1.45.1 |
| pip | 25.1 |

Available but not fully version-listed here: jupyter, notebook, ipykernel, plotly, statsmodels, scikit-image, imbalanced-learn, shap.

Not found in Anaconda during quick import check:

- torch
- tensorflow

## VS Code Extensions Observed

- `ms-python.python`
- `ms-python.vscode-pylance`
- `ms-python.debugpy`
- `ms-python.vscode-python-envs`
- `ms-toolsai.jupyter`
- `ms-toolsai.jupyter-keymap`
- `ms-toolsai.jupyter-renderers`
- `ms-toolsai.vscode-jupyter-cell-tags`
- `ms-toolsai.vscode-jupyter-slideshow`
- `ms-vscode.cpptools`
- `ms-ceintl.vscode-language-pack-zh-hans`

## Environment Notes

- Current shell PATH exposed Python 3.11 and VS Code, but not conda.
- `py -0p` reported no installed Pythons, so it is not reliable on this machine.
- Direct execution of `C:\Users\86185\AppData\Local\Programs\Python\Python311\python.exe` was denied in the sandbox.
- `C:\Anaconda\Scripts\pip.exe` was denied, but `C:\Anaconda\python.exe -m pip` worked.
- Anaconda can write new files in the workspace. Existing CSV overwrite and `os.replace` may hit `PermissionError`; timestamped report files are safer.
