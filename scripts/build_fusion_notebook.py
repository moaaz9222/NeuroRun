"""Generate a self-contained Colab fallback using the exact project training code."""

import json

from neurorun.common import ROOT

source = (ROOT / "src/neurorun/models/fusion.py").read_text(encoding="utf-8")
manifest = json.loads((ROOT / "reports/v2/bnci_download.json").read_text())["files"]
cells = []


def markdown(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})


def code(text):
    cells.append(
        {
            "cell_type": "code",
            "metadata": {},
            "source": text.splitlines(True),
            "execution_count": None,
            "outputs": [],
        }
    )


markdown("""# NeuroWaveFusion — تدريب رباعي من الصفر

نسخة احتياطية لـColab؛ التدريب الأساسي على PC داخل WSL.
اختار Runtime → Change runtime type → GPU، ثم Run all.
لا توجد أوزان جاهزة داخل هذا الـNotebook. الكود مكتفي بذاته.
التطبيع واختيار epochs من T فقط؛ تُقرأ E بعد تجميد جميع النماذج.
التصميم يجمع تقنيات معروفة، ولا يدّعي ابتكارًا بحثيًا غير مسبوق.
""")
code("%pip install -q keras==3.15.1 PyWavelets scipy scikit-learn matplotlib\n")
code("""from pathlib import Path
from google.colab import drive
import tensorflow as tf
assert tf.config.list_physical_devices('GPU'), 'اختار GPU من إعدادات Runtime أولًا'
drive.mount('/content/drive')
SUBJECTS = list(range(1, 10))
VARIANTS = ['fusion', 'temporal', 'wavelet']
EPOCHS = 200
SEED = 42
DATA = Path('/content/neurorun_data')
OUTPUT = Path('/content/drive/MyDrive/NeuroRun/fusion_v2')
DATA.mkdir(exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)
print(tf.__version__, tf.config.list_physical_devices('GPU'))
""")
code(
    "Path('/content/neurorun_fusion.py').write_text(" + repr(source) + ", encoding='utf-8')\n"
    "import sys\nsys.path.insert(0, '/content')\nimport neurorun_fusion as fusion\n"
)
markdown("## تنزيل T فقط — التحقق من SHA256 مقابل الملفات الأصلية المحفوظة عندنا")
code(
    "import urllib.request, hashlib, json\nMANIFEST = "
    + repr(manifest)
    + "\n"
    + """
def download_session(session):
    for subject in SUBJECTS:
        name = f'A{subject:02d}{session}.mat'
        record = next(row for row in MANIFEST if row['filename'] == name)
        path = DATA / name
        if not path.exists():
            temporary = path.with_suffix('.part')
            urllib.request.urlretrieve(record['url'], temporary)
            temporary.replace(path)
        assert fusion.sha256(path) == record['sha256'], f'Hash mismatch: {name}'
        print(name, 'verified')
download_session('T')
"""
)
markdown("## تدريب واختيار على T ثم إعادة تدريب من أوزان عشوائية على كل T")
code("""for subject in SUBJECTS:
    for variant in VARIANTS:
        fusion.train_subject(DATA, OUTPUT, subject, variant, EPOCHS, SEED)
registry = fusion.freeze_registry(OUTPUT, SUBJECTS, VARIANTS)
print('All requested models frozen before E evaluation')
""")
markdown("## تقييم E مرة واحدة — هذه نتائج benchmark سبق الاطلاع عليها لموديلات أخرى")
code("""download_session('E')
report = fusion.evaluate_frozen(DATA, OUTPUT)
for variant, values in report['by_variant'].items():
    print(variant, f"{values['mean_balanced_accuracy']:.2%}",
          values['participants'], 'participants')
""")
markdown("## حفظ وتنزيل الأوزان وسجلات التدريب — بدون الداتا أو مكتبات CUDA")
code("""import zipfile
from google.colab import files
archive = Path('/content/NeuroWaveFusion_trained.zip')
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as target:
    for path in OUTPUT.rglob('*'):
        if path.is_file():
            target.write(path, Path('fusion_v2') / path.relative_to(OUTPUT))
files.download(str(archive))
""")
notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "cells": cells,
    "metadata": {
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
        "colab": {"name": "NeuroWaveFusion_Train_From_Scratch.ipynb"},
    },
}
path = ROOT / "notebooks/NeuroWaveFusion_Train_From_Scratch.ipynb"
path.parent.mkdir(exist_ok=True)
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
for cell in cells:
    if cell["cell_type"] == "code":
        lines = [line for line in cell["source"] if not line.startswith("%")]
        compile("".join(lines), str(path), "exec")
print(f"Self-contained notebook created and code cells compiled: {path}")
