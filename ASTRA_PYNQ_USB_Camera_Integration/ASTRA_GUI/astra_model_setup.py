"""ASTRA pretrained ASL model repair. Run on Windows laptop, not PYNQ-Z1.

Reuses an existing trusted checkpoint where possible; otherwise downloads
weights directly from the original author via Hugging Face. No training.
"""
from __future__ import annotations
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

APP = Path(__file__).resolve().parent
MODEL = 'asl_unified_letters_yolo11n_mp_best.pt'
TARGET = APP / MODEL
REPO = 'ajdanoff/asl-unified-letters-yolo11n-mp'
MINIMUM_SIZE = 3_000_000


def is_valid_weight_file(path):
    try:
        return path.is_file() and path.stat().st_size > MINIMUM_SIZE and zipfile.is_zipfile(path)
    except OSError:
        return False


def pip_install(*args):
    command = [sys.executable, '-m', 'pip', 'install', *args]
    print('Installing missing Python dependency:', ' '.join(args), flush=True)
    subprocess.check_call(command)


def check_dependencies():
    needed = [('customtkinter', 'requirements.txt'),
              ('cv2', 'requirements.txt'),
              ('mediapipe', 'requirements.txt'),
              ('PIL', 'requirements.txt'),
              ('numpy', 'requirements.txt')]
    if any(importlib.util.find_spec(module) is None for module, _ in needed):
        pip_install('-r', str(APP/'requirements.txt'))
    ml_need = ('ultralytics', 'huggingface_hub')
    if any(importlib.util.find_spec(name) is None for name in ml_need):
        pip_install('-r', str(APP/'requirements_asl_model.txt'))


def copy_old_model():
    downloads = Path.home()/'Downloads'
    paths = [
        downloads/'ASTRA_Pretrained_ASL_NoTraining_Kit'/'ASTRA_Pretrained_YOLO_Test'/MODEL,
        downloads/'ASTRA_Pretrained_YOLO_Test'/MODEL,
        downloads/'ASTRA_GUI_ExternalCamera_StableLetters'/'ASTRA_GUI'/MODEL,
        downloads/'ASTRA_GUI_Camera_Stable_V3'/MODEL,
        downloads/MODEL,
    ]
    for candidate in paths:
        if is_valid_weight_file(candidate):
            print('Found previously downloaded ASL weights:',candidate,flush=True)
            shutil.copy2(candidate,TARGET)
            return True
    # Check limited directories commonly used for ASTRA GUI builds.
    for parent in downloads.glob('ASTRA*'):
        if not parent.is_dir() or parent == APP.parent:
            continue
        for candidate in [parent/MODEL, parent/'ASTRA_GUI'/MODEL, parent/'ASTRA_Pretrained_YOLO_Test'/MODEL]:
            if is_valid_weight_file(candidate):
                print('Reusing existing ASL weights:',candidate,flush=True)
                shutil.copy2(candidate,TARGET)
                return True
    return False


def main():
    print('==== ASTRA MODEL SETUP ====',flush=True)
    print('GUI folder:',APP,flush=True)
    if is_valid_weight_file(TARGET):
        print('Existing checkpoint verified:',TARGET.name,flush=True)
    elif copy_old_model():
        print('Copied checkpoint into correct GUI folder.',flush=True)
    else:
        check_dependencies()
        from huggingface_hub import hf_hub_download
        print('Downloading pretrained model from its author (about 5.5 MB)...',flush=True)
        try:
            path=hf_hub_download(repo_id=REPO, filename=MODEL, local_dir=str(APP))
        except Exception as exc:
            print('Automatic download failed:',exc,flush=True)
            print('You can manually download this original model to the ASTRA_GUI folder:',flush=True)
            print('https://huggingface.co/'+REPO+'/resolve/main/'+MODEL+'?download=true',flush=True)
            raise
        if Path(path).resolve() != TARGET.resolve():
            shutil.copy2(path,TARGET)
    if not is_valid_weight_file(TARGET):
        raise RuntimeError('Downloaded weights are missing, too small or not a valid checkpoint.')
    # Check required Python components; cannot verify model accuracy until run on webcam.
    check_dependencies()
    print('SUCCESS: '+MODEL+' ('+str(round(TARGET.stat().st_size/1_000_000,2))+' MB)',flush=True)
    print('Starting ASTRA. Choose PYNQ USB camera, IP 192.168.137.99, port 5002.',flush=True)

if __name__=='__main__':
    try: main()
    except Exception as exc:
        print('\nASTRA SETUP FAILED:',exc,flush=True)
        sys.exit(1)
