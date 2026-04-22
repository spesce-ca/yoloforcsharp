import os
import shutil

from ultralytics import YOLO

# Download pt models from the official ultralyitcs repository
# (eg for classification) https://docs.ultralytics.com/it/tasks/classify/#export
baseDir = 'cls'
models_dir = 'models'

# assicurati che la cartella models/ esista
os.makedirs(models_dir, exist_ok=True)

# per ogni file .pt nella cartella 'rec', esegui l'esportazione e sposta in models/
for filename in os.listdir(baseDir):
    if filename.endswith('.pt'):
        model_path = os.path.join(baseDir, filename)
        print(f"Esportando {model_path}...")
        model = YOLO(model_path)
        percorso_esportazione = model.export(
            format='onnx',
            imgsz=640,
            half=False,
            simplify=True,
            opset=13,
            dynamic=False
        )

        # model.export può ritornare una stringa o una lista; normalizziamo
        exported_paths = []
        if isinstance(percorso_esportazione, (list, tuple)):
            exported_paths = list(percorso_esportazione)
        elif isinstance(percorso_esportazione, str):
            exported_paths = [percorso_esportazione]

        for src in exported_paths:
            if not src:
                continue
            src = os.path.abspath(src)
            dest = os.path.join(os.path.abspath(models_dir), os.path.basename(src))
            # se il file non è già nella cartella models/, spostalo
            try:
                if os.path.abspath(os.path.dirname(src)) != os.path.abspath(models_dir):
                    shutil.move(src, dest)
                    print(f"Modello esportato e spostato in: {dest}")
                else:
                    print(f"Modello esportato in: {src} (già in models/)")
            except Exception as e:
                print(f"Impossibile spostare {src} in {dest}: {e}")
