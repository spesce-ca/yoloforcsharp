from ultralytics import YOLO

# 1. Carica il tuo modello YOLO addestrato
model = YOLO('models/yolo26s.onnx')

# 2. Imposta il percorso del video da testare
source = 'videos/HouseInsideShort.mp4'

# 3. Esegui la predizione (inferenza)
# 'show=True' aprirà una finestra per mostrarti il video elaborato in tempo reale
# 'save=True' salverà una copia del video con i bounding box disegnati sopra
results = model.predict(source=source, stream=True, show=True, save=False)

# Con stream=True, devi iterare sui risultati per far partire l'elaborazione
for r in results:
    pass  # Ultralytics gestisce automaticamente il 'show' ad ogni ciclo

print("Test sul video completato!")