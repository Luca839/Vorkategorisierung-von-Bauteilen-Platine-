import os
from ultralytics import YOLO

def main():
    # 1. Pfad zur data.yaml dynamisch erstellen
    # Das verhindert Fehler, egal von wo das Skript gestartet wird
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_yaml_path = os.path.join(current_dir, 'components_data_uncropped', 'data.yaml')

    # Überprüfung, ob die Datei gefunden wird
    if not os.path.exists(data_yaml_path):
        print(f"FEHLER: Datei nicht gefunden unter: {data_yaml_path}")
        return

    print(f"Starte Training mit Konfiguration: {data_yaml_path}")

    # 2. Modell laden
    # 'yolov8n.pt' ist das Nano-Modell (schnell). 
    # Für höhere Genauigkeit bei kleinen Bauteilen können Sie 'yolov8s.pt' oder 'yolov8m.pt' nehmen.
    model = YOLO('yolov8n.pt') 

    # 3. Training starten
    results = model.train(
        data=data_yaml_path,
        epochs=50,       # Anzahl der Durchläufe (bei PCBs evtl. später auf 100 erhöhen)
        imgsz=640,       # Bildgröße. Bei sehr kleinen SMDs evtl. auf 1280 setzen
        batch=16,        # Wie viele Bilder pro Schritt (bei Speicherfehlern reduzieren)
        project='pcb_projekt', # Name des Output-Ordners
        name='yolo_run1',      # Name des spezifischen Trainingslaufs
        device='0' if 0 else 'cpu' # Nutzt GPU 0 falls vorhanden, sonst CPU (Auto-Detect ist Standard)
    )

    print("Training abgeschlossen!")

if __name__ == '__main__':
    # Dieser Schutz (if name == main) ist unter Windows für Multiprocessing zwingend nötig!
    main()