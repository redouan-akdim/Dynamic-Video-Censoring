# 🎥 Dynamische Videozensur mittels Deep Learning

## Kurzbeschreibung

Dieses Projekt implementiert eine **automatische Videoanonymisierung**, bei der **Gesichter** und **Kfz-Kennzeichen** in Videos zuverlässig erkannt und unkenntlich gemacht werden.  
Ziel ist es, manuelles und fehleranfälliges Verpixeln durch eine **robuste, reproduzierbare Deep-Learning-Pipeline** zu ersetzen.

Das Projekt wurde **im Rahmen des Moduls „Deep Learning Applications in Computer Vision (DLACV)”** an der FH Aachen durchgeführt.

---

## Motivation

Videos enthalten häufig **personenbezogene Daten**, z. B. Gesichter oder Kennzeichen.  
Manuelle Anonymisierung ist:

- zeitaufwändig
- nicht skalierbar
- fehleranfällig

Eine automatisierte Lösung ist insbesondere relevant für:

- Forschung & Lehre
- Videoanalyse
- datenschutzkonforme Veröffentlichung von Videomaterial

---

## Projektziele

- Automatische Detektion von **Gesichtern** und **Kennzeichen**
- **Frame-basierte Videoverarbeitung**
- Verschiedene **Zensurmethoden** (Mosaik, Gauß, Schwärzen)
- Klare Trennung von **Detektion** und **Zensur**
- Erweiterbarkeit (GPU, neue Filter, neue Modelle)

---

## Systemübersicht & Pipeline

**Verarbeitungsschritte:**

1. Videoeinlesung
2. Frame-Extraktion
3. Gesicht- und Kennzeichenerkennung
4. Anwendung des gewählten Zensurfilters auf ROI
5. Re-Encoding zum Ausgabevideo

---

## Modellarchitektur & Designentscheidungen

### Getrennte Modelle (bewusste Entscheidung)

- **Gesichtsdetektion:** YOLOv8 (feingetunt auf Gesichter)
- **Kennzeichendetektion:** YOLOv11 (feingetunt auf Kennzeichen)

**Begründung:**

- Gemeinsames Training war **ressourcenintensiv**
- Fehlende ausreichend große kombinierte Datensätze
- Bessere Wartbarkeit & gezieltes Fine-Tuning

---

### Hardware-Setup

- Aktuell: **CPU**
- Architektur ist **GPU-fähig** (CUDA)
- Einfache Umstellung durch Anpassung des Device-Parameters

---

## Zensurmethoden

Unterstützte (erweiterbare) Filter:

- Mosaik (Pixelation)
- Gauß Filter
- Schwärzen

Die Filter werden **nach der Detektion** angewandt, wodurch Detektionsqualität und Zensur klar getrennt bleiben.

---

## Demo & Anwendung

### Typischer Workflow

1. Video auswählen
2. Zensurparameter festlegen
3. Video verarbeiten
4. Ergebnisvideo erhalten

### Evaluation

Die Ergebnisse der Evaluation des fingetunten Modells (face + license plate) im Ordner [`evaluation/`](evaluation/) dokumentiert. Der hierfür genutzte Datensatz befindet sich im [`dataset/`](evaluation/dataset) Ordner.

Demonstrationsvideos befinden sich im Ordner.

Weitere Informationen sowie Evaluationsergebnisse der separaten Modelle sind extern verfügbar:  
Das Kennzeichenmodell (License Plate) ist unter  
https://huggingface.co/morsetechlab/yolov11-license-plate-detection  
und das Gesichtsmodell (Face Detection) unter  
https://huggingface.co/arnabdhar/YOLOv8-Face-Detection/tensorboard  
einsehbar.

---

## Setup & Installation

### Conda-Umgebung

Stelle sicher, dass **Conda** installiert ist. Erstelle anschließend die Umgebung direkt aus der Datei `environment.yml`:

```bash
conda create -f environment.yml -y
conda activate video-anonymizer
```

### Webanwendung lokal starten

```bash
streamlit run app.py
```
