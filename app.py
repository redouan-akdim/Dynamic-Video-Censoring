# app.py
import os
import tempfile
from pathlib import Path

import streamlit as st

from video_processor import VideoProcessor
from detectors.face_detector import FaceDetector
from detectors.plate_detector import PlateDetector


# Load models just once
@st.cache_resource
def load_detectors():
    # Hier später echte Modelle/Paths angeben
    face_detector = FaceDetector("models/face_model.pt", device="cpu")
    plate_detector = PlateDetector("models/license-plate-finetune-v1x.pt", device="cpu")
    return face_detector, plate_detector


def main():
    st.set_page_config(page_title="Video Anonymizer", page_icon=":material/comedy_mask:")
    st.title("🔒 Dynamic Video Censoring")
    st.write("Gesichter und Kennzeichen in Videos automatisch unkenntlich machen.")

    # Optionen
    blur_faces = st.checkbox("Gesichter anonymisieren", value=True)
    blur_plates = st.checkbox("Kennzeichen anonymisieren", value=True)

    st.markdown("---")

    # Video Upload
    uploaded_file = st.file_uploader(
        "Wähle ein Video aus",
        type=["mp4", "avi", "mov", "mkv"],
    )

    if uploaded_file is not None:
        st.video(uploaded_file)

    # Start-Button
    if st.button("Video anonymisieren", disabled=uploaded_file is None):
        if uploaded_file is None:
            st.warning("Bitte zuerst ein Video hochladen.")
            return

        # Temporäre Dateien
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            input_path = tmpdir / "input_video"
            output_path = tmpdir / "output_anonymized.mp4"

            # Hochgeladenes Video speichern
            with open(input_path, "wb") as f:
                f.write(uploaded_file.read())

            st.info("Lade Modelle...")
            face_detector, plate_detector = load_detectors()

            processor = VideoProcessor(
                face_detector=face_detector,
                plate_detector=plate_detector,
            )

            progress_bar = st.progress(0)
            status_text = st.empty()

            def progress_callback(current, total):
                if total > 0:
                    percent = int(current / total * 100)
                    progress_bar.progress(min(percent, 100))
                    status_text.text(f"Verarbeite Frame {current}/{total} ({percent} %)")

            st.info("Video wird verarbeitet. Bitte Fenster geöffnet lassen.")
            try:
                processor.process(
                    str(input_path),
                    str(output_path),
                    blur_faces=blur_faces,
                    blur_plates=blur_plates,
                    progress_callback=progress_callback,
                )
            except Exception as e:
                st.error(f"Fehler bei der Verarbeitung: {e}")
                return

            status_text.text("Fertig!")
            progress_bar.progress(100)

            # Ausgabe zum Download anbieten
            with open(output_path, "rb") as f:
                st.download_button(
                    label="Anonymisiertes Video herunterladen",
                    data=f,
                    file_name="anonymized_video.mp4",
                    mime="video/mp4",
                )


if __name__ == "__main__":
    main()
