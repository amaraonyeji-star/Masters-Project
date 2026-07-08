import os
import shutil

# Mapping from RAVDESS emotion codes to our target emotion folder names
RAVDESS_EMOTIONS = {
    "01": "Neutral",
    "02": "Neutral",      # Mapping "calm" to "Neutral" to fit our 8 classes
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Afraid",       # Mapping "fearful" to "Afraid"
    "07": "Neutral",      # Mapping "disgust" to "Neutral" (or skip if not needed)
    "08": "Surprised"
}

def organize_ravdess(src_dir, target_audio_dir):
    """
    Scans a directory containing RAVDESS Actor_xx folders, decodes the emotion
    from the filenames, and copies the files into organized emotion directories.
    """
    print(f"Scanning RAVDESS directory: {src_dir}...")
    if not os.path.exists(src_dir):
        print(f"Error: Source directory {src_dir} does not exist.")
        return

    os.makedirs(target_audio_dir, exist_ok=True)
    for emotion_name in set(RAVDESS_EMOTIONS.values()):
        os.makedirs(os.path.join(target_audio_dir, emotion_name), exist_ok=True)

    copied_count = 0
    # Walk through the actor folders
    for root, dirs, files in os.walk(src_dir):
        for file in files:
            if file.endswith(".wav"):
                parts = file.split("-")
                # RAVDESS filenames follow: modality-vocalChannel-emotion-intensity-statement-repetition-actor.wav
                if len(parts) >= 3:
                    emotion_code = parts[2]
                    emotion_folder = RAVDESS_EMOTIONS.get(emotion_code)
                    
                    if emotion_folder:
                        src_file_path = os.path.join(root, file)
                        dest_file_path = os.path.join(target_audio_dir, emotion_folder, file)
                        
                        shutil.copy2(src_file_path, dest_file_path)
                        copied_count += 1

    print(f"Successfully organized {copied_count} RAVDESS files into {target_audio_dir}!")

if __name__ == "__main__":
    # Resolve paths relative to this script directory to ensure correctness
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Try looking for ravdess_extracted inside masters2/
    source_extracted_dir = os.path.join(script_dir, "../ravdess_extracted")
    if not os.path.exists(source_extracted_dir):
        # Fallback to local Code/ravdess_extracted folder
        source_extracted_dir = os.path.join(script_dir, "ravdess_extracted")
        
    destination_audio_dir = os.path.join(script_dir, "../audio")
    
    organize_ravdess(source_extracted_dir, destination_audio_dir)
