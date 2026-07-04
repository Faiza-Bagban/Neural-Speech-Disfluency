import whisper


def main():
    print("Loading Whisper model...")
    model = whisper.load_model("base")  # good speed + accuracy

    audio_path = input("Enter audio file path: ")

    print("Transcribing...")
    result = model.transcribe(audio_path)

    print("\nTranscription:\n")
    print(result["text"])


if __name__ == "__main__":
    main()
