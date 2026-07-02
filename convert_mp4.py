from moviepy import AudioFileClip

try:
    print("Extracting audio from noise4.mp4...")
    audio = AudioFileClip(r"d:\Tata hackathon\noise4.mp4")
    audio.write_audiofile(r"d:\Tata hackathon\noise4.wav")
    print("Conversion successful!")
except Exception as e:
    print(f"Error converting: {e}")
