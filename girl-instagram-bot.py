# insta_dance_bot.py

from dotenv import load_dotenv
import os, random, openai, torch
from moviepy.editor import ImageClip, concatenate_videoclips, AudioFileClip
from diffusers import StableDiffusionPipeline
from instabot import Bot
from apscheduler.schedulers.blocking import BlockingScheduler

# === Step 1: Load Environment Variables ===
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
INSTAGRAM_USERNAME = os.getenv("INSTAGRAM_USERNAME")
INSTAGRAM_PASSWORD = os.getenv("INSTAGRAM_PASSWORD")
openai.api_key = OPENAI_API_KEY

# === Step 2: Setup Constants ===
REEL_OUTPUT = "reel_today.mp4"
MUSIC_FOLDER = "./music"
IMAGE_FOLDER = "./images"
NUM_IMAGES = 5

os.makedirs(MUSIC_FOLDER, exist_ok=True)
os.makedirs(IMAGE_FOLDER, exist_ok=True)

# === Step 3: Load Stable Diffusion Model ===
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16
).to("cuda")

# === Step 4: Dance Prompts for AI Image Generation ===
prompts = [
    "beautiful Indian girl dancing in red silk saree, cinematic lighting",
    "graceful classical dancer smiling, low angle, traditional temple",
    "young girl in blue lehenga spinning, fusion dance, dramatic light",
    "elegant pose, expressive hands and eyes, bharatanatyam style",
    "classical dancer with joyful smile, hair moving in rhythm"
]

def generate_images():
    paths = []
    for i in range(NUM_IMAGES):
        prompt = random.choice(prompts)
        image = pipe(prompt, guidance_scale=7.5).images[0]
        path = f"{IMAGE_FOLDER}/img_{i}.png"
        image.save(path)
        paths.append(path)
    return paths

# === Step 5: Pick Random Music Track ===
def pick_random_music():
    tracks = os.listdir(MUSIC_FOLDER)
    return os.path.join(MUSIC_FOLDER, random.choice(tracks))

# === Step 6: Create Reel from Images and Music ===
def make_reel(images, music_path):
    clips = [ImageClip(img).set_duration(2) for img in images]
    video = concatenate_videoclips(clips, method="compose")
    audio = AudioFileClip(music_path).set_duration(video.duration)
    final = video.set_audio(audio)
    final.write_videofile(REEL_OUTPUT, fps=24)

# === Step 7: Generate Captions Using OpenAI GPT ===
def generate_caption():
    response = openai.ChatCompletion.create(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": "Write a short, stylish Instagram caption for a cinematic classical Indian dance reel with 4 trending hashtags."
        }]
    )
    return response.choices[0].message.content.strip()

# === Step 8: Post to Instagram ===
def post_to_instagram(video_path, caption):
    bot = Bot()
    bot.login(username=INSTAGRAM_USERNAME, password=INSTAGRAM_PASSWORD)
    bot.upload_video(video_path, caption=caption)

# === Step 9: Main Bot Runner ===
def run_bot():
    print("🧨 Generating images...")
    images = generate_images()
    print("🎼 Picking music...")
    music = pick_random_music()
    print("🎬 Making reel...")
    make_reel(images, music)
    print("✍️ Generating caption...")
    caption = generate_caption()
    print("📲 Posting to Instagram...")
    post_to_instagram(REEL_OUTPUT, caption)
    print("✅ DONE!")

# === Step 10: Optional Daily Scheduler ===
sched = BlockingScheduler()
@sched.scheduled_job('cron', hour=9)
def daily_post():
    run_bot()

if __name__ == "__main__":
    run_bot()  # Run once now
    # sched.start()  # Uncomment to schedule daily
