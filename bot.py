import telebot
import torch
import torchaudio
import librosa
import os
from CNN import Network, device
import numpy as np
import uuid
from PIL import Image
import keras
from RCNN import RCNN
import imageio
import cv2

TOKEN = '8172601004:AAH9IEMkWTBmUYYg7rQCJu2rKEbPGl1tDAc'
bot = telebot.TeleBot(token=TOKEN)

audio_model = Network(0.1)
audio_model.load_state_dict(torch.load('audio.pth'))

target_duration_sec = 3 
sample_rate = 16000      
target_length = target_duration_sec * sample_rate

def fix_audio_length(audio, target_length):
    length = len(audio)
    if length < target_length:
        padding = target_length - length
        audio = np.pad(audio, (0, padding), mode='constant')
        return audio
    else:
        return audio[:target_length]

def voice_to_spectrogram_torchaudio(bot: telebot.TeleBot, message):
    try:
        file_info = bot.get_file(message.voice.file_id)
        ogg_data = bot.download_file(file_info.file_path)
        
        unique_id = str(uuid.uuid4())[:8]
        ogg_path = f"temp_voice_{unique_id}.ogg"
        
        with open(ogg_path, 'wb') as f:
            f.write(ogg_data)
        
        waveform, sr = torchaudio.load(ogg_path)
        
        if sr != sample_rate:
            resampler = torchaudio.transforms.Resample(sr, sample_rate)
            waveform = resampler(waveform)
        
        waveform_np = waveform.mean(0).numpy()  
        fixed_audio = fix_audio_length(waveform_np, target_length)
        
        audio_spectrogram = librosa.stft(fixed_audio)
        spect = np.abs(audio_spectrogram)
        spect_db = librosa.amplitude_to_db(spect, ref=np.max)
        audio_tensor = torch.Tensor(spect_db).to(device)
        
        os.remove(ogg_path)
        
        return audio_tensor
        
    except Exception as e:
        if 'ogg_path' in locals() and os.path.exists(ogg_path):
            os.remove(ogg_path)
        raise Exception(f"Ошибка: {str(e)}")

def predict(audio_tensor):
    prediction = audio_model.predict(audio_tensor)
    return prediction

@bot.message_handler(commands=['start'])
def start_func(message):
    bot.send_message(chat_id=message.chat.id, 
                     text='🤖 Бот для определения дипфейков готов!\nВы можете проверить видео/мзображение/аудио.')
    bot.send_message(chat_id=message.chat.id,
                     text='Чтобы проверить изображение просто отпрвьте его.\nЧтобы проверить аудио отправьте голосовое или MP3/WAV\nЧтобы проверить видео отправьте его в формате mp4')
    

@bot.message_handler(content_types=['voice'])
def voice_message(message):
    try:
        print("🔄 Обрабатываем голосовое...")
        audio_tensor = voice_to_spectrogram_torchaudio(bot, message)
        prediction = np.argmax(predict(audio_tensor))
        classes = ['✅ Это реальная запись', '❌ Это аудиодипфейк']
        
        bot.reply_to(message, text=f'{classes[prediction]}')
        print(f"Готово: {classes[prediction]}")
        
    except Exception as e:
        bot.reply_to(message, text=f'❌ Ошибка: {str(e)}')
        print(f"Ошибка: {e}")


image_model = keras.models.load_model('My_ResNet50V2.keras')
@bot.message_handler(content_types=['photo'])
def prediction(message):
    temp_path = None
    try:
        file_id = message.photo[-1].file_id
        file_info = bot.get_file(file_id)
        download_file = bot.download_file(file_info.file_path)
        
        temp_image_path = f'temp_{file_id}.jpg'
        with open(temp_image_path, 'wb') as f:
            f.write(download_file)
        
        bot.reply_to(message, text=f'{processing_image(temp_image_path,image_model)}')
        os.remove(temp_image_path)
    except Exception as e:
        bot.reply_to(message, text=f'❌ Ошибка: {str(e)}')
        print(f"Ошибка: {e}")


def processing_image(image_path, model):
    img = Image.open(image_path)
    img = img.resize((256,256))
    
    img_arr = np.array(img)/255.0  
    img_arr = np.expand_dims(img_arr, axis=0)
    
    prediction = model.predict(img_arr)
    cls = np.argmax(prediction)
    classes = ['✅ Это реальное изображение', '❌ Это дипфейк']
    return classes[cls]





video_model = RCNN(512,2,1e-4)
video_model.load_state_dict(torch.load('video.pth'))

def process_video_to_tensor(bot: telebot.TeleBot, message, frame_size=(227, 227), max_frames=5):
    if not message.video:
        raise ValueError("Сообщение должно содержать видео")
    
    file_info = bot.get_file(message.video.file_id)
    downloaded_file = bot.download_file(file_info.file_path)
    
    unique_id = str(uuid.uuid4())[:8]
    video_path = f"temp_video_{unique_id}.mp4"
    
    with open(video_path, 'wb') as f:
        f.write(downloaded_file)
    
    try:
        reader = imageio.get_reader(video_path)
        
        frames = []
        for frame in reader:
            frame_rgb = frame  # Уже RGB
            frame_resize = cv2.resize(frame_rgb, frame_size)
            frames.append(frame_resize / 255.0)
            
            if len(frames) >= max_frames:
                break
        
        reader.close()
        
        while len(frames) < max_frames:
            frames.append(frames[-1])
        
        video_tensor = torch.FloatTensor(np.array(frames)).permute(0, 3, 1, 2)
        
        return video_tensor.to(device)
        
    finally:
        if os.path.exists(video_path):
            os.remove(video_path)

@bot.message_handler(content_types=['video'])
def predict_video(message):
    video_tensor = process_video_to_tensor(bot,message)
    prediction = video_model.forward(video_tensor)
    video_class = np.argmax(prediction.cpu().detach().numpy())
    classes = ['✅ Это реальное видео', '❌ Это видео фейк']
    bot.reply_to(message, text=f'{classes[video_class]}')


bot.polling(non_stop=True)
