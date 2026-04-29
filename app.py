import os
import uuid
import tempfile
import torch
import torchaudio
import librosa
import numpy as np
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from PIL import Image
import keras
import cv2
import imageio
import logging

from CNN import Network, device as cnn_device
from RCNN import RCNN

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__, template_folder='templates')
CORS(app)

# Загрузка моделей
logger.info("Загрузка аудио модели...")
audio_model = Network(0.1)
audio_model.load_state_dict(torch.load('audio.pth', map_location=cnn_device, weights_only=False))
audio_model.eval()
logger.info("Аудио модель загружена")

logger.info("Загрузка модели изображений...")
image_model = keras.models.load_model('My_ResNet50V2.keras')
logger.info("Модель изображений загружена")

logger.info("Загрузка видео модели...")
video_model = RCNN(512, 2, 1e-4)
video_model.load_state_dict(torch.load('video.pth', map_location=cnn_device, weights_only=False))
video_model.eval()
logger.info("Видео модель загружена")

# Параметры для аудио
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


def process_audio_to_tensor(audio_path):
    waveform, sr = torchaudio.load(audio_path)
    
    if sr != sample_rate:
        resampler = torchaudio.transforms.Resample(sr, sample_rate)
        waveform = resampler(waveform)
    
    waveform_np = waveform.mean(0).numpy()
    fixed_audio = fix_audio_length(waveform_np, target_length)
    
    audio_spectrogram = librosa.stft(fixed_audio)
    spect = np.abs(audio_spectrogram)
    spect_db = librosa.amplitude_to_db(spect, ref=np.max)
    audio_tensor = torch.Tensor(spect_db).to(cnn_device)
    
    return audio_tensor


def predict_audio(audio_tensor):
    with torch.no_grad():
        output = audio_model.forward(audio_tensor.unsqueeze(0).unsqueeze(0))
        prediction = torch.argmax(output).item()
    return prediction


def process_image(image_path):
    try:
        img = Image.open(image_path).convert('RGB')
        img = img.resize((256, 256))
        
        img_arr = np.array(img, dtype=np.float32) / 255.0
        img_arr = np.expand_dims(img_arr, axis=0)
        
        logger.info(f"Обработка изображения: {image_path}, форма массива: {img_arr.shape}")
        prediction = image_model.predict(img_arr, verbose=0)
        cls = int(np.argmax(prediction))
        logger.info(f"Предсказание: {cls}, вероятности: {prediction}")
        return cls
    except Exception as e:
        logger.error(f"Ошибка при обработке изображения: {e}")
        raise


def extract_audio_from_video(video_path, output_audio_path):
    """Извлекает аудиодорожку из видеофайла"""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    
    command = [
        'ffmpeg', '-i', video_path,
        '-vn', '-acodec', 'pcm_s16le',
        '-ar', str(sample_rate), '-ac', '1',
        '-y', output_audio_path
    ]
    os.system(' '.join(command))
    return output_audio_path


def process_video_to_tensor(video_path, frame_size=(227, 227), max_frames=5):
    reader = imageio.get_reader(video_path)
    
    frames = []
    for frame in reader:
        frame_rgb = frame
        frame_resize = cv2.resize(frame_rgb, frame_size)
        frames.append(frame_resize / 255.0)
        
        if len(frames) >= max_frames:
            break
    
    reader.close()
    
    while len(frames) < max_frames:
        frames.append(frames[-1])
    
    video_tensor = torch.FloatTensor(np.array(frames)).permute(0, 3, 1, 2)
    
    return video_tensor.to(cnn_device)


def predict_video(video_tensor):
    with torch.no_grad():
        prediction = video_model.forward(video_tensor)
        video_class = np.argmax(prediction.cpu().detach().numpy())
    return video_class


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    temp_dir = None
    temp_path = None
    
    try:
        if 'file' not in request.files:
            logger.error("Файл не найден в запросе")
            return jsonify({'error': 'Файл не найден'}), 400
        
        file = request.files['file']
        file_type = request.form.get('file_type', 'auto')
        
        if file.filename == '':
            logger.error("Файл не выбран")
            return jsonify({'error': 'Файл не выбран'}), 400
        
        # Определение типа файла
        ext = os.path.splitext(file.filename)[1].lower()
        
        if file_type == 'auto':
            if ext in ['.mp4', '.avi', '.mov', '.mkv', '.webm']:
                file_type = 'video'
            elif ext in ['.mp3', '.wav', '.ogg', '.flac', '.m4a']:
                file_type = 'audio'
            elif ext in ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp']:
                file_type = 'image'
            else:
                logger.error(f"Неподдерживаемый формат файла: {ext}")
                return jsonify({'error': 'Неподдерживаемый формат файла'}), 400
        
        logger.info(f"Получен файл: {file.filename}, тип: {file_type}, расширение: {ext}")
        
        # Создаем временную директорию
        temp_dir = tempfile.mkdtemp()
        temp_path = os.path.join(temp_dir, f"{uuid.uuid4()}{ext}")
        
        file.save(temp_path)
        logger.info(f"Файл сохранён: {temp_path}")
        
        result = {
            'file_name': file.filename,
            'file_type': file_type,
            'analysis': {}
        }
        
        if file_type == 'audio':
            audio_tensor = process_audio_to_tensor(temp_path)
            prediction = predict_audio(audio_tensor)
            classes = ['✅ Это реальная запись', '❌ Это аудиодипфейк']
            result['analysis']['audio'] = {
                'result': classes[prediction],
                'is_fake': bool(prediction == 1)
            }

        elif file_type == 'image':
            prediction = process_image(temp_path)
            classes = ['✅ Это реальное изображение', '❌ Это дипфейк']
            result['analysis']['image'] = {
                'result': classes[prediction],
                'is_fake': bool(prediction == 1)
            }

        elif file_type == 'video':
            # Анализ видео
            video_tensor = process_video_to_tensor(temp_path)
            video_prediction = predict_video(video_tensor)
            video_classes = ['✅ Это реальное видео', '❌ Это видео фейк']

            result['analysis']['video'] = {
                'result': video_classes[video_prediction],
                'is_fake': bool(video_prediction == 1)
            }

            # Попытка извлечь аудио и проанализировать его
            try:
                audio_path = os.path.join(temp_dir, f"{uuid.uuid4()}.wav")
                extract_audio_from_video(temp_path, audio_path)

                if os.path.exists(audio_path) and os.path.getsize(audio_path) > 0:
                    audio_tensor = process_audio_to_tensor(audio_path)
                    audio_prediction = predict_audio(audio_tensor)
                    audio_classes = ['✅ Аудиодорожка реальная', '❌ Аудиодорожка - дипфейк']

                    result['analysis']['audio_from_video'] = {
                        'result': audio_classes[audio_prediction],
                        'is_fake': bool(audio_prediction == 1) if audio_prediction is not None else None
                    }

                    # Общий вывод по двойному анализу
                    video_is_fake = bool(video_prediction == 1)
                    audio_is_fake = bool(audio_prediction == 1) if audio_prediction is not None else False

                    if video_is_fake and audio_is_fake:
                        result['analysis']['combined'] = {
                            'result': '❌ Видео и аудио - оба являются дипфейком',
                            'video_fake': True,
                            'audio_fake': True
                        }
                    elif video_is_fake:
                        result['analysis']['combined'] = {
                            'result': '⚠️ Видео изменено, аудио реальное',
                            'video_fake': True,
                            'audio_fake': False
                        }
                    elif audio_is_fake:
                        result['analysis']['combined'] = {
                            'result': '⚠️ Видео реальное, аудио изменено',
                            'video_fake': False,
                            'audio_fake': True
                        }
                    else:
                        result['analysis']['combined'] = {
                            'result': '✅ Видео и аудио - оба реальные',
                            'video_fake': False,
                            'audio_fake': False
                        }
                else:
                    result['analysis']['audio_from_video'] = {
                        'result': '⚠️ Не удалось извлечь аудиодорожку',
                        'is_fake': None
                    }

            except Exception as e:
                logger.error(f"Ошибка при извлечении аудио: {e}")
                result['analysis']['audio_from_video'] = {
                    'result': f'⚠️ Ошибка при анализе аудио: {str(e)}',
                    'is_fake': None
                }
        
        # Очистка временных файлов
        cleanup_temp(temp_dir, temp_path)
        
        logger.info(f"Результат: {result}")
        return jsonify(result)
    
    except Exception as e:
        logger.error(f"Критическая ошибка: {e}", exc_info=True)
        # Очистка в случае ошибки
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except:
                pass
        if temp_dir and os.path.exists(temp_dir):
            try:
                cleanup_temp(temp_dir, None)
            except:
                pass
        
        return jsonify({'error': f'Ошибка при обработке: {str(e)}'}), 500


def cleanup_temp(temp_dir, temp_path):
    """Очистка временных файлов"""
    try:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        if os.path.exists(temp_dir):
            for f in os.listdir(temp_dir):
                os.remove(os.path.join(temp_dir, f))
            os.rmdir(temp_dir)
    except Exception as e:
        logger.error(f"Ошибка при очистке временных файлов: {e}")


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
