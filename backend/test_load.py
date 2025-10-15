# test_load.py
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import LSTM, Bidirectional
from tensorflow.keras.saving import register_keras_serializable
import pickle

# Register LSTM with the original class name
@register_keras_serializable(package='Custom', name='LSTM')
class MyLSTM(LSTM):
    pass

try:
    image_model = load_model('model/resnet50_classifier.h5')
    print('✅ Image model loaded')

    nlp_model = load_model('model/aih_nlp.h5')
    print('✅ NLP model loaded')

    with open('model/label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
    print('✅ Label encoder loaded')

except Exception as e:
    print("❌ Error:", e)
