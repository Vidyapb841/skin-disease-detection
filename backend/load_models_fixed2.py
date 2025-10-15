import pickle
from tensorflow.keras.models import load_model
from custom_lstm import LSTM

try:
    # Load image model normally
    image_model = load_model('model/resnet50_classifier.h5')
    print('✅ Image model loaded')

    # Load NLP model with custom LSTM
    nlp_model = load_model('model/aih_nlp.h5', custom_objects={'LSTM': LSTM})
    print('✅ NLP model loaded')

    # Load label encoder
    with open('model/label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
    print('✅ Label encoder loaded')

except Exception as e:
    print('❌ Error:', e)
