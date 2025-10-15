import pickle
from tensorflow.keras.models import load_model

try:
    # Load image model normally
    image_model = load_model('model/resnet50_classifier.h5')
    print('✅ Image model loaded')

    # Load NLP model without compiling (ignore optimizer & old arguments)
    nlp_model = load_model('model/aih_nlp.h5', compile=False)
    print('✅ NLP model loaded (compile=False)')

    # Load label encoder
    with open('model/label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
    print('✅ Label encoder loaded')

except Exception as e:
    print('❌ Error:', e)
