from tensorflow.keras.layers import LSTM as KerasLSTM
from tensorflow.keras.utils import register_keras_serializable

# Register old LSTM config for compatibility
@register_keras_serializable()
class LSTM(KerasLSTM):
    def __init__(self, *args, **kwargs):
        # Remove unsupported arguments for modern Keras
        kwargs.pop('time_major', None)
        kwargs.pop('unit_forget_bias', None)
        super().__init__(*args, **kwargs)
