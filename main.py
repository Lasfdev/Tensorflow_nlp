import tensorflow as tf
import tensorflow_datasets as tfds

# Carregar os dados
dataset, _ = tfds.load('imdb_reviews', with_info=True, as_supervised=True)
train_ds = dataset['train'].batch(32).prefetch(tf.data.AUTOTUNE)
test_ds = dataset['test'].batch(32).prefetch(tf.data.AUTOTUNE)

# Configurar a camada que transforma texto em números
VOCAB_SIZE = 10000
MAX_LEN = 250

encoder = tf.keras.layers.TextVectorization(
    max_tokens = VOCAB_SIZE,
    output_sequence_length = MAX_LEN
)

# Adapta o vocabulário apenas nos tentos de treino
encoder.adapt(train_ds.map(lambda text, label: text))

# Montar o modelo na ordem correta
model = tf.keras.Sequential([
    encoder,                                              # Texto -> IDs
    tf.keras.layers.Embedding(VOCAB_SIZE, 64),            # IDs -> Vetores com contexto
    tf.keras.layers.Conv1D(64,5, activation='relu'),      # Camada 1D (lê blocos de 5 palavras)
    tf.keras.layers.GlobalMaxPooling1D(),                 # Achata os dados para a camada dense
    tf.keras.layers.Dense(32, activation='relu'),         # CamadaDenda com ReLU
    tf.keras.layers.Dense(1, activation='sigmoid')        # Saída: 0 (Ruim) a 1(Bom)
])

# Compilar e treinar
model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.fit(train_ds, epochs=3, validation_data=test_ds)

# Salva a arquitetura, os pesos treinados e o vocabulário em um único arquivo
model.save('modelo_sentimento.keras')