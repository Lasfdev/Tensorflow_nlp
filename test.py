import tensorflow as tf

# Carrega o modelo pronto
modelo_carregado = tf.keras.models.load_model('modelo_sentimento.keras')

# Novas frases para testar 
novos_textos = tf.constant([
    "This movie was fantastic! The acting was great and the plot was engaging.",
    "Terrible  movie, complete waste of time. Boring frim start to finish."
])

# faz a previsão
previsoes = modelo_carregado.predict(novos_textos)

# exibe os resultados
for texto, nota in zip(novos_textos.numpy(), previsoes):
    sentimento = "Bom" if nota[0] > 0.5 else "Ruim"
    print(f"Texto: {texto.decode('utf-8')}")
    print(f"Resultado: {sentimento} (Confiança: {nota[0]:.2f})\n")