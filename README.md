# Classificação de Gatos e Cachorros com Transfer Learning 🐱🐶

Projeto desenvolvido para o desafio **Treinamento de Redes Neurais com Transfer Learning**, da formação **Machine Learning Specialist da DIO**, utilizando Python no Google Colab.

## Objetivo

Construir um classificador binário de imagens de gatos e cachorros aproveitando características visuais aprendidas pela **MobileNet** no ImageNet, sem treinar toda a rede do zero.

## Tecnologias

- Python e Google Colab
- TensorFlow / Keras: construção, treinamento e inferência da rede neural
- MobileNet: extrator de características pré-treinado
- NumPy: manipulação de arrays de imagens
- Matplotlib: visualização das imagens e curvas de treinamento
- Pandas: biblioteca importada para análise de dados (não essencial ao pipeline apresentado)
- Pillow: abertura e ajuste de imagens enviadas para teste

## Dados

O notebook baixa um arquivo ZIP de um repositório GitHub e espera a estrutura:

    cats_and_dogs_filtered/
      train/
        cats/
        dogs/
      validation/
        cats/
        dogs/

As imagens são carregadas com `image_dataset_from_directory`, redimensionadas para **224 × 224**, com lotes de **32** imagens. Os rótulos são binários: **0 = gato** e **1 = cachorro**.

> O endereço do dataset deve estar acessível e conter essas pastas. Confira a origem e os direitos de uso das imagens antes de redistribuí-las.

## Arquitetura e treinamento

1. Carrega a **MobileNet** com `weights="imagenet"` e `include_top=False`.
2. Congela a rede base (`trainable=False`).
3. Aplica aumento de dados com espelhamento horizontal, rotação e zoom.
4. Normaliza os pixels de `[0, 255]` para `[-1, 1]` **dentro do modelo**.
5. Usa `GlobalAveragePooling2D`, uma camada `Dense(128, relu)`, `Dropout(0.5)` e uma saída `Dense(1, sigmoid)`.
6. Treina a nova cabeça de classificação com `Adam(learning_rate=0.0001)`, perda `binary_crossentropy` e métrica `accuracy`.

| Parâmetro | Valor |
|---|---|
| Resolução | 224 × 224 RGB |
| Batch size | 32 |
| Épocas máximas | 10 |
| Semente | 42 |
| EarlyStopping | `val_loss`, paciência 3, restaura melhores pesos |
| ModelCheckpoint | salva melhor modelo segundo `val_loss` |

## Como executar

1. Abra `transfer_learning_gatos_cachorros.ipynb` no **Google Colab**.
2. Execute as células na ordem: importações, download do dataset, preparação das imagens e treinamento.
3. Confira os totais de imagens e as classes detectadas.
4. Execute a avaliação e a célula de gráficos.
5. Execute a célula de teste para enviar uma ou mais imagens locais e visualizar a classificação.

> Os caminhos `/content/...` são específicos do Colab. Para execução local, ajuste os diretórios e remova a dependência de `google.colab.files`.

## Testando imagens novas

O teste carrega `melhor_modelo_gatos_cachorros.keras`, redimensiona a imagem para 224 × 224 RGB e executa `predict`. **Não normalize a imagem novamente**, pois a camada `Rescaling` já está incorporada ao modelo.

- Saída próxima de **0**: gato.
- Saída próxima de **1**: cachorro.
- Limiar de classificação: **0,5**.

A pontuação apresentada é uma estimativa do modelo, não uma garantia de acerto.

## Resultados e avaliação

O notebook inclui avaliação no conjunto de validação e código para gerar curvas de **acurácia** e **perda** durante o treinamento. As métricas efetivamente obtidas devem ser registradas após a execução completa, sem presumir valores.

Quando o arquivo estiver disponível no repositório, o gráfico poderá ser exibido aqui:

![Curvas de treinamento e validação](graficos_treinamento.png)

Para uma avaliação mais confiável, recomenda-se também usar um conjunto de **teste independente**, não utilizado no treinamento nem na escolha do melhor modelo.

## Arquivos gerados

- `melhor_modelo_gatos_cachorros.keras`: melhor checkpoint segundo a perda de validação.
- `modelo_gatos_cachorros.keras`: modelo salvo ao final da execução.
- `graficos_treinamento.png`: curvas de acurácia e perda, quando geradas.

Os modelos podem ser grandes; não é necessário versioná-los diretamente no GitHub.

## Aprendizados

Este projeto pratica **transfer learning**, classificação binária, preparação e aumento de imagens, prevenção de overfitting, checkpoints, avaliação e inferência com imagens externas.

## Contexto

Desafio educacional da **DIO | Formação Machine Learning Specialist**. O repositório documenta o código desenvolvido e deve ser atualizado com os resultados reais obtidos em execução.
