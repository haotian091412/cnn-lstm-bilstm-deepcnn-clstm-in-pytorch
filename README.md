## Introduction ##

- A classification task implement in pytorch, contains some neural networks in [models](https://github.com/bamtercelboo/cnn-lstm-bilstm-deepcnn-clstm-in-pytorch/tree/master/models).

* Recenely,  I've released the code. 
	* **old-version-17** release [here](https://github.com/bamtercelboo/cnn-lstm-bilstm-deepcnn-clstm-in-pytorch/releases/tag/pytorch0.3.1-old_version_17)  
	* **pytorch version == 0.3.1** release on [here](https://github.com/bamtercelboo/cnn-lstm-bilstm-deepcnn-clstm-in-pytorch/releases/tag/pytorch0.3.1)  

- This is a version of my own architecture  ---  [pytorch-text-classification](https://github.com/bamtercelboo/pytorch_text_classification)  

- **BERT For Text Classification**  --- [PyTorch_Bert_Text_Classification](https://github.com/bamtercelboo/PyTorch_Bert_Text_Classification)  


## Requirement ##

	pyorch : 1.0.1
	python : 3.6
	torchtext: 0.2.1
	cuda : 8.0 (support cuda speed up, can chose, default True)

## Usage ##
 
modify the config file, see the Config directory([here](https://github.com/bamtercelboo/cnn-lstm-bilstm-deepcnn-clstm-in-pytorch/tree/master/Config)) for detail.  

	1、python main.py
	2、python main.py --config_file ./Config/config.cfg 
	3、sh run.sh

## Testing ##

This project includes unit tests for the data loading module and model architecture module.

### Data Module Tests

The data module tests verify that the data loading and processing functionality works correctly. The tests cover:

- Two-classification data loading (`mydatasets_self_two.py`)
- Five-classification data loading (`mydatasets_self_five.py`)
- Dataset creation and example structure
- Vocabulary building
- Data iterator creation
- String cleaning function
- Character-level data processing

### Model Architecture Tests

The model tests verify that all neural network architectures are correctly defined and can perform forward passes. The tests cover:

- **CNN Model** (`model_CNN.py`): 
  - Embedding layer initialization
  - Convolution layers with different kernel sizes
  - Fully connected layer
  - Forward pass with different batch sizes

- **LSTM Model** (`model_LSTM.py`):
  - Embedding layer
  - LSTM layer properties (input size, hidden size, num layers)
  - Linear output layer
  - Bidirectional LSTM for BiLSTM model

- **DeepCNN Model** (`model_DeepCNN.py`):
  - Two-layer CNN architecture
  - Multiple convolution layers
  - Forward pass validation

### Common Model Tests

All models are tested for:
- Inheriting from `nn.Module`
- Parameter gradient requirements
- Consistent output shapes
- Train vs eval mode behavior (dropout consistency)

### Running Tests

To run all tests:

```bash
python -m unittest discover tests/
```

To run only data module tests:

```bash
python -m unittest tests.test_data_module
```

To run only model tests:

```bash
python -m unittest tests.test_models
```

To run a specific test case:

```bash
python -m unittest tests.test_data_module.TestDataModuleTwoClass
python -m unittest tests.test_models.TestCNNModel
```

### Test Coverage

**Data Module Tests (`tests/test_data_module.py`)**:
- `TestDataModuleTwoClass`: Tests for two-classification data loading
- `TestDataModuleFiveClass`: Tests for five-classification data loading
- `TestCharData`: Tests for character-level data processing

**Model Tests (`tests/test_models.py`)**:
- `TestCNNModel`: Tests for CNN model architecture
- `TestLSTMModel`: Tests for LSTM model architecture
- `TestBiLSTMModel`: Tests for BiLSTM model architecture
- `TestDeepCNNModel`: Tests for DeepCNN model architecture
- `TestModelCommonProperties`: Common tests across all models
- `TestModelSubModules`: Tests for individual sub-modules
- `TestModelTrainingMode`: Tests for train/eval mode behavior

## Model ##

Contains some neural networks implement in pytorch, see the [models](https://github.com/bamtercelboo/cnn-lstm-bilstm-deepcnn-clstm-in-pytorch/tree/master/models) for detail.

## Data ##

SST-1 and SST-2.

## Result ##

I haven't adjusted the hyper-parameters seriously, you can also see train log in [here](https://github.com/bamtercelboo/cnn-lstm-bilstm-deepcnn-clstm-in-pytorch/tree/master/result).  

The following test set accuracy are based on the best dev set accuracy.    

| Data/Model | % SST-1 | % SST-2 |  
| ------------ | ------------ | ------------ |  
| CNN | 46.1086 | 84.2943 |  
| Bi-LSTM | 47.9186 | 86.3262 |  
| Bi-GRU | 47.6923 | 86.7655 |  


## Reference ##

- [基于pytorch的CNN-LSTM神经网络模型调参小结](http://www.cnblogs.com/bamtercelboo/p/7469005.html "基于pytorch的CNN-LSTM神经网络模型调参小结")
- [Convolutional Neural Networks for Sentence Classification](https://arxiv.org/pdf/1408.5882.pdf)
-  [Context-Sensitive Lexicon Features for Neural Sentiment Analysis](https://arxiv.org/pdf/1408.5882.pdf)

