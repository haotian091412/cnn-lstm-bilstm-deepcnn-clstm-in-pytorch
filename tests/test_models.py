# coding=utf-8
# @Author : bamtercelboo
# @Datetime : 2018/07/19 22:35
# @File : test_models.py
# @Last Modify Time : 2018/07/19 22:35
# @Contact : bamtercelboo@{gmail.com, 163.com}

import unittest
import os
import sys
import torch
import torch.nn as nn
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from DataUtils.Common import seed_num

torch.manual_seed(seed_num)
np.random.seed(seed_num)


class MockArgs:
    """Mock arguments class for testing models"""
    
    def __init__(self, embed_num=1000, embed_dim=100, class_num=2, 
                 kernel_num=100, kernel_sizes=[3, 4, 5],
                 lstm_hidden_dim=100, lstm_num_layers=1,
                 dropout=0.5, dropout_embed=0.5,
                 max_norm=None, paddingId=0, unkId=1,
                 word_Embedding=False, pretrained_weight=None,
                 static=False, wide_conv=True,
                 init_weight=True, init_weight_value=2.0,
                 batch_normalizations=False, bath_norm_momentum=0.1,
                 batch_norm_affine=False, cuda=False,
                 embed_num_mui=1000, paddingId_mui=0):
        self.embed_num = embed_num
        self.embed_dim = embed_dim
        self.class_num = class_num
        self.kernel_num = kernel_num
        self.kernel_sizes = kernel_sizes
        self.lstm_hidden_dim = lstm_hidden_dim
        self.lstm_num_layers = lstm_num_layers
        self.dropout = dropout
        self.dropout_embed = dropout_embed
        self.max_norm = max_norm
        self.paddingId = paddingId
        self.unkId = unkId
        self.word_Embedding = word_Embedding
        self.pretrained_weight = pretrained_weight if pretrained_weight else np.random.rand(embed_num, embed_dim)
        self.static = static
        self.wide_conv = wide_conv
        self.init_weight = init_weight
        self.init_weight_value = init_weight_value
        self.batch_normalizations = batch_normalizations
        self.bath_norm_momentum = bath_norm_momentum
        self.batch_norm_affine = batch_norm_affine
        self.cuda = cuda
        self.embed_num_mui = embed_num_mui
        self.paddingId_mui = paddingId_mui


class TestCNNModel(unittest.TestCase):
    """Test CNN model architecture"""

    def setUp(self):
        """Set up test environment"""
        self.args = MockArgs(embed_num=5000, embed_dim=300, class_num=5,
                             kernel_num=100, kernel_sizes=[3, 4, 5])
        self.batch_size = 4
        self.seq_length = 20
        
        from models.model_CNN import CNN_Text
        self.CNN_Text = CNN_Text

    def test_cnn_model_initialization(self):
        """Test CNN model initialization"""
        model = self.CNN_Text(self.args)
        
        self.assertIsNotNone(model)
        self.assertIsInstance(model, nn.Module)
        
        self.assertIsInstance(model.embed, nn.Embedding)
        self.assertEqual(model.embed.num_embeddings, self.args.embed_num)
        self.assertEqual(model.embed.embedding_dim, self.args.embed_dim)
        
        self.assertEqual(len(model.convs1), len(self.args.kernel_sizes))
        for conv in model.convs1:
            self.assertIsInstance(conv, nn.Conv2d)
        
        expected_in_features = len(self.args.kernel_sizes) * self.args.kernel_num
        self.assertEqual(model.fc.in_features, expected_in_features)
        self.assertEqual(model.fc.out_features, self.args.class_num)

    def test_cnn_forward_pass(self):
        """Test CNN forward pass"""
        model = self.CNN_Text(self.args)
        model.eval()
        
        x = torch.randint(0, self.args.embed_num, (self.batch_size, self.seq_length), dtype=torch.long)
        
        with torch.no_grad():
            output = model(x)
        
        expected_shape = (self.batch_size, self.args.class_num)
        self.assertEqual(output.shape, expected_shape)
        
        self.assertFalse(torch.isnan(output).any())
        self.assertFalse(torch.isinf(output).any())

    def test_cnn_batch_different_sizes(self):
        """Test CNN with different batch sizes"""
        model = self.CNN_Text(self.args)
        model.eval()
        
        for batch_size in [1, 8, 16]:
            x = torch.randint(0, self.args.embed_num, (batch_size, self.seq_length), dtype=torch.long)
            with torch.no_grad():
                output = model(x)
            self.assertEqual(output.shape, (batch_size, self.args.class_num))


class TestLSTMModel(unittest.TestCase):
    """Test LSTM model architecture"""

    def setUp(self):
        """Set up test environment"""
        self.args = MockArgs(embed_num=5000, embed_dim=300, class_num=5,
                             lstm_hidden_dim=200, lstm_num_layers=1)
        self.batch_size = 4
        self.seq_length = 20
        
        from models.model_LSTM import LSTM
        self.LSTM = LSTM

    def test_lstm_model_initialization(self):
        """Test LSTM model initialization"""
        model = self.LSTM(self.args)
        
        self.assertIsNotNone(model)
        self.assertIsInstance(model, nn.Module)
        
        self.assertIsInstance(model.embed, nn.Embedding)
        self.assertEqual(model.embed.num_embeddings, self.args.embed_num)
        self.assertEqual(model.embed.embedding_dim, self.args.embed_dim)
        
        self.assertIsInstance(model.lstm, nn.LSTM)
        self.assertEqual(model.lstm.input_size, self.args.embed_dim)
        self.assertEqual(model.lstm.hidden_size, self.args.lstm_hidden_dim)
        
        self.assertEqual(model.hidden2label.in_features, self.args.lstm_hidden_dim)
        self.assertEqual(model.hidden2label.out_features, self.args.class_num)

    def test_lstm_forward_pass(self):
        """Test LSTM forward pass"""
        model = self.LSTM(self.args)
        model.eval()
        
        x = torch.randint(0, self.args.embed_num, (self.seq_length, self.batch_size), dtype=torch.long)
        
        with torch.no_grad():
            output = model(x)
        
        expected_shape = (self.batch_size, self.args.class_num)
        self.assertEqual(output.shape, expected_shape)
        
        self.assertFalse(torch.isnan(output).any())
        self.assertFalse(torch.isinf(output).any())


class TestBiLSTMModel(unittest.TestCase):
    """Test BiLSTM model architecture"""

    def setUp(self):
        """Set up test environment"""
        self.args = MockArgs(embed_num=5000, embed_dim=300, class_num=5,
                             lstm_hidden_dim=200, lstm_num_layers=1)
        self.batch_size = 4
        self.seq_length = 20
        
        from models.model_BiLSTM import BiLSTM
        self.BiLSTM = BiLSTM

    def test_bilstm_model_initialization(self):
        """Test BiLSTM model initialization"""
        model = self.BiLSTM(self.args)
        
        self.assertIsNotNone(model)
        self.assertIsInstance(model, nn.Module)
        
        self.assertIsInstance(model.embed, nn.Embedding)
        
        self.assertIsInstance(model.bilstm, nn.LSTM)
        self.assertEqual(model.bilstm.input_size, self.args.embed_dim)
        self.assertEqual(model.bilstm.hidden_size, self.args.lstm_hidden_dim // 2)
        self.assertTrue(model.bilstm.bidirectional)
        
        self.assertEqual(model.hidden2label2.out_features, self.args.class_num)

    def test_bilstm_forward_pass(self):
        """Test BiLSTM forward pass"""
        model = self.BiLSTM(self.args)
        model.eval()
        
        x = torch.randint(0, self.args.embed_num, (self.seq_length, self.batch_size), dtype=torch.long)
        
        with torch.no_grad():
            output = model(x)
        
        expected_shape = (self.batch_size, self.args.class_num)
        self.assertEqual(output.shape, expected_shape)
        
        self.assertFalse(torch.isnan(output).any())
        self.assertFalse(torch.isinf(output).any())


class TestDeepCNNModel(unittest.TestCase):
    """Test DeepCNN model architecture"""

    def setUp(self):
        """Set up test environment"""
        self.args = MockArgs(embed_num=5000, embed_dim=300, class_num=5,
                             kernel_num=100, kernel_sizes=[3, 4, 5])
        self.batch_size = 4
        self.seq_length = 20
        
        from models.model_DeepCNN import DEEP_CNN
        self.DEEP_CNN = DEEP_CNN

    def test_deepcnn_model_initialization(self):
        """Test DeepCNN model initialization"""
        model = self.DEEP_CNN(self.args)
        
        self.assertIsNotNone(model)
        self.assertIsInstance(model, nn.Module)
        
        self.assertIsInstance(model.embed, nn.Embedding)
        
        self.assertEqual(len(model.convs1), len(self.args.kernel_sizes))
        self.assertEqual(len(model.convs2), len(self.args.kernel_sizes))
        
        for conv in model.convs1:
            self.assertIsInstance(conv, nn.Conv2d)
        for conv in model.convs2:
            self.assertIsInstance(conv, nn.Conv2d)

    def test_deepcnn_forward_pass(self):
        """Test DeepCNN forward pass"""
        model = self.DEEP_CNN(self.args)
        model.eval()
        
        x = torch.randint(0, self.args.embed_num, (self.batch_size, self.seq_length), dtype=torch.long)
        
        with torch.no_grad():
            output = model(x)
        
        expected_shape = (self.batch_size, self.args.class_num)
        self.assertEqual(output.shape, expected_shape)
        
        self.assertFalse(torch.isnan(output).any())
        self.assertFalse(torch.isinf(output).any())


class TestModelCommonProperties(unittest.TestCase):
    """Test common properties across all models"""

    def setUp(self):
        """Set up test environment"""
        self.args = MockArgs(embed_num=1000, embed_dim=100, class_num=2)

    def test_all_models_are_nn_modules(self):
        """Test that all models inherit from nn.Module"""
        from models.model_CNN import CNN_Text
        from models.model_LSTM import LSTM
        from models.model_BiLSTM import BiLSTM
        from models.model_DeepCNN import DEEP_CNN
        
        models = [CNN_Text(self.args), LSTM(self.args), 
                  BiLSTM(self.args), DEEP_CNN(self.args)]
        
        for model in models:
            self.assertIsInstance(model, nn.Module)

    def test_model_parameters_require_grad(self):
        """Test that model parameters require gradients by default"""
        from models.model_CNN import CNN_Text
        
        model = CNN_Text(self.args)
        
        for name, param in model.named_parameters():
            if 'embed' not in name:
                self.assertTrue(param.requires_grad, f"Parameter {name} does not require grad")

    def test_model_output_shape_consistency(self):
        """Test that all models produce consistent output shapes"""
        from models.model_CNN import CNN_Text
        from models.model_LSTM import LSTM
        from models.model_BiLSTM import BiLSTM
        
        batch_size = 8
        seq_length = 15
        class_num = 5
        
        args = MockArgs(embed_num=5000, embed_dim=200, class_num=class_num,
                        kernel_num=50, kernel_sizes=[3, 4],
                        lstm_hidden_dim=100)
        
        cnn_model = CNN_Text(args)
        lstm_model = LSTM(args)
        bilstm_model = BiLSTM(args)
        
        x_cnn = torch.randint(0, args.embed_num, (batch_size, seq_length), dtype=torch.long)
        x_rnn = torch.randint(0, args.embed_num, (seq_length, batch_size), dtype=torch.long)
        
        cnn_model.eval()
        lstm_model.eval()
        bilstm_model.eval()
        
        with torch.no_grad():
            cnn_output = cnn_model(x_cnn)
            lstm_output = lstm_model(x_rnn)
            bilstm_output = bilstm_model(x_rnn)
        
        expected_shape = (batch_size, class_num)
        self.assertEqual(cnn_output.shape, expected_shape)
        self.assertEqual(lstm_output.shape, expected_shape)
        self.assertEqual(bilstm_output.shape, expected_shape)


class TestModelSubModules(unittest.TestCase):
    """Test model sub-modules like embedding layers, convolutions, linear layers"""

    def setUp(self):
        """Set up test environment"""
        self.args = MockArgs(embed_num=5000, embed_dim=300, class_num=5,
                             kernel_num=100, kernel_sizes=[3, 4, 5],
                             lstm_hidden_dim=200)

    def test_cnn_embedding_layer(self):
        """Test CNN embedding layer properties"""
        from models.model_CNN import CNN_Text
        
        model = CNN_Text(self.args)
        
        self.assertEqual(model.embed.num_embeddings, self.args.embed_num)
        self.assertEqual(model.embed.embedding_dim, self.args.embed_dim)
        
        test_input = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)
        embedding = model.embed(test_input)
        
        self.assertEqual(embedding.shape, (2, 3, self.args.embed_dim))

    def test_cnn_convolution_layers(self):
        """Test CNN convolution layers"""
        from models.model_CNN import CNN_Text
        
        model = CNN_Text(self.args)
        
        for i, conv in enumerate(model.convs1):
            self.assertEqual(conv.in_channels, 1)
            self.assertEqual(conv.out_channels, self.args.kernel_num)
            
            expected_kernel_h = self.args.kernel_sizes[i]
            expected_kernel_w = self.args.embed_dim
            self.assertEqual(conv.kernel_size, (expected_kernel_h, expected_kernel_w))

    def test_cnn_linear_layer(self):
        """Test CNN linear (fully connected) layer"""
        from models.model_CNN import CNN_Text
        
        model = CNN_Text(self.args)
        
        expected_in_features = len(self.args.kernel_sizes) * self.args.kernel_num
        self.assertEqual(model.fc.in_features, expected_in_features)
        self.assertEqual(model.fc.out_features, self.args.class_num)

    def test_lstm_embedding_layer(self):
        """Test LSTM embedding layer properties"""
        from models.model_LSTM import LSTM
        
        model = LSTM(self.args)
        
        self.assertEqual(model.embed.num_embeddings, self.args.embed_num)
        self.assertEqual(model.embed.embedding_dim, self.args.embed_dim)

    def test_lstm_layer_properties(self):
        """Test LSTM layer properties"""
        from models.model_LSTM import LSTM
        
        model = LSTM(self.args)
        
        self.assertEqual(model.lstm.input_size, self.args.embed_dim)
        self.assertEqual(model.lstm.hidden_size, self.args.lstm_hidden_dim)
        self.assertEqual(model.lstm.num_layers, self.args.lstm_num_layers)
        self.assertFalse(model.lstm.bidirectional)

    def test_bilstm_layer_properties(self):
        """Test BiLSTM layer properties"""
        from models.model_BiLSTM import BiLSTM
        
        model = BiLSTM(self.args)
        
        self.assertEqual(model.bilstm.input_size, self.args.embed_dim)
        self.assertEqual(model.bilstm.hidden_size, self.args.lstm_hidden_dim // 2)
        self.assertTrue(model.bilstm.bidirectional)


class TestModelTrainingMode(unittest.TestCase):
    """Test model behavior in train vs eval mode"""

    def setUp(self):
        """Set up test environment"""
        self.args = MockArgs(embed_num=1000, embed_dim=100, class_num=2,
                             kernel_num=50, kernel_sizes=[3, 4],
                             lstm_hidden_dim=100, dropout=0.5)

    def test_cnn_train_eval_mode(self):
        """Test CNN train vs eval mode behavior"""
        from models.model_CNN import CNN_Text
        
        model = CNN_Text(self.args)
        x = torch.randint(0, self.args.embed_num, (4, 10), dtype=torch.long)
        
        model.train()
        self.assertTrue(model.training)
        self.assertTrue(model.dropout.training)
        self.assertTrue(model.dropout_embed.training)
        
        outputs_train = []
        for _ in range(5):
            with torch.no_grad():
                outputs_train.append(model(x).clone())
        
        model.eval()
        self.assertFalse(model.training)
        self.assertFalse(model.dropout.training)
        self.assertFalse(model.dropout_embed.training)
        
        outputs_eval = []
        for _ in range(5):
            with torch.no_grad():
                outputs_eval.append(model(x).clone())
        
        for i in range(1, 5):
            self.assertTrue(torch.allclose(outputs_eval[0], outputs_eval[i]))

    def test_lstm_train_eval_mode(self):
        """Test LSTM train vs eval mode behavior"""
        from models.model_LSTM import LSTM
        
        model = LSTM(self.args)
        x = torch.randint(0, self.args.embed_num, (10, 4), dtype=torch.long)
        
        model.train()
        self.assertTrue(model.training)
        
        model.eval()
        self.assertFalse(model.training)
        
        with torch.no_grad():
            output = model(x)
        
        self.assertEqual(output.shape, (4, self.args.class_num))


if __name__ == '__main__':
    unittest.main()
