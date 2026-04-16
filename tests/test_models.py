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
import torch.nn.functional as F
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


class TestCNNPoolingLayer(unittest.TestCase):
    """Test CNN pooling layer behavior"""

    def setUp(self):
        """Set up test environment"""
        self.args = MockArgs(embed_num=5000, embed_dim=300, class_num=5,
                             kernel_num=100, kernel_sizes=[3, 4, 5])
        self.batch_size = 4
        self.seq_length = 20

    def test_max_pool1d_basic_behavior(self):
        """Test max pooling 1D basic behavior"""
        import torch.nn.functional as F
        
        input_tensor = torch.tensor([[[1, 3, 2, 5, 4],
                                       [2, 1, 4, 3, 5]]], dtype=torch.float32)
        
        pooled = F.max_pool1d(input_tensor, kernel_size=input_tensor.size(2)).squeeze(2)
        
        expected = torch.tensor([[5, 5]], dtype=torch.float32)
        self.assertTrue(torch.allclose(pooled, expected))

    def test_cnn_pooling_output_shape(self):
        """Test CNN pooling output shape"""
        from models.model_CNN import CNN_Text
        
        model = CNN_Text(self.args)
        model.eval()
        
        x = torch.randint(0, self.args.embed_num, (self.batch_size, self.seq_length), dtype=torch.long)
        
        with torch.no_grad():
            x_embed = model.embed(x)
            x_unsqueezed = x_embed.unsqueeze(1)
            
            conv_outputs = []
            for conv in model.convs1:
                conv_out = F.relu(conv(x_unsqueezed)).squeeze(3)
                conv_outputs.append(conv_out)
            
            pooled_outputs = []
            for i in conv_outputs:
                pooled = F.max_pool1d(i, i.size(2)).squeeze(2)
                pooled_outputs.append(pooled)
            
            for pooled in pooled_outputs:
                self.assertEqual(pooled.shape, (self.batch_size, self.args.kernel_num))

    def test_cnn_concat_after_pooling(self):
        """Test CNN concatenation after pooling"""
        from models.model_CNN import CNN_Text
        
        model = CNN_Text(self.args)
        model.eval()
        
        x = torch.randint(0, self.args.embed_num, (self.batch_size, self.seq_length), dtype=torch.long)
        
        with torch.no_grad():
            x_embed = model.embed(x)
            x_unsqueezed = x_embed.unsqueeze(1)
            
            conv_outputs = [F.relu(conv(x_unsqueezed)).squeeze(3) for conv in model.convs1]
            pooled_outputs = [F.max_pool1d(i, i.size(2)).squeeze(2) for i in conv_outputs]
            concatenated = torch.cat(pooled_outputs, 1)
            
            expected_features = len(self.args.kernel_sizes) * self.args.kernel_num
            self.assertEqual(concatenated.shape, (self.batch_size, expected_features))

    def test_rnn_pooling_in_lstm(self):
        """Test pooling in LSTM model"""
        from models.model_LSTM import LSTM
        
        model = LSTM(self.args)
        model.eval()
        
        x = torch.randint(0, self.args.embed_num, (self.seq_length, self.batch_size), dtype=torch.long)
        
        with torch.no_grad():
            embed = model.embed(x)
            x_view = embed.view(len(x), embed.size(1), -1)
            lstm_out, _ = model.lstm(x_view)
            
            lstm_out_transposed = torch.transpose(lstm_out, 0, 1)
            lstm_out_transposed = torch.transpose(lstm_out_transposed, 1, 2)
            
            pooled = F.max_pool1d(lstm_out_transposed, lstm_out_transposed.size(2)).squeeze(2)
            
            self.assertEqual(pooled.shape, (self.batch_size, self.args.lstm_hidden_dim))

    def test_deepcnn_pooling_layers(self):
        """Test DeepCNN pooling layers"""
        from models.model_DeepCNN import DEEP_CNN
        
        model = DEEP_CNN(self.args)
        model.eval()
        
        x = torch.randint(0, self.args.embed_num, (self.batch_size, self.seq_length), dtype=torch.long)
        
        with torch.no_grad():
            one_layer = model.embed(x)
            one_layer = one_layer.unsqueeze(1)
            
            one_layer_outputs = [torch.transpose(F.relu(conv(one_layer)).squeeze(3), 1, 2) for conv in model.convs1]
            two_layer_outputs = [F.relu(conv(one_layer.unsqueeze(1))).squeeze(3) for (conv, one_layer) in zip(model.convs2, one_layer_outputs)]
            
            pooled_outputs = [F.max_pool1d(i, i.size(2)).squeeze(2) for i in two_layer_outputs]
            
            for pooled in pooled_outputs:
                self.assertEqual(pooled.shape, (self.batch_size, self.args.kernel_num))


class TestRNNGateModules(unittest.TestCase):
    """Test RNN gate modules (LSTM/GRU gates)"""

    def setUp(self):
        """Set up test environment"""
        self.args = MockArgs(embed_num=5000, embed_dim=300, class_num=5,
                             lstm_hidden_dim=200, lstm_num_layers=1)
        self.batch_size = 4
        self.seq_length = 20

    def test_lstm_hidden_states(self):
        """Test LSTM hidden states (h_n and c_n)"""
        from models.model_LSTM import LSTM
        
        model = LSTM(self.args)
        model.eval()
        
        x = torch.randint(0, self.args.embed_num, (self.seq_length, self.batch_size), dtype=torch.long)
        
        with torch.no_grad():
            embed = model.embed(x)
            x_view = embed.view(len(x), embed.size(1), -1)
            lstm_out, (h_n, c_n) = model.lstm(x_view)
            
            self.assertEqual(h_n.shape, (self.args.lstm_num_layers, self.batch_size, self.args.lstm_hidden_dim))
            self.assertEqual(c_n.shape, (self.args.lstm_num_layers, self.batch_size, self.args.lstm_hidden_dim))

    def test_lstm_output_vs_hidden_state(self):
        """Test LSTM output vs hidden state relationship"""
        from models.model_LSTM import LSTM
        
        model = LSTM(self.args)
        model.eval()
        
        x = torch.randint(0, self.args.embed_num, (self.seq_length, self.batch_size), dtype=torch.long)
        
        with torch.no_grad():
            embed = model.embed(x)
            x_view = embed.view(len(x), embed.size(1), -1)
            lstm_out, (h_n, c_n) = model.lstm(x_view)
            
            self.assertEqual(lstm_out.shape, (self.seq_length, self.batch_size, self.args.lstm_hidden_dim))
            self.assertTrue(torch.allclose(lstm_out[-1], h_n[0]))

    def test_gru_hidden_state(self):
        """Test GRU hidden state (h_n only)"""
        from models.model_GRU import GRU
        
        args_gru = MockArgs(embed_num=5000, embed_dim=300, class_num=5,
                            lstm_hidden_dim=200, lstm_num_layers=1)
        
        model = GRU(args_gru)
        model.eval()
        
        x = torch.randint(0, args_gru.embed_num, (self.seq_length, self.batch_size), dtype=torch.long)
        
        with torch.no_grad():
            embed = model.embed(x)
            x_view = embed.view(len(x), embed.size(1), -1)
            gru_out, h_n = model.gru(x_view)
            
            self.assertEqual(h_n.shape, (args_gru.lstm_num_layers, self.batch_size, args_gru.lstm_hidden_dim))

    def test_bilstm_hidden_states(self):
        """Test BiLSTM hidden states (bidirectional)"""
        from models.model_BiLSTM import BiLSTM
        
        args_bilstm = MockArgs(embed_num=5000, embed_dim=300, class_num=5,
                               lstm_hidden_dim=200, lstm_num_layers=1)
        
        model = BiLSTM(args_bilstm)
        model.eval()
        
        x = torch.randint(0, args_bilstm.embed_num, (self.seq_length, self.batch_size), dtype=torch.long)
        
        with torch.no_grad():
            embed = model.embed(x)
            x_view = embed.view(len(x), embed.size(1), -1)
            bilstm_out, (h_n, c_n) = model.bilstm(x_view)
            
            expected_hidden_size = args_bilstm.lstm_hidden_dim // 2
            self.assertEqual(h_n.shape, (2 * args_bilstm.lstm_num_layers, self.batch_size, expected_hidden_size))
            self.assertEqual(c_n.shape, (2 * args_bilstm.lstm_num_layers, self.batch_size, expected_hidden_size))

    def test_bigru_hidden_state(self):
        """Test BiGRU hidden state"""
        from models.model_BiGRU import BiGRU
        
        args_bigru = MockArgs(embed_num=5000, embed_dim=300, class_num=5,
                              lstm_hidden_dim=200, lstm_num_layers=1)
        
        model = BiGRU(args_bigru)
        model.eval()
        
        x = torch.randint(0, args_bigru.embed_num, (self.seq_length, self.batch_size), dtype=torch.long)
        
        with torch.no_grad():
            embed = model.embed(x)
            embed = model.dropout(embed)
            x_view = embed.view(len(x), embed.size(1), -1)
            bigru_out, h_n = model.bigru(x_view)
            
            expected_hidden_size = args_bigru.lstm_hidden_dim
            self.assertEqual(h_n.shape, (2 * args_bigru.lstm_num_layers, self.batch_size, expected_hidden_size))

    def test_multilayer_lstm_hidden_states(self):
        """Test multi-layer LSTM hidden states"""
        from models.model_LSTM import LSTM
        
        args_multilayer = MockArgs(embed_num=5000, embed_dim=300, class_num=5,
                                   lstm_hidden_dim=200, lstm_num_layers=2)
        
        model = LSTM(args_multilayer)
        model.eval()
        
        x = torch.randint(0, args_multilayer.embed_num, (self.seq_length, self.batch_size), dtype=torch.long)
        
        with torch.no_grad():
            embed = model.embed(x)
            x_view = embed.view(len(x), embed.size(1), -1)
            lstm_out, (h_n, c_n) = model.lstm(x_view)
            
            self.assertEqual(h_n.shape, (args_multilayer.lstm_num_layers, self.batch_size, args_multilayer.lstm_hidden_dim))
            self.assertEqual(c_n.shape, (args_multilayer.lstm_num_layers, self.batch_size, args_multilayer.lstm_hidden_dim))

    def test_lstm_gate_through_output(self):
        """Test LSTM gate behavior through output"""
        from models.model_LSTM import LSTM
        
        model = LSTM(self.args)
        model.eval()
        
        x1 = torch.randint(0, self.args.embed_num, (self.seq_length, self.batch_size), dtype=torch.long)
        x2 = torch.randint(0, self.args.embed_num, (self.seq_length, self.batch_size), dtype=torch.long)
        
        with torch.no_grad():
            out1 = model(x1)
            out2 = model(x2)
            
            self.assertFalse(torch.allclose(out1, out2))
            self.assertEqual(out1.shape, (self.batch_size, self.args.class_num))
            self.assertEqual(out2.shape, (self.batch_size, self.args.class_num))

    def test_clstm_cnn_to_lstm_flow(self):
        """Test CLSTM model: CNN output to LSTM flow"""
        from models.model_CLSTM import CLSTM
        
        args_clstm = MockArgs(embed_num=5000, embed_dim=300, class_num=5,
                              kernel_num=100, kernel_sizes=[3, 4, 5],
                              lstm_hidden_dim=200, lstm_num_layers=1)
        
        model = CLSTM(args_clstm)
        model.eval()
        
        batch_size = 4
        seq_length = 20
        x = torch.randint(0, args_clstm.embed_num, (batch_size, seq_length), dtype=torch.long)
        
        with torch.no_grad():
            embed = model.embed(x)
            cnn_x = model.dropout(embed)
            cnn_x = cnn_x.unsqueeze(1)
            
            cnn_outputs = [F.relu(conv(cnn_x)).squeeze(3) for conv in model.convs1]
            cnn_concat = torch.cat(cnn_outputs, 0)
            cnn_transposed = torch.transpose(cnn_concat, 1, 2)
            
            lstm_out, (h_n, c_n) = model.lstm(cnn_transposed)
            
            expected_seq_length = len(args_clstm.kernel_sizes) * batch_size
            expected_batch_size = seq_length
            self.assertEqual(lstm_out.shape, (expected_seq_length, expected_batch_size, args_clstm.lstm_hidden_dim))
            self.assertEqual(h_n.shape, (args_clstm.lstm_num_layers, expected_batch_size, args_clstm.lstm_hidden_dim))
            self.assertEqual(c_n.shape, (args_clstm.lstm_num_layers, expected_batch_size, args_clstm.lstm_hidden_dim))

    def test_lstm_forget_gate_through_cell_state_propagation(self):
        """Test LSTM forget gate behavior through cell state propagation
        
        The forget gate controls how much of the previous cell state
        should be forgotten. This test verifies that cell state changes
        as we process different inputs in the sequence.
        """
        from models.model_LSTM import LSTM
        
        model = LSTM(self.args)
        model.eval()
        
        seq_length = 5
        x = torch.randint(0, self.args.embed_num, (seq_length, self.batch_size), dtype=torch.long)
        
        with torch.no_grad():
            embed = model.embed(x)
            x_view = embed.view(len(x), embed.size(1), -1)
            lstm_out, (h_n, c_n) = model.lstm(x_view)
            
            self.assertEqual(c_n.shape, (self.args.lstm_num_layers, self.batch_size, self.args.lstm_hidden_dim))
            self.assertFalse(torch.allclose(c_n, torch.zeros_like(c_n)))
            
            for i in range(1, seq_length):
                self.assertFalse(torch.allclose(lstm_out[i], lstm_out[i-1]))

    def test_lstm_input_gate_through_new_information(self):
        """Test LSTM input gate behavior through new information integration
        
        The input gate controls how much new information should be added
        to the cell state. This test verifies that different inputs produce
        different hidden states.
        """
        from models.model_LSTM import LSTM
        
        model = LSTM(self.args)
        model.eval()
        
        x1 = torch.randint(0, self.args.embed_num, (self.seq_length, self.batch_size), dtype=torch.long)
        x2 = torch.randint(0, self.args.embed_num, (self.seq_length, self.batch_size), dtype=torch.long)
        
        with torch.no_grad():
            embed1 = model.embed(x1)
            x_view1 = embed1.view(len(x1), embed1.size(1), -1)
            lstm_out1, (h_n1, c_n1) = model.lstm(x_view1)
            
            embed2 = model.embed(x2)
            x_view2 = embed2.view(len(x2), embed2.size(1), -1)
            lstm_out2, (h_n2, c_n2) = model.lstm(x_view2)
            
            self.assertFalse(torch.allclose(h_n1, h_n2))
            self.assertFalse(torch.allclose(c_n1, c_n2))

    def test_lstm_output_gate_through_hidden_output_relationship(self):
        """Test LSTM output gate behavior through hidden-output relationship
        
        The output gate controls how much of the cell state should be
        output as the hidden state. This test verifies that the final
        output is related to the final hidden state.
        """
        from models.model_LSTM import LSTM
        
        model = LSTM(self.args)
        model.eval()
        
        x = torch.randint(0, self.args.embed_num, (self.seq_length, self.batch_size), dtype=torch.long)
        
        with torch.no_grad():
            embed = model.embed(x)
            x_view = embed.view(len(x), embed.size(1), -1)
            lstm_out, (h_n, c_n) = model.lstm(x_view)
            
            self.assertTrue(torch.allclose(lstm_out[-1], h_n[0]))
            
            lstm_out_transposed = torch.transpose(lstm_out, 0, 1)
            lstm_out_transposed = torch.transpose(lstm_out_transposed, 1, 2)
            
            pooled = F.max_pool1d(lstm_out_transposed, lstm_out_transposed.size(2)).squeeze(2)
            tanhed = F.tanh(pooled)
            output = model.hidden2label(tanhed)
            
            self.assertEqual(output.shape, (self.batch_size, self.args.class_num))

    def test_lstm_sequence_propagation_across_time_steps(self):
        """Test LSTM state propagation across time steps
        
        This test verifies that the LSTM maintains state across the
        sequence and that each time step's output depends on previous states.
        """
        from models.model_LSTM import LSTM
        
        model = LSTM(self.args)
        model.eval()
        
        seq_length = 10
        x = torch.randint(0, self.args.embed_num, (seq_length, self.batch_size), dtype=torch.long)
        
        with torch.no_grad():
            embed = model.embed(x)
            x_view = embed.view(len(x), embed.size(1), -1)
            lstm_out, (h_n, c_n) = model.lstm(x_view)
            
            for i in range(seq_length):
                self.assertEqual(lstm_out[i].shape, (self.batch_size, self.args.lstm_hidden_dim))
            
            self.assertEqual(h_n[0].shape, (self.batch_size, self.args.lstm_hidden_dim))
            self.assertTrue(torch.allclose(lstm_out[-1], h_n[0]))

    def test_gru_update_gate_through_hidden_state_propagation(self):
        """Test GRU update gate behavior through hidden state propagation
        
        The update gate controls how much of the previous hidden state
        should be carried forward. This test verifies that hidden state
        changes as we process different inputs in the sequence.
        """
        from models.model_GRU import GRU
        
        args_gru = MockArgs(embed_num=5000, embed_dim=300, class_num=5,
                            lstm_hidden_dim=200, lstm_num_layers=1)
        
        model = GRU(args_gru)
        model.eval()
        
        seq_length = 5
        x = torch.randint(0, args_gru.embed_num, (seq_length, self.batch_size), dtype=torch.long)
        
        with torch.no_grad():
            embed = model.embed(x)
            x_view = embed.view(len(x), embed.size(1), -1)
            gru_out, h_n = model.gru(x_view)
            
            self.assertEqual(h_n.shape, (args_gru.lstm_num_layers, self.batch_size, args_gru.lstm_hidden_dim))
            self.assertFalse(torch.allclose(h_n, torch.zeros_like(h_n)))
            
            for i in range(1, seq_length):
                self.assertFalse(torch.allclose(gru_out[i], gru_out[i-1]))

    def test_gru_reset_gate_through_input_impact(self):
        """Test GRU reset gate behavior through input impact on hidden state
        
        The reset gate controls how much of the previous hidden state
        should be ignored when computing the new candidate state. This test
        verifies that different inputs produce different hidden states.
        """
        from models.model_GRU import GRU
        
        args_gru = MockArgs(embed_num=5000, embed_dim=300, class_num=5,
                            lstm_hidden_dim=200, lstm_num_layers=1)
        
        model = GRU(args_gru)
        model.eval()
        
        x1 = torch.randint(0, args_gru.embed_num, (self.seq_length, self.batch_size), dtype=torch.long)
        x2 = torch.randint(0, args_gru.embed_num, (self.seq_length, self.batch_size), dtype=torch.long)
        
        with torch.no_grad():
            embed1 = model.embed(x1)
            x_view1 = embed1.view(len(x1), embed1.size(1), -1)
            gru_out1, h_n1 = model.gru(x_view1)
            
            embed2 = model.embed(x2)
            x_view2 = embed2.view(len(x2), embed2.size(1), -1)
            gru_out2, h_n2 = model.gru(x_view2)
            
            self.assertFalse(torch.allclose(h_n1, h_n2))
            self.assertFalse(torch.allclose(gru_out1[-1], gru_out2[-1]))

    def test_gru_hidden_output_relationship(self):
        """Test GRU hidden state and output relationship
        
        In GRU, the output is the hidden state at each time step.
        This test verifies this relationship.
        """
        from models.model_GRU import GRU
        
        args_gru = MockArgs(embed_num=5000, embed_dim=300, class_num=5,
                            lstm_hidden_dim=200, lstm_num_layers=1)
        
        model = GRU(args_gru)
        model.eval()
        
        x = torch.randint(0, args_gru.embed_num, (self.seq_length, self.batch_size), dtype=torch.long)
        
        with torch.no_grad():
            embed = model.embed(x)
            x_view = embed.view(len(x), embed.size(1), -1)
            gru_out, h_n = model.gru(x_view)
            
            self.assertTrue(torch.allclose(gru_out[-1], h_n[0]))
            self.assertEqual(gru_out.shape, (self.seq_length, self.batch_size, args_gru.lstm_hidden_dim))
            self.assertEqual(h_n.shape, (args_gru.lstm_num_layers, self.batch_size, args_gru.lstm_hidden_dim))

    def test_gru_sequence_propagation(self):
        """Test GRU sequence propagation
        
        This test verifies that the GRU maintains state across the sequence
        and that each time step's output depends on previous states.
        """
        from models.model_GRU import GRU
        
        args_gru = MockArgs(embed_num=5000, embed_dim=300, class_num=5,
                            lstm_hidden_dim=200, lstm_num_layers=1)
        
        model = GRU(args_gru)
        model.eval()
        
        seq_length = 10
        x = torch.randint(0, args_gru.embed_num, (seq_length, self.batch_size), dtype=torch.long)
        
        with torch.no_grad():
            embed = model.embed(x)
            x_view = embed.view(len(x), embed.size(1), -1)
            gru_out, h_n = model.gru(x_view)
            
            for i in range(seq_length):
                self.assertEqual(gru_out[i].shape, (self.batch_size, args_gru.lstm_hidden_dim))
            
            self.assertEqual(h_n[0].shape, (self.batch_size, args_gru.lstm_hidden_dim))
            self.assertTrue(torch.allclose(gru_out[-1], h_n[0]))


class TestPoolingGateIntegration(unittest.TestCase):
    """Test integration of pooling and gate modules"""

    def setUp(self):
        """Set up test environment"""
        self.args = MockArgs(embed_num=5000, embed_dim=300, class_num=5,
                             kernel_num=100, kernel_sizes=[3, 4, 5],
                             lstm_hidden_dim=200, lstm_num_layers=1)
        self.batch_size = 4
        self.seq_length = 20

    def test_lstm_pooling_after_gate(self):
        """Test pooling after LSTM gate operations"""
        from models.model_LSTM import LSTM
        
        model = LSTM(self.args)
        model.eval()
        
        x = torch.randint(0, self.args.embed_num, (self.seq_length, self.batch_size), dtype=torch.long)
        
        with torch.no_grad():
            embed = model.embed(x)
            x_view = embed.view(len(x), embed.size(1), -1)
            lstm_out, (h_n, c_n) = model.lstm(x_view)
            
            lstm_out_transposed = torch.transpose(lstm_out, 0, 1)
            lstm_out_transposed = torch.transpose(lstm_out_transposed, 1, 2)
            
            pooled = F.max_pool1d(lstm_out_transposed, lstm_out_transposed.size(2)).squeeze(2)
            tanhed = F.tanh(pooled)
            output = model.hidden2label(tanhed)
            
            self.assertEqual(output.shape, (self.batch_size, self.args.class_num))

    def test_bigru_pooling_flow(self):
        """Test BiGRU pooling flow"""
        from models.model_BiGRU import BiGRU
        
        model = BiGRU(self.args)
        model.eval()
        
        x = torch.randint(0, self.args.embed_num, (self.seq_length, self.batch_size), dtype=torch.long)
        
        with torch.no_grad():
            embed = model.embed(x)
            embed = model.dropout(embed)
            x_view = embed.view(len(x), embed.size(1), -1)
            bigru_out, h_n = model.bigru(x_view)
            
            bigru_out_transposed = torch.transpose(bigru_out, 0, 1)
            bigru_out_transposed = torch.transpose(bigru_out_transposed, 1, 2)
            
            pooled = F.max_pool1d(bigru_out_transposed, bigru_out_transposed.size(2)).squeeze(2)
            tanhed = F.tanh(pooled)
            output = model.hidden2label(tanhed)
            
            self.assertEqual(output.shape, (self.batch_size, self.args.class_num))

    def test_cnn_pooling_vs_rnn_pooling_comparison(self):
        """Compare CNN pooling vs RNN pooling shapes"""
        from models.model_CNN import CNN_Text
        from models.model_LSTM import LSTM
        
        cnn_model = CNN_Text(self.args)
        lstm_model = LSTM(self.args)
        
        cnn_model.eval()
        lstm_model.eval()
        
        x_cnn = torch.randint(0, self.args.embed_num, (self.batch_size, self.seq_length), dtype=torch.long)
        x_rnn = torch.randint(0, self.args.embed_num, (self.seq_length, self.batch_size), dtype=torch.long)
        
        with torch.no_grad():
            cnn_output = cnn_model(x_cnn)
            lstm_output = lstm_model(x_rnn)
            
            self.assertEqual(cnn_output.shape, lstm_output.shape)
            self.assertEqual(cnn_output.shape, (self.batch_size, self.args.class_num))


if __name__ == '__main__':
    unittest.main()
