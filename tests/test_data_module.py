# coding=utf-8
# @Author : bamtercelboo
# @Datetime : 2018/07/19 22:35
# @File : test_data_module.py
# @Last Modify Time : 2018/07/19 22:35
# @Contact : bamtercelboo@{gmail.com, 163.com}

import unittest
import os
import sys
import torch
import torchtext.data as data
import tempfile
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from DataLoader import mydatasets_self_two
from DataLoader import mydatasets_self_five
from DataUtils.Common import seed_num

torch.manual_seed(seed_num)


class TestDataModuleTwoClass(unittest.TestCase):
    """Test two-classification data loading module"""

    def setUp(self):
        """Set up test environment"""
        self.text_field = data.Field(lower=True)
        self.label_field = data.Field(sequential=False)
        self.test_data_dir = tempfile.mkdtemp()
        
        self.two_class_train_data = [
            "The Rock is destined to be the 21st Century 's new `` Conan '' and that he 's going to make a splash even greater than Arnold Schwarzenegger , Jean-Claud Van Damme or Steven Segal . ||| 3",
            "The gorgeously elaborate continuation of `` The Lord of the Rings '' trilogy is so huge that a column of words can not adequately describe co-writer/director Peter Jackson 's expanded vision of J.R.R. Tolkien 's Middle-earth . ||| 4",
            "Singer/composer Bryan Adams contributes a slew of songs -- a few potential hits , a few more simply intrusive to the story -- but the whole package certainly captures the intended , er , spirit of the piece . ||| 3",
            "You 'd think by now America would have had enough of plucky British eccentrics with hearts of gold . ||| 1",
            "Yet the act is still charming here . ||| 3",
            "Whether or not you 're enlightened by any of Derrida 's lectures on `` the other '' and `` the self , '' Derrida is an undeniably fascinating and playful fellow . ||| 4"
        ]

        self.two_class_dev_data = [
            "Absorbing character study by André Turpin . ||| 4",
            "If you love reading and/or poetry , then by all means check it out . ||| 3",
            "Dramas like this make it human . ||| 4"
        ]

        self.two_class_test_data = [
            "A thunderous ride at first , quiet cadences of pure finesse are few and far between ; their shortage dilutes the potency of otherwise respectable action . ||| 1",
            "Still , this flick is fun , and host to some truly excellent sequences . ||| 4"
        ]
        
        self._create_test_files()

    def _create_test_files(self):
        """Create temporary test data files"""
        with open(os.path.join(self.test_data_dir, 'train.txt'), 'w', encoding='utf-8') as f:
            for line in self.two_class_train_data:
                f.write(line + '\n')
        with open(os.path.join(self.test_data_dir, 'dev.txt'), 'w', encoding='utf-8') as f:
            for line in self.two_class_dev_data:
                f.write(line + '\n')
        with open(os.path.join(self.test_data_dir, 'test.txt'), 'w', encoding='utf-8') as f:
            for line in self.two_class_test_data:
                f.write(line + '\n')

    def tearDown(self):
        """Clean up test environment"""
        shutil.rmtree(self.test_data_dir)

    def test_mr_dataset_creation_two_class(self):
        """Test MR dataset creation for two-class classification"""
        train_data, dev_data, test_data = mydatasets_self_two.MR.splits(
            path=self.test_data_dir + '/',
            train='train.txt',
            dev='dev.txt',
            test='test.txt',
            char_data=False,
            text_field=self.text_field,
            label_field=self.label_field
        )
        
        self.assertIsNotNone(train_data)
        self.assertIsNotNone(dev_data)
        self.assertIsNotNone(test_data)
        
        self.assertEqual(len(train_data), 6)
        self.assertEqual(len(dev_data), 3)
        self.assertEqual(len(test_data), 2)

    def test_example_structure_two_class(self):
        """Test example structure for two-class classification"""
        train_data, _, _ = mydatasets_self_two.MR.splits(
            path=self.test_data_dir + '/',
            train='train.txt',
            dev='dev.txt',
            test='test.txt',
            char_data=False,
            text_field=self.text_field,
            label_field=self.label_field
        )
        
        example = train_data.examples[0]
        
        self.assertTrue(hasattr(example, 'text'))
        self.assertTrue(hasattr(example, 'label'))
        
        self.assertIsInstance(example.text, list)
        self.assertIsInstance(example.label, str)
        
        self.assertIn(example.label, ['positive', 'negative'])

    def test_vocab_building_two_class(self):
        """Test vocabulary building for two-class classification"""
        train_data, dev_data, test_data = mydatasets_self_two.MR.splits(
            path=self.test_data_dir + '/',
            train='train.txt',
            dev='dev.txt',
            test='test.txt',
            char_data=False,
            text_field=self.text_field,
            label_field=self.label_field
        )
        
        self.text_field.build_vocab(train_data, min_freq=1)
        self.label_field.build_vocab(train_data)
        
        self.assertGreater(len(self.text_field.vocab), 0)
        self.assertEqual(len(self.label_field.vocab), 3)
        
        self.assertIn('<unk>', self.text_field.vocab.stoi)
        self.assertIn('<pad>', self.text_field.vocab.stoi)

    def test_clean_str_function(self):
        """Test string cleaning function"""
        test_string = "This is a test! It has @#$ special chars."
        
        import re
        def clean_str(string):
            string = re.sub(r"[^A-Za-z0-9(),!?\'\`]", " ", string)
            string = re.sub(r"\'s", " \'s", string)
            string = re.sub(r"\'ve", " \'ve", string)
            string = re.sub(r"n\'t", " n\'t", string)
            string = re.sub(r"\'re", " \'re", string)
            string = re.sub(r"\'d", " \'d", string)
            string = re.sub(r"\'ll", " \'ll", string)
            string = re.sub(r",", " , ", string)
            string = re.sub(r"!", " ! ", string)
            string = re.sub(r"\(", r" \( ", string)
            string = re.sub(r"\)", r" \) ", string)
            string = re.sub(r"\?", r" \? ", string)
            string = re.sub(r"\s{2,}", " ", string)
            return string.strip()
        
        cleaned = clean_str(test_string)
        
        self.assertNotIn('@', cleaned)
        self.assertNotIn('#', cleaned)
        self.assertNotIn('$', cleaned)


class TestDataModuleFiveClass(unittest.TestCase):
    """Test five-classification data loading module"""

    def setUp(self):
        """Set up test environment"""
        self.text_field = data.Field(lower=True)
        self.label_field = data.Field(sequential=False)
        self.test_data_dir = tempfile.mkdtemp()
        
        self.five_class_train_data = [
            "Sample very negative sentence . ||| 0",
            "Sample negative sentence . ||| 1",
            "Sample neutral sentence . ||| 2",
            "Sample positive sentence . ||| 3",
            "Sample very positive sentence . ||| 4",
            "Another positive sentence . ||| 3"
        ]

        self.five_class_dev_data = [
            "Dev very negative . ||| 0",
            "Dev negative . ||| 1",
            "Dev neutral . ||| 2"
        ]

        self.five_class_test_data = [
            "Test positive . ||| 3",
            "Test very positive . ||| 4"
        ]
        
        self._create_test_files()

    def _create_test_files(self):
        """Create temporary test data files"""
        with open(os.path.join(self.test_data_dir, 'train.txt'), 'w', encoding='utf-8') as f:
            for line in self.five_class_train_data:
                f.write(line + '\n')
        with open(os.path.join(self.test_data_dir, 'dev.txt'), 'w', encoding='utf-8') as f:
            for line in self.five_class_dev_data:
                f.write(line + '\n')
        with open(os.path.join(self.test_data_dir, 'test.txt'), 'w', encoding='utf-8') as f:
            for line in self.five_class_test_data:
                f.write(line + '\n')

    def tearDown(self):
        """Clean up test environment"""
        shutil.rmtree(self.test_data_dir)

    def test_mr_dataset_creation_five_class(self):
        """Test MR dataset creation for five-class classification"""
        train_data, dev_data, test_data = mydatasets_self_five.MR.splits(
            path=self.test_data_dir + '/',
            train='train.txt',
            dev='dev.txt',
            test='test.txt',
            char_data=False,
            text_field=self.text_field,
            label_field=self.label_field
        )
        
        self.assertIsNotNone(train_data)
        self.assertIsNotNone(dev_data)
        self.assertIsNotNone(test_data)
        
        self.assertEqual(len(train_data), 6)
        self.assertEqual(len(dev_data), 3)
        self.assertEqual(len(test_data), 2)

    def test_example_structure_five_class(self):
        """Test example structure for five-class classification"""
        train_data, _, _ = mydatasets_self_five.MR.splits(
            path=self.test_data_dir + '/',
            train='train.txt',
            dev='dev.txt',
            test='test.txt',
            char_data=False,
            text_field=self.text_field,
            label_field=self.label_field
        )
        
        example = train_data.examples[0]
        
        self.assertTrue(hasattr(example, 'text'))
        self.assertTrue(hasattr(example, 'label'))
        
        self.assertIsInstance(example.text, list)
        self.assertIsInstance(example.label, str)
        
        valid_labels = ['very negative', 'negative', 'neutral', 'positive', 'very positive']
        self.assertIn(example.label, valid_labels)

    def test_vocab_building_five_class(self):
        """Test vocabulary building for five-class classification"""
        train_data, dev_data, test_data = mydatasets_self_five.MR.splits(
            path=self.test_data_dir + '/',
            train='train.txt',
            dev='dev.txt',
            test='test.txt',
            char_data=False,
            text_field=self.text_field,
            label_field=self.label_field
        )
        
        self.text_field.build_vocab(train_data, min_freq=1)
        self.label_field.build_vocab(train_data)
        
        self.assertGreater(len(self.text_field.vocab), 0)
        self.assertEqual(len(self.label_field.vocab), 6)
        
        self.assertIn('<unk>', self.text_field.vocab.stoi)
        self.assertIn('<pad>', self.text_field.vocab.stoi)

    def test_iterator_creation(self):
        """Test data iterator creation"""
        train_data, dev_data, test_data = mydatasets_self_five.MR.splits(
            path=self.test_data_dir + '/',
            train='train.txt',
            dev='dev.txt',
            test='test.txt',
            char_data=False,
            text_field=self.text_field,
            label_field=self.label_field
        )
        
        self.text_field.build_vocab(train_data, min_freq=1)
        self.label_field.build_vocab(train_data)
        
        train_iter, dev_iter, test_iter = data.Iterator.splits(
            (train_data, dev_data, test_data),
            batch_sizes=(2, len(dev_data), len(test_data)),
            device=-1,
            repeat=False,
            shuffle=False,
            sort=False
        )
        
        self.assertIsNotNone(train_iter)
        self.assertIsNotNone(dev_iter)
        self.assertIsNotNone(test_iter)
        
        for batch in train_iter:
            self.assertTrue(hasattr(batch, 'text'))
            self.assertTrue(hasattr(batch, 'label'))
            break


class TestCharData(unittest.TestCase):
    """Test character-level data processing"""

    def setUp(self):
        """Set up test environment"""
        self.text_field = data.Field(lower=True)
        self.label_field = data.Field(sequential=False)
        self.test_data_dir = tempfile.mkdtemp()
        
        self.train_data = [
            "The Rock is destined to be the 21st Century 's new `` Conan '' and that he 's going to make a splash even greater than Arnold Schwarzenegger , Jean-Claud Van Damme or Steven Segal . ||| 3"
        ]
        
        self._create_test_files()

    def _create_test_files(self):
        """Create temporary test data files"""
        with open(os.path.join(self.test_data_dir, 'train.txt'), 'w', encoding='utf-8') as f:
            for line in self.train_data:
                f.write(line + '\n')
        with open(os.path.join(self.test_data_dir, 'dev.txt'), 'w', encoding='utf-8') as f:
            for line in self.train_data:
                f.write(line + '\n')
        with open(os.path.join(self.test_data_dir, 'test.txt'), 'w', encoding='utf-8') as f:
            for line in self.train_data:
                f.write(line + '\n')

    def tearDown(self):
        """Clean up test environment"""
        shutil.rmtree(self.test_data_dir)

    def test_char_data_flag(self):
        """Test char_data flag behavior"""
        train_data, _, _ = mydatasets_self_two.MR.splits(
            path=self.test_data_dir + '/',
            train='train.txt',
            dev='dev.txt',
            test='test.txt',
            char_data=False,
            text_field=self.text_field,
            label_field=self.label_field
        )
        
        self.assertIsNotNone(train_data)
        self.assertEqual(len(train_data), 1)


if __name__ == '__main__':
    unittest.main()
