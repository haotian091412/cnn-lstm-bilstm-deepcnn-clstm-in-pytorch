import sys
sys.path.insert(0, '.')

import torch
import torchtext.data as data
from Config import config as configurable
from models.model_CNN_MUI import CNN_MUI
from DataLoader import mydatasets_self_two
from DataUtils.Common import pad, unk, seed_num

# 加载配置
config = configurable.Configurable(config_file='./Config/config.cfg')
config.CNN_MUI = True
config.CNN = False
config.BiGRU = False
config.cuda = False
config.batch_size = 2
config.epochs = 1

# 设置字段
text_field = data.Field(lower=True)
label_field = data.Field(sequential=False)
static_text_field = data.Field(lower=True)
static_label_field = data.Field(sequential=False)

# 加载数据
print("Loading data...")
train_data, dev_data, test_data = mydatasets_self_two.MR.splits(
    config.datafile_path, config.name_trainfile, config.name_devfile, config.name_testfile,
    config.char_data, text_field, label_field)

static_train_data, static_dev_data, static_test_data = mydatasets_self_two.MR.splits(
    config.datafile_path, config.name_trainfile, config.name_devfile, config.name_testfile,
    config.char_data, static_text_field, static_label_field)

# 构建vocab
text_field.build_vocab(train_data, min_freq=config.min_freq)
label_field.build_vocab(train_data)
static_text_field.build_vocab(static_train_data, static_dev_data, static_test_data, min_freq=config.min_freq)
static_label_field.build_vocab(static_train_data, static_dev_data, static_test_data)

print(f"text_field vocab size: {len(text_field.vocab)}")
print(f"static_text_field vocab size: {len(static_text_field.vocab)}")

# 创建迭代器
train_iter, dev_iter, test_iter = data.Iterator.splits(
    (train_data, dev_data, test_data), batch_sizes=(config.batch_size, len(dev_data), len(test_data)),
    device=-1, repeat=False, shuffle=False, sort=False)

static_train_iter, static_dev_iter, static_test_iter = data.Iterator.splits(
    (static_train_data, static_dev_data, static_test_data), batch_sizes=(config.batch_size, len(dev_data), len(test_data)),
    device=-1, repeat=False, shuffle=False, sort=False)

# 获取一个batch
batch = next(iter(train_iter))
static_batch = next(iter(static_train_iter))

print(f"\nBatch text shape: {batch.text.shape}")
print(f"Static batch text shape: {static_batch.text.shape}")
print(f"Batch text first sample: {batch.text[:, 0]}")
print(f"Static batch text first sample: {static_batch.text[:, 0]}")

# 检查两个batch的文本是否相同（原始文本）
print("\n检查vocab的映射差异:")
# 找一个例子看看索引差异
for i in range(10):
    word = text_field.vocab.itos[i]
    idx1 = text_field.vocab.stoi[word]
    idx2 = static_text_field.vocab.stoi.get(word, -1)
    if idx2 >= 0:
        print(f"Word: {word:20} text_field idx: {idx1:4d} static_text_field idx: {idx2:4d}")
    else:
        print(f"Word: {word:20} text_field idx: {idx1:4d} NOT in static")

# 现在测试模型
config.embed_num = len(text_field.vocab)
config.embed_num_mui = len(static_text_field.vocab)
config.class_num = len(label_field.vocab) - 1
config.paddingId = text_field.vocab.stoi[pad]
config.unkId = text_field.vocab.stoi[unk]
config.paddingId_mui = static_text_field.vocab.stoi[pad]
config.unkId_mui = static_text_field.vocab.stoi[unk]
config.word_Embedding = False
config.pretrained_weight = None
config.pretrained_weight_static = None

print("\nCreating MUI model...")
model = CNN_MUI(config)
print(model)

# 测试用train_iter的batch
print("\nTesting with train_iter batch (text_field)...")
try:
    feature = batch.text
    feature.data.t_()
    print(f"Input shape: {feature.shape}")
    output = model(feature)
    print(f"Output shape: {output.shape}")
    print("SUCCESS: Model works with text_field input!")
except Exception as e:
    print(f"ERROR: {e}")

# 测试用static_train_iter的batch
print("\nTesting with static_train_iter batch (static_text_field)...")
try:
    feature = static_batch.text
    feature.data.t_()
    print(f"Input shape: {feature.shape}")
    output = model(feature)
    print(f"Output shape: {output.shape}")
    print("SUCCESS: Model works with static_text_field input!")
except Exception as e:
    print(f"ERROR: {e}")

# 问题关键：如果用text_field的索引去查static_embed，会怎样？
print("\n=== 关键测试 ===")
print("embed_no_static.weight.shape:", model.embed_no_static.weight.shape)
print("embed_static.weight.shape:", model.embed_static.weight.shape)

# 检查最大索引
print(f"\ntext_field vocab size: {len(text_field.vocab)}, max index in batch: {batch.text.max().item()}")
print(f"static_text_field vocab size: {len(static_text_field.vocab)}, max index in static batch: {static_batch.text.max().item()}")

# 如果用一个batch的索引去查两个不同的embedding
x = batch.text.t()
print(f"\nInput x max value: {x.max().item()}, embed_static vocab size: {config.embed_num_mui}")
if x.max().item() >= config.embed_num_mui:
    print("ERROR: 索引越界！x中的索引超过了static嵌入层的vocab大小！")
