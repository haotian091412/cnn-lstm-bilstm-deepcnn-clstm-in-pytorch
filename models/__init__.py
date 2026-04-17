# coding=utf-8
# @Author : bamtercelboo
# @Datetime : 2018/07/19 22:35
# @File : __init__.py
# @Last Modify Time : 2018/07/19 22:35
# @Contact : bamtercelboo@{gmail.com, 163.com}

"""
模型注册表 (Model Registry)
使用 model_name 字符串替代多个布尔开关，提高可维护性和可扩展性。

设计思路：
1. MODEL_REGISTRY: 存储所有模型的元信息（类、文件路径、训练器类型）
2. 工厂函数: 通过 model_name 获取模型实例和元信息
3. 新增模型只需在注册表添加一条记录，无需修改 main.py

训练器类型说明：
- "CNN": 使用 train_ALL_CNN.py 训练（CNN 系列模型）
- "LSTM": 使用 train_ALL_LSTM.py 训练（LSTM/GRU/RNN 系列模型）
"""

from models.model_CNN import CNN_Text
from models.model_HighWay_CNN import HighWay_CNN
from models.model_DeepCNN import DEEP_CNN
from models.model_LSTM import LSTM
from models.model_BiLSTM import BiLSTM
from models.model_CNN_LSTM import CNN_LSTM
from models.model_CLSTM import CLSTM
from models.model_GRU import GRU
from models.model_CBiLSTM import CBiLSTM
from models.model_CGRU import CGRU
from models.model_CNN_BiLSTM import CNN_BiLSTM
from models.model_BiGRU import BiGRU
from models.model_CNN_BiGRU import CNN_BiGRU
from models.model_CNN_MUI import CNN_MUI
from models.model_DeepCNN_MUI import DEEP_CNN_MUI
from models.model_BiLSTM_1 import BiLSTM_1
from models.model_HighWay_BiLSTM_1 import HighWay_BiLSTM_1


MODEL_REGISTRY = {
    "CNN": {
        "class": CNN_Text,
        "file": "model_CNN.py",
        "trainer": "CNN",
        "description": "基础 CNN 文本分类模型"
    },
    "HighWay_CNN": {
        "class": HighWay_CNN,
        "file": "model_HighWay_CNN.py",
        "trainer": "CNN",
        "description": "带 Highway 网络的 CNN 模型"
    },
    "DEEP_CNN": {
        "class": DEEP_CNN,
        "file": "model_DeepCNN.py",
        "trainer": "CNN",
        "description": "深度 CNN 模型"
    },
    "DEEP_CNN_MUI": {
        "class": DEEP_CNN_MUI,
        "file": "model_DeepCNN_MUI.py",
        "trainer": "CNN",
        "description": "多通道输入深度 CNN 模型"
    },
    "CNN_MUI": {
        "class": CNN_MUI,
        "file": "model_CNN_MUI.py",
        "trainer": "CNN",
        "description": "多通道输入 CNN 模型"
    },
    "LSTM": {
        "class": LSTM,
        "file": "model_LSTM.py",
        "trainer": "LSTM",
        "description": "基础 LSTM 模型"
    },
    "GRU": {
        "class": GRU,
        "file": "model_GRU.py",
        "trainer": "LSTM",
        "description": "GRU 模型"
    },
    "BiLSTM": {
        "class": BiLSTM,
        "file": "model_BiLSTM.py",
        "trainer": "LSTM",
        "description": "双向 LSTM 模型"
    },
    "BiLSTM_1": {
        "class": BiLSTM_1,
        "file": "model_BiLSTM_1.py",
        "trainer": "LSTM",
        "description": "双向 LSTM 变体模型"
    },
    "HighWay_BiLSTM_1": {
        "class": HighWay_BiLSTM_1,
        "file": "model_HighWay_BiLSTM_1.py",
        "trainer": "LSTM",
        "description": "带 Highway 网络的双向 LSTM 模型"
    },
    "CNN_LSTM": {
        "class": CNN_LSTM,
        "file": "model_CNN_LSTM.py",
        "trainer": "LSTM",
        "description": "CNN + LSTM 混合模型"
    },
    "CLSTM": {
        "class": CLSTM,
        "file": "model_CLSTM.py",
        "trainer": "LSTM",
        "description": "C-LSTM 模型"
    },
    "CBiLSTM": {
        "class": CBiLSTM,
        "file": "model_CBiLSTM.py",
        "trainer": "LSTM",
        "description": "C-BiLSTM 模型"
    },
    "CGRU": {
        "class": CGRU,
        "file": "model_CGRU.py",
        "trainer": "LSTM",
        "description": "C-GRU 模型"
    },
    "CNN_BiLSTM": {
        "class": CNN_BiLSTM,
        "file": "model_CNN_BiLSTM.py",
        "trainer": "LSTM",
        "description": "CNN + 双向 LSTM 混合模型"
    },
    "BiGRU": {
        "class": BiGRU,
        "file": "model_BiGRU.py",
        "trainer": "LSTM",
        "description": "双向 GRU 模型"
    },
    "CNN_BiGRU": {
        "class": CNN_BiGRU,
        "file": "model_CNN_BiGRU.py",
        "trainer": "LSTM",
        "description": "CNN + 双向 GRU 混合模型"
    }
}


def get_available_models():
    """
    获取所有可用的模型名称列表
    """
    return list(MODEL_REGISTRY.keys())


def get_model_info(model_name):
    """
    获取模型的元信息
    
    Args:
        model_name: 模型名称（如 "CNN", "LSTM" 等）
    
    Returns:
        dict: 包含 class, file, trainer, description 的字典
    
    Raises:
        ValueError: 如果 model_name 不在注册表中
    """
    if model_name not in MODEL_REGISTRY:
        available = ", ".join(get_available_models())
        raise ValueError(
            f"Unknown model name: '{model_name}'. "
            f"Available models: {available}"
        )
    return MODEL_REGISTRY[model_name]


def create_model(model_name, config):
    """
    工厂函数：根据 model_name 创建模型实例
    
    Args:
        model_name: 模型名称（如 "CNN", "LSTM" 等）
        config: 配置对象，包含模型初始化所需的参数
    
    Returns:
        nn.Module: 实例化的模型对象
    
    Example:
        >>> model = create_model("CNN", config)
    """
    model_info = get_model_info(model_name)
    model_class = model_info["class"]
    print(f"loading {model_name} model.....")
    print(f"Description: {model_info['description']}")
    return model_class(config)


def get_model_file(model_name):
    """
    获取模型文件的相对路径（用于复制到 snapshot）
    
    Args:
        model_name: 模型名称
    
    Returns:
        str: 模型文件路径，如 "model_CNN.py"
    """
    return get_model_info(model_name)["file"]


def get_trainer_type(model_name):
    """
    获取模型对应的训练器类型
    
    Args:
        model_name: 模型名称
    
    Returns:
        str: "CNN" 或 "LSTM"
    """
    return get_model_info(model_name)["trainer"]
