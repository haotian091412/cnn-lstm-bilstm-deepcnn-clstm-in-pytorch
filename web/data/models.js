const MODELS_DATA = {
    CNN: {
        name: "CNN",
        fullName: "Convolutional Neural Network",
        description: "使用卷积操作提取文本特征，适合捕捉局部n-gram信息",
        color: "#3498db",
        layers: [
            {
                name: "Input",
                type: "input",
                description: "输入层 - 文本序列",
                shape: "None, seq_length",
                params: 0
            },
            {
                name: "Embedding",
                type: "embedding",
                description: "词嵌入层 - 将词索引映射为向量表示",
                shape: "None, seq_length, embed_dim",
                params: "vocab_size * embed_dim"
            },
            {
                name: "Dropout",
                type: "dropout",
                description: "Dropout层 - 防止过拟合",
                shape: "None, seq_length, embed_dim",
                params: 0
            },
            {
                name: "Conv2D",
                type: "conv",
                description: "卷积层 - 提取局部特征",
                shape: "None, num_filters, seq_length, 1",
                params: "kernel_sizes * embed_dim * num_filters",
                kernelSizes: [2, 3, 4, 5]
            },
            {
                name: "MaxPooling",
                type: "pooling",
                description: "最大池化层 - 保留最重要的特征",
                shape: "None, num_filters * len(kernel_sizes)",
                params: 0
            },
            {
                name: "Dropout",
                type: "dropout",
                description: "Dropout层 - 防止过拟合",
                shape: "None, num_filters * len(kernel_sizes)",
                params: 0
            },
            {
                name: "Linear",
                type: "linear",
                description: "全连接层 - 输出分类结果",
                shape: "None, num_classes",
                params: "(num_filters * len(kernel_sizes)) * num_classes"
            }
        ],
        metrics: {
            totalLayers: 7,
            trainableLayers: 3,
            params: {
                embedding: "~2M",
                conv: "~1M",
                linear: "~50K",
                total: "~3.05M"
            },
            complexity: {
                time: "O(n * k * d * f)",
                space: "O(n * f)",
                explanation: "n为序列长度，k为卷积核大小，d为嵌入维度，f为卷积核数量"
            },
            advantages: [
                "并行计算能力强，训练速度快",
                "善于捕捉局部n-gram特征",
                "参数量相对较少",
                "实现简单，易于理解"
            ],
            disadvantages: [
                "无法有效捕捉长距离依赖关系",
                "对序列顺序不敏感",
                "池化操作会丢失位置信息"
            ]
        }
    },
    
    LSTM: {
        name: "LSTM",
        fullName: "Long Short-Term Memory",
        description: "长短期记忆网络，通过门控机制解决长期依赖问题",
        color: "#e74c3c",
        layers: [
            {
                name: "Input",
                type: "input",
                description: "输入层 - 文本序列",
                shape: "None, seq_length",
                params: 0
            },
            {
                name: "Embedding",
                type: "embedding",
                description: "词嵌入层 - 将词索引映射为向量表示",
                shape: "None, seq_length, embed_dim",
                params: "vocab_size * embed_dim"
            },
            {
                name: "Dropout",
                type: "dropout",
                description: "Dropout层 - 防止过拟合",
                shape: "None, seq_length, embed_dim",
                params: 0
            },
            {
                name: "LSTM",
                type: "lstm",
                description: "LSTM层 - 捕捉序列依赖关系",
                shape: "None, seq_length, hidden_dim",
                params: "4 * ((embed_dim + hidden_dim) * hidden_dim + hidden_dim)",
                numLayers: 1
            },
            {
                name: "MaxPooling",
                type: "pooling",
                description: "最大池化层 - 聚合序列信息",
                shape: "None, hidden_dim",
                params: 0
            },
            {
                name: "Linear",
                type: "linear",
                description: "全连接层 - 输出分类结果",
                shape: "None, num_classes",
                params: "hidden_dim * num_classes"
            }
        ],
        metrics: {
            totalLayers: 6,
            trainableLayers: 3,
            params: {
                embedding: "~2M",
                lstm: "~500K",
                linear: "~5K",
                total: "~2.505M"
            },
            complexity: {
                time: "O(n * h^2)",
                space: "O(n * h)",
                explanation: "n为序列长度，h为隐藏层维度"
            },
            advantages: [
                "能够有效捕捉长距离依赖关系",
                "通过门控机制控制信息流动",
                "保留序列顺序信息",
                "适合处理变长序列"
            ],
            disadvantages: [
                "训练速度较慢，难以并行化",
                "参数量较大",
                "对短文本可能表现一般",
                "训练可能不稳定"
            ]
        }
    },
    
    BiLSTM: {
        name: "BiLSTM",
        fullName: "Bidirectional Long Short-Term Memory",
        description: "双向LSTM，同时考虑上下文信息",
        color: "#2ecc71",
        layers: [
            {
                name: "Input",
                type: "input",
                description: "输入层 - 文本序列",
                shape: "None, seq_length",
                params: 0
            },
            {
                name: "Embedding",
                type: "embedding",
                description: "词嵌入层 - 将词索引映射为向量表示",
                shape: "None, seq_length, embed_dim",
                params: "vocab_size * embed_dim"
            },
            {
                name: "Dropout",
                type: "dropout",
                description: "Dropout层 - 防止过拟合",
                shape: "None, seq_length, embed_dim",
                params: 0
            },
            {
                name: "BiLSTM",
                type: "bilstm",
                description: "双向LSTM层 - 同时捕捉前向和后向依赖",
                shape: "None, seq_length, 2 * hidden_dim",
                params: "2 * 4 * ((embed_dim + hidden_dim/2) * hidden_dim/2 + hidden_dim/2)",
                numLayers: 1,
                bidirectional: true
            },
            {
                name: "MaxPooling",
                type: "pooling",
                description: "最大池化层 - 聚合序列信息",
                shape: "None, 2 * hidden_dim",
                params: 0
            },
            {
                name: "Linear",
                type: "linear",
                description: "全连接层1 - 特征变换",
                shape: "None, hidden_dim / 2",
                params: "(2 * hidden_dim) * (hidden_dim / 2)"
            },
            {
                name: "Linear",
                type: "linear",
                description: "全连接层2 - 输出分类结果",
                shape: "None, num_classes",
                params: "(hidden_dim / 2) * num_classes"
            }
        ],
        metrics: {
            totalLayers: 7,
            trainableLayers: 4,
            params: {
                embedding: "~2M",
                bilstm: "~500K",
                linear: "~55K",
                total: "~2.555M"
            },
            complexity: {
                time: "O(n * h^2)",
                space: "O(n * h)",
                explanation: "n为序列长度，h为隐藏层维度（双向会加倍计算）"
            },
            advantages: [
                "同时利用上下文信息",
                "更全面的序列理解",
                "在情感分析等任务中表现优秀",
                "能够捕捉更丰富的语义信息"
            ],
            disadvantages: [
                "计算量是单向LSTM的2倍",
                "训练时间更长",
                "需要更多内存",
                "可能过拟合"
            ]
        }
    },
    
    CLSTM: {
        name: "CLSTM",
        fullName: "CNN-LSTM Hybrid Model",
        description: "CNN和LSTM的混合模型，结合两者优势",
        color: "#9b59b6",
        layers: [
            {
                name: "Input",
                type: "input",
                description: "输入层 - 文本序列",
                shape: "None, seq_length",
                params: 0
            },
            {
                name: "Embedding",
                type: "embedding",
                description: "词嵌入层 - 将词索引映射为向量表示",
                shape: "None, seq_length, embed_dim",
                params: "vocab_size * embed_dim"
            },
            {
                name: "Dropout",
                type: "dropout",
                description: "Dropout层 - 防止过拟合",
                shape: "None, seq_length, embed_dim",
                params: 0
            },
            {
                name: "Conv2D",
                type: "conv",
                description: "卷积层 - 提取局部特征",
                shape: "None, embed_dim, seq_length, 1",
                params: "kernel_sizes * embed_dim * embed_dim",
                kernelSizes: [2, 3, 4, 5]
            },
            {
                name: "LSTM",
                type: "lstm",
                description: "LSTM层 - 捕捉序列依赖关系",
                shape: "None, seq_length, hidden_dim",
                params: "4 * ((embed_dim + hidden_dim) * hidden_dim + hidden_dim)",
                numLayers: 1
            },
            {
                name: "MaxPooling",
                type: "pooling",
                description: "最大池化层 - 聚合序列信息",
                shape: "None, hidden_dim",
                params: 0
            },
            {
                name: "Linear",
                type: "linear",
                description: "全连接层1 - 特征变换",
                shape: "None, hidden_dim / 2",
                params: "hidden_dim * (hidden_dim / 2)"
            },
            {
                name: "Linear",
                type: "linear",
                description: "全连接层2 - 输出分类结果",
                shape: "None, num_classes",
                params: "(hidden_dim / 2) * num_classes"
            }
        ],
        metrics: {
            totalLayers: 8,
            trainableLayers: 5,
            params: {
                embedding: "~2M",
                conv: "~1.2M",
                lstm: "~500K",
                linear: "~55K",
                total: "~3.755M"
            },
            complexity: {
                time: "O(n * k * d^2 + n * h^2)",
                space: "O(n * max(d, h))",
                explanation: "n为序列长度，k为卷积核大小，d为嵌入维度，h为隐藏层维度"
            },
            advantages: [
                "结合CNN和LSTM的优势",
                "既捕捉局部特征又捕捉序列依赖",
                "在复杂任务中表现出色",
                "灵活性高，可以调整各部分权重"
            ],
            disadvantages: [
                "结构复杂，参数量大",
                "训练难度高，容易过拟合",
                "计算资源消耗大",
                "调参复杂"
            ]
        }
    }
};

const MODEL_TYPES = {
    input: {
        shape: "ellipse",
        color: "#95a5a6",
        strokeColor: "#7f8c8d"
    },
    embedding: {
        shape: "rect",
        color: "#3498db",
        strokeColor: "#2980b9"
    },
    dropout: {
        shape: "rect",
        color: "#9b59b6",
        strokeColor: "#8e44ad"
    },
    conv: {
        shape: "rect",
        color: "#e74c3c",
        strokeColor: "#c0392b"
    },
    lstm: {
        shape: "rect",
        color: "#2ecc71",
        strokeColor: "#27ae60"
    },
    bilstm: {
        shape: "rect",
        color: "#f39c12",
        strokeColor: "#e67e22"
    },
    pooling: {
        shape: "rect",
        color: "#1abc9c",
        strokeColor: "#16a085"
    },
    linear: {
        shape: "rect",
        color: "#e67e22",
        strokeColor: "#d35400"
    }
};
