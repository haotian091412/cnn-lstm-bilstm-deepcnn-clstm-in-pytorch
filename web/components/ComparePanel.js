class ComparePanel {
    constructor(containerId) {
        this.container = document.getElementById(containerId);
        this.models = [];
        this.currentTab = 'structure';
        this.graphs = [];
    }

    setModels(models) {
        this.models = models;
        this.render();
    }

    render() {
        if (!this.container || this.models.length === 0) {
            return;
        }

        this.clearGraphs();
        
        switch (this.currentTab) {
            case 'structure':
                this.renderStructureComparison();
                break;
            case 'layers':
                this.renderLayersComparison();
                break;
            case 'params':
                this.renderParamsComparison();
                break;
            case 'complexity':
                this.renderComplexityComparison();
                break;
        }
    }

    clearGraphs() {
        this.graphs.forEach(graph => {
            if (graph && graph.destroy) {
                graph.destroy();
            }
        });
        this.graphs = [];
    }

    renderStructureComparison() {
        if (this.models.length === 1) {
            this.container.innerHTML = `
                <div class="single-model-view">
                    <h3>${this.models[0].name} - 模型结构</h3>
                    <div class="model-graph-large" id="compare-graph-0"></div>
                </div>
            `;
            
            setTimeout(() => {
                const graph = new ModelGraph('compare-graph-0', this.models[0], {
                    width: 700,
                    height: 400
                });
                this.graphs.push(graph);
            }, 50);
        } else {
            this.container.innerHTML = `
                <div class="side-by-side-comparison">
                    <div class="model-comparison-column">
                        <h3 style="color: ${this.models[0].color}">${this.models[0].name}</h3>
                        <div class="model-graph-large" id="compare-graph-0"></div>
                    </div>
                    <div class="model-comparison-column">
                        <h3 style="color: ${this.models[1].color}">${this.models[1].name}</h3>
                        <div class="model-graph-large" id="compare-graph-1"></div>
                    </div>
                </div>
                <div class="structure-diff" id="structureDiff"></div>
            `;
            
            setTimeout(() => {
                const graph0 = new ModelGraph('compare-graph-0', this.models[0], {
                    width: 350,
                    height: 350,
                    layerSpacing: 50,
                    nodeWidth: 70,
                    nodeHeight: 35
                });
                const graph1 = new ModelGraph('compare-graph-1', this.models[1], {
                    width: 350,
                    height: 350,
                    layerSpacing: 50,
                    nodeWidth: 70,
                    nodeHeight: 35
                });
                this.graphs.push(graph0, graph1);
                this.renderStructureDiff();
            }, 50);
        }
    }

    renderStructureDiff() {
        const diffContainer = document.getElementById('structureDiff');
        if (!diffContainer || this.models.length < 2) return;

        const model1 = this.models[0];
        const model2 = this.models[1];

        const layerTypes1 = this.getLayerTypeCounts(model1);
        const layerTypes2 = this.getLayerTypeCounts(model2);

        const allTypes = new Set([...Object.keys(layerTypes1), ...Object.keys(layerTypes2)]);
        
        let diffHTML = `
            <div class="diff-section">
                <h4>结构差异分析</h4>
                <div class="diff-grid">
                    <div class="diff-item">
                        <span class="diff-label">总层数对比:</span>
                        <span class="diff-value">
                            ${model1.name}: <strong>${model1.metrics.totalLayers}</strong> 层, 
                            ${model2.name}: <strong>${model2.metrics.totalLayers}</strong> 层
                            ${model1.metrics.totalLayers > model2.metrics.totalLayers ? 
                                `<span class="diff-indicator more">(${model1.name} 多 ${model1.metrics.totalLayers - model2.metrics.totalLayers} 层)</span>` : 
                                model1.metrics.totalLayers < model2.metrics.totalLayers ?
                                `<span class="diff-indicator less">(${model2.name} 多 ${model2.metrics.totalLayers - model1.metrics.totalLayers} 层)</span>` :
                                '<span class="diff-indicator same">(层数相同)</span>'}
                        </span>
                    </div>
        `;

        allTypes.forEach(type => {
            const count1 = layerTypes1[type] || 0;
            const count2 = layerTypes2[type] || 0;
            
            if (count1 !== count2) {
                const typeName = this.getLayerTypeName(type);
                diffHTML += `
                    <div class="diff-item">
                        <span class="diff-label">${typeName}层对比:</span>
                        <span class="diff-value">
                            ${model1.name}: <strong>${count1}</strong> 个, 
                            ${model2.name}: <strong>${count2}</strong> 个
                        </span>
                    </div>
                `;
            }
        });

        diffHTML += `
                </div>
            </div>
        `;

        diffContainer.innerHTML = diffHTML;
    }

    getLayerTypeCounts(model) {
        const counts = {};
        model.layers.forEach(layer => {
            counts[layer.type] = (counts[layer.type] || 0) + 1;
        });
        return counts;
    }

    getLayerTypeName(type) {
        const names = {
            input: '输入',
            embedding: '嵌入',
            conv: '卷积',
            lstm: 'LSTM',
            bilstm: 'BiLSTM',
            pooling: '池化',
            linear: '全连接',
            dropout: 'Dropout'
        };
        return names[type] || type;
    }

    renderLayersComparison() {
        if (this.models.length === 1) {
            this.renderSingleModelLayers(this.models[0]);
        } else {
            this.renderDualModelLayers();
        }
    }

    renderSingleModelLayers(model) {
        let html = `
            <div class="layers-comparison">
                <h3>${model.name} - 各层详情</h3>
                <div class="layers-table">
                    <table>
                        <thead>
                            <tr>
                                <th>层级</th>
                                <th>类型</th>
                                <th>名称</th>
                                <th>输出形状</th>
                                <th>参数量</th>
                            </tr>
                        </thead>
                        <tbody>
        `;

        model.layers.forEach((layer, index) => {
            const layerType = MODEL_TYPES[layer.type];
            html += `
                <tr>
                    <td>${index + 1}</td>
                    <td>
                        <span class="layer-type-badge" style="background: ${layerType.color}">
                            ${this.getLayerTypeName(layer.type)}
                        </span>
                    </td>
                    <td>${layer.name}</td>
                    <td>${layer.shape}</td>
                    <td>${layer.params === 0 ? '-' : layer.params}</td>
                </tr>
            `;
        });

        html += `
                        </tbody>
                    </table>
                </div>
            </div>
        `;

        this.container.innerHTML = html;
    }

    renderDualModelLayers() {
        const model1 = this.models[0];
        const model2 = this.models[1];
        const maxLayers = Math.max(model1.layers.length, model2.layers.length);

        let html = `
            <div class="layers-comparison">
                <h3>各层对比</h3>
                <div class="layers-table-comparison">
                    <table>
                        <thead>
                            <tr>
                                <th>层级</th>
                                <th colspan="2">${model1.name}</th>
                                <th colspan="2">${model2.name}</th>
                            </tr>
                            <tr>
                                <th></th>
                                <th>类型</th>
                                <th>名称</th>
                                <th>类型</th>
                                <th>名称</th>
                            </tr>
                        </thead>
                        <tbody>
        `;

        for (let i = 0; i < maxLayers; i++) {
            const layer1 = model1.layers[i];
            const layer2 = model2.layers[i];
            
            const layerType1 = layer1 ? MODEL_TYPES[layer1.type] : null;
            const layerType2 = layer2 ? MODEL_TYPES[layer2.type] : null;

            const hasDiff = layer1 && layer2 && (layer1.type !== layer2.type);

            html += `
                <tr class="${hasDiff ? 'diff-row' : ''}">
                    <td>${i + 1}</td>
                    <td>
                        ${layer1 ? `<span class="layer-type-badge" style="background: ${layerType1.color}">${this.getLayerTypeName(layer1.type)}</span>` : '-'}
                    </td>
                    <td>${layer1 ? layer1.name : '-'}</td>
                    <td>
                        ${layer2 ? `<span class="layer-type-badge" style="background: ${layerType2.color}">${this.getLayerTypeName(layer2.type)}</span>` : '-'}
                    </td>
                    <td>${layer2 ? layer2.name : '-'}</td>
                </tr>
            `;
        }

        html += `
                        </tbody>
                    </table>
                </div>
            </div>
        `;

        this.container.innerHTML = html;
    }

    renderParamsComparison() {
        if (this.models.length === 1) {
            this.renderSingleModelParams(this.models[0]);
        } else {
            this.renderDualModelParams();
        }
    }

    renderSingleModelParams(model) {
        let html = `
            <div class="params-comparison">
                <h3>${model.name} - 参数量分析</h3>
                <div class="params-summary">
                    <div class="param-summary-card">
                        <span class="param-label">总参数量</span>
                        <span class="param-value">${model.metrics.params.total}</span>
                    </div>
                </div>
                <div class="params-breakdown">
                    <h4>各部分参数量</h4>
                    <div class="params-chart" id="paramsChart"></div>
                    <div class="params-list">
        `;

        const params = model.metrics.params;
        Object.keys(params).forEach(key => {
            if (key !== 'total') {
                const keyName = this.getParamKeyName(key);
                html += `
                    <div class="param-item">
                        <span class="param-key">${keyName}:</span>
                        <span class="param-value-small">${params[key]}</span>
                    </div>
                `;
            }
        });

        html += `
                    </div>
                </div>
            </div>
        `;

        this.container.innerHTML = html;
        this.renderParamsChart(model);
    }

    renderDualModelParams() {
        const model1 = this.models[0];
        const model2 = this.models[1];

        let html = `
            <div class="params-comparison">
                <h3>参数量对比</h3>
                <div class="params-summary dual">
                    <div class="param-summary-card" style="border-left: 4px solid ${model1.color}">
                        <span class="param-model">${model1.name}</span>
                        <span class="param-value">${model1.metrics.params.total}</span>
                    </div>
                    <div class="param-summary-card" style="border-left: 4px solid ${model2.color}">
                        <span class="param-model">${model2.name}</span>
                        <span class="param-value">${model2.metrics.params.total}</span>
                    </div>
                </div>
                <div class="params-comparison-table">
                    <table>
                        <thead>
                            <tr>
                                <th>组件</th>
                                <th>${model1.name}</th>
                                <th>${model2.name}</th>
                                <th>差异</th>
                            </tr>
                        </thead>
                        <tbody>
        `;

        const params1 = model1.metrics.params;
        const params2 = model2.metrics.params;
        const allKeys = new Set([...Object.keys(params1), ...Object.keys(params2)]);

        allKeys.forEach(key => {
            const val1 = params1[key] || '0';
            const val2 = params2[key] || '0';
            const keyName = this.getParamKeyName(key);
            
            const num1 = this.parseParamValue(val1);
            const num2 = this.parseParamValue(val2);
            let diff = '';
            
            if (num1 > num2) {
                diff = `<span class="diff-indicator more">+${((num1 - num2) / num2 * 100).toFixed(1)}%</span>`;
            } else if (num1 < num2) {
                diff = `<span class="diff-indicator less">-${((num2 - num1) / num2 * 100).toFixed(1)}%</span>`;
            } else {
                diff = '<span class="diff-indicator same">相同</span>';
            }

            html += `
                <tr>
                    <td>${keyName}</td>
                    <td>${val1}</td>
                    <td>${val2}</td>
                    <td>${diff}</td>
                </tr>
            `;
        });

        html += `
                        </tbody>
                    </table>
                </div>
            </div>
        `;

        this.container.innerHTML = html;
    }

    getParamKeyName(key) {
        const names = {
            embedding: '嵌入层',
            conv: '卷积层',
            lstm: 'LSTM层',
            bilstm: 'BiLSTM层',
            linear: '全连接层',
            total: '总计'
        };
        return names[key] || key;
    }

    parseParamValue(value) {
        if (typeof value === 'number') return value;
        const str = String(value).replace('~', '');
        if (str.includes('M')) {
            return parseFloat(str) * 1000000;
        }
        if (str.includes('K')) {
            return parseFloat(str) * 1000;
        }
        return parseFloat(str) || 0;
    }

    renderParamsChart(model) {
        const chartContainer = document.getElementById('paramsChart');
        if (!chartContainer) return;

        const params = model.metrics.params;
        const data = [];
        
        Object.keys(params).forEach(key => {
            if (key !== 'total') {
                data.push({
                    name: this.getParamKeyName(key),
                    value: this.parseParamValue(params[key])
                });
            }
        });

        const total = data.reduce((sum, d) => sum + d.value, 0);
        
        chartContainer.innerHTML = `
            <div class="chart-bars">
                ${data.map(d => {
                    const percentage = (d.value / total * 100).toFixed(1);
                    return `
                        <div class="chart-bar-item">
                            <div class="chart-bar-label">${d.name}</div>
                            <div class="chart-bar-wrapper">
                                <div class="chart-bar" style="width: ${percentage}%; background: ${model.color}">
                                    <span class="chart-bar-percent">${percentage}%</span>
                                </div>
                            </div>
                            <div class="chart-bar-value">${this.formatValue(d.value)}</div>
                        </div>
                    `;
                }).join('')}
            </div>
        `;
    }

    formatValue(value) {
        if (value >= 1000000) {
            return (value / 1000000).toFixed(1) + 'M';
        }
        if (value >= 1000) {
            return (value / 1000).toFixed(1) + 'K';
        }
        return value.toString();
    }

    renderComplexityComparison() {
        if (this.models.length === 1) {
            this.renderSingleModelComplexity(this.models[0]);
        } else {
            this.renderDualModelComplexity();
        }
    }

    renderSingleModelComplexity(model) {
        const complexity = model.metrics.complexity;
        
        let html = `
            <div class="complexity-comparison">
                <h3>${model.name} - 计算复杂度分析</h3>
                <div class="complexity-cards">
                    <div class="complexity-card">
                        <h4>时间复杂度</h4>
                        <div class="complexity-formula">${complexity.time}</div>
                        <p class="complexity-explanation">${complexity.explanation}</p>
                    </div>
                    <div class="complexity-card">
                        <h4>空间复杂度</h4>
                        <div class="complexity-formula">${complexity.space}</div>
                    </div>
                </div>
                <div class="complexity-details">
                    <h4>优势与劣势</h4>
                    <div class="advantages-disadvantages">
                        <div class="advantages">
                            <h5>优势</h5>
                            <ul>
                                ${model.metrics.advantages.map(adv => `<li>${adv}</li>`).join('')}
                            </ul>
                        </div>
                        <div class="disadvantages">
                            <h5>劣势</h5>
                            <ul>
                                ${model.metrics.disadvantages.map(dis => `<li>${dis}</li>`).join('')}
                            </ul>
                        </div>
                    </div>
                </div>
            </div>
        `;

        this.container.innerHTML = html;
    }

    renderDualModelComplexity() {
        const model1 = this.models[0];
        const model2 = this.models[1];

        let html = `
            <div class="complexity-comparison">
                <h3>计算复杂度对比</h3>
                <div class="complexity-comparison-grid">
                    <div class="model-complexity-column">
                        <h4 style="color: ${model1.color}">${model1.name}</h4>
                        <div class="complexity-item">
                            <span class="complexity-label">时间复杂度:</span>
                            <span class="complexity-formula-small">${model1.metrics.complexity.time}</span>
                        </div>
                        <div class="complexity-item">
                            <span class="complexity-label">空间复杂度:</span>
                            <span class="complexity-formula-small">${model1.metrics.complexity.space}</span>
                        </div>
                    </div>
                    <div class="model-complexity-column">
                        <h4 style="color: ${model2.color}">${model2.name}</h4>
                        <div class="complexity-item">
                            <span class="complexity-label">时间复杂度:</span>
                            <span class="complexity-formula-small">${model2.metrics.complexity.time}</span>
                        </div>
                        <div class="complexity-item">
                            <span class="complexity-label">空间复杂度:</span>
                            <span class="complexity-formula-small">${model2.metrics.complexity.space}</span>
                        </div>
                    </div>
                </div>
                
                <div class="complexity-comparison-details">
                    <h4>详细对比</h4>
                    <div class="comparison-table">
                        <table>
                            <thead>
                                <tr>
                                    <th>维度</th>
                                    <th>${model1.name}</th>
                                    <th>${model2.name}</th>
                                </tr>
                            </thead>
                            <tbody>
                                <tr>
                                    <td class="category">计算效率</td>
                                    <td>${this.getEfficiencyLevel(model1.name)}</td>
                                    <td>${this.getEfficiencyLevel(model2.name)}</td>
                                </tr>
                                <tr>
                                    <td class="category">并行能力</td>
                                    <td>${this.getParallelismLevel(model1.name)}</td>
                                    <td>${this.getParallelismLevel(model2.name)}</td>
                                </tr>
                                <tr>
                                    <td class="category">内存占用</td>
                                    <td>${this.getMemoryLevel(model1.name)}</td>
                                    <td>${this.getMemoryLevel(model2.name)}</td>
                                </tr>
                                <tr>
                                    <td class="category">序列依赖</td>
                                    <td>${this.getSequenceDependency(model1.name)}</td>
                                    <td>${this.getSequenceDependency(model2.name)}</td>
                                </tr>
                            </tbody>
                        </table>
                    </div>
                </div>

                <div class="use-case-recommendation">
                    <h4>适用场景推荐</h4>
                    <div class="recommendation-grid">
                        <div class="recommendation-card">
                            <h5>推荐使用 ${model1.name}</h5>
                            <ul>
                                ${this.getUseCases(model1.name).map(uc => `<li>${uc}</li>`).join('')}
                            </ul>
                        </div>
                        <div class="recommendation-card">
                            <h5>推荐使用 ${model2.name}</h5>
                            <ul>
                                ${this.getUseCases(model2.name).map(uc => `<li>${uc}</li>`).join('')}
                            </ul>
                        </div>
                    </div>
                </div>
            </div>
        `;

        this.container.innerHTML = html;
    }

    getEfficiencyLevel(modelName) {
        const levels = {
            CNN: '高 - 可高度并行计算',
            LSTM: '中 - 序列依赖性限制并行',
            BiLSTM: '中低 - 双向计算增加复杂度',
            CLSTM: '低 - 混合结构计算量大'
        };
        return levels[modelName] || '未知';
    }

    getParallelismLevel(modelName) {
        const levels = {
            CNN: '优秀 - 卷积操作天然支持并行',
            LSTM: '一般 - 只能在batch维度并行',
            BiLSTM: '一般 - 只能在batch维度并行',
            CLSTM: '较差 - 混合结构限制并行能力'
        };
        return levels[modelName] || '未知';
    }

    getMemoryLevel(modelName) {
        const levels = {
            CNN: '低 - 参数量相对较少',
            LSTM: '中 - 需要存储隐藏状态',
            BiLSTM: '中高 - 双向隐藏状态加倍',
            CLSTM: '高 - 混合结构需要更多内存'
        };
        return levels[modelName] || '未知';
    }

    getSequenceDependency(modelName) {
        const levels = {
            CNN: '低 - 对序列位置不敏感',
            LSTM: '高 - 严格按顺序处理',
            BiLSTM: '高 - 严格按顺序处理(双向)',
            CLSTM: '中高 - CNN部分无依赖，LSTM部分有依赖'
        };
        return levels[modelName] || '未知';
    }

    getUseCases(modelName) {
        const useCases = {
            CNN: [
                '短文本分类',
                '关键词提取',
                '情感分析(简单)',
                '实时处理场景'
            ],
            LSTM: [
                '序列标注',
                '时间序列预测',
                '文本生成',
                '需要理解上下文的任务'
            ],
            BiLSTM: [
                '命名实体识别',
                '情感分析(复杂)',
                '问答系统',
                '机器翻译'
            ],
            CLSTM: [
                '复杂文本分类',
                '多模态任务',
                '需要结合局部和全局特征的任务',
                '高要求的NLP任务'
            ]
        };
        return useCases[modelName] || [];
    }

    setActiveTab(tabName) {
        this.currentTab = tabName;
        this.render();
    }
}
