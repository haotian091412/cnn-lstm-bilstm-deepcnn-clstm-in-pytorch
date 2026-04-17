class ModelGraph {
    constructor(containerId, modelData, options = {}) {
        this.container = document.getElementById(containerId);
        this.modelData = modelData;
        this.options = {
            width: options.width || 600,
            height: options.height || 400,
            layerSpacing: options.layerSpacing || 80,
            nodeRadius: options.nodeRadius || 30,
            nodeWidth: options.nodeWidth || 100,
            nodeHeight: options.nodeHeight || 40,
            fontSize: options.fontSize || 12,
            ...options
        };
        
        this.svg = null;
        this.tooltip = null;
        this.init();
    }

    init() {
        if (!this.container) {
            console.error('Container not found');
            return;
        }

        this.svg = d3.select(this.container)
            .append('svg')
            .attr('width', this.options.width)
            .attr('height', this.options.height)
            .attr('viewBox', `0 0 ${this.options.width} ${this.options.height}`)
            .attr('preserveAspectRatio', 'xMidYMid meet');

        this.createTooltip();
        this.render();
    }

    createTooltip() {
        this.tooltip = d3.select('body')
            .append('div')
            .attr('class', 'model-tooltip')
            .style('position', 'absolute')
            .style('background', 'rgba(0, 0, 0, 0.9)')
            .style('color', 'white')
            .style('padding', '10px')
            .style('border-radius', '5px')
            .style('font-size', '12px')
            .style('max-width', '250px')
            .style('z-index', '1000')
            .style('pointer-events', 'none')
            .style('opacity', 0);
    }

    showTooltip(event, layer) {
        let content = `<strong>${layer.name}</strong><br>`;
        content += `<span style="color: #aaa;">${layer.description}</span><br><br>`;
        content += `<strong>输出形状:</strong> ${layer.shape}<br>`;
        
        if (layer.params !== 0) {
            content += `<strong>参数:</strong> ${layer.params}<br>`;
        }
        
        if (layer.kernelSizes) {
            content += `<strong>卷积核大小:</strong> [${layer.kernelSizes.join(', ')}]<br>`;
        }
        
        if (layer.numLayers) {
            content += `<strong>层数:</strong> ${layer.numLayers}<br>`;
        }
        
        if (layer.bidirectional) {
            content += `<strong>双向:</strong> 是<br>`;
        }

        this.tooltip
            .html(content)
            .style('opacity', 1)
            .style('left', (event.pageX + 15) + 'px')
            .style('top', (event.pageY - 10) + 'px');
    }

    hideTooltip() {
        this.tooltip.style('opacity', 0);
    }

    render() {
        const layers = this.modelData.layers;
        const totalLayers = layers.length;
        
        const startX = 60;
        const endX = this.options.width - 60;
        const availableWidth = endX - startX;
        const spacing = availableWidth / (totalLayers - 1);
        
        const centerY = this.options.height / 2;

        const defs = this.svg.append('defs');
        
        const filter = defs.append('filter')
            .attr('id', 'drop-shadow')
            .attr('x', '-50%')
            .attr('y', '-50%')
            .attr('width', '200%')
            .attr('height', '200%');
        
        filter.append('feGaussianBlur')
            .attr('in', 'SourceAlpha')
            .attr('stdDeviation', 2);
        
        filter.append('feOffset')
            .attr('dx', 0)
            .attr('dy', 1)
            .attr('result', 'offsetblur');
        
        const feComponentTransfer = filter.append('feComponentTransfer');
        feComponentTransfer.append('feFuncA')
            .attr('type', 'linear')
            .attr('slope', 0.3);
        
        const feMerge = filter.append('feMerge');
        feMerge.append('feMergeNode');
        feMerge.append('feMergeNode').attr('in', 'SourceGraphic');

        const arrowMarker = defs.append('marker')
            .attr('id', 'arrowhead')
            .attr('viewBox', '0 -5 10 10')
            .attr('refX', 20)
            .attr('refY', 0)
            .attr('markerWidth', 6)
            .attr('markerHeight', 6)
            .attr('orient', 'auto');

        arrowMarker.append('polygon')
            .attr('points', '0,-5 10,0 0,5')
            .attr('fill', '#95a5a6');

        const arrowMarkerSelected = defs.append('marker')
            .attr('id', 'arrowhead-selected')
            .attr('viewBox', '0 -5 10 10')
            .attr('refX', 20)
            .attr('refY', 0)
            .attr('markerWidth', 6)
            .attr('markerHeight', 6)
            .attr('orient', 'auto');

        arrowMarkerSelected.append('polygon')
            .attr('points', '0,-5 10,0 0,5')
            .attr('fill', '#3498db');

        this.svg.append('text')
            .attr('x', this.options.width / 2)
            .attr('y', 30)
            .attr('text-anchor', 'middle')
            .attr('font-size', '18px')
            .attr('font-weight', 'bold')
            .attr('fill', this.modelData.color)
            .text(`${this.modelData.name} 模型结构`);

        this.svg.append('text')
            .attr('x', this.options.width / 2)
            .attr('y', 50)
            .attr('text-anchor', 'middle')
            .attr('font-size', '12px')
            .attr('fill', '#7f8c8d')
            .text(this.modelData.description);

        layers.forEach((layer, index) => {
            if (index < layers.length - 1) {
                const x1 = startX + index * spacing;
                const x2 = startX + (index + 1) * spacing;
                
                this.svg.append('line')
                    .attr('class', 'connection-line')
                    .attr('x1', x1 + this.options.nodeWidth / 2)
                    .attr('y1', centerY)
                    .attr('x2', x2 - this.options.nodeWidth / 2)
                    .attr('y2', centerY)
                    .attr('stroke', '#bdc3c7')
                    .attr('stroke-width', 2)
                    .attr('marker-end', 'url(#arrowhead)');
            }
        });

        layers.forEach((layer, index) => {
            const x = startX + index * spacing - this.options.nodeWidth / 2;
            const y = centerY - this.options.nodeHeight / 2;
            
            const layerType = MODEL_TYPES[layer.type];
            const isInput = layer.type === 'input';
            
            const group = this.svg.append('g')
                .attr('class', 'layer-node')
                .style('cursor', 'pointer');

            if (isInput) {
                group.append('ellipse')
                    .attr('cx', startX + index * spacing)
                    .attr('cy', centerY)
                    .attr('rx', this.options.nodeRadius + 10)
                    .attr('ry', this.options.nodeRadius)
                    .attr('fill', layerType.color)
                    .attr('stroke', layerType.strokeColor)
                    .attr('stroke-width', 2)
                    .attr('filter', 'url(#drop-shadow)');
            } else {
                const rect = group.append('rect')
                    .attr('x', x)
                    .attr('y', y)
                    .attr('width', this.options.nodeWidth)
                    .attr('height', this.options.nodeHeight)
                    .attr('rx', 8)
                    .attr('ry', 8)
                    .attr('fill', layerType.color)
                    .attr('stroke', layerType.strokeColor)
                    .attr('stroke-width', 2)
                    .attr('filter', 'url(#drop-shadow)');

                const gradient = defs.append('linearGradient')
                    .attr('id', `gradient-${index}`)
                    .attr('x1', '0%')
                    .attr('y1', '0%')
                    .attr('x2', '0%')
                    .attr('y2', '100%');
                
                gradient.append('stop')
                    .attr('offset', '0%')
                    .attr('stop-color', layerType.color)
                    .attr('stop-opacity', 1);
                
                gradient.append('stop')
                    .attr('offset', '100%')
                    .attr('stop-color', layerType.strokeColor)
                    .attr('stop-opacity', 1);

                rect.attr('fill', `url(#gradient-${index})`);
            }

            group.append('text')
                .attr('x', startX + index * spacing)
                .attr('y', centerY)
                .attr('text-anchor', 'middle')
                .attr('dominant-baseline', 'middle')
                .attr('fill', 'white')
                .attr('font-size', this.options.fontSize)
                .attr('font-weight', 'bold')
                .text(layer.name);

            group.append('text')
                .attr('x', startX + index * spacing)
                .attr('y', centerY + this.options.nodeHeight / 2 + 15)
                .attr('text-anchor', 'middle')
                .attr('fill', '#7f8c8d')
                .attr('font-size', '10px')
                .text(layer.shape.split(', ').slice(-1)[0]);

            group.on('mouseover', (event) => {
                this.showTooltip(event, layer);
                
                if (!isInput) {
                    d3.select(group.node()).select('rect')
                        .transition()
                        .duration(200)
                        .attr('transform', 'scale(1.1)')
                        .attr('x', x - 5)
                        .attr('y', y - 2.5)
                        .attr('width', this.options.nodeWidth + 10)
                        .attr('height', this.options.nodeHeight + 5);
                }
            })
            .on('mouseout', () => {
                this.hideTooltip();
                
                if (!isInput) {
                    d3.select(group.node()).select('rect')
                        .transition()
                        .duration(200)
                        .attr('transform', 'scale(1)')
                        .attr('x', x)
                        .attr('y', y)
                        .attr('width', this.options.nodeWidth)
                        .attr('height', this.options.nodeHeight);
                }
            });
        });

        this.renderLegend();
    }

    renderLegend() {
        const legendY = this.options.height - 30;
        const legendStartX = 20;
        
        const legendItems = [
            { type: 'input', label: '输入' },
            { type: 'embedding', label: '嵌入' },
            { type: 'conv', label: '卷积' },
            { type: 'lstm', label: 'LSTM' },
            { type: 'bilstm', label: 'BiLSTM' },
            { type: 'pooling', label: '池化' },
            { type: 'linear', label: '全连接' },
            { type: 'dropout', label: 'Dropout' }
        ];

        const legendGroup = this.svg.append('g')
            .attr('transform', `translate(${legendStartX}, ${legendY})`);

        let currentX = 0;
        
        legendItems.forEach((item, index) => {
            const layerType = MODEL_TYPES[item.type];
            
            legendGroup.append('rect')
                .attr('x', currentX)
                .attr('y', -10)
                .attr('width', 16)
                .attr('height', 16)
                .attr('rx', 3)
                .attr('fill', layerType.color)
                .attr('stroke', layerType.strokeColor)
                .attr('stroke-width', 1);

            legendGroup.append('text')
                .attr('x', currentX + 22)
                .attr('y', 2)
                .attr('fill', '#7f8c8d')
                .attr('font-size', '11px')
                .text(item.label);

            currentX += 80;
        });
    }

    highlight() {
        this.container.style.boxShadow = `0 0 20px ${this.modelData.color}`;
        this.container.style.border = `2px solid ${this.modelData.color}`;
    }

    unhighlight() {
        this.container.style.boxShadow = 'none';
        this.container.style.border = '2px solid #ecf0f1';
    }

    destroy() {
        if (this.svg) {
            this.svg.remove();
        }
        if (this.tooltip) {
            this.tooltip.remove();
        }
    }
}

class ModelCard {
    constructor(modelData, onSelect, onDeselect) {
        this.modelData = modelData;
        this.onSelect = onSelect;
        this.onDeselect = onDeselect;
        this.isSelected = false;
        this.element = null;
        this.graph = null;
    }

    render() {
        this.element = document.createElement('div');
        this.element.className = 'model-card';
        this.element.dataset.modelName = this.modelData.name;
        
        this.element.innerHTML = `
            <div class="model-card-header" style="background: linear-gradient(135deg, ${this.modelData.color}dd, ${this.modelData.color})">
                <h3>${this.modelData.name}</h3>
                <p class="model-fullname">${this.modelData.fullName}</p>
            </div>
            <div class="model-card-body">
                <div class="model-graph-container" id="graph-${this.modelData.name}"></div>
                <div class="model-stats">
                    <div class="stat-item">
                        <span class="stat-label">总层数</span>
                        <span class="stat-value">${this.modelData.metrics.totalLayers}</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">可训练层</span>
                        <span class="stat-value">${this.modelData.metrics.trainableLayers}</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">参数量</span>
                        <span class="stat-value">${this.modelData.metrics.params.total}</span>
                    </div>
                </div>
                <div class="model-description">
                    <p>${this.modelData.description}</p>
                </div>
            </div>
            <div class="model-card-footer">
                <button class="select-btn">选择对比</button>
            </div>
        `;

        this.element.addEventListener('click', (e) => {
            if (e.target.closest('.select-btn')) {
                this.toggleSelection();
            }
        });

        setTimeout(() => {
            this.initGraph();
        }, 100);

        return this.element;
    }

    initGraph() {
        const container = document.getElementById(`graph-${this.modelData.name}`);
        if (container) {
            this.graph = new ModelGraph(`graph-${this.modelData.name}`, this.modelData, {
                width: 280,
                height: 180,
                layerSpacing: 45,
                nodeRadius: 18,
                nodeWidth: 60,
                nodeHeight: 28,
                fontSize: 10
            });
        }
    }

    toggleSelection() {
        this.isSelected = !this.isSelected;
        
        if (this.isSelected) {
            if (this.onSelect) {
                const canSelect = this.onSelect(this.modelData);
                if (!canSelect) {
                    this.isSelected = false;
                    return;
                }
            }
            this.element.classList.add('selected');
            if (this.graph) {
                this.graph.highlight();
            }
        } else {
            if (this.onDeselect) {
                this.onDeselect(this.modelData);
            }
            this.element.classList.remove('selected');
            if (this.graph) {
                this.graph.unhighlight();
            }
        }
    }

    getElement() {
        return this.element;
    }
}
