// 全局变量
let modelData = [];
let filteredData = [];
let performanceChart = null;
let complexityChart = null;
let currentSortField = '';
let currentSortOrder = 'desc';

// 页面加载完成后初始化
document.addEventListener('DOMContentLoaded', function() {
    initApp();
});

// 初始化应用
async function initApp() {
    try {
        // 初始化图表
        initCharts();
        
        // 加载模型名称到筛选器
        await loadModelNames();
        
        // 加载模型数据
        await loadModelData();
        
        // 绑定事件监听器
        bindEventListeners();
        
    } catch (error) {
        console.error('初始化失败:', error);
        showError('加载数据失败，请刷新页面重试。');
    }
}

// 加载模型名称
async function loadModelNames() {
    try {
        const response = await fetch('/api/models/names');
        const result = await response.json();
        
        if (result.success) {
            populateModelFilter(result.data);
        }
    } catch (error) {
        console.error('加载模型名称失败:', error);
    }
}

// 填充模型筛选器
function populateModelFilter(names) {
    const container = document.getElementById('model-checkboxes');
    container.innerHTML = '';
    
    // 添加所有模型的复选框
    names.forEach(name => {
        const label = document.createElement('label');
        label.className = 'multiselect-option';
        
        const checkbox = document.createElement('input');
        checkbox.type = 'checkbox';
        checkbox.value = name;
        checkbox.className = 'model-checkbox';
        checkbox.checked = true; // 默认全选
        
        label.appendChild(checkbox);
        label.appendChild(document.createTextNode(' ' + name));
        container.appendChild(label);
    });
    
    // 更新选中的模型文字
    updateSelectedModelsText();
}

// 加载模型数据
async function loadModelData() {
    try {
        const response = await fetch('/api/models');
        const result = await response.json();
        
        if (result.success) {
            modelData = result.data;
            filteredData = [...modelData];
            updateTable();
            updateCharts();
            updateDataCount();
        }
    } catch (error) {
        console.error('加载模型数据失败:', error);
        throw error;
    }
}

// 初始化图表
function initCharts() {
    // 初始化性能对比图表
    const performanceChartDom = document.getElementById('performance-chart');
    performanceChart = echarts.init(performanceChartDom);
    
    // 初始化复杂度图表
    const complexityChartDom = document.getElementById('complexity-chart');
    complexityChart = echarts.init(complexityChartDom);
    
    // 窗口大小变化时调整图表
    window.addEventListener('resize', function() {
        performanceChart.resize();
        complexityChart.resize();
    });
}

// 更新所有图表
function updateCharts() {
    updatePerformanceChart();
    updateComplexityChart();
}

// 更新性能对比图表（准确率或F1分数）
function updatePerformanceChart() {
    const metricType = document.querySelector('input[name="metric-type"]:checked').value;
    
    // 按任务类型分组
    const sst2Data = filteredData.filter(item => item.task_type === 'SST-2 (2分类)');
    const sst1Data = filteredData.filter(item => item.task_type === 'SST-1 (5分类)');
    
    // 获取所有模型名称
    const allModels = [...new Set(filteredData.map(item => item.model_name))].sort();
    
    // 准备数据
    const sst2Values = allModels.map(model => {
        const item = sst2Data.find(d => d.model_name === model);
        return item ? item[metricType] : null;
    });
    
    const sst1Values = allModels.map(model => {
        const item = sst1Data.find(d => d.model_name === model);
        return item ? item[metricType] : null;
    });
    
    const metricName = metricType === 'accuracy' ? '准确率' : 'F1分数';
    
    const option = {
        title: {
            text: `模型${metricName}对比`,
            left: 'center',
            textStyle: {
                fontSize: 16,
                fontWeight: 'bold'
            }
        },
        tooltip: {
            trigger: 'axis',
            axisPointer: {
                type: 'shadow'
            },
            formatter: function(params) {
                let result = params[0].name + '<br/>';
                params.forEach(param => {
                    if (param.value !== null) {
                        result += param.marker + param.seriesName + ': ' + param.value.toFixed(2) + '%<br/>';
                    }
                });
                return result;
            }
        },
        legend: {
            data: ['SST-2 (2分类)', 'SST-1 (5分类)'],
            bottom: 0
        },
        grid: {
            left: '3%',
            right: '4%',
            bottom: '15%',
            top: '15%',
            containLabel: true
        },
        xAxis: {
            type: 'category',
            data: allModels,
            axisLabel: {
                rotate: 45,
                interval: 0
            }
        },
        yAxis: {
            type: 'value',
            name: metricName + ' (%)',
            min: function(value) {
                return Math.floor(value.min / 10) * 10;
            }
        },
        series: [
            {
                name: 'SST-2 (2分类)',
                type: 'bar',
                data: sst2Values,
                itemStyle: {
                    color: '#667eea'
                }
            },
            {
                name: 'SST-1 (5分类)',
                type: 'bar',
                data: sst1Values,
                itemStyle: {
                    color: '#764ba2'
                }
            }
        ]
    };
    
    performanceChart.setOption(option);
}

// 更新复杂度图表（参数量或推理耗时）
function updateComplexityChart() {
    const complexityType = document.querySelector('input[name="complexity-type"]:checked').value;
    
    // 获取所有模型名称和对应的数据
    const modelNames = [...new Set(filteredData.map(item => item.model_name))].sort();
    
    // 对于每个模型，计算平均值或取特定任务的值
    const values = modelNames.map(model => {
        const modelItems = filteredData.filter(item => item.model_name === model);
        if (modelItems.length > 0) {
            // 取平均值
            const sum = modelItems.reduce((acc, item) => acc + item[complexityType], 0);
            return sum / modelItems.length;
        }
        return null;
    });
    
    const complexityName = complexityType === 'parameters' ? '参数量 (M)' : '推理耗时 (s)';
    const color = complexityType === 'parameters' ? '#f093fb' : '#f5576c';
    
    const option = {
        title: {
            text: `模型${complexityName}对比`,
            left: 'center',
            textStyle: {
                fontSize: 16,
                fontWeight: 'bold'
            }
        },
        tooltip: {
            trigger: 'axis',
            axisPointer: {
                type: 'shadow'
            },
            formatter: function(params) {
                return params[0].name + '<br/>' + 
                       params[0].marker + params[0].seriesName + ': ' + 
                       params[0].value.toFixed(2) + (complexityType === 'parameters' ? ' M' : ' s');
            }
        },
        grid: {
            left: '3%',
            right: '4%',
            bottom: '15%',
            top: '15%',
            containLabel: true
        },
        xAxis: {
            type: 'category',
            data: modelNames,
            axisLabel: {
                rotate: 45,
                interval: 0
            }
        },
        yAxis: {
            type: 'value',
            name: complexityName
        },
        series: [
            {
                name: complexityName,
                type: 'bar',
                data: values,
                itemStyle: {
                    color: function(params) {
                        // 根据值的大小设置不同的颜色深浅
                        const value = params.value;
                        const max = Math.max(...values);
                        const ratio = value / max;
                        const r = Math.floor(240 - ratio * 50);
                        const g = Math.floor(147 - ratio * 50);
                        const b = Math.floor(251 - ratio * 50);
                        return `rgb(${r}, ${g}, ${b})`;
                    }
                },
                label: {
                    show: true,
                    position: 'top',
                    formatter: function(params) {
                        return params.value.toFixed(2);
                    }
                }
            }
        ]
    };
    
    complexityChart.setOption(option);
}

// 更新表格
function updateTable() {
    const tableBody = document.getElementById('table-body');
    
    if (filteredData.length === 0) {
        tableBody.innerHTML = '<tr><td colspan="8" class="empty">没有找到匹配的模型数据</td></tr>';
        return;
    }
    
    let html = '';
    filteredData.forEach(item => {
        html += `
            <tr>
                <td>${item.model_name}</td>
                <td>${item.task_type}</td>
                <td>${item.accuracy.toFixed(2)}</td>
                <td>${item.precision.toFixed(2)}</td>
                <td>${item.recall.toFixed(2)}</td>
                <td>${item.f1_score.toFixed(2)}</td>
                <td>${item.parameters.toFixed(1)}</td>
                <td>${item.inference_time.toFixed(2)}</td>
            </tr>
        `;
    });
    
    tableBody.innerHTML = html;
    updateSortIndicators();
}

// 更新数据计数
function updateDataCount() {
    const countElement = document.getElementById('data-count');
    countElement.textContent = `共 ${filteredData.length} 条数据`;
}

// 获取选中的模型名称列表
function getSelectedModels() {
    const checkboxes = document.querySelectorAll('.model-checkbox:checked');
    return Array.from(checkboxes).map(cb => cb.value);
}

// 更新选中的模型文字显示
function updateSelectedModelsText() {
    const selectedModels = getSelectedModels();
    const textElement = document.getElementById('selected-models-text');
    const allCheckboxes = document.querySelectorAll('.model-checkbox');
    const selectAllCheckbox = document.getElementById('select-all-models');
    
    if (selectedModels.length === 0) {
        textElement.textContent = '未选择模型';
    } else if (selectedModels.length === allCheckboxes.length) {
        textElement.textContent = '全部模型';
    } else if (selectedModels.length <= 3) {
        textElement.textContent = selectedModels.join(', ');
    } else {
        textElement.textContent = `已选择 ${selectedModels.length} 个模型`;
    }
    
    // 更新全选复选框的状态
    if (selectAllCheckbox) {
        if (selectedModels.length === 0) {
            selectAllCheckbox.checked = false;
            selectAllCheckbox.indeterminate = false;
        } else if (selectedModels.length === allCheckboxes.length) {
            selectAllCheckbox.checked = true;
            selectAllCheckbox.indeterminate = false;
        } else {
            selectAllCheckbox.checked = false;
            selectAllCheckbox.indeterminate = true;
        }
    }
}

// 切换下拉菜单的显示/隐藏
function toggleDropdown() {
    const header = document.getElementById('model-filter-header');
    const dropdown = document.getElementById('model-filter-dropdown');
    
    header.classList.toggle('active');
    dropdown.classList.toggle('show');
}

// 关闭下拉菜单
function closeDropdown() {
    const header = document.getElementById('model-filter-header');
    const dropdown = document.getElementById('model-filter-dropdown');
    
    header.classList.remove('active');
    dropdown.classList.remove('show');
}

// 应用筛选和排序
function applyFiltersAndSort() {
    const selectedModels = getSelectedModels();
    const taskFilter = document.getElementById('task-filter').value;
    const sortBy = document.getElementById('sort-by').value;
    const sortOrder = document.getElementById('sort-order').value;
    
    // 应用筛选
    filteredData = [...modelData];
    
    // 按选中的模型筛选
    if (selectedModels.length > 0) {
        filteredData = filteredData.filter(item => 
            selectedModels.includes(item.model_name)
        );
    } else {
        // 如果没有选中任何模型，显示空数据
        filteredData = [];
    }
    
    // 按任务类型筛选
    if (taskFilter) {
        filteredData = filteredData.filter(item => item.task_type === taskFilter);
    }
    
    // 应用排序
    if (sortBy) {
        currentSortField = sortBy;
        currentSortOrder = sortOrder;
        
        filteredData.sort((a, b) => {
            const aValue = a[sortBy];
            const bValue = b[sortBy];
            
            if (typeof aValue === 'string') {
                return sortOrder === 'asc' 
                    ? aValue.localeCompare(bValue) 
                    : bValue.localeCompare(aValue);
            } else {
                return sortOrder === 'asc' ? aValue - bValue : bValue - aValue;
            }
        });
    }
    
    // 更新UI
    updateTable();
    updateCharts();
    updateDataCount();
}

// 更新排序指示器
function updateSortIndicators() {
    const headers = document.querySelectorAll('#model-table th');
    
    headers.forEach(header => {
        const sortField = header.dataset.sort;
        const indicator = header.querySelector('.sort-indicator');
        
        if (sortField === currentSortField) {
            indicator.textContent = currentSortOrder === 'asc' ? ' ↑' : ' ↓';
        } else {
            indicator.textContent = '';
        }
    });
}

// 绑定模型复选框的事件监听器
function bindModelCheckboxListeners() {
    // 全选复选框
    const selectAllCheckbox = document.getElementById('select-all-models');
    if (selectAllCheckbox) {
        selectAllCheckbox.addEventListener('change', function() {
            const isChecked = this.checked;
            document.querySelectorAll('.model-checkbox').forEach(checkbox => {
                checkbox.checked = isChecked;
            });
            updateSelectedModelsText();
            applyFiltersAndSort();
        });
    }
    
    // 模型复选框（使用事件委托，因为复选框是动态生成的）
    const modelCheckboxesContainer = document.getElementById('model-checkboxes');
    if (modelCheckboxesContainer) {
        modelCheckboxesContainer.addEventListener('change', function(e) {
            if (e.target && e.target.classList.contains('model-checkbox')) {
                updateSelectedModelsText();
                applyFiltersAndSort();
            }
        });
    }
}

// 绑定事件监听器
function bindEventListeners() {
    // 多选组件头部点击事件
    const modelFilterHeader = document.getElementById('model-filter-header');
    if (modelFilterHeader) {
        modelFilterHeader.addEventListener('click', function(e) {
            // 阻止事件冒泡，防止立即触发点击外部关闭
            e.stopPropagation();
            toggleDropdown();
        });
    }
    
    // 点击下拉菜单内部时不关闭
    const modelFilterDropdown = document.getElementById('model-filter-dropdown');
    if (modelFilterDropdown) {
        modelFilterDropdown.addEventListener('click', function(e) {
            e.stopPropagation();
        });
    }
    
    // 点击外部区域关闭下拉菜单
    document.addEventListener('click', function(e) {
        const container = document.querySelector('.multiselect-container');
        if (container && !container.contains(e.target)) {
            closeDropdown();
        }
    });
    
    // 绑定模型复选框的事件监听器
    bindModelCheckboxListeners();
    
    // 其他筛选器变化事件
    document.getElementById('task-filter').addEventListener('change', applyFiltersAndSort);
    document.getElementById('sort-by').addEventListener('change', applyFiltersAndSort);
    document.getElementById('sort-order').addEventListener('change', applyFiltersAndSort);
    
    // 重置按钮
    document.getElementById('reset-btn').addEventListener('click', function() {
        // 重置所有模型复选框为选中状态
        document.querySelectorAll('.model-checkbox').forEach(checkbox => {
            checkbox.checked = true;
        });
        
        // 重置其他筛选器
        document.getElementById('task-filter').value = '';
        document.getElementById('sort-by').value = '';
        document.getElementById('sort-order').value = 'desc';
        
        // 更新选中的模型文字和全选状态
        updateSelectedModelsText();
        
        // 重置排序状态
        currentSortField = '';
        currentSortOrder = 'desc';
        
        // 应用筛选和排序
        applyFiltersAndSort();
    });
    
    // 图表单选按钮变化事件
    document.querySelectorAll('input[name="metric-type"]').forEach(radio => {
        radio.addEventListener('change', updatePerformanceChart);
    });
    
    document.querySelectorAll('input[name="complexity-type"]').forEach(radio => {
        radio.addEventListener('change', updateComplexityChart);
    });
    
    // 表头点击排序
    document.querySelectorAll('#model-table th').forEach(header => {
        header.addEventListener('click', function() {
            const sortField = this.dataset.sort;
            if (sortField) {
                // 如果点击的是当前排序字段，则切换排序方向
                if (sortField === currentSortField) {
                    currentSortOrder = currentSortOrder === 'asc' ? 'desc' : 'asc';
                } else {
                    currentSortField = sortField;
                    currentSortOrder = 'desc';
                }
                
                // 更新下拉框的值
                document.getElementById('sort-by').value = currentSortField;
                document.getElementById('sort-order').value = currentSortOrder;
                
                applyFiltersAndSort();
            }
        });
    });
}

// 显示错误信息
function showError(message) {
    const tableBody = document.getElementById('table-body');
    tableBody.innerHTML = `<tr><td colspan="8" class="error">${message}</td></tr>`;
}
